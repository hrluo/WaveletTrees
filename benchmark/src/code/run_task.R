source(file.path(Sys.getenv("FRECHET_RUN_ROOT"),"code/load_engine.R"))
tid<-as.integer(commandArgs(TRUE)[1]);tasks<-jsonlite::read_json(file.path(root,"tasks.json"),simplifyVector=FALSE);task<-tasks[[tid+1]]
stopifnot(task$task_id==tid)
method<-task$method;key<-task$key;p<-file.path(root,"data",key);meta<-jsonlite::read_json(file.path(p,"metadata.json"),simplifyVector=TRUE)
out<-file.path(root,"results",sprintf("task-%06d",tid));if(dir.exists(out))stop("Refusing to replace an existing result directory")
tmp<-tempfile(sprintf("task-%06d-",tid),file.path(root,"attempts"));dir.create(tmp)
started<-proc.time()[3];n<-meta$n_train+meta$n_test
X<-matrix(readBin(file.path(p,"X.bin"),"double",n*3,size=8,endian="little"),n,3);y<-readBin(file.path(p,"y.bin"),"double",n,size=8,endian="little")
folds<-jsonlite::read_json(file.path(p,"folds.json"),simplifyVector=FALSE)
boost<-method%in%c("frechet_boost","rr_frechet_boost");rot<-method%in%c("rr_frechet_boost","rr_frechet_forest")
stages<-as.integer(if(boost)meta$stages else meta$forest_stages);rates<-if(boost)meta$learning_rates else 1
checkpoints<-as.integer(jsonlite::read_json(file.path(root,"config.json"),simplifyVector=TRUE)$display_stages);cfg<-jsonlite::read_json(file.path(root,"config.json"),simplifyVector=TRUE);stages<-as.integer(if(boost)cfg$tree$estimators else cfg$tree$forest_estimators)
checkpoint_error<-0
scale_train<-function(yy){if(!meta$scale_response)return(1);s<-sqrt(mean((yy-mean(yy))^2));if(s<=1e-12)1 else s}
search<-list();pooled<-list();warnings<-0;failures<-0
for(mtry in cfg$frechet_mtry) for(ei in seq_along(rates)){
 total<-numeric(length(stages));count<-0
 for(k in seq_along(folds)){
  tr<-as.integer(unlist(folds[[k]]$train))+1L;va<-as.integer(unlist(folds[[k]]$valid))+1L;s<-scale_train(y[tr]);set.seed(meta$seed+k-1L)
  fit<-scalar_scores(X[tr,,drop=FALSE],y[tr]/s,X[va,,drop=FALSE],stages,rates[ei],boost,rot,rotation,kmns_addr,y[va],s,as.integer(mtry))
  scores<-fit$mse;stopifnot(all(is.finite(scores)),fit$failures==0)
  total<-total+scores*length(va);count<-count+length(va);warnings<-warnings+fit$warnings;failures<-failures+fit$failures
  search[[length(search)+1]]<-data.frame(mtry=mtry,inner_fold=k-1L,n_estimators=stages,learning_rate=if(boost)rates[ei] else NA_real_,valid_mse=scores,n_valid=length(va),fit_n=length(tr),response_scale=s,seed=meta$seed+k-1L)
  progress<-list(task_id=tid,case_id=meta$case_id,method=method,replication=meta$replication,completed_paths=length(search),total_paths=length(cfg$frechet_mtry)*length(rates)*length(folds),elapsed_seconds=unname(proc.time()[3]-started))
  pp<-file.path(root,"progress",sprintf("task-%06d.json",tid));jsonlite::write_json(progress,paste0(pp,".tmp"),auto_unbox=TRUE);file.rename(paste0(pp,".tmp"),pp)
 }
 pooled[[length(pooled)+1]]<-data.frame(mtry=mtry,n_estimators=stages,learning_rate=if(boost)rates[ei] else NA_real_,validation_mse=total/count)
}
search<-do.call(rbind,search);pooled<-do.call(rbind,pooled);best<-pooled[which.min(pooled$validation_mse),]
# Freeze hyperparameters before accessing final test responses or scoring test paths.
selected<-list(n_estimators=as.integer(best$n_estimators),learning_rate=if(boost)best$learning_rate else NULL,rotate=rot,mtry=as.integer(best$mtry),nodesize=1,ERT=FALSE,validation_mse=best$validation_mse,final_fit_n=meta$n_train,path_max_estimators=max(stages))
jsonlite::write_json(selected,file.path(tmp,"selection_frozen.json"),auto_unbox=TRUE,pretty=TRUE,digits=17)
stages<-sort(unique(c(checkpoints,as.integer(best$n_estimators))))
tr<-seq_len(meta$n_train);te<-seq.int(meta$n_train+1,n);s<-scale_train(y[tr]);set.seed(meta$seed)
fit<-scalar_path(X[tr,,drop=FALSE],y[tr]/s,X[te,,drop=FALSE],stages,if(boost)best$learning_rate else 1,boost,rot,rotation,kmns_addr,as.integer(best$mtry))
stopifnot(all(is.finite(fit$train)),all(is.finite(fit$test)),fit$failures==0)
test<-fit$test*s;train<-fit$train*s;j<-match(best$n_estimators,stages);pp<-test[j,];tp<-train[j,]
testmse<-rowMeans((test-matrix(y[te],length(stages),length(te),byrow=TRUE))^2);trainmse<-rowMeans((train-matrix(y[tr],length(stages),length(tr),byrow=TRUE))^2)
selected$response_scale<-s
write.csv(search,file.path(tmp,"validation_search.csv"),row.names=FALSE);write.csv(pooled,file.path(tmp,"validation_pooled.csv"),row.names=FALSE)
write.csv(data.frame(n_estimators=stages,test_mse=testmse,train_mse=trainmse,selected=seq_along(stages)==j),file.path(tmp,"test_curve.csv"),row.names=FALSE)
write.csv(data.frame(local_index=te-1L,truth=y[te],prediction=pp),file.path(tmp,"predictions.csv"),row.names=FALSE)
write.csv(data.frame(local_index=tr-1L,truth=y[tr],prediction=tp),file.path(tmp,"train_predictions.csv"),row.names=FALSE)
metrics<-list(task_id=tid,case_id=meta$case_id,replication=meta$replication,method=method,key=key,n_train=meta$n_train,n_test=meta$n_test,inner_folds=length(folds),seed=meta$seed,test_mse=testmse[j],train_mse=trainmse[j],validation_mse=best$validation_mse,selected_params=selected,warnings=warnings+fit$warnings,failures=failures+fit$failures,checkpoint_max_absolute_error=checkpoint_error,seconds=unname(proc.time()[3]-started))
jsonlite::write_json(metrics,file.path(tmp,"metrics.json"),auto_unbox=TRUE,pretty=TRUE,digits=17)
stopifnot(!dir.exists(out),file.rename(tmp,out));cat("Completed",tid,meta$case_id,method,"MSE",format(testmse[j],digits=9),"seconds",metrics$seconds,"\n")
