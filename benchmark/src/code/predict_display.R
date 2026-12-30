source(file.path(Sys.getenv("FRECHET_RUN_ROOT"),"code/load_engine.R"))
tid<-as.integer(commandArgs(TRUE)[1]);task<-jsonlite::read_json(file.path(root,"tasks.json"),simplifyVector=FALSE)[[tid+1]]
metrics<-jsonlite::read_json(file.path(root,"results",sprintf("task-%06d",tid),"metrics.json"),simplifyVector=TRUE)
best<-metrics$selected_params;meta<-jsonlite::read_json(file.path(root,"data",task$key,"metadata.json"),simplifyVector=TRUE)
p<-file.path(root,"data",task$key);n<-meta$n_train+meta$n_test;X<-matrix(readBin(file.path(p,"X.bin"),"double",n*3,size=8),n,3);y<-readBin(file.path(p,"y.bin"),"double",n,size=8)
dp<-file.path(root,"output/maps",task$case_id);dm<-jsonlite::read_json(file.path(dp,"metadata.json"),simplifyVector=TRUE)
xmap<-matrix(readBin(file.path(dp,"X.bin"),"double",dm$n_map*3,size=8),dm$n_map,3)
tr<-seq_len(meta$n_train);te<-seq.int(meta$n_train+1,n);boost<-grepl("boost",task$method);rot<-grepl("^rr_",task$method)
set.seed(meta$seed);fit<-scalar_path(X[tr,,drop=FALSE],y[tr]/best$response_scale,rbind(X[te,,drop=FALSE],xmap),as.integer(best$n_estimators),if(boost)best$learning_rate else 1,boost,rot,rotation,kmns_addr,as.integer(best$mtry))
pred<-as.numeric(fit$test)*best$response_scale
old<-read.csv(file.path(root,"results",sprintf("task-%06d",tid),"predictions.csv"))$prediction
stopifnot(fit$failures==0,all(is.finite(pred)),max(abs(pred[seq_along(te)]-old))<1e-10*max(1,max(abs(old))))
out<-file.path(dp,paste0(task$method,".csv"));stopifnot(!file.exists(out));write.table(pred[-seq_along(te)],out,row.names=FALSE,col.names=FALSE)
jsonlite::write_json(list(task_id=tid,selected_n=best$n_estimators,max_test_prediction_error=max(abs(pred[seq_along(te)]-old)),max_absolute_training_error=max(abs(as.numeric(fit$train)*best$response_scale-y[tr]))),file.path(dp,paste0(task$method,"_verification.json")),auto_unbox=TRUE,pretty=TRUE,digits=17)
