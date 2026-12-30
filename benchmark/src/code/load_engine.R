root<-Sys.getenv('FRECHET_RUN_ROOT');stopifnot(nzchar(root))
if (Sys.info()[['sysname']]=='Darwin' && dir.exists('/Library/Developer/CommandLineTools')) Sys.setenv(DEVELOPER_DIR='/Library/Developer/CommandLineTools')
library(Rcpp)
source(file.path(root,'code/frechet_cache.R'))
with_frechet_cache(root,function(cache){
  sourceCpp(file.path(root,'code',if(Sys.getenv('FRECHET_INSTRUMENTED')=='1')'instrumented.cpp' else 'scalar_frechet.cpp'),
            cacheDir=cache,rebuild=FALSE,showOutput=FALSE,env=.GlobalEnv)
})
kmns_addr<-getNativeSymbolInfo('kmns',getLoadedDLLs()[['stats']],withRegistrationInfo=FALSE)$address
rotation<-function(X=NULL,Xeval=NULL){Q<-qr.Q(qr(matrix(rnorm(9),3,3)));if(det(Q)<0)Q[,1]<- -Q[,1];if(is.null(X))Q else list(X%*%t(Q),Xeval%*%t(Q))}
# Rcpp exceptions unwind the RNGScope before this wrapper normalizes the
# condition class/message to Rtmax's original names<- error.
normalize_empty_tree<-function(f){
 force(f)
 function(...)tryCatch(f(...),error=function(e){
  if(identical(conditionMessage(e),"'names' attribute [3] must be the same length as the vector [0]"))
   stop(simpleError(conditionMessage(e),call=NULL))
  stop(e)
 })
}
for(nm in c('scalar_tree','scalar_path','scalar_scores'))assign(nm,normalize_empty_tree(get(nm)),envir=.GlobalEnv)
save_json<-function(object,path){
 tmp<-paste0(path,'.tmp');jsonlite::write_json(object,tmp,auto_unbox=TRUE,pretty=TRUE,digits=17,na='null')
 stopifnot(file.rename(tmp,path))
}
load_reference<-function(){
 library(stringr);ref<-new.env(parent=.GlobalEnv)
 for(f in list.files(file.path(root,'vendor/FrechForest-fa98224/R'),pattern='[.]R$',full.names=TRUE))sys.source(f,envir=ref)
 lockEnvironment(ref,bindings=TRUE);ref
}
