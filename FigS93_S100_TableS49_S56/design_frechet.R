# Replay one selected scalar ensemble or single tree on a supplied aligned grid.
root <- normalizePath(".")
Sys.setenv(FRECHET_RUN_ROOT=root)
source("code/load_engine.R")
job <- jsonlite::read_json("design.json",simplifyVector=TRUE)
read_matrix <- function(file,rows,cols) matrix(readBin(file,"double",rows*cols,endian="little"),nrow=rows)
X <- read_matrix("X.bin",1000L,3L)
Q <- read_matrix("grid.bin",12288L,3L)
Y <- read_matrix("responses.bin",1000L,job$draws)
for(method in names(job$methods)){
    opts <- job$methods[[method]]
    for(j in seq_len(job$draws)){
        set.seed(job$seed)
        if(method=="frechet_single"){
            fit <- scalar_tree(X,Y[,j],Q,kmns_addr)
            pred <- fit$pred
        }else{
            fit <- scalar_path(X,Y[,j],Q,as.integer(opts$count),opts$rate,
                grepl("boost$",method),startsWith(method,"rr_"),rotation,kmns_addr,as.integer(opts$mtry))
            pred <- as.vector(fit$test)
        }
        stopifnot(length(pred)==nrow(Q),fit$failures==0,all(is.finite(pred)))
        writeBin(as.double(pred),sprintf("%s_%02d.bin",method,j-1L),size=8,endian="little")
    }
}

