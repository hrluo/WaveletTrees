# Fit the fixed-mtry=1 sensitivity paths. The reference scores are checked in Python.
args <- commandArgs(TRUE)
Sys.setenv(FRECHET_RUN_ROOT=normalizePath("."))
source("code/load_engine.R")
jobs <- read.csv("jobs.csv")
fit_one <- function(i) {
    j <- jobs[i,]
    dat <- function(s) readBin(file.path(j$key, s), "double", n=1e6L, endian="little")
    X <- matrix(dat("X"), ncol=3)
    y <- dat("y")
    Q <- matrix(dat("Q"), ncol=3)
    rot <- startsWith(j$method,"rr_")
    if (args[1]=="retune") {
        fold <- jsonlite::read_json(file.path(j$key,"fold.json"), simplifyVector=TRUE)
        tr <- fold$train + 1L
        va <- fold$valid + 1L
        scores <- lapply(c(.01,.02,.05,.1),function(rate) {
            set.seed(j$seed)
            v <- scalar_scores(X[tr,],y[tr],X[va,],seq_len(5000),rate,TRUE,rot,
                               rotation,kmns_addr,y[va],1,1L)
            stopifnot(v$failures==0,all(is.finite(v$mse)))
            data.frame(count=which.min(v$mse),rate=rate,mse=min(v$mse))
        })
        scores <- do.call(rbind,scores)
        pick <- scores[which.min(scores$mse),]
        j$count <- pick$count
        j$rate <- pick$rate
    }
    set.seed(j$seed)
    pred <- scalar_path(X,y,Q,as.integer(j$count),j$rate,TRUE,rot,rotation,kmns_addr,1L)
    stopifnot(pred$failures==0,length(pred$test)==12288L,all(is.finite(pred$test)))
    writeBin(as.double(pred$test),paste0(i,".bin"),endian="little")
    j
}
fits <- parallel::mclapply(seq_len(nrow(jobs)),fit_one,mc.cores=as.integer(args[2]),mc.set.seed=FALSE)
stopifnot(all(vapply(fits,is.data.frame,logical(1))))
write.csv(do.call(rbind,fits),"choices.csv",row.names=FALSE)
