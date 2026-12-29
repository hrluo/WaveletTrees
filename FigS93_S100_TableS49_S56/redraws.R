# Check the mapping directly before using it to compress predictions.
args <- commandArgs(TRUE)
root <- normalizePath(args[1])
Sys.setenv(FRECHET_RUN_ROOT=root)
source(file.path(root,"code/load_engine.R"))
jobs <- read.csv(file.path(root,"jobs.csv"),stringsAsFactors=FALSE)
read_mat <- function(path,n,m) {
  a <- readBin(path,"double",n*m,endian="little")
  stopifnot(length(a)==n*m,all(is.finite(a)))
  matrix(a,nrow=n)
}
check <- function(i) {
  j <- jobs[i,]
  x <- read_mat(file.path(root,paste0(j$key,".bin")),1000L,4L)
  q <- read_mat(j$grid,12288L,3L)
  y <- read_mat(j$response,1000L,20L)
  fit <- function(v) {
    set.seed(j$seed)
    z <- scalar_tree(x[,1:3],v,q,kmns_addr)
    stopifnot(z$failures==0,length(z$pred)==nrow(q),all(is.finite(z$pred)))
    z
  }
  base <- fit(x[,4])
  # Node rows index the unique bootstrap sample, starting at zero.
  nboot <- length(base$boot)
  leaves <- Filter(function(node) node$col==0L,base$nodes)
  sizes <- vapply(leaves,function(node) length(node$rows),integer(1))
  rows <- as.integer(unlist(lapply(leaves,function(node) node$rows)))
  stopifnot(nboot>0L,!anyDuplicated(base$boot),all(base$boot>=0L & base$boot<nrow(x)),
            all(sizes==1L),identical(sort(rows),seq_len(nboot)-1L))
  writeLines(paste(nboot,length(leaves),sum(sizes==1L),sep=","),
             file.path(root,paste0(j$key,".leaves")))
  idx <- match(base$pred,x[,4])
  stopifnot(!anyNA(idx),!anyDuplicated(x[,4]))
  for (k in seq_len(ncol(y))) {
    z <- fit(y[,k])
    stopifnot(identical(z$boot,base$boot),!anyDuplicated(y[,k]),
              identical(as.double(z$pred),as.double(y[idx,k])))
  }
  writeBin(as.integer(idx-1L),file.path(root,paste0(j$key,".idx")),size=4,endian="little")
  TRUE
}
cores <- if (.Platform$OS.type=="windows") 1L else as.integer(args[2])
ok <- parallel::mclapply(seq_len(nrow(jobs)),check,mc.cores=cores,mc.set.seed=FALSE)
stopifnot(all(vapply(ok,identical,FALSE,TRUE)))
cat(nrow(jobs),"original fits and",20*nrow(jobs),"Fréchet redraws passed.\n")
