# R matrices use x as their first index, following the imager convention.
args <- commandArgs(trailingOnly=TRUE)
src <- args[1]
method <- args[2]
w <- as.integer(args[3])
h <- as.integer(args[4])
x <- matrix(readBin(args[5], what="double", n=w*h, endian="little"), nrow=w)
set.seed(as.integer(args[7]))
if (startsWith(method,"BMA_cs")) {
    suppressPackageStartupMessages(library(WARP))
    hyper <- hyper_default(x, dim(x))
    estimate <- tree_fit(x, dim(x), hyper, as.integer(sub("BMA_cs","",method)))
} else if (method == "SHAH") {
    source(file.path(src, "shah.R"))
    estimate <- den.2s(x)$im.rec
} else if (method == "BART") {
    # Keep the BART training and prediction coordinates in the same order.
    X <- expand.grid(x1=seq_len(h), x2=seq_len(w))
    quick <- args[8] == "quick"
    fit <- BART::wbart(X, as.vector(x), ntree=if (quick) 2L else 200L,
                      nskip=if (quick) 0L else 5000L, ndpost=if (quick) 2L else 1000L,
                      keepevery=if (quick) 1L else 10L, printevery=1000L)
    estimate <- fit$yhat.train.mean
} else stop("Unknown R method")
stopifnot(length(estimate)==w*h, all(is.finite(estimate)), !file.exists(args[6]))
writeBin(as.double(estimate),args[6],endian="little")
