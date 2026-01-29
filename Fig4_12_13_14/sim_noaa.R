set.seed(37)

n_train <- 1941
X_train <- readr::read_csv("noaa_X_train_1941.csv", col) |> as.matrix()
X_test <- readr::read_csv("noaa_X_test_7766.csv", col) |> as.matrix()
y_train <- readr::read_csv("noaa_y_train_1941.csv", col) |> as.matrix()
y_test <- readr::read_csv("noaa_y_test_7766.csv", col) |> as.matrix()
# f_train <- readr::read_csv(glue::glue("Freq/sphere/f_train_{n_train}.csv"), col) |> as.matrix()
str(X_train)

use_FF <- FALSE  # If FALSE, use RRFB_Sphere

# install.packages("kmlShape")
library(FrechForest)  # doesn't work on Mac; only on my Linux machine
# remotes::install_github("Lcapitaine/FrechForest")
source("RRFB_Sphere.R")


for (n_tree in c(1000)) {
    print(glue::glue("ntree: {n_tree}"))
    start.time <- Sys.time()
    if (use_FF) {
        FRF <- FrechForest(Scalar=list(type="scalar", X=X_train, id=1:n_train), 
                           Y=list(type="scalar", Y=y_train, id=1:n_train), 
                           ERT=F, ntree=n_tree, ncores=2, importance=F)
    } else {
        RRFB <- RRFB_Sphere$new(n_estimators = n_tree, 
                                learning_rate = 0.05, 
                                random_state = my_seed)
        RRFB$fit(X_train, y_train)
    }
    run.time <- Sys.time() - start.time
    print(paste('run.time', run.time))
    
    start.time <- Sys.time()
    if (use_FF) {
        y_pred_train <- predict(FRF, Scalar=list(type="scalar", X=X_train, id=1:n_train))
    } else {
        y_pred_train <- RRFB$predict(X_train)
        fn_predtimestrain <- glue::glue("noaa_RRFB_predtimestrain_{n_train}_ntree{n_tree}.txt")
        RRFB$pred_times |> write.table(fn_predtimestrain, col.names=F, row.names=F)
    }
    pred.time <- Sys.time() - start.time
    print(paste('pred.time train', pred.time))
    train_mse <- (y_pred_train - y_train)^2  |> mean(na.rm=TRUE)
    print(glue::glue("train_mse: {train_mse}"))
    
    if (use_FF) {
        start.time <- Sys.time()
        inds_test <- 1:15300    # inds_test <- sample.int(nrow(X_test), 15300)
        y_pred <- predict(FRF, Scalar=list(type="scalar", X=X_test[inds_test,], id=1:length(inds_test)))
        pred.time <- Sys.time() - start.time
        print(paste('pred.time test', pred.time))
        test_mse <- (y_pred - y_test[inds_test])^2 |> mean(na.rm=TRUE)  # single value
        print(glue::glue("test_mse: {test_mse}"))
        fn_pred <- glue::glue("FF_pred_{n_train}_ntree{n_tree}.txt")
        y_pred |> write.table(fn_pred, col.names=F, row.names=F)
    } else {
        y_pred <- RRFB$predict(X_test, cumulative_pred=FALSE)
        fn_pred <- glue::glue("noaa_RRFB_pred_{n_train}_ntree{n_tree}.txt")
        y_pred |> write.table(fn_pred, col.names=F, row.names=F)
        fn_predtimestest <- glue::glue("noaa_RRFB_predtimestest_{n_train}_ntree{n_tree}.txt")
        RRFB$pred_times |> write.table(fn_predtimestest, col.names=F, row.names=F)
        fn_testmses <- glue::glue("noaa_RRFB_mse_{n_train}_ntree{n_tree}.txt")
        test_mses <- RRFB$compute_cumulative_test_mse(y_test) 
        test_mses |> write.table(fn_testmses, col.names=F, row.names=F)
    }
}


