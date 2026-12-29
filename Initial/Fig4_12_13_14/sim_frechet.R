my_seed <- 37
set.seed(my_seed)

n_train <- 300
n_test <- 2448 # 15300, 2448
X_train <- readr::read_csv(glue::glue("sim3_data_X_train_{n_train}.csv"), col) |> as.matrix()
X_test <- readr::read_csv(glue::glue("sim3_data_X_test_{n_test}.csv"), col) |> as.matrix()
y_train <- readr::read_csv(glue::glue("sim3_data_y_train_{n_train}.csv"), col) |> as.matrix()
y_test <- readr::read_csv(glue::glue("sim3_data_y_test_{n_test}.csv"), col) |> as.matrix()
f_train <- readr::read_csv(glue::glue("sim3_data_f_train_{n_train}.csv"), col) |> as.matrix()
str(X_train)
# 
# n_train <- 300
# X_train <- readr::read_csv("noaa_X_train_1941.csv", col) |> as.matrix()
# X_test <- readr::read_csv("noaa_X_test_7766.csv", col) |> as.matrix()
# y_train <- readr::read_csv("noaa_y_train_1941.csv", col) |> as.matrix()
# y_test <- readr::read_csv("noaa_y_test_7766.csv", col) |> as.matrix()
# str(X_train)

# use_FF <- FALSE  # If FALSE, use RRFB_Sphere

method_vec <- c("FB_Sphere", "RRFB_Sphere", "RRFF_Sphere", "FF")

# install.packages("kmlShape")
library(FrechForest)  # doesn't work on Mac; only on my Linux machine
# remotes::install_github("Lcapitaine/FrechForest")
source("RRFB_Sphere.R")
source("RRFF_Sphere.R")
for (method in method_vec[4]) {
    for (n_tree in c(1,2,5,10,20,50,100,200,500)[1:8]) {
        print(glue::glue("ntree: {n_tree}"))
        start.time <- Sys.time()
        if (method=="FF") {
            FRF <- FrechForest(Scalar=list(type="scalar", X=X_train, id=1:n_train), 
                               Y=list(type="scalar", Y=y_train, id=1:n_train), 
                               ERT=F, ntree=n_tree, ncores=2, importance=F)
        } else if (method=="RRFB_Sphere") {
            RRFB <- RRFB_Sphere$new(n_estimators = n_tree, 
                                    learning_rate = 0.05, 
                                    random_state = my_seed)
            RRFB$fit(X_train, y_train)
        } else if (method=="FB_Sphere") {
            FB <- RRFB_Sphere$new(n_estimators = n_tree, 
                                  learning_rate = 0.05, 
                                  random_state = my_seed, 
                                  to_rotate  = FALSE)
            FB$fit(X_train, y_train)
        } else if (method=="RRFF_Sphere") {
            RRFF <- RRFF_Sphere$new(n_estimators = n_tree, 
                                    random_state = my_seed)
            RRFF$fit(X_train, y_train)
        }
        run.time <- Sys.time() - start.time
        print(paste('run.time', run.time))
        
        if (method=="FF") {
            start.time <- Sys.time()
            y_pred_train <- predict(FRF, Scalar=list(type="scalar", X=X_train, id=1:n_train))
            pred.time <- Sys.time() - start.time
            print(paste('pred.time train', pred.time))
            fn_predtimestrain <- glue::glue("sim3_FF_predtimestrain_{n_train}_ntree{n_tree}.txt")
            pred.time |> write.table(fn_predtimestrain, col.names=F, row.names=F)
            # train_mse <- (y_pred_train - y_train)^2  |> mean(na.rm=TRUE)
            # print(glue::glue("train_mse: {train_mse}"))
        } else if (method=="RRFB_Sphere") {
            y_pred_train <- RRFB$predict(X_train)
            fn_predtimestrain <- glue::glue("sim3_RRFB_predtimestrain_{n_train}_ntree{n_tree}.txt")
            RRFB$pred_times |> write.table(fn_predtimestrain, col.names=F, row.names=F)
        } else if (method=="FB_Sphere") {
            y_pred_train <- FB$predict(X_train)
            fn_predtimestrain <- glue::glue("sim3_FB_predtimestrain_{n_train}_ntree{n_tree}.txt")
            FB$pred_times |> write.table(fn_predtimestrain, col.names=F, row.names=F)
        } else if (method=="RRFF_Sphere") {
            y_pred_train <- RRFF$predict(X_train)
            fn_predtimestrain <- glue::glue("sim3_RRFF_predtimestrain_{n_train}_ntree{n_tree}.txt")
            RRFF$pred_times |> write.table(fn_predtimestrain, col.names=F, row.names=F)
        }
        
        if (method=="FF") {
            start.time <- Sys.time()
            inds_test <- 1:n_test    # inds_test <- sample.int(nrow(X_test), 15300)
            y_pred <- predict(FRF, Scalar=list(type="scalar", X=X_test[inds_test,], id=1:length(inds_test)))
            pred.time <- Sys.time() - start.time
            print(paste('pred.time test', pred.time))
            fn_pred <- glue::glue("sim3_FF_pred_{n_train}_ntree{n_tree}.txt")
            y_pred |> write.table(fn_pred, col.names=F, row.names=F)
            fn_testmse <- glue::glue("sim3_FF_mse_{n_train}_ntree{n_tree}.txt")
            test_mse <- (y_pred - y_test[inds_test])^2 |> mean(na.rm=TRUE)  # single value
            test_mse |> write.table(fn_testmse, col.names=F, row.names=F)
            print(glue::glue("test_mse: {test_mse}"))
        } else if (method=="RRFB_Sphere") {
            y_pred <- RRFB$predict(X_test, cumulative_pred=FALSE)
            fn_pred <- glue::glue("sim3_RRFB_pred_{n_train}_ntree{n_tree}.txt")
            y_pred |> write.table(fn_pred, col.names=F, row.names=F)
            fn_predtimestest <- glue::glue("sim3_RRFB_predtimestest_{n_train}_ntree{n_tree}.txt")
            RRFB$pred_times |> write.table(fn_predtimestest, col.names=F, row.names=F)
            fn_testmses <- glue::glue("sim3_RRFB_mse_{n_train}_ntree{n_tree}.txt")
            test_mses <- RRFB$compute_cumulative_test_mse(y_test) 
            test_mses |> write.table(fn_testmses, col.names=F, row.names=F)
        } else if (method=="FB_Sphere") {
            y_pred <- FB$predict(X_test, cumulative_pred=FALSE)
            fn_pred <- glue::glue("sim3_FB_pred_{n_train}_ntree{n_tree}.txt")
            y_pred |> write.table(fn_pred, col.names=F, row.names=F)
            fn_predtimestest <- glue::glue("sim3_FB_predtimestest_{n_train}_ntree{n_tree}.txt")
            FB$pred_times |> write.table(fn_predtimestest, col.names=F, row.names=F)
            fn_testmses <- glue::glue("sim3_FB_mse_{n_train}_ntree{n_tree}.txt")
            test_mses <- FB$compute_cumulative_test_mse(y_test) 
            test_mses |> write.table(fn_testmses, col.names=F, row.names=F)
        } else if (method=="RRFF_Sphere") {
            y_pred <- RRFF$predict(X_test, show_each_learner=FALSE)
            fn_pred <- glue::glue("sim3_RRFF_pred_{n_train}_ntree{n_tree}.txt")
            y_pred |> write.table(fn_pred, col.names=F, row.names=F)
            fn_predtimestest <- glue::glue("sim3_RRFF_predtimestest_{n_train}_ntree{n_tree}.txt")
            RRFF$pred_times |> write.table(fn_predtimestest, col.names=F, row.names=F)
            fn_testmses <- glue::glue("sim3_RRFF_mse_{n_train}_ntree{n_tree}.txt")
            test_mses <- RRFF$compute_cumulative_test_mse(y_test) 
            test_mses |> write.table(fn_testmses, col.names=F, row.names=F)
            print(glue::glue("test_mse: {tail(test_mses, n=1L)}"))
        }
    }
}
