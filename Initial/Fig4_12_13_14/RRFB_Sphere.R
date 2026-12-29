
library(FrechForest)  # doesn't work on Mac; only on my Linux machine
library(R6)

# Helper: Random rotation matrix using QR decomposition
random_rotation_matrix <- function(p, rng) {
    Z <- matrix(rng$normal(n = p * p), nrow = p, ncol = p)
    qr_result <- qr(Z)
    Q <- qr.Q(qr_result)
    if (det(Q) < 0) {
        Q[, 1] <- -Q[, 1]
    }
    return(Q)
}

# Dummy rng wrapper using base R's RNG (for reproducibility)
RNGWrapper <- R6Class("RNGWrapper",
                      public = list(
                          initialize = function(seed = NULL) {
                              if (!is.null(seed)) set.seed(seed)
                          },
                          normal = function(n) {
                              rnorm(n)
                          }
                      )
)

# R6 Class: Rotation-based Gradient Boosting on Sphere
RRFB_Sphere <- R6Class("RRFB_Sphere",
                       public = list(
                           n_estimators = NULL,
                           learning_rate = NULL,
                           base_params = NULL,
                           rng = NULL,
                           to_rotate = NULL,
                           offset_ = NULL,
                           learners_ = NULL,
                           train_history_ = NULL,
                           R_ = NULL,
                           preds = NULL,
                           fit_times = NULL,
                           pred_times = NULL,
                           
                           initialize = function(n_estimators = 100, 
                                                 learning_rate = 0.1, 
                                                 base_params = list(), 
                                                 random_state = NULL, 
                                                 to_rotate = TRUE) {
                               self$n_estimators <- n_estimators
                               self$learning_rate <- learning_rate
                               self$base_params <- base_params
                               self$rng <- RNGWrapper$new(random_state)
                               self$to_rotate <- to_rotate
                               self$learners_ <- list()
                               self$train_history_ <- c()
                               self$R_ <- list()
                           },
                           
                           fit = function(X, y) {
                               self$offset_ <- mean(y)
                               residual <- y - self$offset_
                               self$fit_times <- numeric(self$n_estimators)
                               
                               for (t in seq_len(self$n_estimators)) {
                                   start_time <- proc.time()[3]
                                   if (self$to_rotate) {
                                       R <- random_rotation_matrix(ncol(X), self$rng)
                                   } else {
                                       R <- diag(1, ncol(X))
                                   }
                                   self$R_[[t]] <- R
                                   X_rot <- X %*% t(R)
                                   
                                   # # Train a SpherePartitionerUH (must exist and support fit/predict methods)
                                   # tree <- SpherePartitionerUH$new(self$base_params)$fit(X_rot, residual)
                                   # pred <- tree$predict(X_rot)
                                   
                                   # Train a FrechForest tree (must exist and support fit/predict methods)
                                   n_train <- length(y)
                                   # n_train <- nrow(X_rot)
                                   tree <- FrechForest(Scalar=list(type="scalar", X=X_rot, id=1:n_train), 
                                                       Y=list(type="scalar", Y=residual, id=1:n_train), 
                                                       ERT=F, ntree=1, ncores=2, importance=F)
                                   pred <- predict(tree, Scalar=list(type="scalar", X=X_rot, id=1:n_train))
                                   
                                   residual <- residual - self$learning_rate * pred
                                   end_time <- proc.time()[3]
                                   self$fit_times[t] <- end_time - start_time
                                   
                                   self$learners_[[t]] <- tree
                                   mse <- mean(residual^2)
                                   self$train_history_ <- c(self$train_history_, mse)
                                   cat(sprintf("[%03d/%d]  train-MSE = %.4f\n", t, self$n_estimators, mse))
                               }
                               
                               invisible(self)
                           },
                           
                           predict = function(X, cumulative_pred=FALSE) {
                               n <- nrow(X)
                               self$preds <- matrix(0, nrow = self$n_estimators, ncol = n)
                               self$pred_times <- numeric(self$n_estimators)
                               
                               for (i in seq_len(self$n_estimators)) {
                                   start_time <- proc.time()[3]
                                   R <- self$R_[[i]]
                                   tree <- self$learners_[[i]]
                                   X_rot <- X %*% t(R)
                                   # self$preds[i, ] <- tree$predict(X %*% t(R))
                                   self$preds[i, ] <- predict(tree, Scalar=list(type="scalar", X=X_rot, id=1:n))
                                   end_time <- proc.time()[3]
                                   self$pred_times[i] <- end_time - start_time
                               }
                               
                               if (cumulative_pred) {
                                   y_pred <- apply(self$preds, 2, cumsum)
                               } else {
                                   y_pred <- colSums(self$preds) 
                               }
                               return(y_pred * self$learning_rate + self$offset_)
                               
                               # if (cumulative_pred) {
                               #     y_cum_pred <- t(apply(self$preds, 1, cumsum)) * self$learning_rate + self$offset_
                               #     return(y_cum_pred)
                               # }
                               # 
                               # y_pred <- colSums(self$preds) * self$learning_rate + self$offset_
                               # return(y_pred)
                           },
                           
                           compute_cumulative_test_mse = function(y_test) {
                               tmp <- apply(self$preds, 2, cumsum) * self$learning_rate + self$offset_
                               mses <- numeric(self$n_estimators)
                               for (t in seq_len(self$n_estimators)) {
                                   mses[t] <- mean((tmp[t, ] - y_test)^2)
                               }
                               return(mses)
                           }
                       )
)
