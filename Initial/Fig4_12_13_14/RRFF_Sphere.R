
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
RRFF_Sphere <- R6Class("RRFF_Sphere",
                       public = list(
                           n_estimators = NULL,
                           # learning_rate = NULL,
                           base_params = NULL,
                           rng = NULL,
                           # offset_ = NULL,
                           learners_ = NULL,
                           train_history_ = NULL,
                           R_ = NULL,
                           preds = NULL,
                           fit_times = NULL,
                           pred_times = NULL,
                           
                           initialize = function(n_estimators = 100, base_params = list(), random_state = NULL) {
                               self$n_estimators <- n_estimators
                               self$base_params <- base_params
                               self$rng <- RNGWrapper$new(random_state)
                               self$learners_ <- list()
                               self$train_history_ <- c()
                               self$R_ <- list()
                           },
                           
                           fit = function(X, y) {
                               self$fit_times <- numeric(self$n_estimators)
                               
                               for (t in seq_len(self$n_estimators)) {
                                   start_time <- proc.time()[3]
                                   R <- random_rotation_matrix(ncol(X), self$rng)
                                   self$R_[[t]] <- R
                                   X_rot <- X %*% t(R)
                                   
                                   # Train a FrechForest tree (must exist and support fit/predict methods)
                                   n_train <- length(y)
                                   tree <- FrechForest(Scalar=list(type="scalar", X=X_rot, id=1:n_train), 
                                                       Y=list(type="scalar", Y=y, id=1:n_train), 
                                                       ERT=F, ntree=1, ncores=2, importance=F)
                                   # pred <- predict(tree, Scalar=list(type="scalar", X=X_rot, id=1:n_train))
                                   
                                   end_time <- proc.time()[3]
                                   self$fit_times[t] <- end_time - start_time
                                   
                                   self$learners_[[t]] <- tree
                                   # mse <- mean(residual^2)
                                   # self$train_history_ <- c(self$train_history_, mse)
                                   # cat(sprintf("[%03d/%d]  train-MSE = %.4f\n", t, self$n_estimators, mse))
                               }
                               
                               invisible(self)
                           },
                           
                           predict = function(X, show_each_learner=FALSE) {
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
                               
                               if (show_each_learner) {
                                   return(self$preds)
                               } 
                               return(colMeans(self$preds))
                           },
                           
                           compute_cumulative_test_mse = function(y_test) {
                               # Uses predictions in self$preds
                               mses <- numeric(self$n_estimators)
                               for (t in seq_len(self$n_estimators)) {
                                   pred_up_to_t <- colMeans(self$preds[1:t, , drop=FALSE])
                                   residual <- pred_up_to_t - y_test
                                   mses[t] <- mean(residual^2)
                               }
                               return(mses)
                           }
                       )
)
