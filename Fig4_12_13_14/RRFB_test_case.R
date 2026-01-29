set.seed(42)
n <- 100
X <- matrix(rnorm(n * 3), ncol = 3)
X <- X / sqrt(rowSums(X^2))  # Normalize to sphere
y <- sin(3 * X[,1]) + rnorm(n, 0, 0.1)
n_est <- 10

model <- RRFB_Sphere$new(n_estimators = n_est, 
                         learning_rate = 0.1, 
                         random_state = 123)
model$fit(X, y)

y_pred_2 <- model$predict(X, cumulative_pred=TRUE)  # (n_estimators, n)
mses_test <- apply(y_pred_2, 1, \(cum_pred) mean((cum_pred-y)^2))  # (n_estimators)
y_pred <- y_pred_2[n_est, ]

if (FALSE) {
    y_pred_direct <- model$predict(X)
    print(y_pred - y_pred_direct)  # should be zero vector
    model$compute_cumulative_test_mse(y)
}

plot(y, y_pred, main = "RRB_Sphere: True vs Predicted", xlab = "True", ylab = "Predicted")
abline(0, 1)

str(model)
model$pred_times
model$fit_times
