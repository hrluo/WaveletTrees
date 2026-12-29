import numpy as np 
from copy import deepcopy
from IPUHCS import *
import time

# Gradient Boosting Regressor Class
class GradientBoostingRegressorImage:
    def __init__(self, n_estimators, learning_rate, weak_learner, n_iterations=1):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        #self.loss_function = loss_function
        self.weak_learner = weak_learner
        self.learners = [deepcopy(self.weak_learner) for _ in range(n_estimators)]
        self.initial_predicted_image = None
        self.n_iterations = n_iterations
        self.pruning = False
        self.train_MSEs = np.zeros([n_iterations, n_estimators])
        self.test_MSEs = np.zeros([n_iterations, n_estimators])
        self.train_MAEs = np.zeros([n_iterations, n_estimators])
        self.test_MAEs = np.zeros([n_iterations, n_estimators])
        self.fit_times = np.zeros([n_iterations, n_estimators])
        self.residual = None
        self.residual_test = None
        print('weak learner hyperparameters:')
        print(weak_learner.get_string_of_hyperparams())
        print('boosting hyperparameters:')
        print('\tlearning_rate', learning_rate)
        
    def fit(self, image=None, image_noiseless=None, method='mean'):

        if image is not None:
            self.image_shape = image.shape
        
        # mean_pixel_value = np.mean(image)
        # image = (image - mean_pixel_value)
        # image_scale = np.std(image)
        # image = image / image_scale # XX to avoid numerical errors, could be better
        

        # Initialize model with a constant value
        self.initial_predicted_image = self.get_model_zero(image)  # e.g., constant mean image
        residual = image - self.initial_predicted_image
        train_MSE = np.mean(residual**2)
        print('training MSE of constant mean image ===', np.round(train_MSE, decimals=5))
        if image_noiseless is not None:
            residual_test = image_noiseless - self.initial_predicted_image
            test_MSE = np.mean(residual_test**2)
            print('test MSE of constant mean image ===', np.round(test_MSE, decimals=5))

        # Iteratively fit weak learners
        j = 0
        start = time.time()
        for i in range(self.n_estimators):
            # Fit weak learner to residual
            learner_pred = self.learners[i].fit_and_predict(residual)  # learner fit function
            if self.pruning:
                self.learners[i].prune()

            # Compute learner contribution
            step_length = 1. 
            # lr = np.min([self.learning_rate, 1./self.n_estimators])
            lr = self.learning_rate
            learner_contribution = self.learning_rate * step_length * learner_pred

            residual -= learner_contribution
            train_MSE = np.mean(residual**2)
            train_MAE = np.mean(np.abs(residual))
            self.train_MSEs[j, i] = train_MSE
            self.train_MAEs[j, i] = train_MAE
            print('iter', j, 'learner', i, '  training MSE ===', np.round(train_MSE, decimals=5))
            if image_noiseless is not None:
                # current_pred_test = self.predict(X_test, regression_method=method)
                residual_test -= learner_contribution
                test_MSE = np.mean(residual_test**2)
                test_MAE = np.mean(np.abs(residual_test))
                self.test_MSEs[j, i] = test_MSE
                self.test_MAEs[j, i] = test_MAE
                print('iter', j, 'learner', i, '  test MSE ===', np.round(test_MSE, decimals=5))

            end = time.time()
            self.fit_times[j, i] = end - start
        
        self.residual = residual
        if image_noiseless is not None:
            self.residual_test = residual_test

    def get_model_zero(self, image):
        # Typically initialize with mean of y for regression tasks
        return np.mean(image) * np.ones(shape=image.shape)
    
    def get_reconstruction(self):
        img_to_ret = self.initial_predicted_image
        for lrnr in self.learners:
            reconstructed_image = lrnr.reconstruct_image()
            img_to_ret += self.learning_rate * reconstructed_image
        return img_to_ret
        
    @staticmethod
    def _shift(img, dr, dc):
        return np.roll(np.roll(img, dr, axis=0), dc, axis=1)

    @classmethod
    def cycle_spinning_denoise(
        cls,
        noisy_img: np.ndarray,
        *,
        n_estimators: int,
        learning_rate: float,
        weak_learner_kwargs: dict, # | None = None,
        shifts: list[tuple[int, int]], # | None = None,
    ) -> np.ndarray:
        """
        Train an independent booster for every cyclic shift and average them.

        Returns the translation‑invariant reconstruction.
        """
        if shifts is None:
            shifts = [(0, 0), (0, 1), (1, 0), (1, 1),
                      (0, -1), (-1, 0), (-1, -1), (1, -1), (-1, 1)]

        if weak_learner_kwargs is None:
            weak_learner_kwargs = {}

        acc = np.zeros_like(noisy_img, float)
        for dr, dc in shifts:
            img_s = cls._shift(noisy_img, dr, dc)

            wk = ImagePartitionerUH(**weak_learner_kwargs)
            booster = cls(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                weak_learner=wk,
            )
            booster.fit(img_s)
            rec_s = booster.get_reconstruction()   # (uses booster.learners)

            acc += cls._shift(rec_s, -dr, -dc)

        return acc / len(shifts)
