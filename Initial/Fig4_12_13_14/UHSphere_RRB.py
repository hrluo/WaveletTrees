from UHSphere import *
import time
# ─────────────────────────────────────────────────────────────────────────────
#  Rotation helpers
# ─────────────────────────────────────────────────────────────────────────────
def random_rotation_matrix(p: int, rng: np.random.Generator):
    """Haar–uniform orthogonal matrix R \in \mathbb{R}^{p*p} (Mezzadri, 2006)."""
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    if np.linalg.det(Q) < 0:            # ensure det = +1 (SO(p))
        Q[:, 0] *= -1
    return Q

# ─────────────────────────────────────────────────────────────────────────────
#  3. RANDOM ROTATION Boosting
# ─────────────────────────────────────────────────────────────────────────────
class RRB_Sphere:
    """
    Gradient‐boosted ensemble of SpherePartitionerUH weak learners.
    ------------------------------------------------------------------
    Parameters
    ----------
    n_estimators : int         – number of trees
    learning_rate : float      – shrinkage eta  (typically (0.02,0.2)
    base_params : dict | None  – kwargs forwarded to SpherePartitionerUH
                                 (e.g. {'max_depth':5, 'min_points':4})
    random_state : int | None  – for reproducibility (seeds numpy)
    """
    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 base_params: dict | None = None,
                 random_state: int | None = None):
        self.n_estimators  = n_estimators
        self.learning_rate = learning_rate
        self.base_params   = base_params or {}
        # self.random_state  = random_state
        self.rng = np.random.default_rng(random_state)
        self.offset_       = None         # global mean
        self.learners_     = []           # fitted SpherePartitionerUH objects
        self.train_history_ = []          # MSE after each boosting step
        self.R_: list[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray):
        # if self.random_state is not None:
        #     np.random.seed(self.random_state)

        self.offset_   = y.mean()
        residual       = y - self.offset_
        self.fit_times = np.empty(self.n_estimators)

        for t in range(self.n_estimators):
            # print("SphereRotationBoostRegressor", t)
            start = time.time()
            R = random_rotation_matrix(X.shape[1], self.rng)
            self.R_.append(R)
            X_rot = (X @ R.T)            # still unit length because R\in SO(3)
            tree = SpherePartitionerUH(**self.base_params).fit(X_rot, residual)
            pred = tree.predict(X_rot)

            # Shrinkage update
            residual -= self.learning_rate * pred
            end = time.time()
            self.fit_times[t] = end - start

            # Book-keeping
            self.learners_.append(tree)
            mse = np.mean(residual ** 2)
            self.train_history_.append(mse)
            # Optional progress print
            print(f"[{t+1:03d}/{self.n_estimators}]  train-MSE = {mse:.4f}")

        return self

    # # ------------------------------------------------------------------
    # def predict(self, X: np.ndarray):
    #     y_pred = np.full(X.shape[0], self.offset_)
    #     for _, (tree, R) in enumerate(zip(self.learners_, self.R_)):
    #         y_pred += self.learning_rate * tree.predict(X @ R.T)
    #     return y_pred

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray):
        self.preds = np.zeros((self.n_estimators, len(X)))
        self.pred_times = np.empty(self.n_estimators)
        for i, (tree, R) in enumerate(zip(self.learners_, self.R_)):
            start = time.time()
            self.preds[i, :] += tree.predict(X @ R.T)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.sum(0) * self.learning_rate + self.offset_
    
    def compute_cumulative_test_mse(self, y_test):
        # Computes cumulative test mse w.r.t. learners
        # Requires having run self.predict() first
        tmp = np.cumsum(self.preds, axis=0) * self.learning_rate + self.offset_
        mses = np.empty(self.n_estimators)
        for t in range(self.n_estimators):
            mses[t] = np.mean((tmp[t,:] - y_test) ** 2)
        return mses
        # return [np.mean((tmp[t,:] - y_test) ** 2) for t in range(self.n_estimators)]

#print(STOP)
