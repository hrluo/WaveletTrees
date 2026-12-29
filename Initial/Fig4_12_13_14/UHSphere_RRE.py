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
# 1) RANDOM ROTATION ENSEMBLE  (Blaser & Fryzlewicz, 2016)
# ─────────────────────────────────────────────────────────────────────────────
class RRE_Sphere:
    """
    Random Rotation Ensemble for SpherePartitionerUH.
      n_estimators : number of base trees
      base_params  : kwargs forwarded to SpherePartitionerUH
    """
    def __init__(self, n_estimators=100, base_params=None,
                 random_state: int | None = None):
        self.M = n_estimators
        self.base_params = base_params or {}
        self.rng = np.random.default_rng(random_state)
        self.models_: list[SpherePartitionerUH] = []
        self.R_: list[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    # ------------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X)
        self.fit_times = np.empty(self.M)
        for ii in range(self.M):
            print('RRE_Sphere',ii)
            start = time.time()
            R = random_rotation_matrix(X.shape[1], self.rng)
            self.R_.append(R)
            X_rot = (X @ R.T)            # still unit length because R\in SO(3)
            mdl = SpherePartitionerUH(**self.base_params).fit(X_rot, y)
            self.models_.append(mdl)
            end = time.time()
            self.fit_times[ii] = end - start
        return self

    # ------------------------------------------------------------------
    def predict(self, X_new):
        X_new = np.asarray(X_new)
        self.preds = np.zeros((self.M, len(X_new)))
        self.pred_times = np.empty(self.M)
        for i, (mdl, R) in enumerate(zip(self.models_, self.R_)):
            start = time.time()
            self.preds[i, :] = mdl.predict(X_new @ R.T)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.mean(0)

#print(STOP)
