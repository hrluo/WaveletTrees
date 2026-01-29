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
# 2) ROTATION FOREST (Rodríguez et al., 2006 – simplified to work for any p >= 1)
# ─────────────────────────────────────────────────────────────────────────────
from typing import List, Optional

# ----------------------------------------------------------------------
def _random_groups(p: int, K: int, rng: np.random.Generator):
    """Return a list of index arrays forming approx K disjoint groups of cols."""
    perm = rng.permutation(p)
    return np.array_split(perm, min(K, p))

# ----------------------------------------------------------------------
def _pca_block(X_block: np.ndarray):
    """
    Return an orthonormal loading matrix (k*k) for the columns in X_block.
    We use the *right* singular vectors so the shape is always square,
    even when k == 1.
    """
    _, _, Vt = np.linalg.svd(X_block - X_block.mean(0), full_matrices=False)
    return Vt.T            # (k * k) orthogonal

# ----------------------------------------------------------------------
class RotForest_Sphere:
    """
    Rotation Forest wrapper around SpherePartitionerUH.
    Parameters
    ----------
    n_estimators : int                – number of base trees
    K            : int                – desired number of feature groups
    bootstrap    : float \in (0,1]      – row subsample fraction for PCA
    base_params  : dict               – forwarded to SpherePartitionerUH
    random_state : int | None         – for reproducibility
    """

    def __init__(self,
                 n_estimators: int = 50,
                 K: int = 3,
                 bootstrap: float = 0.75,
                 base_params: Optional[dict] = None,
                 random_state: int | None = None):
        self.M = n_estimators
        self.K = K
        self.bootstrap = bootstrap
        self.base_params = base_params or {}
        self.rng = np.random.default_rng(random_state)

        # learned attributes
        self.models_: List[SpherePartitionerUH] = []
        self.R_: List[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X);  n, p = X.shape
        self.models_.clear(); self.R_.clear()
        self.fit_times = np.empty(self.M)

        for ii in range(self.M):
            print('RotForest_Sphere',ii)
            start = time.time()
            # 1) bootstrap rows for PCA
            rows = self.rng.choice(n, int(self.bootstrap * n), replace=True)

            # 2) randomly group features, run PCA inside each group
            R = np.eye(p)
            for g in _random_groups(p, self.K, self.rng):
                if len(g) == 0:
                    continue
                A = _pca_block(X[rows][:, g])   # (k*k) orthonormal
                R[np.ix_(g, g)] = A

            # 3) fit base tree on rotated data
            X_rot = X @ R.T                     # still on S² because R ∈ O(3)
            tree = SpherePartitionerUH(**self.base_params).fit(X_rot, y)
            end = time.time()

            self.R_.append(R); self.models_.append(tree)
            self.fit_times[ii] = end - start
        return self

    # ------------------------------------------------------------------
    def predict(self, X_new: np.ndarray):
        X_new = np.asarray(X_new)
        self.preds = np.zeros((self.M, len(X_new)))
        self.pred_times = np.empty(self.M)
        
        for i, (tree, R) in enumerate(zip(self.models_, self.R_)):
            start = time.time()
            self.preds[i, :] = tree.predict(X_new @ R.T)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.mean(0)

class RotForest_Sphere_SPCA:
    """
    Rotation-Forest with spherical PCA (See Luo, Purvis and Li, JMLR 2024) on bootstrap rows (S^2 only).
    """

    def __init__(self, n_estimators=50, base_params=None,
                 bootstrap=0.75, random_state=None):
        self.M = n_estimators
        self.base_params = base_params or {}
        self.bootstrap = bootstrap
        self.rng = np.random.default_rng(random_state)
        self.R_, self.models_ = [], []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    # ---------- spherical PCA rotation ---------------------------------
    def _spca_rotation(self, X_sub: np.ndarray) -> np.ndarray:
        mu = X_sub.mean(0);  mu /= np.linalg.norm(mu)          # intrinsic mean

        V = X_sub - (X_sub @ mu)[:, None] * mu                 # tangent vectors
        V = V[np.linalg.norm(V, axis=1) > 1e-12]               # drop zero rows
        if len(V) < 2:                                         # degenerate case
            # pick arbitrary orthonormal basis in plane ⟂ mu
            e1 = np.cross(mu, [1, 0, 0]);  e1 /= np.linalg.norm(e1)
            e2 = np.cross(mu, e1);         e2 /= np.linalg.norm(e2)
        else:
            _, _, Vt = np.linalg.svd(V, full_matrices=False)   # Vt: 3*3
            e1, e2 = Vt[0], Vt[1]                              # principal axes

        R = np.column_stack([e1, e2, mu])                      # 3*3 rotation
        if np.linalg.det(R) < 0: R[:, 0] *= -1                 # ensure det=+1
        return R

    # ---------- fit ----------------------------------------------------
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n = len(X)
        self.fit_times = np.empty(self.M)
        for ii in range(self.M):
            print('RotForest_Sphere_SPCA',ii)
            start = time.time()
            rows = self.rng.choice(n, int(self.bootstrap * n), replace=True)
            R = self._spca_rotation(X[rows])
            self.R_.append(R)
            mdl = SpherePartitionerUH(**self.base_params).fit(X @ R.T, y)
            self.models_.append(mdl)
            end = time.time()
            self.fit_times[ii] = end - start
        return self

    # ---------- predict ------------------------------------------------
    def predict(self, X_new):
        X_new = np.asarray(X_new, float)
        self.preds = np.empty((self.M, len(X_new)))
        self.pred_times = np.empty(self.M)
        for i, (mdl, R) in enumerate(zip(self.models_, self.R_)):
            start = time.time()
            self.preds[i] = mdl.predict(X_new @ R.T)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.mean(0)

#print(STOP)
