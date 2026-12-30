# Binary benchmark definitions.
"""Spherical regression with binary unbalanced Haar trees.

The 20 faces of the icosahedron form the roots. Each tree selects a split
by the absolute wavelet detail coefficient and predicts using leaf means.
"""
from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List

def point_in_triangle_signed(p, a, b, c):
    """Closed, outward-oriented triangle test; ownership is assigned separately."""
    if a is None or b is None or c is None:
        return False
    return bool(_triangle_mask(np.asarray(p, float), (a, b, c)))

def normalize(v: np.ndarray) -> np.ndarray:
    """Return *unit‑length* copy of a vector or array of shape (…,3)."""
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)

def spherical_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Girard’s theorem via the solid‑angle / atan2 formula (numerically stable)."""
    num = abs(np.dot(a, np.cross(b, c)))
    den = 1 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a)
    return 2 * math.atan2(num, den)

def point_in_spherical_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, *, atol=1e-08) -> bool:
    area_tot = spherical_triangle_area(a, b, c)
    area_sum = spherical_triangle_area(p, b, c) + spherical_triangle_area(a, p, c) + spherical_triangle_area(a, b, p)
    return abs(area_sum - area_tot) <= atol

def foot_on_arc(p: np.ndarray, a: np.ndarray, b: np.ndarray, eps=1e-12):
    """
    Orthogonal projection of point p (unit vector) onto the great-circle arc AB.
    Returns a unit vector on S² that lies ON the *minor* arc from A→B.
    If the perpendicular foot falls outside the arc, the closer endpoint
    (A or B) is returned.
    """
    n = np.cross(a, b)
    if np.linalg.norm(n) < eps:
        return a.copy()
    n /= np.linalg.norm(n)
    q = p - np.dot(p, n) * n
    q /= np.linalg.norm(q)
    if np.arccos(np.clip(np.dot(a, q), -1, 1)) + np.arccos(np.clip(np.dot(q, b), -1, 1)) - np.arccos(np.clip(np.dot(a, b), -1, 1)) > 1e-06:
        return a if np.dot(p, a) > np.dot(p, b) else b
    return q
_phi = (1 + 5 ** 0.5) / 2
_vertices = np.array([[0, 1, _phi], [0, -1, _phi], [0, 1, -_phi], [0, -1, -_phi], [1, _phi, 0], [-1, _phi, 0], [1, -_phi, 0], [-1, -_phi, 0], [_phi, 0, 1], [-_phi, 0, 1], [_phi, 0, -1], [-_phi, 0, -1]], dtype=float)
_vertices = normalize(_vertices)
_faces = [(0, 1, 8), (0, 4, 5), (0, 5, 9), (0, 8, 4), (0, 9, 1), (1, 6, 8), (1, 7, 6), (1, 9, 7), (2, 3, 11), (2, 4, 10), (2, 5, 4), (2, 10, 3), (2, 11, 5), (3, 6, 7), (3, 7, 11), (3, 10, 6), (4, 8, 10), (5, 11, 9), (6, 10, 8), (7, 9, 11)]
GEOMETRY_TOL = 1e-12

def _as_sphere_points(X):
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError('Expected an (n, 3) array of unit sphere points.')
    if not np.all(np.isfinite(X)) or not np.allclose(np.linalg.norm(X, axis=1), 1.0, rtol=0.0, atol=1e-08):
        raise ValueError('Sphere inputs must be finite unit vectors.')
    return X

def _unit_edge_normal(a, b):
    normal = np.cross(a, b)
    length = np.linalg.norm(normal)
    if length <= np.finfo(float).eps:
        raise ValueError('Degenerate spherical edge.')
    return normal / length

def _triangle_mask(points, vertices):
    a, b, c = vertices
    points = np.asarray(points, float)
    scores = [np.sum(points * _unit_edge_normal(u, v), axis=-1) for u, v in ((a, b), (b, c), (c, a))]
    return np.logical_and.reduce([s >= -GEOMETRY_TOL for s in scores])

def _triangle_owners(points, triangles):
    """Assign every point to the first accepting triangle, exactly once."""
    points = np.asarray(points, float)
    owners = np.full(len(points), -1, dtype=int)
    for j, vertices in enumerate(triangles):
        accept = _triangle_mask(points, vertices)
        owners[(owners < 0) & accept] = j
    if np.any(owners < 0):
        raise ValueError('Triangle collection does not cover the input points.')
    return owners

def _root_owners(points):
    return _triangle_owners(points, [_vertices[list(f)] for f in _faces])

def _binary_left_mask(points, left_vertices):
    """Route by the shared cut only; points within tolerance go left."""
    _, cut_point, opposite_vertex = left_vertices
    normal = _unit_edge_normal(cut_point, opposite_vertex)
    return np.sum(np.asarray(points, float) * normal, axis=-1) >= -GEOMETRY_TOL

def _binary_indices(points, indices, left_vertices):
    indices = np.asarray(indices, dtype=int)
    left = _binary_left_mask(points[indices], left_vertices)
    return (indices[left].tolist(), indices[~left].tolist())

def _child_index(point, children):
    if len(children) == 2:
        left = children[0]
        return 0 if _binary_left_mask(point, (left.v0, left.v1, left.v2)) else 1
    triangles = [(ch.v0, ch.v1, ch.v2) for ch in children]
    return int(_triangle_owners(np.asarray(point)[None, :], triangles)[0])
point_check_handle = point_in_triangle_signed

@dataclass
class Node:
    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    depth: int
    idx: List[int]
    mean: float | None = None
    coeff: float | None = None
    children: List['Node'] = field(default_factory=list)

    def contains(self, p: np.ndarray) -> bool:
        return point_check_handle(p, self.v0, self.v1, self.v2)

class SpherePartitionerUH:
    """
    Greedy unbalanced-Haar regression on scattered spherical data.
    Shrinkage rule: split only when |w| > τ·σ  (σ given or estimated).
    method = 'balance'      : 2-child, longest-edge midpoint
           = 'adapt'        : 2-child, choose the best edge but still midpoint 
           = 'adapt_vertex' : 2-child, choose the best edge and the split point
    """

    def __init__(self, *, max_depth=5, min_points=10, method='balance', sigma: float=0.01, tau: float=1.0):
        self.max_depth, self.min_points = (max_depth, min_points)
        self.method = method
        self.sigma = sigma
        self.tau = tau
        self.root_nodes: List[Node] = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X, self.y = (_as_sphere_points(X), np.asarray(y, float))
        if self.y.shape != (len(self.X),) or not np.all(np.isfinite(self.y)):
            raise ValueError('Responses must be a finite vector matching X.')
        self.n = len(y)
        self.root_nodes = self._build_icosahedron()
        if self.method == 'balance':
            for node in self.root_nodes:
                self._grow_binary(node)
        elif self.method == 'adapt':
            for node in self.root_nodes:
                self._grow(node)
        elif self.method == 'adapt_vertex':
            for node in self.root_nodes:
                self._grow_adapt(node)
        else:
            raise ValueError(f"Unsupported binary rule {self.method!r}. Choose 'balance', 'adapt' or 'adapt_vertex'.")
        return self

    def _build_icosahedron(self) -> List[Node]:
        owners = _root_owners(self.X)
        return [Node(*_vertices[list(face)], 0, np.flatnonzero(owners == j).tolist()) for j, face in enumerate(_faces)]

    def _great_circle_len(u, v):
        """Great-circle distance (radians) between two unit vectors on S²."""
        return math.acos(np.clip(np.dot(u, v), -1.0, 1.0))

    def _compute_coeff_2children(self, node: Node, verts1, verts2):
        idx1, idx2 = _binary_indices(self.X, node.idx, verts1)
        if not idx1 or not idx2:
            return None
        if len(idx1) < self.min_points or len(idx2) < self.min_points:
            return None
        mean1, mean2 = (self.y[idx1].mean(), self.y[idx2].mean())
        area1, area2 = (len(idx1), len(idx2))
        area_p = area1 + area2
        w = math.sqrt(area1 * area2 / area_p) * (mean1 - mean2)
        return w

    def _grow_binary(self, node: Node):
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0
        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return
        candidates = [(node.v0, node.v1, node.v2), (node.v1, node.v2, node.v0), (node.v2, node.v0, node.v1)]
        a, b, c = max(candidates, key=lambda t: math.acos(np.clip(np.dot(t[0], t[1]), -1.0, 1.0)))
        m = normalize(a + b)
        verts1, verts2 = ((a, m, c), (m, b, c))
        idx1, idx2 = _binary_indices(self.X, node.idx, verts1)
        if len(idx1) < self.min_points or len(idx2) < self.min_points:
            return
        child1 = Node(*verts1, node.depth + 1, idx1)
        child2 = Node(*verts2, node.depth + 1, idx2)
        node.children = [child1, child2]
        node.coeff = self._compute_coeff_2children(node, verts1, verts2)
        for ch in node.children:
            self._grow_binary(ch)

    def _grow(self, node: Node):
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0
        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return
        best = None
        for a, b, c in ((node.v0, node.v1, node.v2), (node.v1, node.v2, node.v0), (node.v2, node.v0, node.v1)):
            m = normalize(a + b)
            verts1, verts2 = ((a, m, c), (m, b, c))
            idx1, idx2 = _binary_indices(self.X, node.idx, verts1)
            if not idx1 or not idx2:
                continue
            if len(idx1) < self.min_points or len(idx2) < self.min_points:
                continue
            mean1, mean2 = (self.y[idx1].mean(), self.y[idx2].mean())
            area1, area2 = (len(idx1), len(idx2))
            area_p = area1 + area2
            w = math.sqrt(area1 * area2 / area_p) * (mean1 - mean2)
            if abs(w) <= self.tau * self.sigma:
                continue
            if best is None or abs(w) > abs(best[0]):
                best = (w, verts1, verts2, idx1, idx2)
        if best is None:
            return
        w, v1, v2, idx1, idx2 = best
        child1 = Node(*v1, node.depth + 1, idx1)
        child2 = Node(*v2, node.depth + 1, idx2)
        node.children = [child1, child2]
        node.coeff = w
        for ch in node.children:
            self._grow(ch)

    def _grow_adapt(self, node: Node):
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0
        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return
        area_P = len(node.idx)
        best = None
        for i in node.idx:
            p = self.X[i]
            for a, b, c in ((node.v0, node.v1, node.v2), (node.v1, node.v2, node.v0), (node.v2, node.v0, node.v1)):
                m = foot_on_arc(p, a, b)
                verts1 = (a, m, c)
                verts2 = (m, b, c)
                if np.linalg.norm(np.cross(a, m)) <= GEOMETRY_TOL or np.linalg.norm(np.cross(m, b)) <= GEOMETRY_TOL:
                    continue
                idx1, idx2 = _binary_indices(self.X, node.idx, verts1)
                if len(idx1) < self.min_points or len(idx2) < self.min_points:
                    continue
                mean1, mean2 = (self.y[idx1].mean(), self.y[idx2].mean())
                area1 = len(idx1)
                area2 = len(idx2)
                w = math.sqrt(area1 * area2 / area_P) * (mean1 - mean2)
                if abs(w) <= self.tau * self.sigma:
                    continue
                if best is None or abs(w) > abs(best[0]):
                    best = (w, verts1, verts2, idx1, idx2)
        if best is None:
            return
        w, v1, v2, idx1, idx2 = best
        node.children = [Node(*v1, node.depth + 1, idx1), Node(*v2, node.depth + 1, idx2)]
        node.coeff = w
        for ch in node.children:
            self._grow_adapt(ch)

    def soft_threshold(self, x, a=0.0):
        """Standard soft threshold, including both equality cases."""
        if a < 0:
            raise ValueError('The threshold must be nonnegative.')
        return np.sign(x) * np.maximum(np.abs(x) - a, 0.0)

    def _predict_point_w(self, p: np.ndarray, node: Node, node_threshold_scalar: float) -> float:
        if not node.children:
            return 0.0
        detail_sum = 0.0
        threshold = node_threshold_scalar * self.sigma * np.sqrt(2.0 * np.log(self.n))
        while node.children:
            if len(node.children) != 2:
                raise ValueError('Wavelet reconstruction requires binary trees.')
            child1, child2 = node.children
            n1, n2 = (len(child1.idx), len(child2.idx))
            coeff = self.soft_threshold(node.coeff, threshold)
            child = _child_index(p, node.children)
            if child == 0:
                detail_sum += coeff * np.sqrt(n2 / ((n1 + n2) * n1))
            else:
                detail_sum -= coeff * np.sqrt(n1 / ((n1 + n2) * n2))
            node = node.children[child]
        return detail_sum

    def predict_w(self, X_new: np.ndarray, node_threshold_scalar: float=0.0) -> np.ndarray:
        if node_threshold_scalar < 0:
            raise ValueError('The threshold multiplier must be nonnegative.')
        X_new = _as_sphere_points(X_new)
        owners = _root_owners(X_new)
        out = np.empty(len(X_new), float)
        for i, (p, owner) in enumerate(zip(X_new, owners)):
            root = self.root_nodes[owner]
            out[i] = root.mean + self._predict_point_w(p, root, node_threshold_scalar)
        return out

    def _predict_point(self, p: np.ndarray, node: Node) -> float:
        while node.children:
            node = node.children[_child_index(p, node.children)]
        return node.mean

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        X_new = _as_sphere_points(X_new)
        owners = _root_owners(X_new)
        return np.asarray([self._predict_point(p, self.root_nodes[owner]) for p, owner in zip(X_new, owners)], dtype=float)

def _print_node(node, indent=''):
    """Recursively pretty-print one Node and its children."""
    npts = len(node.idx)
    w = getattr(node, 'wavelet', None)
    desc = f'{indent}depth={node.depth:<2}  n={npts:<4}  mean={node.mean:+.3f}'
    if w is not None:
        desc += f'  w={w:+.3f}'
    print(desc)
    for child in getattr(node, 'children', []):
        _print_node(child, indent + '  ')

def print_tree(tree):
    """
    List the structure of a fitted SpherePartitionerUH.
    Example:
        tree = SpherePartitionerUH(...).fit(X, y)
        print_tree(tree)
    """
    for i, root in enumerate(tree.root_nodes):
        print(f'Root face {i:02d}')
        _print_node(root, indent='  ')
import time

def random_rotation_matrix(p: int, rng: np.random.Generator):
    """Gaussian QR rotation with determinant corrected to +1."""
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q

def pca_rotation(X_subset: np.ndarray):
    """Return PCA loading matrix for X_subset (n×k)."""
    U, _, _ = np.linalg.svd(X_subset - X_subset.mean(0), full_matrices=False)
    return U.T

class RRE_Sphere:
    """
    Random Rotation Ensemble for SpherePartitionerUH.
      n_estimators : number of base trees
      base_params  : kwargs forwarded to SpherePartitionerUH
    """

    def __init__(self, n_estimators=100, base_params=None, to_rotate=True, random_state: int | None=None):
        self.M = n_estimators
        self.base_params = base_params or {}
        self.to_rotate = to_rotate
        self.rng = np.random.default_rng(random_state)
        self.models_: list[SpherePartitionerUH] = []
        self.R_: list[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    def fit(self, X, y):
        X = np.asarray(X)
        self.fit_times = np.empty(self.M)
        for ii in range(self.M):
            print('RRE_Sphere', ii)
            start = time.time()
            if self.to_rotate:
                R = random_rotation_matrix(X.shape[1], self.rng)
            else:
                R = np.identity(X.shape[1])
            self.R_.append(R)
            X_rot = X @ R.T
            mdl = SpherePartitionerUH(**self.base_params).fit(X_rot, y)
            self.models_.append(mdl)
            end = time.time()
            self.fit_times[ii] = end - start
        return self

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
from typing import List, Optional

def _random_groups(p: int, K: int, rng: np.random.Generator):
    """Return a list of index arrays forming ≈K disjoint groups of cols."""
    perm = rng.permutation(p)
    return np.array_split(perm, min(K, p))

def _pca_block(X_block: np.ndarray):
    """
    Return an orthonormal loading matrix (k×k) for the columns in X_block.
    We use the *right* singular vectors so the shape is always square,
    even when k == 1.
    """
    _, _, Vt = np.linalg.svd(X_block - X_block.mean(0), full_matrices=False)
    return Vt.T

class RotForest_Sphere:
    """
    Rotation Forest wrapper around SpherePartitionerUH.
    Parameters
    ----------
    n_estimators : int                – number of base trees
    K            : int                – desired number of feature groups
    bootstrap    : float ∈ (0,1]      – row subsample fraction for PCA
    base_params  : dict               – forwarded to SpherePartitionerUH
    random_state : int | None         – for reproducibility
    """

    def __init__(self, n_estimators: int=50, K: int=3, bootstrap: float=0.75, base_params: Optional[dict]=None, random_state: int | None=None):
        self.M = n_estimators
        self.K = K
        self.bootstrap = bootstrap
        self.base_params = base_params or {}
        self.rng = np.random.default_rng(random_state)
        self.to_rotate = True
        self.models_: List[SpherePartitionerUH] = []
        self.R_: List[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X)
        n, p = X.shape
        self.models_.clear()
        self.R_.clear()
        self.fit_times = np.empty(self.M)
        for ii in range(self.M):
            print('RotForest_Sphere', ii)
            start = time.time()
            rows = self.rng.choice(n, int(self.bootstrap * n), replace=True)
            R = np.eye(p)
            for g in _random_groups(p, self.K, self.rng):
                if len(g) == 0:
                    continue
                A = _pca_block(X[rows][:, g])
                R[np.ix_(g, g)] = A
            X_rot = X @ R.T
            tree = SpherePartitionerUH(**self.base_params).fit(X_rot, y)
            end = time.time()
            self.R_.append(R)
            self.models_.append(tree)
            self.fit_times[ii] = end - start
        return self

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
    Rotation-Forest with spherical PCA on bootstrap rows (S² only).
    """

    def __init__(self, n_estimators=50, base_params=None, bootstrap=0.75, random_state=None):
        self.M = n_estimators
        self.base_params = base_params or {}
        self.bootstrap = bootstrap
        self.rng = np.random.default_rng(random_state)
        self.R_, self.models_ = ([], [])
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    def _spca_rotation(self, X_sub: np.ndarray) -> np.ndarray:
        mu = X_sub.mean(0)
        mu /= np.linalg.norm(mu)
        V = X_sub - (X_sub @ mu)[:, None] * mu
        V = V[np.linalg.norm(V, axis=1) > 1e-12]
        if len(V) < 2:
            e1 = np.cross(mu, [1, 0, 0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(mu, e1)
            e2 /= np.linalg.norm(e2)
        else:
            _, _, Vt = np.linalg.svd(V, full_matrices=False)
            e1, e2 = (Vt[0], Vt[1])
        R = np.column_stack([e1, e2, mu])
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
        return R

    def fit(self, X, y):
        X, y = (np.asarray(X, float), np.asarray(y, float))
        n = len(X)
        self.fit_times = np.empty(self.M)
        for ii in range(self.M):
            print('RotForest_Sphere_SPCA', ii)
            start = time.time()
            rows = self.rng.choice(n, int(self.bootstrap * n), replace=True)
            R = self._spca_rotation(X[rows])
            self.R_.append(R)
            mdl = SpherePartitionerUH(**self.base_params).fit(X @ R.T, y)
            self.models_.append(mdl)
            end = time.time()
            self.fit_times[ii] = end - start
        return self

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
import time

class RRB_Sphere:
    """
    Gradient‐boosted ensemble of SpherePartitionerUH weak learners.
    ------------------------------------------------------------------
    Parameters
    ----------
    n_estimators : int         – number of trees
    learning_rate : float      – shrinkage η  (typ. 0.02…0.2)
    base_params : dict | None  – kwargs forwarded to SpherePartitionerUH
                                 (e.g. {'max_depth':5, 'min_points':4})
    random_state : int | None  – for reproducibility (seeds numpy)
    """

    def __init__(self, n_estimators: int=100, learning_rate: float=0.1, to_rotate=True, base_params: dict | None=None, random_state: int | None=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.to_rotate = to_rotate
        self.base_params = base_params or {}
        self.rng = np.random.default_rng(random_state)
        self.offset_ = None
        self.learners_ = []
        self.train_history_ = []
        self.R_: list[np.ndarray] = []
        self.preds: np.ndarray
        self.fit_times: np.ndarray
        self.pred_times: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.offset_ = y.mean()
        residual = y - self.offset_
        self.fit_times = np.empty(self.n_estimators)
        for t in range(self.n_estimators):
            start = time.time()
            if self.to_rotate:
                R = random_rotation_matrix(X.shape[1], self.rng)
            else:
                R = np.identity(X.shape[1])
            self.R_.append(R)
            X_rot = X @ R.T
            tree = SpherePartitionerUH(**self.base_params).fit(X_rot, residual)
            pred = tree.predict(X_rot)
            residual -= self.learning_rate * pred
            end = time.time()
            self.fit_times[t] = end - start
            self.learners_.append(tree)
            mse = np.mean(residual ** 2)
            self.train_history_.append(mse)
            print(f'[{t + 1:03d}/{self.n_estimators}]  train-MSE = {mse:.4f}')
        return self

    def predict(self, X: np.ndarray):
        self.preds = np.zeros((self.n_estimators, len(X)))
        self.pred_times = np.empty(self.n_estimators)
        for i, (tree, R) in enumerate(zip(self.learners_, self.R_)):
            start = time.time()
            self.preds[i, :] += tree.predict(X @ R.T)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.sum(0) * self.learning_rate + self.offset_

    def predict_w(self, X: np.ndarray, node_threshold_scalar: float):
        self.preds = np.zeros((self.n_estimators, len(X)))
        self.pred_times = np.empty(self.n_estimators)
        for i, (tree, R) in enumerate(zip(self.learners_, self.R_)):
            start = time.time()
            self.preds[i, :] += tree.predict_w(X @ R.T, node_threshold_scalar)
            end = time.time()
            self.pred_times[i] = end - start
        return self.preds.sum(0) * self.learning_rate + self.offset_

    def compute_cumulative_test_mse(self, y_test):
        tmp = np.cumsum(self.preds, axis=0) * self.learning_rate + self.offset_
        mses = np.empty(self.n_estimators)
        for t in range(self.n_estimators):
            mses[t] = np.mean((tmp[t, :] - y_test) ** 2)
        return mses

def cumpreds(preds, axis=0):
    cs = np.cumsum(preds, axis=axis)
    if axis == 0:
        for i in range(cs.shape[0]):
            cs[i, :] = cs[i, :] / (i + 1)
        return cs
    elif axis == 1:
        for i in range(cs.shape[1]):
            cs[:, i] = cs[:, i] / (i + 1)
        return cs
    print('error: axis should be either 0 or 1')
    return preds

def compute_test_mse(preds, y_test):
    n_est = preds.shape[0]
    mses = np.empty(n_est)
    for i in range(n_est):
        mses[i] = np.mean((preds[i, :] - y_test) ** 2)
    return mses
import json
import math
import os
import time
import numpy as np
import pandas as pd
RUN_SPATIAL_BASELINES = True
SPATIAL_BASELINE_MAX_TRAIN = 1200
SPATIAL_BASELINE_MAX_CV = 500
SPATIAL_BASELINE_PRED_BATCH = 4096

def _as_response(y):
    return np.asarray(y, dtype=float).reshape(-1)

def _unit_sphere_array(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError('Spherical baselines expect X with shape (n, 3).')
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return X / norms

def _subsample_indices(n, max_n=None, random_state=0):
    if max_n is None or n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n, size=max_n, replace=False))

def _spherical_distance(X1, X2):
    X1 = _unit_sphere_array(X1)
    X2 = _unit_sphere_array(X2)
    dots = np.clip(X1 @ X2.T, -1.0, 1.0)
    return np.arccos(dots)

def _median_spherical_distance(X, random_state=0, max_points=512):
    idx = _subsample_indices(len(X), max_points, random_state)
    D = _spherical_distance(X[idx], X[idx])
    vals = D[np.triu_indices_from(D, k=1)]
    vals = vals[vals > 1e-10]
    if len(vals) == 0:
        return 1.0
    return float(np.median(vals))

def _lengthscale_grid(X, random_state=0):
    base = _median_spherical_distance(X, random_state=random_state)
    vals = base * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    vals = np.clip(vals, 0.04, np.pi)
    return np.unique(np.round(vals, 6))

def _kernel_from_distance(D, kind, length_scale):
    length_scale = max(float(length_scale), 1e-08)
    z = D / length_scale
    if kind == 'exponential':
        return np.exp(-z)
    if kind == 'matern32':
        root3 = np.sqrt(3.0)
        return (1.0 + root3 * z) * np.exp(-root3 * z)
    if kind == 'geodesic_rbf':
        return np.exp(-0.5 * z ** 2)
    if kind == 'chordal_rbf':
        R = 2.0 * np.sin(0.5 * np.clip(D, 0.0, np.pi))
        return np.exp(-0.5 * (R / length_scale) ** 2)
    raise ValueError(f'Unknown spherical kernel: {kind}')

def _thin_plate_sphere_kernel_from_distance(D):
    R = 2.0 * np.sin(0.5 * np.clip(D, 0.0, np.pi))
    K = np.zeros_like(R)
    mask = R > 1e-12
    K[mask] = R[mask] ** 2 * np.log(R[mask])
    return K

def _safe_cho_solve(K, y):
    eye = np.eye(K.shape[0])
    for jitter in [0.0, 1e-10, 1e-08, 1e-06, 0.0001, 0.01]:
        try:
            L = np.linalg.cholesky(K + jitter * eye)
            return (np.linalg.solve(L.T, np.linalg.solve(L, y)), jitter)
        except np.linalg.LinAlgError:
            continue
    return (np.linalg.solve(K + 0.1 * eye, y), 0.1)

def _fit_kernel_dual_model(X, y, kernel_kind, length_scale, alpha, center=True):
    X = _unit_sphere_array(X)
    y = _as_response(y)
    offset = float(np.mean(y)) if center else 0.0
    D = _spherical_distance(X, X)
    K = _kernel_from_distance(D, kernel_kind, length_scale)
    coef, jitter = _safe_cho_solve(K + float(alpha) * np.eye(len(X)), y - offset)
    return {'type': 'kernel_dual', 'X': X, 'coef': coef, 'offset': offset, 'kernel_kind': kernel_kind, 'length_scale': float(length_scale), 'alpha': float(alpha), 'jitter': float(jitter)}

def _predict_kernel_dual(model, X_new, batch_size=SPATIAL_BASELINE_PRED_BATCH):
    X_new = _unit_sphere_array(X_new)
    out = np.empty(len(X_new), dtype=float)
    for start in range(0, len(X_new), batch_size):
        stop = min(start + batch_size, len(X_new))
        D = _spherical_distance(X_new[start:stop], model['X'])
        K = _kernel_from_distance(D, model['kernel_kind'], model['length_scale'])
        out[start:stop] = model['offset'] + K @ model['coef']
    return out

def _trend_matrix(X, trend):
    X = _unit_sphere_array(X)
    if trend == 'constant':
        return np.ones((len(X), 1))
    if trend == 'linear':
        return np.column_stack([np.ones(len(X)), X])
    raise ValueError(f'Unknown trend: {trend}')

def _fit_augmented_kernel_model(X, y, kernel_kind, length_scale=None, alpha=1e-06, trend='constant'):
    X = _unit_sphere_array(X)
    y = _as_response(y)
    if kernel_kind == 'sphere_tps':
        K = _thin_plate_sphere_kernel_from_distance(_spherical_distance(X, X))
    else:
        K = _kernel_from_distance(_spherical_distance(X, X), kernel_kind, length_scale)
    P = _trend_matrix(X, trend)
    n, q = P.shape
    A = np.block([[K + float(alpha) * np.eye(n), P], [P.T, np.zeros((q, q))]])
    rhs = np.concatenate([y, np.zeros(q)])
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return {'type': 'augmented_kernel', 'X': X, 'coef': sol[:n], 'beta': sol[n:], 'kernel_kind': kernel_kind, 'length_scale': None if length_scale is None else float(length_scale), 'alpha': float(alpha), 'trend': trend}

def _predict_augmented_kernel(model, X_new, batch_size=SPATIAL_BASELINE_PRED_BATCH):
    X_new = _unit_sphere_array(X_new)
    out = np.empty(len(X_new), dtype=float)
    for start in range(0, len(X_new), batch_size):
        stop = min(start + batch_size, len(X_new))
        D = _spherical_distance(X_new[start:stop], model['X'])
        if model['kernel_kind'] == 'sphere_tps':
            K = _thin_plate_sphere_kernel_from_distance(D)
        else:
            K = _kernel_from_distance(D, model['kernel_kind'], model['length_scale'])
        P = _trend_matrix(X_new[start:stop], model['trend'])
        out[start:stop] = K @ model['coef'] + P @ model['beta']
    return out

def _train_valid_split(n, random_state=0, valid_fraction=0.25):
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(n)
    n_valid = int(round(valid_fraction * n))
    n_valid = min(max(n_valid, 1), n - 1)
    return (perm[n_valid:], perm[:n_valid])

def _holdout_tuning_data(X, y, random_state=0, max_cv=SPATIAL_BASELINE_MAX_CV):
    idx = _subsample_indices(len(X), max_cv, random_state=random_state)
    X_tune, y_tune = (X[idx], y[idx])
    tr, va = _train_valid_split(len(X_tune), random_state=random_state)
    return (X_tune[tr], y_tune[tr], X_tune[va], y_tune[va])

def _mse(pred, truth):
    if truth is None:
        return np.nan
    return float(np.mean((np.asarray(pred) - np.asarray(truth)) ** 2))

def _choose_gp_params(X, y, random_state=0):
    idx = _subsample_indices(len(X), SPATIAL_BASELINE_MAX_CV, random_state=random_state)
    X_tune, y_tune = (X[idx], y[idx])
    yc = y_tune - np.mean(y_tune)
    D = _spherical_distance(X_tune, X_tune)
    best = None
    for length_scale in _lengthscale_grid(X_tune, random_state=random_state):
        K0 = _kernel_from_distance(D, 'exponential', length_scale)
        for nugget in [1e-05, 0.0001, 0.001, 0.01, 0.1]:
            K = K0 + nugget * np.eye(len(X_tune))
            try:
                L = np.linalg.cholesky(K)
                alpha_vec = np.linalg.solve(L.T, np.linalg.solve(L, yc))
                quad = max(float(yc @ alpha_vec), 1e-300)
                logdet = 2.0 * np.sum(np.log(np.diag(L)))
                nll = 0.5 * len(yc) * np.log(quad / len(yc)) + 0.5 * logdet + 0.5 * len(yc) * (1.0 + np.log(2.0 * np.pi))
            except np.linalg.LinAlgError:
                nll = np.inf
            if best is None or nll < best['score']:
                best = {'length_scale': float(length_scale), 'nugget': float(nugget), 'score': float(nll)}
    return best

def _choose_kernel_holdout_params(X, y, kernel_kind, random_state=0):
    X_tr, y_tr, X_va, y_va = _holdout_tuning_data(X, y, random_state=random_state)
    alpha_grid = [1e-06, 0.0001, 0.001, 0.01, 0.1]
    best = None
    for length_scale in _lengthscale_grid(X_tr, random_state=random_state):
        for alpha in alpha_grid:
            model = _fit_kernel_dual_model(X_tr, y_tr, kernel_kind, length_scale, alpha)
            pred = _predict_kernel_dual(model, X_va)
            score = _mse(pred, y_va)
            if best is None or score < best['score']:
                best = {'length_scale': float(length_scale), 'alpha': float(alpha), 'score': float(score)}
    return best

def _choose_kriging_params(X, y, random_state=0):
    X_tr, y_tr, X_va, y_va = _holdout_tuning_data(X, y, random_state=random_state)
    best = None
    for length_scale in _lengthscale_grid(X_tr, random_state=random_state):
        for alpha in [1e-06, 0.0001, 0.001, 0.01]:
            model = _fit_augmented_kernel_model(X_tr, y_tr, 'exponential', length_scale=length_scale, alpha=alpha, trend='constant')
            pred = _predict_augmented_kernel(model, X_va)
            score = _mse(pred, y_va)
            if best is None or score < best['score']:
                best = {'length_scale': float(length_scale), 'alpha': float(alpha), 'score': float(score)}
    return best

def _choose_tps_params(X, y, random_state=0):
    X_tr, y_tr, X_va, y_va = _holdout_tuning_data(X, y, random_state=random_state)
    best = None
    for alpha in [1e-07, 1e-06, 1e-05, 0.0001, 0.001, 0.01, 0.1]:
        model = _fit_augmented_kernel_model(X_tr, y_tr, 'sphere_tps', alpha=alpha, trend='linear')
        pred = _predict_augmented_kernel(model, X_va)
        score = _mse(pred, y_va)
        if best is None or score < best['score']:
            best = {'alpha': float(alpha), 'score': float(score)}
    return best

def _cart_to_lon_colat(X):
    X = _unit_sphere_array(X)
    lon = np.mod(np.arctan2(X[:, 1], X[:, 0]), 2.0 * np.pi)
    colat = np.arccos(np.clip(X[:, 2], -1.0, 1.0))
    return (lon, colat)

def _associated_legendre(l, m, x):
    x = np.asarray(x, dtype=float)
    pmm = np.ones_like(x)
    if m > 0:
        somx2 = np.sqrt(np.maximum(0.0, (1.0 - x) * (1.0 + x)))
        fact = 1.0
        for _ in range(1, m + 1):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    p_lm_minus2 = pmm
    p_lm_minus1 = pmmp1
    for ell in range(m + 2, l + 1):
        pll = ((2 * ell - 1) * x * p_lm_minus1 - (ell + m - 1) * p_lm_minus2) / (ell - m)
        p_lm_minus2, p_lm_minus1 = (p_lm_minus1, pll)
    return p_lm_minus1

def _spherical_harmonic_norm(l, m):
    log_norm = np.log(2 * l + 1) - np.log(4.0 * np.pi) + math.lgamma(l - m + 1) - math.lgamma(l + m + 1)
    return float(np.exp(0.5 * log_norm))

def _spherical_harmonic_design(X, degree):
    lon, colat = _cart_to_lon_colat(X)
    cos_colat = np.cos(colat)
    cols = []
    for l in range(degree + 1):
        P_l0 = _associated_legendre(l, 0, cos_colat)
        cols.append(_spherical_harmonic_norm(l, 0) * P_l0)
        for m in range(1, l + 1):
            P_lm = _associated_legendre(l, m, cos_colat)
            scale = np.sqrt(2.0) * _spherical_harmonic_norm(l, m) * P_lm
            cols.append(scale * np.cos(m * lon))
            cols.append(scale * np.sin(m * lon))
    return np.column_stack(cols)

def _fit_spherical_harmonic_model(X, y, degree, alpha):
    Phi = _spherical_harmonic_design(X, degree)
    y = _as_response(y)
    A = Phi.T @ Phi + float(alpha) * np.eye(Phi.shape[1])
    A[0, 0] -= float(alpha)
    b = Phi.T @ y
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]
    return {'type': 'spherical_harmonic', 'degree': int(degree), 'alpha': float(alpha), 'coef': coef}

def _predict_spherical_harmonic(model, X_new):
    return _spherical_harmonic_design(X_new, model['degree']) @ model['coef']

def _choose_spherical_harmonic_params(X, y, random_state=0):
    X_tr, y_tr, X_va, y_va = _holdout_tuning_data(X, y, random_state=random_state)
    max_train_features = max(4, int(0.85 * len(y_tr)))
    candidate_degrees = [2, 4, 6, 8, 10, 12, 14, 16]
    degree_grid = [d for d in candidate_degrees if (d + 1) ** 2 <= max_train_features]
    if not degree_grid:
        degree_grid = [1]
    alpha_grid = [0.0, 1e-08, 1e-06, 0.0001, 0.01, 0.1, 1.0]
    best = None
    for degree in degree_grid:
        for alpha in alpha_grid:
            model = _fit_spherical_harmonic_model(X_tr, y_tr, degree, alpha)
            pred = _predict_spherical_harmonic(model, X_va)
            score = _mse(pred, y_va)
            if best is None or score < best['score']:
                best = {'degree': int(degree), 'alpha': float(alpha), 'score': float(score)}
    return best

def _fit_one_spatial_baseline(method, X, y, random_state=0):
    if method == 'spherical_gp':
        params = _choose_gp_params(X, y, random_state=random_state)
        model = _fit_kernel_dual_model(X, y, 'exponential', params['length_scale'], params['nugget'], center=True)
        model['params'] = {'kernel': 'geodesic_exponential', **params}
        model['predict'] = _predict_kernel_dual
        return model
    if method == 'ordinary_kriging':
        params = _choose_kriging_params(X, y, random_state=random_state)
        model = _fit_augmented_kernel_model(X, y, 'exponential', length_scale=params['length_scale'], alpha=params['alpha'], trend='constant')
        model['params'] = {'kernel': 'geodesic_exponential', 'trend': 'constant', **params}
        model['predict'] = _predict_augmented_kernel
        return model
    if method == 'spherical_harmonic_regression':
        params = _choose_spherical_harmonic_params(X, y, random_state=random_state)
        model = _fit_spherical_harmonic_model(X, y, params['degree'], params['alpha'])
        model['params'] = params
        model['predict'] = _predict_spherical_harmonic
        return model
    if method == 'sphere_tps':
        params = _choose_tps_params(X, y, random_state=random_state)
        model = _fit_augmented_kernel_model(X, y, 'sphere_tps', alpha=params['alpha'], trend='linear')
        model['params'] = {'kernel': 'chordal thin-plate', 'trend': 'linear', **params}
        model['predict'] = _predict_augmented_kernel
        return model
    if method == 'spherical_krr':
        params = _choose_kernel_holdout_params(X, y, 'chordal_rbf', random_state=random_state)
        model = _fit_kernel_dual_model(X, y, 'chordal_rbf', params['length_scale'], params['alpha'], center=True)
        model['params'] = {'kernel': 'chordal_rbf', **params}
        model['predict'] = _predict_kernel_dual
        return model
    raise ValueError(f'Unknown spatial baseline method: {method}')

def run_spatial_baselines(dataset_name, X_train, y_train, X_test, y_test=None, out_dir=None, file_prefix=None, random_state=0, max_train=SPATIAL_BASELINE_MAX_TRAIN, methods=None, run=RUN_SPATIAL_BASELINES):
    if not run:
        print(f'Skipping spatial baselines for {dataset_name}.')
        return {}
    X_train = _unit_sphere_array(X_train)
    y_train = _as_response(y_train)
    X_test = _unit_sphere_array(X_test)
    y_test = None if y_test is None else _as_response(y_test)
    if len(X_train) != len(y_train):
        raise ValueError('X_train and y_train have incompatible lengths.')
    methods = methods or ['spherical_gp', 'ordinary_kriging', 'spherical_harmonic_regression', 'sphere_tps', 'spherical_krr']
    file_prefix = file_prefix or dataset_name
    fit_idx = _subsample_indices(len(X_train), max_train, random_state=random_state)
    X_fit, y_fit = (X_train[fit_idx], y_train[fit_idx])
    if len(fit_idx) < len(X_train):
        print(f'{dataset_name}: using {len(fit_idx)} of {len(X_train)} training points for cubic baselines.')
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        np.savetxt(os.path.join(out_dir, f'{file_prefix}_spatial_baseline_fit_indices.csv'), fit_idx, fmt='%d', delimiter=',', comments='')
    results = {}
    rows = []
    for method_i, method in enumerate(methods):
        start = time.time()
        print(f'{dataset_name}: fitting {method}')
        model = _fit_one_spatial_baseline(method, X_fit, y_fit, random_state=random_state + method_i)
        predictor = model['predict']
        y_hat_train = predictor(model, X_train)
        y_hat_test = predictor(model, X_test)
        elapsed = time.time() - start
        train_mse = _mse(y_hat_train, y_train)
        test_mse = _mse(y_hat_test, y_test)
        params = dict(model.get('params', {}))
        params['n_train_used'] = int(len(X_fit))
        params['n_train_total'] = int(len(X_train))
        print(f'{method} Train MSE: {train_mse:.6g}')
        if y_test is not None:
            print(f'{method} Test  MSE: {test_mse:.6g}')
        print(f'{method} Time taken {elapsed:.2f} seconds')
        results[method] = {'model': model, 'y_hat_train': y_hat_train, 'y_hat_test': y_hat_test, 'train_mse': train_mse, 'test_mse': test_mse, 'fit_seconds': elapsed, 'params': params}
        rows.append({'dataset': dataset_name, 'method': method, 'train_mse': train_mse, 'test_mse': test_mse, 'fit_seconds': elapsed, 'n_train_used': len(X_fit), 'n_train_total': len(X_train), 'params': json.dumps(params, sort_keys=True)})
        if out_dir is not None:
            np.savetxt(os.path.join(out_dir, f'{file_prefix}_{method}_y_hat_train_{len(y_hat_train)}.csv'), y_hat_train, delimiter=',', comments='')
            np.savetxt(os.path.join(out_dir, f'{file_prefix}_{method}_y_hat_test_{len(y_hat_test)}.csv'), y_hat_test, delimiter=',', comments='')
    metrics = pd.DataFrame(rows)
    if out_dir is not None:
        metrics.to_csv(os.path.join(out_dir, f'{file_prefix}_spatial_baselines_metrics.csv'), index=False)
    return results

def estimate_rrb_noise_sigma(X, y, k=8, random_state=0, max_points=700):
    """Robust fallback noise estimate from local nearest-neighbor differences."""
    X = _unit_sphere_array(X)
    y = np.asarray(y, dtype=float).reshape(-1)
    idx = _subsample_indices(len(X), max_points, random_state=random_state)
    Xs, ys = (X[idx], y[idx])
    D = _spherical_distance(Xs, Xs)
    np.fill_diagonal(D, np.inf)
    k_eff = min(k, len(Xs) - 1)
    nn = np.argpartition(D, kth=k_eff - 1, axis=1)[:, :k_eff]
    diffs = (ys[:, None] - ys[nn]).reshape(-1)
    mad = np.median(np.abs(diffs - np.median(diffs)))
    sigma = 1.4826 * mad / np.sqrt(2.0)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 0.1 * np.std(y)
    return float(max(sigma, 1e-08))

def _rrb_stage_predictions(model, X, node_threshold_scalar=0.0):
    X = np.asarray(X, dtype=float)
    stage = np.zeros((len(model.learners_), len(X)), dtype=float)
    for i, (tree, R) in enumerate(zip(model.learners_, model.R_)):
        X_rot = X @ R.T
        if node_threshold_scalar and node_threshold_scalar > 0:
            stage[i, :] = tree.predict_w(X_rot, node_threshold_scalar)
        else:
            stage[i, :] = tree.predict(X_rot)
    return stage

def _rrb_cumulative_predictions_from_stage(model, stage_preds):
    return np.cumsum(stage_preds, axis=0) * model.learning_rate + model.offset_

def _rrb_predict_selected(model, X, n_estimators=None, node_threshold_scalar=0.0):
    stage = _rrb_stage_predictions(model, X, node_threshold_scalar=node_threshold_scalar)
    if n_estimators is None:
        n_estimators = stage.shape[0]
    n_estimators = int(np.clip(n_estimators, 1, stage.shape[0]))
    return stage[:n_estimators].sum(axis=0) * model.learning_rate + model.offset_
