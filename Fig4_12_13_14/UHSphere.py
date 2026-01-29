"""
  * builds a **20‑face icosahedral cover** of the unit sphere,
  * grows an **adaptive unbalanced‑Haar binary tree** inside each face, choosing
    the child split that maximises the absolute wavelet detail coefficient,
  * predicts by **leaf means**, and
"""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass, field
from typing import List

# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------
def point_in_triangle_signed(p, a, b, c):
    """
    Return True iff p lies strictly inside the (a,b,c) spherical triangle
    whose vertices are ordered CCW as seen from the origin (outward normal).
    """
    if a is None:
        return False
    if b is None:
        return False
    if c is None:
        return False
    
    return (np.dot(np.cross(a, b), p) > 0 and
            np.dot(np.cross(b, c), p) > 0 and
            np.dot(np.cross(c, a), p) > 0)

def normalize(v: np.ndarray) -> np.ndarray:
    """Return *unit‑length* copy of a vector or array of shape (…,3)."""
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def spherical_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Girard’s theorem via the solid‑angle / atan2 formula (numerically stable)."""
    num = abs(np.dot(a, np.cross(b, c)))
    den = 1 + np.dot(a, b) + np.dot(b, c) + np.dot(c, a)
    return 2 * math.atan2(num, den)
 
# Orientation‑free point‑in‑triangle test: area additivity ---------------------

def point_in_spherical_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, *, atol=1e-8) -> bool:
    area_tot = spherical_triangle_area(a, b, c)
    area_sum = (spherical_triangle_area(p, b, c) +
                spherical_triangle_area(a, p, c) +
                spherical_triangle_area(a, b, p))
    return abs(area_sum - area_tot) <= atol

def foot_on_arc(p: np.ndarray, a: np.ndarray, b: np.ndarray, eps=1e-12):
    """
    Orthogonal projection of point p (unit vector) onto the great-circle arc AB.
    Returns a unit vector on S² that lies ON the *minor* arc from A→B.
    If the perpendicular foot falls outside the arc, the closer endpoint
    (A or B) is returned.
    """
    # normal to the plane of the great-circle
    n = np.cross(a, b)
    if np.linalg.norm(n) < eps:          # A ≈ B — degenerate edge
        return a.copy()

    n /= np.linalg.norm(n)
    q = p - np.dot(p, n) * n             # drop perpendicular to plane
    q /= np.linalg.norm(q)               # back to unit sphere

    # check if q is between A and B on the *minor* arc
    if (np.arccos(np.clip(np.dot(a, q), -1, 1)) +
        np.arccos(np.clip(np.dot(q, b), -1, 1))
        - np.arccos(np.clip(np.dot(a, b), -1, 1))) > 1e-6:
        # outside → clamp to the closer endpoint
        return a if np.dot(p, a) > np.dot(p, b) else b
    return q

# Canonical icosahedron (12 vertices, 20 faces) --------------------------------

_phi = (1 + 5 ** 0.5) / 2
_vertices = np.array([
    [0,  1,  _phi],  [0, -1,  _phi],  [0,  1, -_phi],  [0, -1, -_phi],
    [1,  _phi,  0], [-1,  _phi,  0],  [1, -_phi,  0], [-1, -_phi,  0],
    [_phi,  0,  1], [-_phi,  0,  1], [_phi,  0, -1], [-_phi,  0, -1]],
    dtype=float)
_vertices = normalize(_vertices)
_faces = [
    (0, 8, 4),  (0, 5, 10), (2, 4, 9),  (2, 11, 5), (1, 6, 8),
    (1, 9, 7), (3, 6, 10), (3, 11, 7), (0, 10, 8), (1, 8, 9),
    (2, 9, 11), (3, 10, 11), (4, 2, 0), (5, 0, 2), (6, 1, 3),
    (7, 3, 1), (8, 6, 4),  (9, 4, 6),  (10, 5, 7), (11, 7, 5)]

# -----------------------------------------------------------------------------
# Tree structures
# -----------------------------------------------------------------------------
point_check_handle = point_in_triangle_signed  
@dataclass
class Node:
    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    depth: int
    idx: List[int]
    mean: float | None = None
    children: List['Node'] = field(default_factory=list)

    # utility
    def contains(self, p: np.ndarray) -> bool:
        return point_check_handle(p, self.v0, self.v1, self.v2)
        #return point_in_spherical_triangle(p, self.v0, self.v1, self.v2)


class SpherePartitionerUH:
    """
    Greedy unbalanced-Haar regression on scattered spherical data.
    Shrinkage rule: split only when |w| > tau·sigma  (sigma given or estimated).
    method = 'balance'      : 2-child, longest-edge midpoint
           = 'adapt'        : 2-child, choose the best edge but still midpoint 
           = 'adapt_vertex' : 2-child, choose the best edge and the split point
           = 'balance4'     : 4-child mid-edge (Schröder)
    """

    def __init__(self, *, max_depth=5, min_points=10,
                 method='balance', sigma: float = 0.01, tau: float = 1.0):
        self.max_depth, self.min_points = max_depth, min_points
        self.method  = method
        self.sigma   = sigma
        self.tau     = tau
        self.root_nodes: List[Node] = []

    # ---------------------------------------------------------------------
    # fitting
    # ---------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X, self.y = np.asarray(X), np.asarray(y)
        self.root_nodes = self._build_icosahedron()
        if self.method == 'balance':
            for node in self.root_nodes:
                self._grow_binary(node)
        if self.method == 'adapt':
            for node in self.root_nodes:
                self._grow(node)
        if self.method == 'adapt_vertex':
            for node in self.root_nodes:
                self._grow_adapt(node)
        if self.method == 'balance4':
            for node in self.root_nodes:
                self._grow4(node)
        return self

    def _build_icosahedron(self) -> List[Node]:
        nodes: List[Node] = []
        for a, b, c in _faces:
            v0, v1, v2 = _vertices[a], _vertices[b], _vertices[c]
            idx = [i for i, p in enumerate(self.X)
                   if point_check_handle(p, v0, v1, v2)]
                   #if point_in_spherical_triangle(p, v0, v1, v2)]
            nodes.append(Node(v0, v1, v2, 0, idx))
        return nodes

    def _great_circle_len(u, v):
        """Great-circle distance (radians) between two unit vectors on S²."""
        return math.acos(np.clip(np.dot(u, v), -1.0, 1.0))

    def _grow_binary(self, node: Node):
        # --- populate statistics --------------------------------------------------
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0

        # --- stopping rule --------------------------------------------------------
        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return

        # --- 1) choose the *longest* edge ----------------------------------------
        candidates = [
            (node.v0, node.v1, node.v2),
            (node.v1, node.v2, node.v0),
            (node.v2, node.v0, node.v1),
        ]
        a, b, c = max(candidates, key=lambda t: math.acos(np.clip(np.dot(t[0], t[1]), -1.0, 1.0)) )

        # --- 2) split at the great-circle midpoint --------------------------------
        m = normalize(a + b)  # midpoint in R^3, then renormalise onto S^2
        verts1, verts2 = (a, m, c), (m, b, c)

        idx1 = [i for i in node.idx if point_check_handle(self.X[i], *verts1)]
        idx2 = [i for i in node.idx if i not in idx1]

        # both children must have enough points
        if len(idx1) < self.min_points or len(idx2) < self.min_points:
            return

        # --- 3) create children and recurse --------------------------------------
        child1 = Node(*verts1, node.depth + 1, idx1)
        child2 = Node(*verts2, node.depth + 1, idx2)
        node.children = [child1, child2]

        for ch in node.children:
            self._grow_binary(ch)          # *balanced* recursion

    def _grow(self, node: Node):
        # populate statistics
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0
        # stopping criteria
        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return
        # evaluate three candidate edge‑midpoint splits and pick max |w|
        best = None
        for (a, b, c) in ((node.v0, node.v1, node.v2),
                          (node.v1, node.v2, node.v0),
                          (node.v2, node.v0, node.v1)):
            m = normalize(a + b)
            verts1, verts2 = (a, m, c), (m, b, c)
            idx1 = [i for i in node.idx if point_check_handle(self.X[i], *verts1)]
            idx2 = [i for i in node.idx if i not in idx1]
            if not idx1 or not idx2:
                continue
            if len(idx1) < self.min_points or len(idx2) < self.min_points:
                continue
            mean1, mean2 = self.y[idx1].mean(), self.y[idx2].mean()
            area1 = spherical_triangle_area(*verts1)
            area2 = spherical_triangle_area(*verts2)
            area_p = spherical_triangle_area(node.v0, node.v1, node.v2)
            w = math.sqrt(area1 * area2 / area_p) * (mean1 - mean2)
            if abs(w)<=self.tau*self.sigma: continue
            if (best is None) or (abs(w) > abs(best[0])):
                best = (w, verts1, verts2, idx1, idx2)
        if best is None:
            return  # no legal split
        _, v1, v2, idx1, idx2 = best
        child1 = Node(*v1, node.depth + 1, idx1)
        child2 = Node(*v2, node.depth + 1, idx2)
        node.children = [child1, child2]
        # recurse
        for ch in node.children:
            self._grow(ch)

    def _grow_adapt(self, node: Node):
        node.mean = float(self.y[node.idx].mean()) if node.idx else 0.0

        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return

        area_P = spherical_triangle_area(node.v0, node.v1, node.v2)
        best   = None

        for i in node.idx:                        # every sample in the triangle
            p = self.X[i]

            for (a, b, c) in ((node.v0, node.v1, node.v2),
                            (node.v1, node.v2, node.v0),
                            (node.v2, node.v0, node.v1)):

                m        = foot_on_arc(p, a, b)        # data-driven cut point
                verts1   = (a, m, c)
                verts2   = (m, b, c)

                idx1 = [j for j in node.idx
                        if point_check_handle(self.X[j], *verts1)]
                idx2 = [j for j in node.idx if j not in idx1]

                if len(idx1) < self.min_points or len(idx2) < self.min_points:
                    continue

                mean1, mean2 = self.y[idx1].mean(), self.y[idx2].mean()
                area1        = spherical_triangle_area(*verts1)
                area2        = spherical_triangle_area(*verts2)
                w            = math.sqrt(area1 * area2 / area_P) * (mean1 - mean2)
                if abs(w)<=self.tau*self.sigma: continue
                if best is None or abs(w) > abs(best[0]):
                    best = (w, verts1, verts2, idx1, idx2)

        if best is None:            # no legal split
            return

        _, v1, v2, idx1, idx2 = best
        node.children = [Node(*v1, node.depth + 1, idx1),
                        Node(*v2, node.depth + 1, idx2)]
        for ch in node.children:
            self._grow_adapt(ch)
 
 
    def _grow4(self, node: Node):
        # ---- leaf statistics --------------------------------------------------
        if node.idx:
            node.mean = float(self.y[node.idx].mean())
        else:
            node.mean = 0.0
            return

        if node.depth >= self.max_depth or len(node.idx) <= self.min_points:
            return

        v0, v1, v2 = node.v0, node.v1, node.v2
        area_P     = spherical_triangle_area(v0, v1, v2)

        # ---- fixed mid-points of each edge ------------------------------------
        m01 = normalize(v0 + v1)
        m12 = normalize(v1 + v2)
        m20 = normalize(v2 + v0)

        children_verts = [
            (v0,  m01, m20),
            (v1,  m12, m01),
            (v2,  m20, m12),
            (m01, m12, m20)           # central cap
        ]

        # ---- assign samples and compute stats ---------------------------------
        child_idx, child_mean, child_area = [], [], []
        for verts in children_verts:
            idx = [j for j in node.idx
                if point_check_handle(self.X[j], *verts)]
            if len(idx) < self.min_points:          # adaptive ⇒ stop
                return
            child_idx.append(idx)
            child_mean.append(self.y[idx].mean())
            child_area.append(spherical_triangle_area(*verts))

        # ---- 4-detail vector & energy -----------------------------------------
        w_vec  = [math.sqrt(a/area_P) * (m - node.mean)
                for a, m in zip(child_area, child_mean)]
         
        w_norm = math.hypot(*w_vec)                 # ‖w‖₂

        if max( abs(w_vec) )<=self.tau*self.sigma:             # not contrastive enough
            return

        # ---- commit split and recurse -----------------------------------------
        node.wavelet  = w_vec
        node.children = [Node(*v, node.depth + 1, idx)
                        for v, idx in zip(children_verts, child_idx)]
        for ch in node.children:
            self._grow4(ch)


    # ---------------------------------------------------------------------
    # prediction
    # ---------------------------------------------------------------------
    def _predict_point(self, p: np.ndarray, node: Node) -> float:
        if not node.children:
            return node.mean
        for child in node.children:
            if child.contains(p):
                return self._predict_point(p, child)
        # numerical edge case – fallback to parent mean
        return node.mean

    def predict(self, X_new: np.ndarray) -> np.ndarray:
        X_new = np.asarray(X_new)
        out = np.empty(len(X_new), float)
        for i, p in enumerate(X_new):
            for root in self.root_nodes:
                if root.contains(p):
                    out[i] = self._predict_point(p, root)
                    break
            else:
                out[i] = 0.0  # should never happen
        return out
def _print_node(node, indent=""):
    """Recursively pretty-print one Node and its children."""
    npts = len(node.idx)
    w    = getattr(node, "wavelet", None)
    desc = f"{indent}depth={node.depth:<2}  n={npts:<4}  mean={node.mean:+.3f}"
    if w is not None:
        desc += f"  w={w:+.3f}"
    print(desc)
    for child in getattr(node, "children", []):
        _print_node(child, indent + "  ")

def print_tree(tree):
    """
    List the structure of a fitted SpherePartitionerUH.
    Example:
        tree = SpherePartitionerUH(...).fit(X, y)
        print_tree(tree)
    """
    for i, root in enumerate(tree.root_nodes):
        print(f"Root face {i:02d}")
        _print_node(root, indent="  ")
        
# ─────────────────────────────────────────────────────────────────────────────
#  SphereBoostRegressor
# ─────────────────────────────────────────────────────────────────────────────
class SphereBoostRegressor:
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
    def __init__(self,
                 n_estimators: int = 100,
                 learning_rate: float = 0.1,
                 base_params: dict | None = None,
                 random_state: int | None = None):
        self.n_estimators  = n_estimators
        self.learning_rate = learning_rate
        self.base_params   = base_params or {}
        self.random_state  = random_state
        self.offset_       = None         # global mean
        self.learners_     = []           # fitted SpherePartitionerUH objects
        self.train_history_ = []          # MSE after each boosting step

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.offset_   = y.mean()
        residual       = y - self.offset_

        for t in range(self.n_estimators):
            print(t)
            tree = SpherePartitionerUH(**self.base_params).fit(X, residual)
            pred = tree.predict(X)

            # Shrinkage update
            residual -= self.learning_rate * pred

            # Book-keeping
            self.learners_.append(tree)
            mse = np.mean(residual ** 2)
            self.train_history_.append(mse)
            # Optional progress print
            # print(f"[{t+1:03d}/{self.n_estimators}]  train-MSE = {mse:.4f}")

        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray):
        y_pred = np.full(X.shape[0], self.offset_)
        for tree in self.learners_:
            y_pred += self.learning_rate * tree.predict(X)
        return y_pred 
        
from typing import Sequence 

def _weighted_quantile(values, weights, tau):
    """1‑D weighted empirical quantile."""
    sorter = np.argsort(values)
    values, weights = values[sorter], weights[sorter]
    cdf = np.cumsum(weights)
    return values[np.searchsorted(cdf, tau, side="right")]

class QuantileForestSphere:
    """
    Bag of SpherePartitionerUH trees that returns conditional quantiles.
    """
    # --------------------------------------------------------- initialisation
    def __init__(self, n_estimators=200, bootstrap=True,
                 base_params=None, random_state=None):
        self.n_estimators = n_estimators
        self.bootstrap    = bootstrap
        self.base_params  = base_params or {}
        self.random_state = random_state
        self.trees_ = []          # will hold fitted trees
        self.X_ = self.y_ = None  # keep full data for fall‑back

    # --------------------------------------------------------------- fitting
    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.X_, self.y_ = np.asarray(X), np.asarray(y)
        n = len(self.X_)

        for _ in range(self.n_estimators):
            # ---- bootstrap or full sample ---------------------------------
            idx = (np.random.randint(0, n, size=n) if self.bootstrap
                   else np.arange(n))
            tree = SpherePartitionerUH(**self.base_params).fit(
                       self.X_[idx], self.y_[idx])
            tree._bootstrap_idx = idx        # keep for later if needed
            self.trees_.append(tree)
        return self
 
    @staticmethod
    def _leaf_node(tree, x):
        """
        Return the leaf Node that contains x.
        If x lies numerically on an icosahedral edge/vertex so that no root
        declares `contains(x)`, pick the root whose *centroid* has the largest
        dot‑product with x.
        """
        roots = tree.root_nodes

        # -------- pick an icosahedral face ---------------------------------
        chosen = next((r for r in roots if r.contains(x)), None)
        if chosen is None:                           # x is on a boundary
            def face_centroid(nd):
                return (nd.v0 + nd.v1 + nd.v2) / np.linalg.norm(nd.v0 + nd.v1 + nd.v2)
            chosen = max(roots, key=lambda r: np.dot(face_centroid(r), x))

        # --------  descend until a leaf is reached --------------------------
        node = chosen
        while node.children:
            in_children = [c for c in node.children if c.contains(x)]
            if in_children:
                node = in_children[0]
            else:                                    # again, boundary ⇒ nearest
                node = max(node.children,
                           key=lambda c: np.dot(face_centroid(c), x))
        return node



    # ---------------------------------------------------- weighted quantile
    @staticmethod
    def _wquantile(values, weights, tau):
        sorter = np.argsort(values)
        values, weights = values[sorter], weights[sorter]
        cdf = np.cumsum(weights)
        return values[np.searchsorted(cdf, tau, side="right")]

    # ------------------------------------------------------ main prediction
    def predict_quantiles(self, X_new, quantiles=(0.05, 0.5, 0.95)):
        X_new  = np.asarray(X_new)
        qs     = np.asarray(quantiles, float)
        out    = np.empty((len(X_new), len(qs)))

        for k, x in enumerate(X_new):
            vals, wts = [], []

            for tree in self.trees_:
                leaf = self._leaf_node(tree, x)
                idx  = np.asarray(leaf.idx, int)
                if idx.size == 0:
                    continue                      # skip empty leaf

                y_leaf = tree.y[idx]              # all responses in that leaf
                # raw weight for every member of that leaf
                w      = 1.0 / (idx.size * self.n_estimators)
                vals.append(y_leaf)
                wts.append(np.full(idx.size, w))

            if not vals:                          # extreme corner case
                out[k] = np.percentile(self.y_, qs*100)
                continue

            vals = np.concatenate(vals)
            wts  = np.concatenate(wts)
            wts /= wts.sum()                      # renormalise to 1

            out[k] = [self._wquantile(vals, wts, q) for q in qs]

        return out

