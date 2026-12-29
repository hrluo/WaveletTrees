"""Full-rank, unit-diagonal second-order Wahba spline on the unit sphere.

K(t) = 1 - pi^2/6 + Li2((1+t)/2) = 4*pi*G(t).
G has spherical-harmonic eigenvalues [l(l+1)]^-2 for l>=1.
Fit SSE + alpha/(4*pi) integral (Delta f)^2, with a free constant.
No knot selection, truncated basis, jitter, or test-driven choices.
"""
import numpy as np
from scipy.special import spence
from scipy.linalg import cho_factor, cho_solve

def unit(X):
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1)
    if X.ndim != 2 or X.shape[1] != 3 or np.any(norms < 1e-12):
        raise ValueError('Expected nonzero three-dimensional sphere coordinates')
    return X / norms[:, None]

def kernel_dot(t):
    return 1.0 - np.pi**2 / 6.0 + spence((1.0 - np.clip(t, -1.0, 1.0)) / 2.0)

def kernel(X, Z):
    return kernel_dot(unit(X) @ unit(Z).T)

def solve(K, y, alpha):
    if alpha <= 0:
        raise ValueError('The prespecified smoothing grid is strictly positive')
    A = np.array(K, dtype=float, order='F', copy=True)
    A.flat[::len(A)+1] += alpha
    factor = cho_factor(A, lower=True, overwrite_a=True, check_finite=False)
    solved = cho_solve(factor, np.column_stack([y, np.ones(len(y))]), check_finite=False)
    beta = float(solved[:, 0].sum() / solved[:, 1].sum())
    coef = solved[:, 0] - beta * solved[:, 1]
    if not np.isfinite(coef).all():
        raise ValueError('Nonfinite Wahba coefficients')
    return coef, beta

def predict(X, coef, beta, Z, batch=1024):
    return np.concatenate([kernel(Z[j:j+batch], X) @ coef + beta
                           for j in range(0, len(Z), batch)])
