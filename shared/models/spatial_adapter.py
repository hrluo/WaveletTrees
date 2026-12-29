"""LAPACK solvers for structured spatial systems."""
def accelerate(m):
    import numpy as np
    from scipy.linalg import cho_factor, cho_solve, solve

    def safe_cho_solve(K, y):
        eye = np.eye(K.shape[0])
        for jitter in [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]:
            try:
                factor = cho_factor(K + jitter * eye, lower=True, check_finite=False)
                return cho_solve(factor, y, check_finite=False), jitter
            except np.linalg.LinAlgError:
                continue
        return np.linalg.solve(K + 1e-1 * eye, y), 1e-1

    def fit_augmented(X, y, kernel_kind, length_scale=None, alpha=1e-6, trend="constant"):
        X = m._unit_sphere_array(X)
        y = m._as_response(y)
        D = m._spherical_distance(X, X)
        if kernel_kind == "sphere_tps":
            K = m._thin_plate_sphere_kernel_from_distance(D)
        else:
            K = m._kernel_from_distance(D, kernel_kind, length_scale)
        P = m._trend_matrix(X, trend)
        n, q = P.shape
        A = np.block([[K + float(alpha) * np.eye(n), P], [P.T, np.zeros((q, q))]])
        rhs = np.concatenate([y, np.zeros(q)])
        try:
            sol = solve(A, rhs, assume_a="sym", check_finite=False)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
        return {"type": "augmented_kernel", "X": X, "coef": sol[:n], "beta": sol[n:],
                "kernel_kind": kernel_kind,
                "length_scale": None if length_scale is None else float(length_scale),
                "alpha": float(alpha), "trend": trend}

    m._safe_cho_solve = safe_cho_solve
    m._fit_augmented_kernel_model = fit_augmented
    return m
