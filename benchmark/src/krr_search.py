"""Inner-fold selection and full-training refit for the four published spherical kernels."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg.lapack import dpotrf, dpotrs

from common import CFG
from krr_kernels import KERNELS, WIDTHS, geometry, gram


def unit_rows(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def solve(kernel, ridge, target):
    work = np.array(kernel, order="F", copy=True)
    work.ravel(order="K")[::len(work) + 1] += ridge
    factor, info = dpotrf(work, lower=1, clean=0, overwrite_a=1)
    if info:
        raise np.linalg.LinAlgError(f"Cholesky factorization returned {info}")
    coef, info = dpotrs(factor, target, lower=1)
    if info:
        raise np.linalg.LinAlgError(f"Cholesky solve returned {info}")
    return coef


def centered(y, enabled):
    scale = float(np.std(y)) if enabled else 1.
    scale = scale if scale > 1e-12 else 1.
    scaled = y / scale
    return scaled - scaled.mean(), scaled.mean(), scale


def predictor(xt, target, mean, scale, k, h, ridge, table):
    coef = solve(gram(geometry(xt, xt), k, h, table), ridge, target)

    def predict(query):
        parts = []
        for start in range(0, len(query), 512):
            cross = gram(geometry(query[start:start+512], xt), k, h, table)
            parts.append((cross @ coef + mean) * scale)
        return np.concatenate(parts)

    return predict


def fit_fixed(X, y, config):
    """Predict with a frozen configuration on the supplied response scale."""
    table = np.load(Path(__file__).with_name("intrinsic_table.npy"), mmap_mode="r")
    target, mean, scale = centered(y, False)
    apply = predictor(unit_rows(unit_rows(X)), target, mean, scale, KERNELS.index(config["kernel"]),
                      WIDTHS.tolist().index(config["length_scale"]), config["alpha"], table)
    return lambda query: apply(unit_rows(unit_rows(query)))


def search(model, task, X, y, folds, train, test, display, freeze, progress):
    grid = CFG["spatial"]
    choices = [(name, width, KERNELS.index(name), WIDTHS.tolist().index(width))
               for name in grid["krr_kernels"] for width in grid["length_scales"]]
    ridges = grid["krr_ridges"]
    table = np.load(Path(__file__).with_name("intrinsic_table.npy"), mmap_mode="r")
    # Match the two unit-vector normalizations used by the published grouped solver.
    x = unit_rows(unit_rows(X))
    score = np.empty((len(choices), len(ridges), len(folds)))
    records = []
    for fold_id, (fit, valid) in enumerate(folds):
        target, mean, scale = centered(y[fit], task["scale_response"])
        fit_geo, val_geo = geometry(x[fit], x[fit]), geometry(x[valid], x[fit])
        for i, (name, width, k, h) in enumerate(choices):
            kernel = gram(fit_geo, k, h, table)
            cross = gram(val_geo, k, h, table)
            coefs = np.column_stack([solve(kernel, ridge, target) for ridge in ridges])
            pred = (cross @ coefs + mean) * scale
            score[i, :, fold_id] = np.mean((pred - y[valid, None])**2, axis=0)
            for j, ridge in enumerate(ridges):
                records.append(dict(config_id=i * len(ridges) + j, inner_fold=fold_id,
                                    kernel=name, length_scale=width, alpha=ridge, fit_n=len(fit),
                                    n_valid=len(valid), response_scale=scale,
                                    valid_mse=score[i, j, fold_id]))
        progress(fold_id + 1, len(folds), None)
    means = np.average(score, axis=2, weights=[len(b) for _, b in folds])
    if not np.isfinite(means).all():
        raise ValueError("Nonfinite KRR validation score")
    idx = int(np.argmin(means))
    i, j = divmod(idx, len(ridges))
    name, width, k, h = choices[i]
    best = dict(config_id=idx, valid_mse=float(means[i, j]),
                config=dict(kernel=name, length_scale=width, alpha=ridges[j]))
    freeze(best)
    target, mean, scale = centered(y[train], task["scale_response"])
    xt = x[train]
    predict = predictor(xt, target, mean, scale, k, h, ridges[j], table)
    best.update(final_fit_n=len(train), response_scale=scale)
    mapped = None if display is None else predict(unit_rows(unit_rows(display)))
    return predict(x[test]), predict(xt), best, pd.DataFrame(records), None, mapped
