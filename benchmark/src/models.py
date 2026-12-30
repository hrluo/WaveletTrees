"""Select tree and spatial model parameters using validation data only."""
from __future__ import annotations

import ast
import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd


SPATIAL = ("spherical_gp", "ordinary_kriging", "spherical_harmonic_regression",
           "sphere_tps", "spherical_krr")
TREES = ("boost", "rrb", "rre", "spca")
FRECHET = ("frechet_boost", "frechet_forest", "rr_frechet_boost", "rr_frechet_forest")


def load_models(source=None):
    """Load a fresh copy of the benchmark reference definitions."""
    import importlib.util
    path = Path(__file__).with_name("reference_models.py")
    spec = importlib.util.spec_from_file_location("revision_notebook_models", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def finite_prediction(pred, n):
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if len(pred) != n or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid prediction length or nonfinite predictions")
    return pred


def mse(pred, truth):
    return float(np.mean((finite_prediction(pred, len(truth)) - truth) ** 2))


def fit_spatial(m, method, X, y, cfg):
    if method == "wahba_spline":
        from wahba import kernel, solve, predict
        coef, intercept = solve(kernel(X, X), y, cfg["alpha"])
        return lambda query: predict(X, coef, intercept, query)
    if method == "spherical_krr" and "kernel" in cfg:
        from krr_search import fit_fixed
        return fit_fixed(X, y, cfg)
    if method in ("spherical_gp", "spherical_krr"):
        kind = "exponential" if method == "spherical_gp" else "chordal_rbf"
        model = m._fit_kernel_dual_model(X, y, kind, cfg["length_scale"], cfg["alpha"], center=True)
        predict = m._predict_kernel_dual
    elif method == "spherical_harmonic_regression":
        model = m._fit_spherical_harmonic_model(X, y, cfg["degree"], cfg["alpha"])
        predict = m._predict_spherical_harmonic
    else:
        kind = "exponential" if method == "ordinary_kriging" else "sphere_tps"
        model = m._fit_augmented_kernel_model(X, y, kind,
            length_scale=cfg.get("length_scale", 1), alpha=cfg["alpha"],
            trend="constant" if method == "ordinary_kriging" else "linear")
        predict = m._predict_augmented_kernel
    return lambda q: finite_prediction(predict(model, q), len(q))


def spatial_configs(method, cfg):
    if method == "spherical_krr" and "krr_kernels" in cfg:
        return [dict(kernel=k, length_scale=w, alpha=r) for k, w, r in
                itertools.product(cfg["krr_kernels"], cfg["length_scales"], cfg["krr_ridges"])]
    if method == "wahba_spline":
        return [dict(alpha=a) for a in cfg["wahba_alpha"]]
    if method == "spherical_harmonic_regression":
        return [dict(degree=d, alpha=a) for d, a in itertools.product(cfg["harmonic_degrees"], cfg["alpha"])]
    if method == "sphere_tps":
        return [dict(alpha=a) for a in cfg["alpha"]]
    alphas = cfg["nugget"] if method == "spherical_gp" else cfg["alpha"]
    return [dict(length_scale=l, alpha=a) for l, a in itertools.product(cfg["length_scales"], alphas)]


def select_spatial(m, method, X, y, folds, train, test, cfg, seed):
    # Same training subset for every candidate within a fold. Cap is recorded.
    cap = cfg["max_train"]
    def subset(idx, salt):
        if cap and len(idx) > cap:
            return np.sort(np.random.default_rng(seed + salt).choice(idx, cap, replace=False))
        return idx
    fit_indices = [subset(tr, k) for k, (tr, va) in enumerate(folds)]
    rows, best = [], None
    for ci, candidate in enumerate(spatial_configs(method, cfg)):
        total, count = 0., 0
        for k, ((tr, va), fit) in enumerate(zip(folds, fit_indices)):
            # A numerical failure is recorded, never silently averaged away.
            error = ""
            try:
                pred = fit_spatial(m, method, X[fit], y[fit], candidate)(X[va])
                score = mse(pred, y[va])
            except (ValueError, np.linalg.LinAlgError) as exc:
                score, error = float("inf"), str(exc)
            rows.append(dict(config_id=ci, inner_fold=k, valid_mse=score,
                             n_valid=len(va), fit_n=len(fit), error=error, **candidate))
            total += score * len(va)
            count += len(va)
        score = total / count
        if np.isfinite(score) and (best is None or score < best["valid_mse"]):
            best = dict(valid_mse=score, config=candidate)
    if best is None:
        raise ValueError(f"All {method} candidates failed validation")
    fit = subset(train, 100000)
    predict = fit_spatial(m, method, X[fit], y[fit], best["config"])
    best["final_fit_n"] = len(fit)
    return predict(X[test]), predict(X[train]), best, pd.DataFrame(rows)


def tree_params(template, sigma):
    params = dict(template)
    params["sigma"] = params.pop("sigma_multiplier") * sigma
    return params


def fit_tree(m, method, X, y, n, params, extra, seed):
    if method in ("boost", "rrb"):
        model = m.RRB_Sphere(n_estimators=n, learning_rate=extra,
                            to_rotate=method == "rrb", base_params=params, random_state=seed)
    elif method == "rre":
        model = m.RRE_Sphere(n_estimators=n, base_params=params, to_rotate=True, random_state=seed)
    else:
        model = m.RotForest_Sphere_SPCA(n_estimators=n, base_params=params,
                                      bootstrap=extra, random_state=seed)
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(X, y)
    return model


def stage_predictions(m, model, method, X, threshold):
    with contextlib.redirect_stdout(io.StringIO()):
        if method in ("boost", "rrb"):
            stage = m._rrb_stage_predictions(model, X, node_threshold_scalar=threshold)
            result = m._rrb_cumulative_predictions_from_stage(model, stage)
        else:
            model.predict(X)
            result = m.cumpreds(model.preds, axis=0)
    if not np.all(np.isfinite(result)):
        raise ValueError("Nonfinite staged predictions")
    return result


def select_tree(m, method, X, y, folds, train, test, cfg, seed):
    # Never use validation/test responses or simulated truth to estimate sigma.
    sigmas = [m.estimate_rrb_noise_sigma(X[tr], y[tr], random_state=seed + k)
              for k, (tr, va) in enumerate(folds)]
    stages = np.asarray(cfg["estimators"], dtype=int)
    extras = cfg["learning_rates"] if method in ("boost", "rrb") else (
        cfg["bootstrap"] if method == "spca" else [1.])
    thresholds = cfg["thresholds"] if method in ("boost", "rrb") else [0.]
    rows, best = [], None
    for ci, template in enumerate(cfg["templates"]):
        for ei, extra in enumerate(extras):
            totals = np.zeros((len(thresholds), len(stages)))
            count = 0
            for k, (tr, va) in enumerate(folds):
                model = fit_tree(m, method, X[tr], y[tr], int(stages.max()),
                                 tree_params(template, sigmas[k]), extra, seed + k + 1009*ci + 37*ei)
                for ti, threshold in enumerate(thresholds):
                    predictions = stage_predictions(m, model, method, X[va], threshold)[stages - 1]
                    scores = np.mean((predictions - y[va]) ** 2, axis=1)
                    totals[ti] += scores * len(va)
                    for n, score in zip(stages, scores):
                        rows.append(dict(config_id=ci, inner_fold=k, n_estimators=int(n),
                            extra=extra, threshold=threshold, noise_sigma=sigmas[k],
                            valid_mse=float(score), n_valid=len(va)))
                count += len(va)
            scores = totals / count
            ti, ni = np.unravel_index(np.argmin(scores), scores.shape)
            if best is None or scores[ti, ni] < best["valid_mse"]:
                best = dict(valid_mse=float(scores[ti, ni]), template=template,
                            n_estimators=int(stages[ni]), extra=extra, threshold=thresholds[ti])
    sigma = m.estimate_rrb_noise_sigma(X[train], y[train], random_state=seed)
    best["final_noise_sigma"] = sigma
    model = fit_tree(m, method, X[train], y[train], best["n_estimators"],
                     tree_params(best["template"], sigma), best["extra"], seed)
    pred_test = stage_predictions(m, model, method, X[test], best["threshold"])[-1]
    pred_train = stage_predictions(m, model, method, X[train], best["threshold"])[-1]
    return pred_test, pred_train, best, pd.DataFrame(rows)
