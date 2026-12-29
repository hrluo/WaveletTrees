"""Rebuild the six spatial predictions at frozen validation choices for S56a–c."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
METHODS = ("spherical_gp", "ordinary_kriging", "spherical_harmonic_regression",
           "sphere_tps", "wahba_spline", "spherical_krr")


def initialize(engine):
    global model, fit_spatial
    sys.path.insert(0, str(engine))
    from models import load_models, fit_spatial
    from spatial_adapter import accelerate
    model = accelerate(load_models())


def grouped_krr(job):
    """Keep the right-hand sides and output columns in the same order for every subset."""
    from krr_kernels import geometry, gram, KERNELS, WIDTHS, RIDGES
    from krr_search import unit_rows, solve
    group, data, out, wanted = job
    keys = group["keys"]
    table = np.load(data / "benchmark/src/intrinsic_table.npy")
    choices = np.asarray(group["candidates"])
    joint = np.asarray(group["joint_family"])
    values = []
    for j, key in enumerate(keys):
        with np.load(data / "benchmark/data/inputs" / key / "input.npz") as source:
            if j == 0:
                coords, tr, te = source["X"], source["train"], source["test"]
                X = unit_rows(unit_rows(coords))
            else:
                for k, ref in [("X", coords), ("train", tr), ("test", te)]:
                    np.testing.assert_array_equal(source[k], ref)
            values.append(source["y"])
        if key in wanted:
            k, h, r = choices[joint[j], j]
            cfg = wanted[key]
            if (KERNELS[k], WIDTHS[h], RIDGES[r]) != (cfg["kernel"], cfg["length_scale"], cfg["alpha"]):
                raise ValueError(f"KRR selection mismatch for {key}")
    rep = keys[0].split("_rep")[1]
    family = "C" if keys[0].startswith("C") else "AB"
    grid = np.fromfile(data / "analysis_inputs/rotated_grid" / f"{family}_{rep}.bin",
                       dtype="<f8").reshape(12288, 3, order="F")
    aligned = unit_rows(unit_rows(np.ascontiguousarray(grid)))
    y = np.column_stack(values)[tr] / np.ones(len(keys))
    mu = y.mean(axis=0)
    target = y - mu
    geo = geometry(X[tr], X[tr])
    result = np.full((len(te)+len(grid), len(keys)), np.nan)
    for k, h in sorted({tuple(choices[joint[j], j, :2]) for j in range(len(keys))}):
        kernel = gram(geo, k, h, table)
        co, dest = [], []
        for r, ridge in enumerate(RIDGES):
            where = np.argwhere(np.all(choices == [k, h, r], axis=2))
            if len(where):
                cols = np.unique(where[:, 1])
                solution = solve(kernel, ridge, target[:, cols])
                for col, j in enumerate(cols):
                    dest.append((j, where[where[:, 1] == j, 0]))
                    co.append(solution[:, col])
        co = np.column_stack(co)
        js = [j for j, _ in dest]
        for query, offset in ((X[te], 0), (aligned, len(te))):
            for i in range(0, len(query), 512):
                cross = gram(geometry(query[i:i+512], X[tr]), k, h, table)
                pred = cross @ co + mu[js]
                for col, (j, slots) in enumerate(dest):
                    if joint[j] in slots:
                        result[offset+i:offset+i+len(pred), j] = pred[:, col]
    for j, key in enumerate(keys):
        if key in wanted:
            with (out / "engine" / (key+".npy")).open("xb") as f:
                np.save(f, result[:, j])


def fit(job):
    key, selections, data, output, compare = job
    case, rep = key.split("_rep")
    with np.load(data / "benchmark/data/inputs" / key / "input.npz") as source:
        X, y, tr, te = [source[k] for k in ("X", "y", "train", "test")]
    if len(tr) != 1000 or len(te) != 10000 or np.intersect1d(tr, te).size:
        raise ValueError(f"Unexpected split for {key}")
    family = "C" if case.startswith("C") else "AB"
    grid = np.fromfile(data / "analysis_inputs/rotated_grid" / f"{family}_{rep}.bin",
                       dtype="<f8").reshape(12288, 3, order="F")
    query = np.vstack([X[te], grid])
    predictions, checks = {}, []
    for method in METHODS:
        params, original = selections[method]
        config = params.get("config", params)
        if params.get("response_scale", 1) != 1 or params.get("final_fit_n", 1000) != len(tr):
            raise ValueError(f"Expected unscaled full training data for {key}")
        if method == "spherical_krr":
            result = np.load(output / "engine" / (key+".npy"))
        else:
            apply = fit_spatial(model, method, X[tr], y[tr], config)
            result = np.concatenate([apply(query[i:i+2048]) for i in range(0, len(query), 2048)])
        if result.shape != (22288,) or not np.isfinite(result).all():
            raise ValueError(f"Invalid predictions for {key} {method}")
        mse = float(np.mean((result[:len(te)] - y[te])**2))
        np.testing.assert_allclose(mse, original, atol=2e-10, rtol=2e-9, err_msg=key+" "+method)
        predictions[method] = result[len(te):]
        row = dict(key=key, method=method, original_mse=original, replayed_mse=mse)
        if compare:
            with np.load(compare / (key+".npz")) as archive:
                ref = archive[method]
            np.testing.assert_allclose(predictions[method], ref, atol=2e-8, rtol=2e-8,
                                       err_msg=key+" "+method)
            row["max_grid_error"] = float(np.max(np.abs(predictions[method] - ref)))
        checks.append(row)
    with (output / (key+".npz")).open("xb") as f:
        np.savez(f, **predictions)
    with (output / (key+".json")).open("x") as f:
        json.dump(checks, f, allow_nan=False)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", nargs="+", help="Design keys, e.g. A1_noise0.1_rep00")
    p.add_argument("--compare", type=Path, help="Directory with saved spatial grid predictions")
    args = p.parse_args()
    data = args.data_root.resolve()
    reference = Path(os.environ.get("WAVELET_FRESH_BENCHMARK", ROOT / "benchmark/reference"))
    def selected(file):
        with (reference / file).open() as f:
            for row in csv.DictReader(f):
                if "_noise" in row["case_id"] and row["method"] in METHODS:
                    yield f"{row['case_id']}_rep{int(row['replication']):02d}", row["method"], row
    scores = {(k, m): float(r["test_mse"]) for k, m, r in selected("replication_mse.csv")}
    by_key = {}
    for key, method, row in selected("selected_parameters.csv"):
        by_key.setdefault(key, {})[method] = (json.loads(row["parameters"]), scores[key, method])
    if len(by_key) != 540 or any(set(v) != set(METHODS) for v in by_key.values()):
        raise ValueError("Incomplete selections")
    keys = args.only or sorted(by_key)
    if len(set(keys)) != len(keys) or not set(keys) <= by_key.keys():
        p.error("Expected distinct published simulation keys")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    engine = out / "engine"
    shutil.copytree(ROOT / "benchmark/src", engine,
                    ignore=shutil.ignore_patterns("tmp", "__pycache__", "intrinsic_table.npy"))
    shutil.copyfile(ROOT / "benchmark/config/benchmark.json", engine / "config.json")
    shutil.copyfile(data / "benchmark/src/intrinsic_table.npy", engine / "intrinsic_table.npy")
    jobs = [(k, by_key[k], data, out, args.compare) for k in keys]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(engine,)) as pool:
        groups = json.loads(Path(__file__).with_name("krr_groups.json").read_text())
        wanted = {k: by_key[k]["spherical_krr"][0]["config"] for k in keys}
        groups = [g for g in groups if wanted.keys() & set(g["keys"])]
        list(pool.map(grouped_krr, [(g, data, out, wanted) for g in groups]))
        print(f"Rebuilt {len(groups)} grouped KRR solves", flush=True)
        rows = []
        for i, batch in enumerate(pool.map(fit, jobs), 1):
            rows.extend(batch)
            if i == 1 or i % 20 == 0 or i == len(jobs):
                print(f"Checked {i}/{len(jobs)} designs", flush=True)
    with (out / "checks.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
