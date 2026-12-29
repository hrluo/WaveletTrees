#!/usr/bin/env python3
"""Summaries, matched comparisons and spherical plots for a fresh benchmark."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

if __package__:
    from . import spherical_plots as plots
else:
    import spherical_plots as plots

PACKAGE = Path(__file__).resolve().parent
KEYS = ["case_id", "replication", "method"]


def read(path):
    return json.loads(path.read_text())


def sd(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else np.nan


def mark_comparisons(scores, column, smoke, *, rtol, atol):
    """Only full-grid rows with a matched reference receive a tolerance decision."""
    reference = scores[column]
    scores["mse_difference"] = scores.test_mse_rerun - reference
    decisions = pd.Series(pd.NA, index=scores.index, dtype="boolean")
    scores["within_tolerance"] = decisions
    scores["status"] = "smoke_test" if smoke else "no_reference"
    if smoke:
        return
    valid = reference.notna()
    matches = np.isclose(scores.loc[valid, "test_mse_rerun"], reference.loc[valid],
                         rtol=rtol, atol=atol)
    scores.loc[valid, "within_tolerance"] = matches
    scores.loc[valid, "status"] = np.where(matches, "match", "mismatch")


def compare_scores(rows, reference, out, frame, smoke):
    """Keep reproduction errors separate from changes in the coordinate system."""
    native = pd.read_csv(reference / "replication_mse.csv", float_precision="round_trip")
    scores = rows.merge(native[KEYS + ["test_mse"]], on=KEYS, how="left", sort=False,
                        suffixes=("_rerun", "_paper"), validate="one_to_one")
    if not frame:
        mark_comparisons(scores, "test_mse_paper", smoke, rtol=1e-8, atol=1e-10)
        scores["smoke_test"] = smoke
        scores.to_csv(out / "comparison_with_paper.csv", index=False)
        print("Benchmark comparison", scores.status.value_counts().to_dict(), flush=True)
        return

    scores["frame"] = frame["frame"]
    scores["grid"] = "3" if frame["mtry"] == [3] else "tuned"
    keys = KEYS + ["frame", "grid"]
    native_change = scores[keys + ["test_mse_rerun", "test_mse_paper"]].rename(columns={
        "test_mse_rerun": "frame_test_mse", "test_mse_paper": "native_main_test_mse"})
    native_change["change_from_native"] = (
        native_change.frame_test_mse - native_change.native_main_test_mse)
    native_change.to_csv(out / "change_from_native_main_benchmark.csv", index=False)

    bank = pd.read_csv(reference / "frame_designs.csv", dtype={"grid": str},
                       float_precision="round_trip").rename(columns={"mse": "saved_frame_mse"})
    check = scores[keys + ["test_mse_rerun"]].merge(
        bank[keys + ["saved_frame_mse"]], how="left", on=keys, validate="one_to_one")
    # Use the same tolerances as the full frame study in spherical_summary.match.
    mark_comparisons(check, "saved_frame_mse", smoke, rtol=2e-8, atol=2e-10)
    check.to_csv(out / "comparison_with_frame.csv", index=False)
    print("Matched-frame verification", check.status.value_counts().to_dict(), flush=True)


def main(root):
    cfg = read(root / "config.json")
    tasks = read(root / "tasks.json")
    frame = read(PACKAGE.parent / "frame.json") if PACKAGE.name == "frame_inputs" else None
    records = []
    for task in tasks:
        d = root / "results" / f"task-{task['task_id']:06d}"
        if not (d / "complete.json").exists():
            raise ValueError("Incomplete task " + str(task["task_id"]))
        metrics = read(d / "metrics.json")
        records.append({k: metrics[k] for k in ("case_id", "method", "replication", "test_mse",
                                                "train_mse", "validation_mse", "seconds")})
    rows = pd.DataFrame(records)
    case_order = {c["case_id"]: i for i, c in enumerate(cfg["cases"])}
    method_order = {m: i for i, m in enumerate(plots.METHOD_ORDER)}
    unknown = set(rows.method) - set(plots.METHOD_ORDER)
    if unknown:
        raise ValueError(f"Unknown method labels: {unknown}")
    rows = (rows.assign(_case=rows.case_id.map(case_order), _method=rows.method.map(method_order))
            .sort_values(["_case", "replication", "_method"])
            .drop(columns=["_case", "_method"]).reset_index(drop=True))
    out = root / "output"
    rows.to_csv(out / "replication_mse.csv", index=False)
    summaries, paired, normalized = [], [], []
    variances = read(PACKAGE / "data/variances.json")
    pages = []
    for case in cfg["cases"]:
        cid = case["case_id"]
        wide = rows[rows.case_id == cid].pivot(index="replication", columns="method", values="test_mse")
        if wide.empty or wide.isna().any().any():
            raise ValueError(f"Missing or unmatched replications for {cid}")
        ranks = wide.mean().rank(method="min")
        n = len(wide)
        if plots.has_pair(wide):
            comparator = wide.drop(columns="rrb").mean().idxmin()
            var = variances[cid]["variance"]
            delta = (wide[comparator] - wide.rrb).to_numpy() / var
            mean, mcse = delta.mean()*1000, sd(delta)/np.sqrt(n)*1000
            normalized.append(dict(case_id=cid, comparator=comparator, variance=var,
                n_rep=n, mean_times1000=mean, mcse_times1000=mcse, lower_times1000=mean-mcse,
                upper_times1000=mean+mcse, rrb_rank=int(ranks.rrb)))
        wide = wide[[m for m in plots.METHOD_ORDER if m in wide]]
        for method in wide:
            v = wide[method].to_numpy()
            delta = v - wide.rrb.to_numpy() if plots.has_pair(wide) else np.full(n, np.nan)
            summaries.append(dict(case_id=cid, method=method, n_rep=n, mean_mse=v.mean(),
                split_sd=sd(v), mean_mcse=sd(v)/np.sqrt(n), rank=int(ranks[method]),
                mean_difference=delta.mean(), paired_split_sd=sd(delta), paired_mcse=sd(delta)/np.sqrt(n)))
            if plots.has_pair(wide):
                paired.extend(dict(case_id=cid, method=method, replication=int(r), difference=float(x))
                              for r, x in zip(wide.index, delta))
        pages.append((case, plots.heading(case, cfg["smoke_test"], frame), wide))
    plots.write_benchmark_plots(root, pages, tasks, cfg["make_maps"])
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(paired, columns=["case_id", "method", "replication", "difference"]).to_csv(
        out / "paired_by_replication.csv", index=False)
    pd.DataFrame(normalized, columns=["case_id", "comparator", "variance", "n_rep", "mean_times1000",
        "mcse_times1000", "lower_times1000", "upper_times1000", "rrb_rank"]).to_csv(
        out / "normalized_best_comparator.csv", index=False)
    compare_scores(rows, PACKAGE / "reference", out, frame, cfg["smoke_test"])
    print("Wrote summaries and comparison plots to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run.resolve())
