"""Recompute supplemental contrasts and selected-size figures from the saved split scores."""
import argparse
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def report_file(relative):
    path=Path(os.environ.get("WAVELET_DERIVED",ROOT))/relative
    return path if path.is_file() else ROOT/relative
def read(relative):
    return pd.read_csv(report_file("studies/"+relative),float_precision="round_trip")
def main(out, plots=True):
    out.mkdir(parents=True,exist_ok=False)
    def save(name,df,by,fields):
        # One row per split/design in each group. MCSE is over matched split-level values.
        rows=[]
        for col in fields:
            v=df.groupby(by)[col].agg(paired_observations="count",mean="mean",mcse="sem").reset_index()
            v["quantity"]=col;rows.append(v)
        pd.concat(rows).to_csv(out/name,index=False)
    p=report_file("benchmark/reference/selected_parameters.csv")
    selected=pd.read_csv(p)
    tree=selected.loc[selected.n_estimators.notna()].copy()
    tree["domain"]=np.where(tree.case_id.str.contains("_noise"),"Simulation","Observed")
    counts=tree[tree.mtry.notna()].groupby(["domain","method","mtry"]).size().rename("n").reset_index()
    counts["percent"]=100*counts.n/counts.groupby(["domain","method"]).n.transform("sum")
    counts.to_csv(out/"mtry_counts.csv",index=False)
    b3=tree[tree.case_id.str.startswith("B3_") & tree.method.isin(["boost","rrb"])].copy()
    def cutoff(s):
        p=json.loads(s)
        return p["threshold"]*p["template"]["sigma_multiplier"]*p["final_noise_sigma"]*np.sqrt(2*np.log(p["final_fit_n"]))
    b3["effective_cutoff"]=b3.parameters.map(cutoff)
    b3.groupby(["case_id","method"])[["effective_cutoff","n_estimators","threshold"]].median().to_csv(out/"B3_tuning_medians.csv")
    krr=read("benchmark/krr/results/selected_krr_by_split.csv")
    primary=pd.read_csv(report_file("benchmark/reference/replication_mse.csv"))
    gaussian = krr[["case_id", "replication", "original_grid_replay_mse"]].rename(
        columns={"original_grid_replay_mse": "test_mse"})
    gaussian["method"] = "gaussian_only_krr"
    primary = pd.concat([primary[primary.method != "spherical_krr"], gaussian], ignore_index=True)
    krr=primary.merge(krr[["case_id","replication","test_mse"]],on=["case_id","replication"],suffixes=("_main","_krr"),validate="many_to_one")
    krr["comparator_minus_tuned_krr"]=krr.test_mse_main-krr.test_mse_krr
    save("krr_pairs.csv",krr,["case_id","method"],["comparator_minus_tuned_krr"])
    noise=read("bias_variance/noise_redraws/results/design_sensitivity.csv")
    save("noise_redraws.csv",noise,["signal","noise_ratio"],["wavelet","frechet","difference"])
    split=read("splitting_rules/main_protocol/results/common_replication_mse.csv")
    by=["signal","n","L","model","noise_sd_ratio"]
    wide=split.pivot(index=by+["replication"],columns="rule",values="normalized_mse").reset_index()
    wide["adapt_minus_balance4"]=wide.adapt-wide.balance4
    wide["balance_minus_balance4"]=wide.balance-wide.balance4
    save("splitting_rule_pairs.csv",wide,by,["adapt_minus_balance4","balance_minus_balance4"])
    fixed=read("benchmark/frechet/results/fixed3_paired_by_split.csv")
    save("fixed3_comparison.csv",fixed,["case_id"],["rotation_fixed3","plain_fixed3_minus_tuned","rotated_fixed3_minus_tuned"])
    frames=read("galactic_frames/random_frames/results/fixed3_split_level.csv")
    save("frames_fixed3.csv",frames,["case_id","frame"],["rr_minus_plain","plain_minus_native","rr_minus_native","change_in_rr_minus_plain"])
    frames=read("galactic_frames/random_frames/results/tuned_paired_by_split.csv")
    save("frames_tuned.csv",frames,["case_id","frame"],["tuned_minus_wavelet","fixed3_minus_tuned","fixed3_minus_wavelet"])
    lat=read("galactic_frames/latitude/results/bands_by_split.csv")
    save("latitude_band_contributions.csv",lat,["case_id","frame","band"],["wavelet_change","frechet_change","gap_change"])
    if plots:
        from benchmark.spherical_plots import plot_selected_learners
        plot_selected_learners(out, tree)
    print(f"Rebuilt supplemental matched comparisons and selection summaries in {out}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-plots", action="store_true", help="Skip both selected-learner PDFs")
    args = p.parse_args()
    main(args.output, plots=not args.no_plots)
