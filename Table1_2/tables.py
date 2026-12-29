"""Rebuild Tables 1, 2, and S3a and paired summaries from the 12,040 outer test MSEs."""
import argparse
import os
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEYS = ["case_id", "method"]

def rebuild(out, plots):
    cfg = json.loads((ROOT/"benchmark/config/benchmark.json").read_text())
    cases = pd.DataFrame(cfg["cases"]).set_index("case_id")
    scale = json.loads((ROOT/"benchmark/data/variances.json").read_text())
    inp = ROOT/"benchmark/reference"
    scorefile=Path(os.environ.get("WAVELET_FRESH_BENCHMARK",inp))/"replication_mse.csv"
    rows = pd.read_csv(scorefile, float_precision="round_trip")
    scores = rows.pivot(index=["case_id","replication"], columns="method", values="test_mse")
    assert set(scores.columns)==set(cfg["methods"]) and scores.shape==(860,14)
    assert np.isfinite(scores).all().all() and set(scores.index.get_level_values(0))==set(cases.index)
    assert all(set(v.index.get_level_values(1))==set(range(20)) for _,v in scores.groupby(level=0))
    delta = scores.sub(scores.rrb, axis="index")
    by_case = scores.groupby(level=0)
    means = by_case.mean()
    ranks = means.rank(axis="columns",method="min")
    pairs = delta.groupby(level=0)
    summary = pd.concat([means.stack().rename("mean_mse"), by_case.sem().stack().rename("mse_mcse"),
                         ranks.stack().rename("rank"), pairs.mean().stack().rename("minus_rrb"),
                         pairs.sem().stack().rename("paired_mcse")],axis=1)
    ref = pd.read_csv(inp/"published_ranks.csv").set_index(KEYS).reindex(summary.index)
    for key, ref_key in [("mean_mse","tuned_mean"),("rank","tuned_rank"),("minus_rrb","mean_minus_rrb"),("paired_mcse","paired_mcse"),("mse_mcse","test_mcse")]:
        if not os.environ.get("WAVELET_FRESH_BENCHMARK"): np.testing.assert_allclose(summary[key],ref[ref_key],rtol=2e-10,atol=2e-12)
    records=[]
    for cid, v in means.iterrows():
        best = v.drop("rrb").idxmin()
        var = scale[cid]["variance"]
        unit = 1000/var
        mean, se = summary.loc[(cid,best),["minus_rrb","paired_mcse"]] * unit
        reduced=v.drop(["frechet_boost","frechet_forest"]).rank(method="min").rrb
        records.append(dict(case_id=cid,group=cases.at[cid,"group"],comparator=best,variance=var,
                            mean_x1000=mean,mcse_x1000=se,lower_x1000=mean-se,upper_x1000=mean+se,
                            rrb_rank=int(ranks.at[cid,"rrb"]),rrb_rank_reduced=int(reduced)))
    tab=pd.DataFrame(records)
    categories=["Simulation" if g=="Simulation" else "Galactic" if cid.split("_")[0] in ("hi4pi","iris","planck","haslam") else "Earth" for cid,g in cases["group"].items()]
    group=pd.Series(categories,index=cases.index)
    wins=ranks.eq(1)
    assert (wins.sum(axis=1)==1).all()
    counts=wins.groupby(group).sum().T[["Simulation","Galactic","Earth"]]
    counts["Total"]=counts.sum(axis=1)
    eligible = means.drop(columns=["frechet_boost", "frechet_forest"])
    reduced_wins = eligible.eq(eligible.min(axis=1), axis=0)
    assert (reduced_wins.sum(axis=1) == 1).all()
    reduced_counts = reduced_wins.groupby(group).sum().T
    counts["Galactic_reduced"] = reduced_counts["Galactic"].astype("Int64")
    counts["Total_reduced"] = reduced_counts.sum(axis=1).astype("Int64")
    counts = counts[["Simulation", "Galactic", "Galactic_reduced", "Earth", "Total", "Total_reduced"]]
    counts=counts.sort_values("Total",ascending=False,kind="stable")
    out.mkdir(parents=True,exist_ok=False)
    summary.to_csv(out/"all_methods.csv")
    delta.stack().rename("comparator_minus_rrb").to_csv(out/"paired_by_split.csv")
    tab[tab.group=="Simulation"].drop(columns="rrb_rank_reduced").to_csv(out/"table1.csv",index=False)
    tab[tab.group!="Simulation"].to_csv(out/"table2.csv",index=False)
    counts.to_csv(out/"tableS3a.csv")
    from tools.setting_tables import build
    build(out, source=scorefile)
    from plots.FigS93_S100.region_counts import build as region_counts
    fresh=out.parent/"regions/paired_differences.csv"
    if fresh.is_file():region_counts(out,fresh)
    else:region_counts(out)
    if plots:
        from benchmark.spherical_plots import plot_saved_comparisons
        plot_saved_comparisons(out, cases, delta, means)
    print(f"Checked {len(rows):,} MSEs, {len(summary)} method/setting summaries, and {len(counts)} first-place counts. Wrote {out}.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="New output directory")
    parser.add_argument("--plots",action="store_true")
    args=parser.parse_args()
    rebuild(args.output,args.plots)

