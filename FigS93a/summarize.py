"""Independently score the saved predictions, form paired contrasts, and draw the figure."""
from pathlib import Path
import argparse
import os
import sys

def summarize(data, out):
    out.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib-cache"))
    os.environ["MPLBACKEND"]="Agg"
    import numpy as np
    import pandas as pd

    # Run either directly in the repository or from a prepared B3 workspace.
    here = Path(__file__).resolve().parent
    source = here.parent / "FigS7_S92_TableS4_S46"
    if not source.is_dir():
        source = here.parents[1] / "analysis"
    staged = here.parents[2] / "benchmark"
    sys.path.insert(0, str(source if (source / "spherical_plots.py").is_file() else staged))
    try:
        from spherical_plots import plot_b3_shared_tree
    finally:
        sys.path.pop(0)

    with np.load(data/"paired_predictions.npz",allow_pickle=False) as a:
        pred=a["prediction"];target=a["truth"];mixed=a["mixed"];leaf=a["first_leaf"]
        assert list(a["arms"])==["fixed","rotated"] and list(a["stages"])==[1,5,10]
    assert pred.shape==(20,2,3,12288)
    np.testing.assert_array_equal(pred[:,0,0],pred[:,1,0])
    scores=pd.read_csv(data/"regional_mse_by_replication.csv",float_precision="round_trip")
    scores=scores.set_index(["replication","arm","stage","region"])
    assert scores.index.is_unique and len(scores)==360
    levels=np.unique(target)
    for r in range(20):
        # Reclassify independently with per-leaf extrema of the noiseless truth.
        lo=np.full(leaf[r].max()+1,np.inf);hi=-lo.copy()
        np.minimum.at(lo,leaf[r],target);np.maximum.at(hi,leaf[r],target)
        np.testing.assert_array_equal((hi-lo)[leaf[r]]>0,mixed[r])
        for ai,arm in enumerate(("fixed","rotated")):
            for si,stage in enumerate((1,5,10)):
                e=(pred[r,ai,si]-target)**2
                for reg,mask in [("mixed",mixed[r]),("single",~mixed[r]),("all",np.ones(len(target),bool))]:
                    row=scores.loc[(r,arm,stage,reg)]
                    assert mask.sum()==row.grid_points
                    np.testing.assert_allclose(row.mse,e[mask].sum()/mask.sum(),rtol=1e-13)
    v=scores.mse.unstack("arm")
    v["rotation_gain"]=v.fixed-v.rotated
    v.to_csv(out/"paired_by_replication.csv")
    s=v.groupby(["stage","region"]).mean()
    for col in v:
        s[col+"_mcse"]=v[col].groupby(["stage","region"]).sem()
    s["positive_pairs"]=v.rotation_gain.gt(0).groupby(["stage","region"]).sum()
    # Standardize the regional contrast by the shared stage-one MSE only as a
    # descriptive check on differences in baseline regional error.
    for stage,region in s.index:
        ix=(stage,region)
        a=v.xs(ix,level=("stage","region")).rotation_gain.to_numpy()
        b=v.xs((1,region),level=("stage","region")).fixed.to_numpy()
        ratios=(a.sum()-a)/(b.sum()-b)
        s.loc[ix,"gain_pct_of_stage1"]=100*a.mean()/b.mean()
        s.loc[ix,"gain_pct_of_stage1_mcse"]=100*np.sqrt(19*np.mean((ratios-ratios.mean())**2))
    s.to_csv(out/"stage_region_summary.csv")
    gains=v.rotation_gain.unstack("region")
    gains["mixed_minus_single"]=gains.mixed-gains.single
    gains.to_csv(out/"interaction_by_replication.csv")
    h=gains.mixed_minus_single.groupby("stage")
    interaction=h.agg(mean="mean",paired_mcse="sem")
    interaction["positive_pairs"]=h.apply(lambda x:(x>0).sum())
    interaction.to_csv(out/"interaction_summary.csv")

    plot_b3_shared_tree(out, s, gains, interaction)
    print(s.round(5).to_string());print(interaction.round(5).to_string())
    print(pd.read_csv(data/"region_sizes.csv")[["mixed_leaves","single_leaves","mixed_points","single_points"]].agg(["min","mean","max"]))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();summarize(a.results.resolve(),a.output.resolve())

