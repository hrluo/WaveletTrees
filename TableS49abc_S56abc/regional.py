"""Recompute S56a–c from aligned predictions with paired delete-one MCSEs."""
import argparse, os
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from geometry import ROOT, RATIOS, masks

sys.path[:0] = [str(ROOT), str(ROOT / "plots/FigS93_S100")]
from aligned_grid import stats, mcse
from region_counts import build

METHODS = {"rr_frechet_boost":"RR Fréchet Boost", "boost":"Boost", "rre":"RR Forest",
           "spca":"SPCA Forest", "rr_frechet_forest":"RR Fréchet Forest",
           "frechet_boost":"Fréchet Boost", "frechet_forest":"Fréchet Forest",
           "spherical_gp":"Spherical GP", "ordinary_kriging":"Kriging",
           "spherical_harmonic_regression":"Harmonics", "wahba_spline":"TPS Wahba",
           "sphere_tps":"TPS Chordal", "spherical_krr":"KRR"}
SPATIAL = tuple(METHODS)[-6:]
TERMS = ["mse", "squared_bias", "variance"]
UNCERTAINTY = [k+"_paired_mcse" for k in TERMS]


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    src = args.data_root / "analysis_inputs"
    spatial = args.spatial or src / "regional_spatial"
    with np.load(src / "aligned/grid.npz") as g:
        grid = dict(g)
    rows, levels, audit = [], [], []
    scores = pd.read_csv(Path(os.environ.get("WAVELET_FRESH_BENCHMARK",ROOT/"benchmark/reference")) / "replication_mse.csv",
                         float_precision="round_trip").set_index(["case_id","replication","method"])
    for sig, regions in masks(grid):
        for rho in RATIOS:
            case = f"{sig}_noise{rho}"
            with np.load(src / "aligned" / (case+".npz")) as trees:
                pred = {k:trees[k] for k in ["rrb", *METHODS] if k not in SPATIAL}
            for m in SPATIAL:
                pred[m] = np.empty((20,12288))
            for rep in range(20):
                key = f"{case}_rep{rep:02d}"
                check = json.loads((spatial / (key+".json")).read_text())
                if len(check)!=6 or {c["method"] for c in check}!=set(SPATIAL):
                    raise ValueError(key)
                with np.load(spatial / (key+".npz")) as z:
                    if set(z.files) != set(SPATIAL):
                        raise ValueError(key)
                    for c in check:
                        m = c["method"]
                        if c["key"] != key or z[m].shape != (12288,):
                            raise ValueError((key,m))
                        np.testing.assert_allclose([c["original_mse"],c["replayed_mse"]],
                                                   scores.loc[(case,rep,m),"test_mse"],
                                                   rtol=2e-9,atol=2e-10)
                        pred[m][rep] = z[m]
                audit.extend(check)
            for name, mask in regions.items():
                estimates = {}
                for method, values in pred.items():
                    if values.shape != (20,12288) or not np.isfinite(values).all():
                        raise ValueError((case,method))
                    v, jack = stats(values[:,mask],grid[sig][mask])
                    estimates[method] = (v[[2,0,1]],jack[:,[2,0,1]])
                    levels.append(dict(signal=sig,rho=rho,region=name,method=method,
                                       **dict(zip(TERMS,estimates[method][0]))))
                base, leave = estimates["rrb"]
                for method, label in METHODS.items():
                    v, jack = estimates[method]
                    diff = v-base
                    np.testing.assert_allclose(diff[0],diff[1]+diff[2],atol=2e-12,rtol=0)
                    rows.append(dict(signal=sig,rho=rho,region=name,comparator=method,label=label,
                                     **dict(zip(TERMS,diff)),**dict(zip(UNCERTAINTY,mcse(jack-leave)))))
    if (len(rows), len(levels), len(audit)) != (1053,1134,3240):
        raise ValueError("Incomplete regional analysis")
    dest = out / "paired_differences.csv"
    pd.DataFrame(rows).to_csv(dest,index=False)
    pd.DataFrame(levels).to_csv(out / "method_components.csv",index=False)
    pd.DataFrame(audit).to_csv(out / "spatial_test_checks.csv",index=False)
    # Counts are built from new calculations. Reference scores are used only for verification.
    build(out,dest)
    def read(path):
        frame = pd.read_csv(path,float_precision="round_trip").set_index(
            ["signal","rho","region","comparator","label"]).sort_index()
        if not frame.index.is_unique:
            raise ValueError("Duplicate regional comparison")
        return frame
    actual = read(dest)
    target = read(ROOT / "plots/FigS93_S100/regional_paired_differences.csv")
    pd.testing.assert_index_equal(actual.index,target.index)
    fields = TERMS + UNCERTAINTY
    differences = (actual[fields]-target[fields]).abs()
    np.testing.assert_allclose(actual[fields],target[fields],atol=2e-12,rtol=0)
    print("Verified all 351 win counts, 1,053 paired rows and 3,240 spatial test scores.")
    print("Maximum absolute errors by field",differences.max().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,default=ROOT)
    p.add_argument("--spatial",type=Path,help="Use outputs from refit_spatial.py")
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())
