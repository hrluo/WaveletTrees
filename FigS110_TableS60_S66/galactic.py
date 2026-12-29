"""Replicate the Galactic latitude-band and blocked Haslam results using matched splits."""
import argparse
import os
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def calculate(out,inputs):
    table=pd.read_csv(Path(os.environ.get("WAVELET_FRESH_BENCHMARK",ROOT/"benchmark/reference"))/"replication_mse.csv").pivot(index=["case_id","replication"],columns="method",values="test_mse")
    band_ref=pd.read_csv(ROOT / "studies/galactic_frames/latitude/results/two_mean_by_split.csv").set_index(["map","holdout","replication"])
    rows=[];latitude_rows=[]
    for cid, map_name in [("planck","Planck"),("hi4pi","HI4PI"),("iris","IRIS"),("haslam","Haslam")]:
        for protocol in ["random","spatial_block"]:
            setting=f"{cid}_{protocol}"
            if protocol=="random":
                with np.load(inputs.parent/"maps"/setting/"reference.npz") as ref:
                    latitude=np.degrees(np.arcsin(np.clip(ref["X"][:,2],-1,1)))
                    band=np.minimum(((latitude+90)//20).astype(int),8)
                    for i in range(9):
                        mask=band==i
                        latitude_rows.append(dict(map=map_name,lower=-90+20*i,upper=-70+20*i,n=int(mask.sum()),mean=float(ref["truth"][mask].mean())))
            for r in range(20):
                with np.load(inputs/f"{setting}_rep{r:02d}"/"input.npz") as d:
                    tr,te,y=d["train"],d["test"],d["y"]
                    mask=np.abs(d["X"][:,2])<=np.sin(np.deg2rad(10))
                    assert 0<mask[tr].sum()<len(tr)
                    pred=np.where(mask[te],y[tr][mask[tr]].mean(),y[tr][~mask[tr]].mean())
                    overall=np.square(y[te]-y[tr].mean()).mean()
                    band=np.square(y[te]-pred).mean()
                vals=[overall,band,table.at[(setting,r),"frechet_boost"],table.at[(setting,r),"frechet_forest"]]
                reference=band_ref.loc[(map_name,protocol,r),["overall_mse","two_mean_mse","boost_mse","forest_mse"]]
                np.testing.assert_allclose(vals,reference.to_numpy(float),rtol=2e-12,atol=2e-12)
                for (i,left),(j,right) in combinations(enumerate(["overall","two_mean","boost","forest"]),2):
                    rows.append((setting,r,left,right,vals[i]-vals[j]))
    frame=pd.DataFrame(rows,columns=["setting","replication","first","second","first_minus_second"])
    pairs=frame.groupby(["setting","first","second"]).first_minus_second.agg(["count","mean","sem"])
    out.mkdir(parents=True,exist_ok=False)
    latitude=pd.DataFrame(latitude_rows)
    assert (latitude.loc[latitude.groupby("map")["mean"].idxmax(),"lower"]==-10).all()
    latitude.to_csv(out/"nine_latitude_bands.csv",index=False)
    pairs.to_csv(out/"two_mean_pairs.csv");frame.to_csv(out/"two_mean_by_split.csv",index=False)
    scores=pd.read_csv(Path(os.environ.get("WAVELET_DERIVED",ROOT)) / "studies/galactic_frames/haslam/results/test_mse_by_split.csv")
    w=scores.set_index(["angle","replication"])[["wavelet_boost","wavelet_rr_boost","frechet_boost","frechet_forest","spca_forest"]]
    assert len(w)==13*4 and w.index.is_unique
    diff=w.sub(w.wavelet_rr_boost,axis=0)
    means=w.groupby(level=0).mean().stack()
    pd.concat([means.rename("mean_mse"),w.groupby(level=0).sem().stack().rename("mcse"),diff.groupby(level=0).mean().stack().rename("minus_rrb"),diff.groupby(level=0).sem().stack().rename("paired_mcse")],axis=1).to_csv(out/"haslam_13_angles.csv")
    print("Verified the four native-coordinate MSEs on all 160 splits and summarized the four common Haslam splits at each of 13 angles.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);p.add_argument("--inputs",type=Path,default=ROOT/"benchmark/data/inputs")
    a=p.parse_args();calculate(a.output,a.inputs)

