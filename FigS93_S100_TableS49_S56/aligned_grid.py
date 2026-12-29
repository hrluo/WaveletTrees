"""Recompute finite-replication bias, variance, and matched jackknife differences."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
TERMS=["squared_bias","variance","mse"]

def components(c):
    n=len(c)
    bias=(c.sum()-np.trace(c))/(n*(n-1))
    mse=np.diag(c).mean()
    return np.array([bias,mse-bias,mse])

def stats(pred, truth):
    errors=pred-truth
    gram=errors@errors.T/errors.shape[1]
    loo=np.stack([components(np.delete(np.delete(gram,i,axis=0),i,axis=1)) for i in range(len(gram))])
    return components(gram),loo

def mcse(loo):
    return np.sqrt((len(loo)-1)*np.mean((loo-loo.mean(axis=0))**2,axis=0))

def fields(point,loo):
    return dict(zip(TERMS,point),**dict(zip([t+"_mcse" for t in TERMS],mcse(loo))))

def analyze(folder,out):
    details=[];contrasts=[];regions=[]
    with np.load(folder/"grid.npz") as grid:
        for path in sorted(folder.glob("*_noise*.npz")):
            sig,ratio=path.stem.split("_noise");truth=grid[sig]
            with np.load(path) as archive:
                all_methods={}
                for name in archive.files:
                    pred=archive[name]
                    assert pred.shape==(20,len(truth))
                    all_methods[name]=stats(pred,truth)
                    details.append(dict(signal=sig,noise_ratio=float(ratio),method=name,**fields(*all_methods[name])))
                for first,second in combinations(all_methods,2):
                    x,jx=all_methods[first];y,jy=all_methods[second]
                    contrasts.append(dict(signal=sig,noise_ratio=float(ratio),first=first,second=second,**fields(x-y,jx-jy)))
                if sig=="B3":
                    values,counts=np.unique(truth,return_counts=True)
                    feature=truth!=values[counts.argmax()]
                    assert feature.sum()==1901
                    chord,_=cKDTree(grid["coordinates"][feature]).query(grid["coordinates"])
                    degrees=np.degrees(2*np.arcsin(np.clip(chord/2,0,1)))
                    masks={"triangles":feature,"background":~feature,"0_to_5":(~feature)&(degrees<=5),"5_to_15":(degrees>5)&(degrees<=15),"over_15":degrees>15}
                    for region,mask in masks.items():
                        for method in ["rrb","boost","frechet_boost","rr_frechet_boost"]:
                            est,jack=stats(archive[method][:,mask],truth[mask])
                            regions.append((ratio,region,int(mask.sum()),method,est,jack))
    assert len(details)==270
    df=pd.DataFrame(details)
    # Use the tuned Fréchet components for this comparison.
    source=ROOT / "studies/bias_variance/ensembles/results/frechet_tuned_method_components.csv"
    truth=pd.read_csv(source)
    merged=df.merge(truth,on=["signal","noise_ratio","method"],suffixes=("","_saved"),validate="one_to_one")
    assert len(merged)==108
    for col in TERMS+[t+"_mcse" for t in TERMS]:
        np.testing.assert_allclose(merged[col],merged[col+"_saved"],atol=2e-12,rtol=1e-9)
    out.mkdir(parents=True,exist_ok=False)
    df.to_csv(out/"method_components.csv",index=False)
    pd.DataFrame(contrasts).to_csv(out/"paired_components.csv",index=False)
    pd.DataFrame([dict(noise_ratio=r,region=k,points=n,method=m,**fields(v,j)) for r,k,n,m,v,j in regions]).to_csv(out/"B3_regions.csv",index=False)
    levels={(r,k,m):(v,j) for r,k,n,m,v,j in regions}
    shifts=[]
    for (r,k,m),(v,j) in levels.items():
        if r=="0.5":
            old,jold=levels["0.1",k,m]
            shifts.append(dict(region=k,method=m,**fields(v-old,j-jold)))
    pd.DataFrame(shifts).to_csv(out/"B3_paired_noise_changes.csv",index=False)
    print("Calculated 270 components and their paired contrasts from 5,400 aligned predictions.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--inputs",type=Path,default=ROOT/"analysis_inputs/aligned");p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();analyze(args.inputs,args.output)

