"""Rebuild the tuning, region, rotation and fixed-one diagnostics in S10.2.10."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT/"plots/FigS93_S100/B3_shared_first"
sys.path.insert(0, str(ROOT/"studies/bias_variance/regions"))
from geometry import observed

LEVELS = (.1, .3, .5)
PAIRS = {"wavelet": ("boost", "rrb"), "frechet": ("frechet_boost","rr_frechet_boost")}
METHODS = sum(PAIRS.values(), ())


def estimates(gram):
    """Rows are the full estimate and the matched delete-one estimates."""
    n = len(gram)
    if n < 3 or gram.shape != (n,n) or not np.isfinite(gram).all():
        raise ValueError("Need at least three complete matched replications")
    trace = np.trace(gram)
    d = np.r_[trace, trace-np.diag(gram)]
    t = np.r_[gram.sum(), gram.sum()-2*gram.sum(1)+np.diag(gram)]
    size = np.r_[n, np.full(n,n-1)]
    bias = (t-d)/(size*(size-1))
    var = d/size-bias
    return np.column_stack((bias,var,d/size,bias-var))


def tuning(path, out):
    df = pd.read_csv(path, float_precision="round_trip")
    rows = []
    for x in df[df.case_id.str.startswith("B3_noise") & df.method.isin(METHODS)].itertuples():
        p = json.loads(x.parameters)
        row = dict(method=x.method, rho=float(x.case_id.split("noise")[1]), replication=x.replication,
                   seed=x.seed, learners=int(x.n_estimators), rate=x.learning_rate, mtry=x.mtry)
        if x.method in PAIRS["wavelet"]:
            row.update(template=x.template_id, depth=p["template"]["max_depth"], threshold=p["threshold"],
                       cutoff=p["threshold"]*p["template"]["sigma_multiplier"]*p["final_noise_sigma"]*
                       np.sqrt(2*np.log(p["final_fit_n"])))
        rows.append(row)
    d = pd.DataFrame(rows).set_index(["method","rho","replication"]).sort_index()
    expect = pd.MultiIndex.from_product([METHODS,LEVELS,range(20)],names=d.index.names)
    if not d.index.equals(expect.sort_values()) or d.groupby(level=2).seed.nunique().max()!=1:
        raise ValueError("Unmatched B3 methods, noise levels or seeds")
    d.to_csv(out/"selections.csv")
    summary, changes = [], []
    for m in METHODS:
        for rho in LEVELS:
            f=d.loc[m,rho,:]
            r=dict(method=m,rho=rho,median_learners=f.learners.median(),small_rate=int(f.rate.isin([.01,.02]).sum()))
            if m in PAIRS["wavelet"]:
                r.update(median_cutoff=f.cutoff.median(),median_threshold=f.threshold.median(),depth_le_6=(f.depth<=6).sum())
            else:
                r["all_coordinates"]=(f.mtry==3).sum()
            summary.append(r)
        a,b = d.loc[m,.1,:],d.loc[m,.5,:]
        r=dict(method=m,more_learners=(b.learners>a.learners).sum(),fewer_learners=(b.learners<a.learners).sum())
        if m in PAIRS["wavelet"]:
            r.update(higher_cutoff=(b.cutoff>a.cutoff).sum(),same_template=(b.template==a.template).sum(),
                     shallower=(b.depth<a.depth).sum())
        changes.append(r)
    pd.DataFrame(summary).to_csv(out/"tuning.csv",index=False)
    pd.DataFrame(changes).to_csv(out/"endpoint_changes.csv",index=False)
    zero = np.logical_and.reduce([d.loc["rrb",r,:].cutoff.to_numpy()==0 for r in (.1,.5)])
    equal = np.logical_and.reduce([d.loc["boost",r,:].cutoff.to_numpy()==d.loc["rrb",r,:].cutoff.to_numpy()
                                   for r in (.1,.5)])
    return np.flatnonzero(zero),np.flatnonzero(equal)


def analyze(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    zero,equal = tuning(args.selections,out)
    with np.load(args.aligned/"grid.npz") as grid:
        y=grid["B3"]
        xyz=grid["coordinates"]
    values,counts=np.unique(y,return_counts=True)
    tri=y!=values[counts.argmax()]
    assert (len(y),tri.sum())==(12288,1901)
    masks={"whole":np.ones(len(y),bool),"triangles":tri,"background":~tri}
    rows, checks, est = [], {}, {}
    def add(label,x):
        x=np.asarray(x)
        if x.ndim==1:
            val,se=x[0],np.sqrt(len(x)-2)*np.std(x[1:])
            checks[label]=[float(val),float(se)]
            rows.append(dict(contrast=label,component="value",n=len(x)-1,estimate=val,mcse=se))
        else:
            se=np.sqrt(len(x)-2)*x[1:].std(axis=0)
            for name,v,s in zip(["squared_bias","variance","mse","bias_minus_variance"],x[0],se):
                rows.append(dict(contrast=label,component=name,n=len(x)-1,estimate=v,mcse=s))
    for rho in LEVELS:
        with np.load(args.aligned/f"B3_noise{rho}.npz") as fits:
            for m in METHODS:
                f=fits[m]
                assert f.shape==(20,len(y))
                for region,mask in masks.items():
                    e=(f-y)[:,mask]
                    gram=e@e.T/mask.sum()
                    est[m,rho,region]=estimates(gram)
                    add(f"{m}.{rho}.{region}",est[m,rho,region])
                    if m=="rrb" and region=="background" and rho!=.3:
                        est["zero",rho]=estimates(gram[np.ix_(zero,zero)])
    add("zero_cutoff_background_change",(est["zero",.5]-est["zero",.1])[:,1])
    for family,(u,v) in PAIRS.items():
        for region,mask in masks.items():
            for m in (u,v):
                change=est[m,.5,region]-est[m,.1,region]
                add(f"{m}.change.{region}",change)
                add(f"{m}.weighted_change.{region}",change*mask.mean())
            gaps={r:est[u,r,region]-est[v,r,region] for r in LEVELS}
            for r,g in gaps.items():
                add(f"{family}.gap.{r}.{region}",g)
            for r in (.1,.3):
                add(f"{family}.gap_change.{r}_to_0.5.{region}",gaps[.5]-gaps[r])
            est[family,region]=(gaps[.1]-gaps[.5])[:,1]*mask.mean()
            add(f"{family}.variance_narrowing.{region}",est[family,region])
    whole=est["frechet","whole"]
    np.testing.assert_allclose(whole,est["frechet","triangles"]+est["frechet","background"],atol=1e-12)
    add("triangle_share_percent",100*est["frechet","triangles"]/whole)
    with np.load(args.grams) as z:
        def gap(r):
            return (estimates(z[f"frechet_boost_{r}"])-estimates(z[f"rr_frechet_boost_{r}"]))[:,1]
        fixed=gap(.1)-gap(.5)
    add("fixed_one_narrowing",fixed)
    add("tuned_minus_fixed_one_narrowing",whole-fixed)
    pd.DataFrame(rows).to_csv(out/"components.csv",index=False)
    bands=observed(args.rotated,"AB")
    with np.load(args.shared/"paired_predictions.npz") as f:
        np.testing.assert_array_equal(f["truth"],y)
        np.testing.assert_allclose(f["coordinates"],xyz,atol=1e-12)
        assert list(f["arms"])==["fixed","rotated"] and list(f["stages"])==[1,5,10]
        pred=f["prediction"]
        np.testing.assert_array_equal(pred[:,0,0],pred[:,1,0])
        err=(pred[:,:,2]-y)**2
        gain=err[:,0]-err[:,1]
        mixed=f["mixed"]
    by_rep=pd.DataFrame(index=pd.RangeIndex(20,name="replication"))
    for label,mask in [("near",bands==1),("far",bands==-1),("mixed",mixed),("single",~mixed)]:
        by_rep[label]=(gain*mask).sum(1)/mask.sum(1)
    by_rep["near_minus_far"]=by_rep.near-by_rep.far
    by_rep["mixed_minus_single"]=by_rep.mixed-by_rep.single
    by_rep["whole"]=gain.mean(1)
    by_rep.to_csv(out/"stage10_by_replication.csv")
    by_rep.agg(["mean","sem"]).T.rename(columns={"sem":"mcse"}).to_csv(out/"stage10.csv")
    for k in by_rep:
        checks["stage10_"+k]=[by_rep[k].mean(),by_rep[k].sem()]
    result=dict(zero_cutoff_ids=zero.tolist(),equal_cutoff_ids=equal.tolist(),estimate_and_mcse=checks)
    (out/"diagnostics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    # Published numbers are used only for verification after calculation.
    expected={"zero_cutoff_background_change":(.0170,.0112,4),"stage10_near":(.1502,.0140,4),
              "stage10_far":(.1262,.0259,4),"stage10_near_minus_far":(.0240,.0282,4),
              "triangle_share_percent":(77.5,11.1,1),"fixed_one_narrowing":(.00795,.00644,5),
              "tuned_minus_fixed_one_narrowing":(.00499,.00721,5)}
    assert len(zero)==5 and len(equal)==1
    for k,(value,se,places) in expected.items():
        np.testing.assert_allclose(checks[k],[value,se],atol=.5*10**(-places),rtol=0,err_msg=k)
    print("Checked B3 tuning, matched regional changes, stage-ten gains and fixed-one sensitivity.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--selections",type=Path,default=ROOT/"benchmark/reference/selected_parameters.csv")
    p.add_argument("--aligned",type=Path,default=ROOT/"analysis_inputs/aligned")
    p.add_argument("--rotated",type=Path,default=ROOT/"analysis_inputs/rotated_grid")
    p.add_argument("--shared",type=Path,default=SHARED)
    p.add_argument("--grams",type=Path,default=ROOT/"studies/bias_variance/ensembles/design/B3_fixed_one_grams.npz")
    analyze(p.parse_args())
