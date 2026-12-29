"""Recompute both noise-redraw diagnostics on the published simulation designs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from spherical_fits import ROOT, ST, js, match, noise_row

REF = ST / "bias_variance/noise_redraws/results/design_sensitivity.csv"
COLS = ["wavelet","frechet","difference","wavelet_redraw_mcse",
        "frechet_redraw_mcse","difference_redraw_mcse"]


def init(engine):
    global model, tree_params, cfg
    sys.path.insert(0,str(engine))
    from common import CFG
    from models import tree_params, load_models
    from fast_tree import install
    model = install(load_models())
    cfg = CFG["tree"]


def one(job):
    key, seed, grid, response, engine = job
    orig = ROOT/"benchmark/data/inputs"/key
    fold = js(orig/"folds.json")[0]
    fi, va = np.array(fold["train"]), np.array(fold["valid"])
    x = np.fromfile(engine/(key+".bin"),"<f8").reshape(1000,4,order="F")[:,:3].copy()
    q = np.fromfile(grid,"<f8").reshape(12288,3,order="F")
    draws = np.fromfile(response,"<f8").reshape(20,1000)
    raw = (engine/(key+".idx")).read_bytes()
    idx = np.frombuffer(raw,"<i4")
    assert idx.size==12288 and idx.min()>=0 and idx.max()<1000
    fits, records = [], []
    for number, y in enumerate(draws):
        s = model.estimate_rrb_noise_sigma(x[fi],y[fi],random_state=seed)
        scores = []
        for template in cfg["templates"]:
            fit = model.SpherePartitionerUH(**tree_params(template,s)).fit(x[fi],y[fi])
            scores.append([np.mean((fit.predict_w(x[va],node_threshold_scalar=t)-y[va])**2)
                           for t in cfg["thresholds"]])
        assert np.isfinite(scores).all()
        i,h = np.unravel_index(np.argmin(scores),np.shape(scores))
        sigma = model.estimate_rrb_noise_sigma(x,y,random_state=seed)
        pars = tree_params(cfg["templates"][i],sigma)
        t = cfg["thresholds"][h]
        fit = model.SpherePartitionerUH(**pars).fit(x,y)
        pred = fit.predict_w(q,node_threshold_scalar=t)
        assert pred.shape==(12288,) and np.isfinite(pred).all()
        fits.append(pred)
        records.append(dict(key=key,draw=number,template=i,threshold_index=h,
                            multiplier=t,applied=t*pars["sigma"]*np.sqrt(2*np.log(len(x))),
                            distinct=len(np.unique(pred))))
    stats = noise_row(dict(wavelet_single=np.stack(fits),frechet_single=draws[:,idx]))
    n,l,s = map(int,(engine/(key+".leaves")).read_text().split(","))
    leaf = dict(key=key,distinct_bootstrap_rows=n,leaves=l,singleton_leaves=s)
    return records, leaf, dict(key=key,grid_points=len(idx),mapping_sha256=hashlib.sha256(raw).hexdigest(),
                         verified_redraws=len(draws),**dict(zip(COLS,stats)))


def leaf_summary(frame, keys):
    assert frame.key.is_unique and set(frame.key)==set(keys)
    n = frame.distinct_bootstrap_rows
    assert n.between(1,1000).all() and (n==frame.leaves).all() and (n==frame.singleton_leaves).all()
    info = dict(trees=len(frame),min_distinct=int(n.min()),max_distinct=int(n.max()),
                leaves=int(frame.leaves.sum()),singleton_leaves=int(frame.singleton_leaves.sum()))
    if len(frame)==540:
        assert (info["min_distinct"],info["max_distinct"],info["leaves"])==(606,651,341064)
    return info


def summarize(data, checks, reference):
    assert not data.duplicated(["key","draw"]).any()
    assert data.groupby("key").draw.apply(lambda a: sorted(a)==list(range(20))).all()
    assert set(data.key)==set(reference.key)==set(checks.key) and checks.key.is_unique
    assert (checks.grid_points==12288).all() and (checks.verified_redraws==20).all()
    assert checks.mapping_sha256.str.fullmatch("[0-9a-f]{64}").all()
    ix = reference.set_index("key")
    match(checks[COLS].to_numpy(),ix.loc[checks.key,COLS].to_numpy())
    changed = data.groupby("key")[["template","threshold_index"]].nunique().max(axis=1)>1
    levels = {}
    for level, z in data.groupby(data.key.map(ix.noise_ratio)):
        levels[str(level)] = dict(median_applied=float(z.applied.median()),
                                  mean_distinct=float(z.distinct.mean()),
                                  selections=len(z))
    return dict(designs=len(checks),redraws=len(data),changed=int(changed.sum()),
                verified_grid_predictions=int((checks.grid_points*checks.verified_redraws).sum()),
                by_noise=levels)


def reference():
    ref = pd.read_csv(REF)
    ref["key"] = [f"{s}_noise{rho}_rep{r:02d}" for s,rho,r in zip(ref.signal,ref.noise_ratio,ref.design)]
    assert len(ref)==540 and ref.key.is_unique and (ref.redraws==20).all()
    return ref


def run(out, workers, only=None):
    ref = reference()
    if only:
        if not set(only)<=set(ref.key): raise ValueError("Unrecognized design")
        ref = ref[ref.key.isin(only)]
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        engine = Path(tmp)/"engine"
        shutil.copytree(ROOT/"benchmark/src",engine,ignore=shutil.ignore_patterns("intrinsic_table.npy","tmp","__pycache__"))
        shutil.copyfile(ROOT/"benchmark/config/benchmark.json",engine/"config.json")
        (engine/"tmp/matplotlib").mkdir(parents=True)
        jobs = []
        for j in ref.itertuples():
            folder = ROOT/"benchmark/data/inputs"/j.key
            group = "C" if j.signal.startswith("C") else "AB"
            grid = ROOT/"analysis_inputs/rotated_grid"/f"{group}_{j.design:02d}.bin"
            response = ROOT/"analysis_inputs/noise"/(j.key+".bin")
            seed = js(folder/"metadata.json")["seed"]
            with np.load(folder/"input.npz") as z:
                tr = z["train"]
                np.column_stack((z["X"][tr],z["y"][tr])).astype("<f8").ravel(order="F").tofile(engine/(j.key+".bin"))
            jobs.append((j.key,seed,grid,response,engine))
        pd.DataFrame(jobs,columns=["key","seed","grid","response","engine"]).to_csv(engine/"jobs.csv",index=False)
        subprocess.run(["Rscript","--vanilla",str(Path(__file__).with_suffix(".R")),str(engine),str(workers)],check=True)
        selections, mappings, leaves = [], [], []
        with ProcessPoolExecutor(workers,initializer=init,initargs=(engine,)) as pool:
            for rows, leaf, mapping in pool.map(one,jobs):
                leaves.append(leaf)
                selections.extend(rows)
                mappings.append(mapping)
                if len(mappings)%25==0: print("Retuned",len(mappings),"designs",flush=True)
    data, checks = pd.DataFrame(selections), pd.DataFrame(mappings)
    summary = summarize(data,checks,ref)
    check_reference(data,checks,summary,ref)
    leaves = pd.DataFrame(leaves)
    details = leaf_summary(leaves,ref.key)
    expected = pd.read_csv(ROOT/"redraw_reference/leaf_membership.csv").set_index("key")
    pd.testing.assert_frame_equal(leaves.set_index("key"),expected.loc[leaves.key])
    leaves.to_csv(out/"leaf_membership.csv",index=False)
    (out/"leaf_summary.json").write_text(json.dumps(details,indent=2)+"\n")
    print(json.dumps(details))
    data.to_csv(out/"selections.csv",index=False)
    checks.to_csv(out/"mappings.csv",index=False)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    return checks


def check_reference(data,checks,summary,ref):
    gold = ROOT/"redraw_reference"
    wanted = set(ref.key)
    for file,current,keys in [("selections.csv",data,["key","draw"]),("mappings.csv",checks,["key"])]:
        baseline = pd.read_csv(gold/file,float_precision="round_trip")
        actual = current.sort_values(keys).reset_index(drop=True)
        expected = baseline[baseline.key.isin(wanted)].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=2e-8,atol=2e-10)
    if len(ref)==540:
        assert summary["changed"]==493 and summary["verified_grid_predictions"]==132710400
        for level,m,d in [("0.1",0.091,226),("0.5",0.222,148)]:
            s=summary["by_noise"][level]
            assert round(s["median_applied"],3)==m and round(s["mean_distinct"])==d


def saved(out):
    gold=ROOT/"redraw_reference"
    a,b=[pd.read_csv(gold/f,float_precision="round_trip") for f in ("selections.csv","mappings.csv")]
    ref=reference()
    s=summarize(a,b,ref)
    check_reference(a,b,s,ref)
    assert s==js(gold/"summary.json")
    leaves = pd.read_csv(gold/"leaf_membership.csv")
    assert leaf_summary(leaves,ref.key)==js(gold/"leaf_summary.json")
    shutil.copytree(gold,out)
    print("Recomputed the redraw summaries from 10,800 saved selections and 540 mapping checks.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--saved",action="store_true",help="Recompute from saved audit records")
    p.add_argument("--only",nargs="+",help="Design keys, e.g. A1_noise0.1_rep00")
    a=p.parse_args()
    if a.workers<1: p.error("Workers must be positive")
    if a.saved:saved(a.output.resolve())
    else:run(a.output.resolve(),a.workers,a.only)
