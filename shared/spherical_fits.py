"""Refit one or more spherical families, checking the matched results before reuse."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from spherical_summary import ROOT,ST,GAL,read,match,frame_data

REF=ROOT/"benchmark/reference"
B3=ROOT/"plots/FigS93_S100/B3_shared_first"
KEYS=["case_id","replication","method"]


def js(p):
    return json.loads(p.read_text())


def dump(p,x):
    with p.open("x") as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.write("\n")


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def call(*cmd):
    subprocess.run([sys.executable,"-B",*map(str,cmd)],cwd=ROOT,check=True)


def keep_partial(p):
    if p.exists():p.rename(p.with_name(p.name+"-partial-"+str(time.time_ns())))


def validation_run(path,out,subset=False):
    """Reject smoke, incomplete, mismatched, changed or duplicate benchmark tasks."""
    cfg=js(path/"config.json")
    contract=js(ROOT/"benchmark/config/benchmark.json")
    run=js(path/"RUN.json")
    if not subset and (cfg["cases"]!=contract["cases"] or set(run["replications"])!=set(range(20))):
        raise ValueError("Expected the published settings and all 20 replications")
    if run["smoke_test"] or cfg["smoke_test"] or not cfg["make_maps"]:
        raise ValueError("A full-grid benchmark with display predictions is required")
    for k in contract:
        if k not in ("cases","make_maps","smoke_test") and cfg[k]!=contract[k]:
            raise ValueError("Benchmark configuration differs at "+k)
    tasks=js(path/"tasks.json")
    manifest=path/"execution_manifest.json"
    digest=sha(manifest)
    for file,h in js(manifest).items():
        q=(path/file).resolve()
        q.relative_to(path)
        if sha(q)!=h:raise ValueError("Changed benchmark file: "+str(q))
    reference=read(REF/"replication_mse.csv").set_index(KEYS)
    saved=read(REF/"selected_parameters.csv").set_index(KEYS)
    keys=[tuple(t[v] for v in KEYS) for t in tasks]
    if len(set(keys))!=len(tasks) or not keys or (not subset and set(keys)!=set(reference.index)):
        raise ValueError("Need each of the 12,040 benchmark keys exactly once")
    assert js(path/"RUN_COMPLETE.json")=={"tasks":len(tasks),"smoke_test":False}
    source={x["key"]:x for x in js(ROOT/"benchmark/data/index.json")}
    rows=[];params=[]
    for i,t in enumerate(tasks):
        key=keys[i]
        assert i==t["task_id"] and t["key"]==f"{key[0]}_rep{key[1]:02d}"
        folder=path/"results"/f"task-{i:06d}"
        stamp=js(folder/"complete.json")
        assert stamp["execution_manifest_sha256"]==digest
        for file,h in stamp["files_sha256"].items():
            target=(folder/file).resolve()
            target.relative_to(folder)
            if sha(target)!=h:raise ValueError("Changed result: "+str(target))
        row=js(folder/"metrics.json")
        assert tuple(row[k] for k in KEYS)==key and row["seed"]==int(saved.loc[key,"seed"])
        assert not row.get("failures",0)
        data=path/"data"/t["key"]
        for name in ("input","folds"):
            assert sha(data/(name+(".npz" if name=="input" else ".json")))==source[t["key"]][name+"_sha256"]
        predictions=read(folder/"predictions.csv")
        with np.load(data/"input.npz") as x:
            np.testing.assert_array_equal(predictions.local_index,x["test"])
            match(predictions.truth,x["y"][x["test"]])
            mse=np.mean((predictions.prediction.to_numpy()-x["y"][x["test"]])**2)
        np.testing.assert_allclose(row["test_mse"],mse,rtol=2e-9,atol=2e-11)
        match(row["test_mse"],reference.at[key,"test_mse"])
        par=row["selected_params"]
        frozen=js(folder/"selection_frozen.json")
        old=json.loads(saved.at[key,"parameters"])
        for name in ("n_estimators","mtry","template_id","threshold","extra","config","learning_rate"):
            if name in par and (name!="learning_rate" or key[2].endswith("boost")):
                assert par[name]==frozen[name],(key,name)
                if name in old:
                    if isinstance(par[name],dict):assert par[name]==old[name],(key,name)
                    else:match(float(par[name]),float(old[name]))
        if key[2]=="wahba_spline":match(par["config"]["alpha"],old["alpha"])
        rows.append((*key,row["test_mse"]))
        params.append(dict(zip(KEYS,key),seed=row["seed"],n_train=row["n_train"],n_test=row["n_test"],
                      n_estimators=par.get("n_estimators"),learning_rate=(par.get("learning_rate",
                      par.get("extra")) if key[2] in ("boost","rrb","frechet_boost","rr_frechet_boost") else None),
                      template_id=par.get("template_id"),threshold=par.get("threshold"),mtry=par.get("mtry"),
                      parameters=json.dumps(par,sort_keys=True)))
    for name in ("replication_mse.csv","selected_parameters.csv"):keep_partial(out/name)
    pd.DataFrame(rows,columns=KEYS+["test_mse"]).to_csv(out/"replication_mse.csv",index=False)
    pd.DataFrame(params).astype({k:"Int64" for k in ("mtry","template_id","n_estimators")}).to_csv(
        out/"selected_parameters.csv",index=False)
    print("Verified",len(rows),"selections, held-out predictions and losses")
    return len(rows)


def check_grouped(path,subset=False):
    ref=read(ST/"benchmark/krr/results/selected_krr_by_split.csv").set_index("key")
    columns=["gaussian_chordal","matern32_chordal","matern52_chordal","matern32_intrinsic"]
    keys=set()
    rows=[]
    for folder in sorted(path.glob("group_*")):
        mat=js(folder/"selection_frozen.json")
        assert mat["frozen_before_test"]
        hashes=js(folder/"complete.json")["sha256"]
        assert all(sha(folder/name)==v for name,v in hashes.items())
        with np.load(folder/"test_predictions.npz") as d:
            losses=((d["predictions"]-d["truth"])**2).mean(axis=1)
        with np.load(folder/"validation.npz") as z:
            scores=np.average(z["fold_mse"],axis=3,weights=z["weights"])
        assert mat["joint_family"]==scores.min(axis=(1,2)).argmin(axis=0).tolist()
        for j,key in enumerate(mat["keys"]):
            assert key not in keys
            keys.add(key)
            row=ref.loc[key]
            best=mat["joint_family"][j]
            assert row.selected_kernel==columns[best]
            match(losses[:,j], [row[c+"_test_mse"] for c in columns]+[row.original_grid_replay_mse])
            match(losses[best,j],row.test_mse)
            rows.append(dict(key=key,test_mse=losses[best,j],original_grid_replay_mse=losses[4,j],
                             selected_kernel=columns[best]))
    assert keys and (subset or keys==set(ref.index))
    return pd.DataFrame(rows)


def variance(x):
    n=len(x)
    squared=((x-x.mean(0))**2).mean(1)
    return squared.sum()/(n-1),(squared.sum()-n*squared/(n-1))/(n-2)


def noise_row(fits):
    a,j=variance(fits["wavelet_single"])
    b,k=variance(fits["frechet_single"])
    return [a,b,b-a,*[v.std()*np.sqrt(len(v)-1) for v in [j,k,k-j]]]


def designs(out,workers):
    src=ROOT/"analysis_inputs/aligned"
    aligned=out/"aligned"
    aligned.mkdir(exist_ok=True)
    if not (aligned/"grid.npz").exists():shutil.copyfile(src/"grid.npz",aligned/"grid.npz")
    assert sha(aligned/"grid.npz")==sha(src/"grid.npz")
    noise=read(ST/"bias_variance/noise_redraws/results/design_sensitivity.csv")
    cols=["wavelet","frechet","difference","wavelet_redraw_mcse","frechet_redraw_mcse","difference_redraw_mcse"]
    lookup=noise.set_index(["signal","noise_ratio","design"])
    cases=[c["case_id"] for c in js(ROOT/"benchmark/config/benchmark.json")["cases"] if c["group"]=="Simulation"]
    redraws=out/"redraws"
    if not (redraws/"summary.json").exists():
        keep_partial(redraws)
        call("tools/redraws.py","--workers",workers,"--output",redraws)
    fresh=read(redraws/"mappings.csv").set_index("key")
    assert len(fresh)==540 and fresh.index.is_unique and js(redraws/"summary.json")["redraws"]==10800
    # Retain only compact predictions, the noise diagnostics and a per-design checksum.
    def one(task):
        case,r=task
        key=f"{case}_rep{r:02d}"
        dest=out/"jobs"/key
        ok=dest/"done.json"
        if ok.exists():
            assert sha(dest/"predictions.npz")==js(ok)["sha256"]
            return
        keep_partial(dest)
        dest.mkdir(parents=True)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            fit=Path(tmp)/"aligned"
            call("tools/refit_design.py","aligned","--case",case,"--replicate",r,"--output",fit)
            shutil.copyfile(fit/"aligned_predictions.npz",dest/"predictions.npz")
        stats=fresh.loc[key,cols].to_numpy(float).tolist()
        sig,rho=case.split("_noise")
        match(stats,lookup.loc[(sig,float(rho),r),cols].to_numpy(float))
        dump(ok,dict(sha256=sha(dest/"predictions.npz"),noise=stats))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one,[(c,r) for c in cases for r in range(20)]))
    for case in cases:
        arrays=defaultdict(list)
        for r in range(20):
            folder=out/"jobs"/f"{case}_rep{r:02d}"
            with np.load(folder/"predictions.npz") as d:
                for k in d.files: arrays[k].append(d[k][0])
            sig,rho=case.split("_noise")
            lookup.loc[(sig,float(rho),r),cols]=js(folder/"done.json")["noise"]
        assert len(arrays)==10
        p=aligned/(case+".npz")
        keep_partial(p)
        np.savez_compressed(p,**{k:np.stack(v) for k,v in arrays.items()})
    lookup.reset_index().to_csv(out/"design_sensitivity.csv",index=False)
    return 540


def grouped_frames():
    data=frame_data()
    # Maximal rectangular groups of distinct methods, cases and replications.
    groups=defaultdict(list)
    for (frame,grid,cid,r),chunk in data.groupby(["frame","grid","case_id","replication"]):
        groups[frame,grid,cid,tuple(sorted(chunk.method))].append(r)
    plan=defaultdict(list)
    for (frame,grid,cid,methods),reps in groups.items():
        plan[frame,grid,methods,tuple(sorted(reps))].append(cid)
    return data,plan


def frames(out,workers):
    data,plan=grouped_frames()
    bank=data.set_index(["case_id","replication","frame","method","grid"])
    scores={};errors={}
    # A full refit can reuse the native validation runs it just completed.
    chosen=js(out.parent/"plan.json")
    main=out.parent/"fit-benchmark/fit"
    if chosen["benchmark_run"]:main=Path(chosen["benchmark_run"])
    fixed=out.parent/"fit-fixed3/fit/fixed"
    native={}
    for grid,folder,family in [("tuned",main,"benchmark"),("3",fixed,"fixed3")]:
        if family in chosen["refits"]:
            native[grid]={(t["case_id"],t["replication"],t["method"]):folder/"results"/f"task-{t['task_id']:06d}"
                          for t in js(folder/"tasks.json")}
    for number,((frame,grid,methods,reps),cases) in enumerate(sorted(plan.items())):
        work=out/f"batch-{number:03d}"
        reuse=frame=="native" and grid in native
        if not reuse and not (work/"fit/RUN_COMPLETE.json").exists():
            keep_partial(work)
            call("tools/refit_frame.py","--frame",frame,"--cases",",".join(cases),"--methods",",".join(methods),
                 "--mtry",grid,"--replicate",",".join(map(str,reps)),"--workers",workers,"--output",work)
        if reuse:
            paths=native[grid]
        else:
            paths={(t["case_id"],t["replication"],t["method"]):work/"fit/results"/f"task-{t['task_id']:06d}"
                   for t in js(work/"fit/tasks.json")}
        for cid in cases:
            for r in reps:
                for m in methods:
                    folder=paths[cid,r,m]
                    key=cid,r,frame,m,grid
                    assert key not in scores
                    scores[key]=js(folder/"metrics.json")["test_mse"]
                    match(scores[key],bank.at[key,"mse"])
                    if frame in ("native","F1","F2","F3") and grid=="tuned" and m in ("rrb","frechet_boost"):
                        pred=read(folder/"predictions.csv")
                        with np.load(ROOT/f"benchmark/data/inputs/{cid}_rep{r:02d}/input.npz") as v:
                            np.testing.assert_array_equal(v["test"],pred.local_index)
                            match(pred.truth,v["y"][v["test"]])
                            xyz=v["X"][v["test"]]
                            lat=np.rad2deg(np.arctan2(abs(xyz[:,2]),np.hypot(xyz[:,0],xyz[:,1])))
                            for edge in (10.,30.):
                                lat[np.isclose(lat,edge,atol=1e-10,rtol=0)]=edge
                        err=(pred.prediction-pred.truth).to_numpy()**2
                        errors[cid,r,frame,m]=np.array([err[lat<10].sum(),err[(lat>=10)&(lat<30)].sum(),
                                                       err[lat>=30].sum(),err.sum()])/len(err)
    assert set(scores)==set(bank.index)
    bank["mse"]=[scores[k] for k in bank.index]
    bank.reset_index().to_csv(out/"frame_scores.csv",index=False)
    bands=read(GAL/"latitude/results/bands_by_split.csv")
    labels=["0_to_under_10","10_to_under_30","30_to_90","all_latitudes"]
    for i,t in enumerate(bands.itertuples()):
        for name,m in [("wavelet","rrb"),("frechet","frechet_boost")]:
            for which,frame in [("native","native"),("rotated",t.frame)]:
                v=errors[t.case_id,t.split,frame,m][labels.index(t.band)]
                match(v,getattr(t,which+"_"+name))
                bands.loc[i,which+"_"+name]=v
            bands.loc[i,name+"_change"]=bands.loc[i,"rotated_"+name]-bands.loc[i,"native_"+name]
    for which in ("native","rotated"):
        bands[which+"_gap"]=bands[which+"_frechet"]-bands[which+"_wavelet"]
    bands["gap_change"]=bands.rotated_gap-bands.native_gap
    bands.to_csv(out/"bands_by_split.csv",index=False)
    return len(scores)


def run(a):
    out=a.output.resolve()
    w=a.workers
    family=a.family
    if family=="validate":
        for k in js(out/"plan.json")["refits"]:
            entry=js(out/f"fit-{k}/verified.json")
            assert entry["family"]==k and entry["count"]==EXPECTED[k]
        return
    out.mkdir(parents=True,exist_ok=True)
    fit=out/"fit"
    if family=="benchmark":
        if a.benchmark_run:fit=a.benchmark_run.resolve()
        elif not (fit/"RUN_COMPLETE.json").exists():
            call("benchmark/run_benchmarks.py","--replicate","all","--workers",w,"--output",fit,
                 *(["--resume"] if (fit/"RUN.json").exists() else []))
        size=validation_run(fit,out)
    elif family=="fixed3":
        if not (fit/"comparisons.csv").exists():
            keep_partial(fit)
            call("tools/refit_fixed3.py","--workers",w,"--output",fit)
        assert read(fit/"comparisons.csv").agrees.all()
        size=len(read(fit/"paired_by_split.csv"))
    elif family=="krr":
        if not fit.exists():
            call("tools/refit_supplement.py","krr","--workers",w,"--output",fit)
        elif not all((fit/f"krr/results/group_{i:03d}/complete.json").is_file() for i in range(280)):
            call(fit/"krr/code/run.py","--workers",w)
        table=check_grouped(fit/"krr/results")
        table.to_csv(out/"krr.csv",index=False)
        size=len(table)
    elif family=="designs":
        size=designs(out,w)
    elif family=="spatial":
        keep_partial(fit)
        call("studies/bias_variance/regions/refit_spatial.py","--workers",w,"--output",fit)
        size=len(read(fit/"checks.csv"))
    elif family=="shared":
        keep_partial(fit)
        call(B3/"experiment.py",fit)
        with np.load(fit/"paired_predictions.npz") as new:
            assert np.isfinite(new["prediction"]).all()
            size=len(new["prediction"])
    elif family=="fixed1":
        keep_partial(fit)
        call("tools/b3_fixed_one.py","--mode","retune","--workers",w,"--output",fit)
        size=len(read(fit/"choices.csv"))
    elif family=="frames":
        size=frames(out,w)
    elif family=="splits":
        call("tools/spherical_splits.py","--workers",w,"--output",fit)
        size=len(read(fit/"scores.csv"))
    else:raise ValueError(family)
    if size!=EXPECTED[family]: raise ValueError(f"Unexpected {family} count {size}")
    dump(out/"verified.json",dict(family=family,count=size))


EXPECTED=dict(benchmark=12040,fixed3=860,krr=860,designs=540,spatial=3240,shared=20,
              fixed1=80,splits=63360,frames=4812)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=list(EXPECTED)+["validate"])
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--benchmark-run",type=Path)
    a=parser.parse_args()
    run(a)
