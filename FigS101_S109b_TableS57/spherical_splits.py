"""Fit all splitting rules in shared workspaces, then check every decomposition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from split_fit import stage_fit
from spherical_summary import ROOT,SPLIT,match,read

SIZES=(288,990,3870,15300)
SIGNALS=[f"{s}{i}" for s in "ABC" for i in range(1,4)]
MODELS=["Single tree","RR Boost"]
RULES=("adapt","balance","balance4")
SHARED=(4,16,64,256)
BLOCKS=["low_noise_a","low_noise_bc","higher_noise"]


def capacities(rule):
    return SHARED if rule=="balance4" else tuple(2**d for d in range(1,9))


def depth(rule,L):
    return (L.bit_length()-1)//(2 if rule=="balance4" else 1)


def stage(work):
    sources={}
    for name,tag,group in zip(BLOCKS,["low_a","low_bc"],["A","BC"]):
        folder=work/name
        if not folder.exists():stage_fit(name,folder)
        src=ROOT/"study_inputs/splitting_rules/main_protocol"/tag/"data"
        if not (folder/"data").exists(): (folder/"data").symlink_to(src,target_is_directory=True)
        assert (folder/"data").resolve()==src.resolve()
        sources[group]=str(folder)
    high=work/BLOCKS[-1]
    if not high.exists():
        stage_fit(BLOCKS[-1],high)
        p=high/"plan.json"
        plan=json.loads(p.read_text())
        plan["sources"]=sources
        p.write_text(json.dumps(plan))
    assert json.loads((high/"plan.json").read_text())["sources"]==sources


def execute(folder,workers,one,small):
    sys.path.insert(0,str(folder/"src"))
    high=folder.name==BLOCKS[-1]
    if high:
        import fit
        func,init=fit.task,fit.engine.initialize
    else:
        import run
        func,init=run.run_task,run.initialize
    tasks=[]
    for n,rule,r in product(SIZES,RULES,range(20)):
        for L in SHARED if high else capacities(rule):
            if small and (n,L)!=(288,4):continue
            if one and (n,rule,r,L)!=(288,"balance4",0,4):continue
            if high:
                path=folder/"results"/f"n{n}_rep{r:02d}_{rule}_L{L}.npz"
                if not path.exists(): tasks.append((n,r,rule,L))
            else:
                d=depth(rule,L)
                path=folder/"results"/f"rep{r:02d}_n{n}_{rule}_d{d}"
                if (path/"complete.json").is_file():continue
                if path.exists():path.rename(path.with_name(path.name+f".partial-{time.time_ns()}"))
                tasks.append((r,n,rule,d))
    if not tasks:return
    print(folder.name,len(tasks),"pending",flush=True)
    with ProcessPoolExecutor(workers,initializer=init) as pool:
        for i,_ in enumerate(pool.map(func,tasks),1):
            if i%20==0: print(i,"of",len(tasks),flush=True)


def load(work,n,rule,L,r):
    d=depth(rule,L)
    y=[];v=[];leaves=[]
    for name,signals in zip(BLOCKS,[SIGNALS[:3],SIGNALS[3:]]):
        source=work/name
        folder=source/"results"/f"rep{r:02d}_n{n}_{rule}_d{d}"
        with np.load(source/"data"/f"test_n{n}.npz") as z:y.extend(z["truth"])
        with np.load(folder/"predictions.npz") as z:
            v.extend([[z[f"{s}_{i}"] for i in range(2)] for s in signals])
        m={(t["signal"],t["model"]):t["mean_leaves"]/20
           for t in json.loads((folder/"metrics.json").read_text())}
        leaves.extend([[m[s,k] for k in MODELS] for s in signals])
    values=[np.asarray(v)]
    sizes=[np.asarray(leaves)]
    if L in SHARED:
        with np.load(work/BLOCKS[-1]/"results"/f"n{n}_rep{r:02d}_{rule}_L{L}.npz") as z:
            values.extend(z["predictions"])
            sizes.extend(z["leaves_per_root"])
        if rule!="adapt":match((values[0]+values[2])/2,values[1])
    return np.stack(values)-np.asarray(y)[None,:,None,:],np.stack(sizes)


def analyze(work,one=False,small=False):
    low=read(SPLIT/"low_replication_mse.csv").rename(columns={"nominal_leaves_per_root":"L","method":"rule"})
    common=read(SPLIT/"common_replication_mse.csv")
    ref=pd.concat([low.assign(noise_sd_ratio=.1),common[common.noise_sd_ratio>.1]])
    names=["signal","n","L","model","rule","noise_sd_ratio"]
    scores=ref.set_index(names+["replication"]).mse.to_dict()
    low=read(SPLIT/"low_components.csv").rename(columns={"nominal_leaves_per_root":"L","method":"rule",
          "mean_realized_leaves_per_root":"mean_leaves_per_root"})
    base=read(SPLIT/"common_method_components.csv")
    scale=base.groupby("signal").calibration_variance.first().reindex(SIGNALS).to_numpy()
    reference=pd.concat([low,base[base.noise_sd_ratio>.1]]).set_index(names)
    rows=[];comparisons=[];records=[];joint=[]
    for n in SIZES:
        for L in capacities("adapt"):
            if small and (n,L)!=(288,4):continue
            cache={}
            for rule in RULES:
                if L not in capacities(rule):continue
                if one and (n,rule,L)!=(288,"balance4",4):continue
                raw=[];grams=[];sizes=[]
                for r in range(1 if one else 20):
                    e,size=load(work,n,rule,L,r)
                    raw.append((e*e).mean(-1));sizes.append(size)
                    grams.append(e)
                losses=np.stack(raw,axis=-1)
                for h,s,i in product(range(len(e)),range(9),range(2)):
                    key=SIGNALS[s],n,L,MODELS[i],rule,(.1,.3,.5)[h]
                    series=losses[h,s,i]
                    match(series,[scores[key+(r,)] for r in range(len(series))])
                    for r,v in enumerate(series):records.append((*key,r,v,v/scale[s]))
                if one:continue
                errors=np.stack(grams,axis=-2)
                gram=errors@errors.swapaxes(-2,-1)/n
                del errors,grams
                trace=losses.sum(-1)
                total=gram.sum((-2,-1))
                d=np.concatenate([trace[...,None],trace[...,None]-losses],axis=-1)
                t=np.concatenate([total[...,None],total[...,None]-2*gram.sum(-1)+losses],axis=-1)
                k=np.r_[20,np.full(20,19)]
                b=(t-d)/(k*(k-1))
                a=np.stack((b,d/k-b,d/k),axis=-1)
                leaves=np.mean(sizes,axis=0)
                cache[rule]=a/scale[None,:,None,None,None]
                for h,s,i in product(range(len(e)),range(9),range(2)):
                    key=SIGNALS[s],n,L,MODELS[i],rule,(.1,.3,.5)[h]
                    x=a[h,s,i]
                    val=np.r_[x[0],np.sqrt(19)*x[1:].std(0),leaves[h,s,i]]
                    match(val,reference.loc[key,fields].to_numpy(float))
                    rows.append((*key,*val))
            if one:continue
            for rule,other in [("balance","adapt"),("balance4","adapt"),("balance4","balance")]:
                if rule not in cache:continue
                delta=cache[rule]-cache[other]
                for h,i in product(range(len(delta)),range(2)):
                    for s in range(9):
                        x=delta[h,s,i]
                        comparisons.append((SIGNALS[s],n,L,MODELS[i],rule,other,(.1,.3,.5)[h],
                                            *x[0],*(np.sqrt(19)*x[1:].std(0))))
                    if L not in SHARED:continue
                    for lo in [-1]+list(range(h)):
                        x=delta[h,:,i].mean(0)
                        if lo>=0:x=x-delta[lo,:,i].mean(0)
                        joint.append((n,L,MODELS[i],rule,other,0 if lo<0 else (.1,.3,.5)[lo],
                                      (.1,.3,.5)[h],*x[0],*(np.sqrt(19)*x[1:].std(0))))
    results=pd.DataFrame(records,columns=names+["replication","mse","normalized_mse"])
    assert len(results)==(54 if one else 3240 if small else 63360)
    if not one:
        keys=["n","L","model","rule","reference","noise_low","noise_high"]
        table=pd.DataFrame(joint,columns=keys+fields[:6])
        ref=pd.concat([read(SPLIT/"common_nine_signal_paired_means.csv").rename(
            columns={"noise_sd_ratio":"noise_high"}).assign(noise_low=0),
            read(SPLIT/"common_nine_signal_paired_changes.csv")])
        if small:ref=ref[(ref.n==288)&(ref.L==4)]
        assert len(table)==len(ref)==(36 if small else 576)
        for col in fields[:6]:
            match(table.set_index(keys).sort_index()[col],ref.set_index(keys).sort_index()[col])
        table.to_csv(work/"paired_noise.csv",index=False)
        pd.DataFrame(comparisons,columns=names[:-1]+["reference","noise_sd_ratio"]+fields[:6]).to_csv(
            work/"paired_rules.csv",index=False)
        pd.DataFrame(rows,columns=names+fields).to_csv(work/"components.csv",index=False)
    results.to_csv(work/"scores.csv",index=False)
    print("Verified",len(results),"matched splitting scores.")


fields=["squared_bias","variance","mse","squared_bias_mcse","variance_mcse","mse_mcse","mean_leaves_per_root"]
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--one",action="store_true",help="Check only n=288, balance4, L=4, replication zero")
    p.add_argument("--small-block",action="store_true",help="All rules, signals, noise levels and replications at n=288 and four leaves per root")
    p.add_argument("--block",choices=BLOCKS,help=argparse.SUPPRESS)
    args=p.parse_args()
    work=args.output.resolve()
    if args.block:
        execute(work/args.block,args.workers,args.one,args.small_block)
    else:
        work.mkdir(parents=True,exist_ok=True)
        stage(work)
        for name in BLOCKS:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--block",name,"--output",str(work),
                            "--workers",str(args.workers)]+(["--one"] if args.one else ["--small-block"] if args.small_block else []),check=True)
        analyze(work,args.one,args.small_block)
