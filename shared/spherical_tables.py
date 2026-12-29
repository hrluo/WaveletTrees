"""Write one full-precision CSV per supplementary numerical table S47–S66."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spherical_summary import ROOT,SPLIT,read,match,paired


def export(run,out):
    out.mkdir(parents=True,exist_ok=False)
    def save(label,df):
        if df.empty:raise ValueError(label)
        df.to_csv(out/f"table{label}.csv",index=False,mode="x")
    def source(name):
        p=run/"derived"/name
        return read(p if p.is_file() else ROOT/name)
    def settings(x,first,second):
        sim=x.case_id.str.contains("_noise")
        save(first,x[sim])
        save(second,x[~sim])
    rows=source("benchmark/reference/replication_mse.csv")
    k=source("studies/benchmark/krr/results/selected_krr_by_split.csv")
    scale=json.loads((ROOT/"benchmark/data/variances.json").read_text())
    k=k.set_index(["case_id","replication"]).sort_index()
    mse=rows.pivot(index=["case_id","replication"],columns="method",values="test_mse").sort_index()
    assert k.index.equals(mse.index)
    values=[]
    for cid,a in mse.groupby(level=0):
        other=a.drop(columns="spherical_krr").mean()
        record=dict(case_id=cid)
        original=k.loc[cid].original_grid_replay_mse.to_numpy()
        selected=a.spherical_krr.to_numpy()
        for name,v in [("gaussian",original),("rrb",a.rrb.to_numpy())]:
            diff=(v-selected)*1000/scale[cid]["variance"]
            record[name+"_minus_krr_x1000"]=diff.mean()
            record[name+"_paired_mcse_x1000"]=diff.std(ddof=1)/np.sqrt(20)
        for name,v in [("gaussian",original),("tuned",selected)]:
            record[name+"_rank"]=1+int((other<v.mean()).sum())
        values.append(record)
    settings(pd.DataFrame(values),"S47","S48")
    by=["signal","noise_ratio"]
    terms=["squared_bias","variance","mse","squared_bias_mcse","variance_mcse","mse_mcse"]
    a=read(run/"aligned/method_components.csv").set_index(by+["method"])
    diff=read(run/"aligned/paired_components.csv").set_index(by+["first","second"])
    present=set(diff.index.droplevel(by))
    def pair(x,y):
        if (x,y) in present:
            v=diff.xs((x,y),level=["first","second"])[terms].copy()
        else:
            v=diff.xs((y,x),level=["first","second"])[terms].copy()
            v[terms[:3]]*=-1
        return v.sort_index()
    for label,x,y in [("S49","boost","rrb"),("S50","spca","rre"),("S51","frechet_boost","rr_frechet_boost"),
                      ("S52","frechet_forest","rr_frechet_forest"),("S53","wavelet_single","frechet_single")]:
        xx,yy=[a.xs(m,level="method")[terms].sort_index() for m in [x,y]]
        gaps=pair(x,y)
        match(xx[terms[:3]]-yy[terms[:3]],gaps[terms[:3]])
        save(label,pd.concat([xx.add_prefix(x+"_"),yy.add_prefix(y+"_"),
                              gaps.add_prefix("first_minus_second_")],axis=1).reset_index())
    for label,pairs in [("S54",[("frechet_single","wavelet_single"),("frechet_boost","boost")]),
                        ("S55",[("wavelet_single","boost"),("frechet_single","frechet_boost")])]:
        save(label,pd.concat([pair(x,y).reset_index().assign(first=x,second=y) for x,y in pairs]))
    save("S56",source("studies/bias_variance/noise_redraws/results/setting_summary.csv"))
    reg=read(run/"regions/regional_win_counts.csv")
    for suffix,rho in zip("abc",[.1,.3,.5]):
        save("S49"+suffix,read(run/f"edges/S49{suffix}.csv"))
        save("S56"+suffix,reg[reg.rho==rho])
    scores=source("studies/splitting_rules/main_protocol/results/common_replication_mse.csv")
    keys=["signal","n","L","model","noise_sd_ratio"]
    v=scores.groupby(keys+["rule"]).normalized_mse.mean().unstack()
    assert v.shape==(864,3)
    winners=v.sub(v.min(axis=1),axis=0).abs().le(1e-12)
    counts=winners.astype(int)
    counts.loc[winners.sum(axis=1)>1,:]=0
    counts["tied"]=(winners.sum(axis=1)>1).astype(int)
    agg=[]
    for dims in [["n","model","noise_sd_ratio"],["model","noise_sd_ratio"]]:
        total=counts.groupby(level=dims).sum().reset_index()
        if "n" not in dims:total["n"]="All"
        total["n"]=total.n.astype(str)
        total["settings"]=total[["adapt","balance","balance4","tied"]].sum(axis=1)
        agg.append(total)
    ix=["n","model","noise_sd_ratio"]
    table=pd.concat(agg).sort_values(ix)
    expected=pd.read_csv(SPLIT/"common_lowest_mse_counts.csv",dtype={"n":str}).sort_values(ix)
    assert list(table.n)==list(expected.n)
    for key in ["settings","adapt","balance","balance4","tied"]:match(table[key],expected[key])
    save("S57",table)
    settings(read(run/"supplement/fixed3_comparison.csv"),"S58","S59")
    samples=read(run/"fit-frames/frame_scores.csv" if (run/"fit-frames/verified.json").is_file()
                 else run/"synthesis/frame_designs.csv")
    idx=["case_id","replication","frame"]
    data=samples[samples.frame.isin(["native","F1","F2","F3"])].pivot(index=idx,columns=["grid","method"],values="mse")
    d=pd.DataFrame(index=data.index)
    d["fixed_plain"]=data["3","frechet_boost"]
    d["fixed_rotated"]=data["3","rr_frechet_boost"]
    d["wavelet"]=data["tuned","rrb"]
    d["frechet"]=data["tuned","frechet_boost"]
    assert len(d)==640 and np.isfinite(d).all().all()
    d["rotation_gap"]=d.fixed_rotated-d.fixed_plain
    d["method_gap"]=d.frechet-d.wavelet
    d["tuning_gain"]=d.fixed_plain-d.frechet
    d=d.reset_index()
    mean=d[d.frame!="native"].drop(columns="frame").groupby(idx[:2]).mean().reset_index()
    d=pd.concat([d,mean.assign(frame="F1-F3 average")],ignore_index=True)
    native=d[d.frame=="native"].drop(columns="frame")
    merged=d.merge(native,on=idx[:2],suffixes=("","_native"),validate="many_to_one")
    for term in ["fixed_plain","fixed_rotated","rotation_gap","wavelet","frechet"]:
        merged[term+"_change"]=merged[term]-merged[term+"_native"]
    for label,cols in [("S60",["rotation_gap"]),("S61",["fixed_plain_change","fixed_rotated_change","rotation_gap_change"]),
                       ("S62",["method_gap"]),("S63",["wavelet_change","frechet_change","tuning_gain"])]:
        frame=merged if label in ("S60","S62") else merged[merged.frame!="native"]
        summary=paired(frame,["case_id","frame"],cols)
        assert (summary.replications==20).all()
        save(label,summary)
    x=source("studies/galactic_frames/controlled_tilts/results/boost_20_paired_by_split.csv")
    x["gap0"]=x.boost0-x.rr0
    x["gap30"]=x.boost30-x.rr30
    x["change"]=x.gap30-x.gap0
    save("S64",paired(x,["case_id"],["gap0","gap30","change"]))
    h=read(run/"galactic/haslam_13_angles.csv")
    h.columns=["angle","method","mean_mse","mcse","minus_rrb","paired_mcse"]
    save("S65",h[h.method!="wavelet_rr_boost"])
    t=read(run/"galactic/two_mean_pairs.csv")
    for left,right in [("two_mean","boost"),("two_mean","forest"),("boost","forest")]:
        m=(t["first"]==left)&(t["second"]==right)
        t.loc[m,["first","second"]]=[right,left]
        t.loc[m,"mean"]*=-1
    save("S66",t.rename(columns={"mean":"first_minus_second","sem":"paired_mcse"}))
    assert len(list(out.glob("*.csv")))==26
    print("Built 26 full-precision supplementary table files, including the six lettered tables.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    export(args.run,args.output)
