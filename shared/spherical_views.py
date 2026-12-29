"""Create numerical inputs to the manuscript renderers using matched rows."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from spherical_summary import ROOT,ST,GAL,SPLIT,match,read


def build(run,out):
    out.mkdir(parents=True,exist_ok=False)
    fresh=set(json.loads((run/"plan.json").read_text())["refits"])
    def publish(relative,frame):
        dest=out/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(dest,index=False,mode="x")
    # A renderer can use descriptive strings and order from the original file.
    # Only matched numerical fields enter the replacement calculations.
    def replace(x,col,value):
        match(x[col].to_numpy(float),np.asarray(value,dtype=float))
        x[col]=np.asarray(value)
    if "benchmark" in fresh:
        for name in ["replication_mse.csv","selected_parameters.csv"]:
            publish("benchmark/reference/"+name,read(run/"fit-benchmark"/name))
    if "krr" in fresh:
        path="studies/benchmark/krr/results/selected_krr_by_split.csv"
        x=read(ROOT/path)
        refit=read(run/"fit-krr/krr.csv").set_index("key").loc[x.key]
        for c in ["test_mse","original_grid_replay_mse"]:replace(x,c,refit[c])
        publish(path,x)
    if "fixed3" in fresh:
        x=read(run/"fit-fixed3/fit/paired_by_split.csv")
        if "benchmark" in fresh:
            tuned=read(run/"fit-benchmark/replication_mse.csv").pivot(index=["case_id","replication"],
                                                                    columns="method",values="test_mse")
            for label,method in [("plain","frechet_boost"),("rotated","rr_frechet_boost")]:
                v=tuned.loc[pd.MultiIndex.from_frame(x[["case_id","replication"]]),method].to_numpy()
                replace(x,label+"_tuned",v)
                x[label+"_fixed3_minus_tuned"]=x[label+"_fixed3"]-v
        publish("studies/benchmark/frechet/results/fixed3_paired_by_split.csv",x)
    fields=["squared_bias","variance","mse","squared_bias_mcse","variance_mcse","mse_mcse"]
    contrasts=read(run/"aligned/paired_components.csv").set_index(["signal","noise_ratio","first","second"])
    pairs=dict(wavelet_boost=("boost","rrb"),wavelet_forest=("spca","rre"),
               frechet_boost=("frechet_boost","rr_frechet_boost"),
               frechet_forest=("frechet_forest","rr_frechet_forest"),
               single_trees=("frechet_single","wavelet_single"),unrotated_boosts=("frechet_boost","boost"),
               wavelet_boosting=("wavelet_single","boost"),frechet_boosting=("frechet_single","frechet_boost"))
    for name in ["boost_paired_reductions","forest_fixed1_paired_reductions",
                 "frechet_tuned_paired_rotation_differences","frechet_tuned_paired_differences"]:
        relative="studies/bias_variance/ensembles/results/"+name+".csv"
        x=read(ROOT/relative)
        if name.startswith("forest_fixed1"):
            # Only the wavelet forest panel uses this file. The two Fréchet panels use tuned rows.
            x=x[x.pair=="wavelet_forest"].copy()
        values=[]
        for t in x.itertuples():
            a,b=pairs[getattr(t,"pair",getattr(t,"comparison","wavelet_boost"))]
            index=t.signal,t.noise_ratio,a,b
            if index in contrasts.index:v=contrasts.loc[index,fields].to_numpy(float)
            else:v=contrasts.loc[(t.signal,t.noise_ratio,b,a),fields].to_numpy(float)*[-1,-1,-1,1,1,1]
            values.append(v)
        for c,v in zip(fields,np.array(values).T):replace(x,c,v)
        publish(relative,x)
    folder="studies/bias_variance/noise_redraws/results/"
    noise=read(run/"fit-designs/design_sensitivity.csv" if "designs" in fresh else ROOT/folder/"design_sensitivity.csv")
    publish(folder+"design_sensitivity.csv",noise)
    y=read(ROOT/folder/"setting_summary.csv").sort_values(["signal","noise_ratio"])
    g=noise.groupby(["signal","noise_ratio"])
    assert (g.size()==20).all()
    for method in ["wavelet","frechet","difference"]:
        replace(y,method,g[method].mean())
        replace(y,method+"_mcse",g[method].sem())
        replace(y,method+"_conditional_mcse",g[method+"_redraw_mcse"].apply(lambda a:np.linalg.norm(a)/len(a)))
    publish(folder+"setting_summary.csv",y)
    if "splits" in fresh:
        directory=run/"fit-splits/fit"
        dest="studies/splitting_rules/main_protocol/results/"
        scores=read(directory/"scores.csv")
        publish(dest+"common_replication_mse.csv",scores[scores.L.isin([4,16,64,256])])
        c=read(directory/"components.csv")
        key=["signal","n","L","model","rule","noise_sd_ratio"]
        c=c.set_index(key)
        for name in ["low_components","common_method_components"]:
            z=read(SPLIT/(name+".csv"))
            rows=z.rename(columns={"nominal_leaves_per_root":"L","method":"rule"})
            v=c.reindex(pd.MultiIndex.from_frame(rows[key]))
            for term in fields:
                replace(z,term,v[term])
                if name.startswith("common"):
                    replace(z,"normalized_"+term,v[term].to_numpy()/z.calibration_variance)
            publish(dest+name+".csv",z)
        joint=read(directory/"paired_noise.csv")
        publish(dest+"common_nine_signal_paired_means.csv",joint[joint.noise_low==0].drop(
            columns="noise_low").rename(columns={"noise_high":"noise_sd_ratio"}))
        publish(dest+"common_nine_signal_paired_changes.csv",joint[joint.noise_low!=0])
    bank=read(run/"fit-frames/frame_scores.csv" if "frames" in fresh else run/"synthesis/frame_designs.csv")
    bank=bank.set_index(["case_id","replication","frame","method","grid"]).mse.to_dict()
    def score(cid,r,f,m,grid="tuned"):
        return bank[cid,r,{"T0":"native","Native":"native","Galactic":"native"}.get(f,f),m,grid]
    gal="studies/galactic_frames/"
    for name in ["forest_20_splits_paired_frame_mse","forest_first_split_paired_frame_mse"]:
        path=gal+"controlled_tilts/results/"+name+".csv"
        x=read(ROOT/path)
        for col,method in [("wavelet","rrb"),("frechet","frechet_boost"),("forest","frechet_forest")]:
            arr=[np.array([score(t.case_id,i,t.frame,method) for i in range(int(t.splits))]) for t in x.itertuples()]
            replace(x,col,[v.mean() for v in arr])
            if col+"_mcse" in x:replace(x,col+"_mcse",[v.std(ddof=1)/np.sqrt(len(v)) for v in arr])
        publish(path,x)
    for name in ["boost_20_paired_by_split","boost_first_single_split_gaps"]:
        path=gal+"controlled_tilts/results/"+name+".csv"
        x=read(ROOT/path)
        for col in (["boost0","boost30","rr0","rr30"] if name.startswith("boost_20") else ["boost","rr_boost"]):
            replace(x,col,[score(t.case_id,t.replication,"T"+str(getattr(t,"tilt",30 if col.endswith("30") else 0)),
                                 "boost" if col.startswith("boost") else "rrb") for t in x.itertuples()])
        publish(path,x)
    folder=gal+"haslam/results/"
    x=read(ROOT/folder/"test_mse_by_split.csv")
    means=read(ROOT/folder/"five_method_means.csv").sort_values("angle")
    for col,method in [("wavelet_boost","boost"),("wavelet_rr_boost","rrb"),("frechet_boost","frechet_boost"),
                       ("frechet_forest","frechet_forest"),("spca_forest","spca")]:
        replace(x,col,[score("haslam_spatial_block",t.replication,f"T{t.angle}",method) for t in x.itertuples()])
        g=x.groupby("angle")[col]
        replace(means,col,g.mean())
        replace(means,col+"_mcse",g.sem())
    publish(folder+"test_mse_by_split.csv",x)
    publish(folder+"five_method_means.csv",means)
    if "frames" in fresh:
        publish(gal+"latitude/results/bands_by_split.csv",read(run/"fit-frames/bands_by_split.csv"))
        folder=gal+"random_frames/results/"
        x=read(ROOT/folder/"tuned_paired_by_split.csv")
        for field,m,grid in [("wavelet_mse","rrb","tuned"),("tuned_frechet_mse","frechet_boost","tuned"),
                             ("fixed3_frechet_mse","frechet_boost","3")]:
            replace(x,field,[score(t.case_id,t.split,t.frame,m,grid) for t in x.itertuples()])
        replace(x,"tuned_minus_wavelet",x.tuned_frechet_mse-x.wavelet_mse)
        replace(x,"fixed3_minus_tuned",x.fixed3_frechet_mse-x.tuned_frechet_mse)
        replace(x,"fixed3_minus_wavelet",x.fixed3_frechet_mse-x.wavelet_mse)
        publish(folder+"tuned_paired_by_split.csv",x)
        x=read(ROOT/folder/"fixed3_split_level.csv")
        for field,m in [("plain","frechet_boost"),("rr","rr_frechet_boost")]:
            def single(t,f):return score(t.case_id,t.replication,f,m,"3")
            replace(x,field+"_mse",[np.mean([single(t,k) for k in ("F1","F2","F3")])
                    if t.frame=="Three-frame mean" else single(t,t.frame) for t in x.itertuples()])
            replace(x,field+"_minus_native",x[field+"_mse"]-[single(t,"native") for t in x.itertuples()])
        replace(x,"rr_minus_plain",x.rr_mse-x.plain_mse)
        replace(x,"change_in_rr_minus_plain",x.rr_minus_native-x.plain_minus_native)
        publish(folder+"fixed3_split_level.csv",x)
    print("Regenerated checked numerical inputs for the manuscript tables and figures.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    build(a.run,a.output)
