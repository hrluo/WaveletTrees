"""Refit the ten aligned-grid estimators or the two noise-redraw trees for one simulation design."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:os.environ[key]="1"
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["aligned","noise"])
    p.add_argument("--case",default="A1_noise0.1");p.add_argument("--replicate",type=int,choices=range(20),default=0)
    p.add_argument("--data-root",type=Path,default=ROOT);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();base=a.data_root.resolve();sig=a.case.split("_")[0];r=a.replicate;key=f"{a.case}_rep{r:02d}"
    if sig not in [f"{s}{i}" for s in "ABC" for i in range(1,4)]:p.error("Choose a published simulation setting")
    src=base/"benchmark/data/inputs"/key
    group="C" if sig[0]=="C" else "AB"
    grid=np.fromfile(base/"analysis_inputs/rotated_grid"/f"{group}_{r:02d}.bin","<f8").reshape(12288,3,order="F")
    with np.load(src/"input.npz") as d:
        tr=d["train"];x=d["X"][tr];y=d["y"][tr]
    fold=json.loads((src/"folds.json").read_text())[0];fi,va=np.array(fold["train"]),np.array(fold["valid"])
    seed=json.loads((src/"metadata.json").read_text())["seed"]
    draws=np.fromfile(base/"analysis_inputs/noise"/f"{key}.bin","<f8").reshape(20,1000) if a.mode=="noise" else y[None,:]
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    engine=out/"engine";shutil.copytree(ROOT/"benchmark/src",engine,ignore=shutil.ignore_patterns("intrinsic_table.npy","tmp","__pycache__"));shutil.copyfile(ROOT/"benchmark/config/benchmark.json",engine/"config.json")
    (engine/"tmp/matplotlib").mkdir(parents=True);os.environ["NUMBA_CACHE_DIR"]=str(engine/"tmp/numba")
    sys.path.insert(0,str(engine))
    from common import CFG
    from models import tree_params,load_models
    from fast_tree import install
    from union_models import stream_path
    model=install(load_models())
    npreds={}
    thresholds=CFG["tree"]["thresholds"];templates=CFG["tree"]["templates"]
    selections=[]
    for yy in draws:
        sigma=model.estimate_rrb_noise_sigma(x[fi],yy[fi],random_state=seed)
        scores=[]
        for tmpl in templates:
            fit=model.SpherePartitionerUH(**tree_params(tmpl,sigma)).fit(x[fi],yy[fi])
            scores.append([np.mean((fit.predict_w(x[va],node_threshold_scalar=t)-yy[va])**2) for t in thresholds])
        i,h=np.unravel_index(np.argmin(scores),np.shape(scores))
        sigma=model.estimate_rrb_noise_sigma(x,yy,random_state=seed)
        fit=model.SpherePartitionerUH(**tree_params(templates[i],sigma)).fit(x,yy)
        npreds.setdefault("wavelet_single",[]).append(fit.predict_w(grid,node_threshold_scalar=thresholds[h]))
        selections.append(dict(template=int(i),threshold=thresholds[h],final_sigma=float(sigma)))
    opts={"frechet_single":{}}
    if a.mode=="aligned":
        with (Path(os.environ.get("WAVELET_FRESH_BENCHMARK",ROOT/"benchmark/reference"))/"selected_parameters.csv").open() as f:
            selected=[j for j in csv.DictReader(f) if j["case_id"]==a.case and int(j["replication"])==r]
        for j in selected:
            method=j["method"];params=json.loads(j["parameters"]);n=j["n_estimators"]
            if not n:continue
            if "frechet" in method:
                opts[method]=dict(count=int(float(n)),rate=float(j["learning_rate"] or 1),mtry=int(float(j["mtry"])))
            elif method in ["boost","rrb","spca","rre"]:
                npreds[method]=[stream_path(model,method,x,y,grid,[int(float(n))],tree_params(params["template"],params["final_noise_sigma"]),params["extra"],[params["threshold"]],seed)[0,0]]
    # All simulation responses use their saved, independently standardized units.
    shutil.copytree(ROOT/"benchmark/src/code",out/"code")
    shutil.copyfile(ROOT/"tools/design_frechet.R",out/"refit.R")
    x.astype("<f8").ravel(order="F").tofile(out/"X.bin");grid.astype("<f8").ravel(order="F").tofile(out/"grid.bin")
    draws.astype("<f8").tofile(out/"responses.bin")
    (out/"design.json").write_text(json.dumps(dict(key=key,seed=seed,draws=len(draws),methods=opts)))
    subprocess.run(["Rscript","refit.R"],cwd=out,check=True)
    for method in opts:
        npreds[method]=[np.fromfile(out/f"{method}_{i:02d}.bin","<f8") for i in range(len(draws))]
    result={m:np.stack(values) for m,values in npreds.items()}
    np.savez_compressed(out/"aligned_predictions.npz",**result)
    (out/"wavelet_selections.json").write_text(json.dumps(selections,indent=2))
    if a.mode=="noise":
        val={m:float(v.var(axis=0,ddof=1).mean()) for m,v in result.items()}
        (out/"conditional_variance.json").write_text(json.dumps(val,indent=2))
    else:
        reference=base/"analysis_inputs/aligned"/(a.case+".npz")
        if reference.exists():
            with np.load(reference) as recorded:
                assert set(recorded.files)==set(result)
                for m,v in result.items():np.testing.assert_allclose(v[0],recorded[m][r],rtol=1e-10,atol=1e-10)
    print(f"Completed {len(result)} methods and {len(draws)} response draw(s) for {key}.")
if __name__=="__main__":main()

