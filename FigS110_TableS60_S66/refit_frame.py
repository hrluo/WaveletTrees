"""Refit selected ensembles in a rotated Galactic frame on the frozen outer/inner splits."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def matrix(frame):
    if frame in ["F1","F2","F3"]:
        spec=ROOT / "studies/galactic_frames/random_frames/design/frames.json"
        return np.array(read(spec)["frames"][frame]["Q"])
    if frame=="native":return np.eye(3)
    if frame=="L45":frame="L45_T0"
    match=re.fullmatch(r"(L45_)?T(\d+)",frame)
    if match is None:raise ValueError("Use native, F1–F3, L45, T30, or L45_T30 (degrees can vary).")
    angle=float(match[2]);lon=45 if match[1] else 0
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    a,b=np.cos(np.deg2rad(lon)),np.sin(np.deg2rad(lon))
    return np.array([[1,0,0],[0,c,-s],[0,s,c]])@np.array([[a,-b,0],[b,a,0],[0,0,1]])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frame",required=True);p.add_argument("--cases",default="all")
    p.add_argument("--replicate",default="0");p.add_argument("--methods",required=True)
    p.add_argument("--mtry",choices=["tuned","3"],default="tuned")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--data-root",type=Path,default=ROOT)
    a=p.parse_args(); q=matrix(a.frame)
    base=ROOT/"benchmark";cfg=read(base/"config/benchmark.json")
    if not (base/"src/intrinsic_table.npy").is_file():
        p.error("Use shared/paper.py prepare before refitting.")
    cases={v["case_id"] for v in cfg["cases"] if v["case_id"].split("_")[0] in ["hi4pi","iris","planck","haslam"]}
    chosen=cases if a.cases=="all" else set(a.cases.split(","))
    reps=set(range(20)) if a.replicate=="all" else set(map(int,a.replicate.split(",")))
    if not chosen or not chosen<=cases or not reps or not reps<=set(range(20)):p.error("Unknown Galactic case or split")
    methods=a.methods.split(",")
    if not set(methods)<=set(cfg["methods"][:4]+[m for m in cfg["methods"] if "frechet" in m]):p.error("Unknown tree ensemble")
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    run=out/"frame_inputs";run.mkdir()
    for name in ["src","vendor","reference"]:
        shutil.copytree(base/name,run/name)
    # Keep the matched reference with the frame inputs for resumed summaries.
    shutil.copyfile(ROOT/"summaries/synthesis/frame_designs.csv", run/"reference/frame_designs.csv")
    for name in ("run_benchmarks.py", "summarize.py", "spherical_plots.py"):
        shutil.copyfile(base / name, run / name)
    (run/"config").mkdir();(run/"data/inputs").mkdir(parents=True)
    cfg["frechet_mtry"]=[3] if a.mtry=="3" else [1,2,3];write(run/"config/benchmark.json",cfg)
    shutil.copyfile(base/"data/variances.json",run/"data/variances.json")
    rows=[]
    for row in read(base/"data/index.json"):
        if row["case_id"] not in chosen or row["replication"] not in reps:continue
        src=a.data_root/"benchmark/data/inputs"/row["key"]
        for name,field in [("input.npz","input_sha256"),("folds.json","folds_sha256")]:
            if digest(src/name)!=row[field]:raise ValueError(f"Changed input {src/name}")
        target=run/"data/inputs"/row["key"];target.mkdir()
        for name in ["metadata.json","folds.json"]:shutil.copyfile(src/name,target/name)
        with np.load(src/"input.npz") as d:
            vals=dict(d)
        x=vals["X"];vals["X"]=x if a.frame=="native" else x@q.T
        np.testing.assert_allclose(vals["X"]@q,x,atol=2e-14,rtol=0)
        np.savez_compressed(target/"input.npz",**vals)
        rows.append(dict(row,input_sha256=digest(target/"input.npz")))
    write(run/"data/index.json",rows)
    write(out/"frame.json",dict(frame=a.frame,matrix=q.tolist(),mtry=cfg["frechet_mtry"],retuned=True,
                                package_manifest_sha256=(ROOT/"READY").read_text().strip()))
    subprocess.run([sys.executable,str(run/"run_benchmarks.py"),"--cases",",".join(sorted(chosen)),"--replicate",a.replicate,"--methods",a.methods,"--workers",str(a.workers),"--no-maps","--output",str(out/"fit")],check=True)
if __name__=="__main__":main()

