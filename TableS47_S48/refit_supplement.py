"""Run published KRR groups or matched splitting-rule fits in a fresh workspace."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

from split_fit import stage_fit

ROOT=Path(__file__).resolve().parents[1]
def study(relative):
    return ROOT / "studies" / relative

def fit_inputs(base, directory):
    return base / "study_inputs" / directory.relative_to(ROOT / "studies")

def require(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Restore the corresponding data asset first.")
    return path.resolve()

def stage_krr(study_dir, out):
    # Preserve the solver's relative imports and the location of the plan.
    dest=out/study_dir.name
    dest.mkdir()
    shutil.copytree(study_dir/"code",dest/"code")
    shutil.copyfile(study_dir/"design/plan.json",dest/"plan.json")
    (dest/"results").mkdir()
    return dest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=["krr","split-rules"])
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--data-root",type=Path,default=ROOT,help="Checkout or restored data root")
    parser.add_argument("--groups",type=int,nargs="+",help="KRR groups 0–279. Omit for all.")
    parser.add_argument("--workers",type=int,default=1,help="Concurrent KRR groups")
    parser.add_argument("--size",type=int,choices=[288,990,3870,15300],default=990)
    parser.add_argument("--replicate",type=int,choices=range(20),default=0)
    parser.add_argument("--rule",choices=["adapt","balance","balance4"],default="adapt")
    parser.add_argument("--leaves",type=int,choices=[2,4,8,16,32,64,128,256],default=16)
    args=parser.parse_args()
    base=args.data_root.resolve()
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    out=args.output.resolve()
    if args.study=="krr":
        if args.workers<1 or (args.groups and any(not 0<=i<280 for i in args.groups)):parser.error("Invalid KRR groups or workers")
        s=study("benchmark/krr");table=require(fit_inputs(base, s) / "design/intrinsic_table.npy")
        inputs=require(base/"benchmark/data/inputs")
        out.mkdir(parents=True,exist_ok=False)
        dest=stage_krr(s,out)
        package=out/"frozen_inputs"; (package/"data").mkdir(parents=True)
        (package/"data/inputs").symlink_to(inputs,target_is_directory=True)
        shutil.copyfile(ROOT/"benchmark/data/index.json",package/"data/index.json")
        (dest/"attempts").mkdir();(dest/"audit").mkdir()
        shutil.copyfile(table,dest/"audit/intrinsic_table.npy")
        cmd=[sys.executable,str(dest/"code/run.py"),"--workers",str(args.workers)]
        if args.groups:cmd+=["--groups",*map(str,args.groups)]
        subprocess.run(cmd,cwd=dest,env=env,check=True)
    else:
        if args.rule=="balance4" and args.leaves not in [4,16,64,256]:parser.error("balance4 uses the four powers of four")
        jobs={"A":("low_noise_a","low_a"),"BC":("low_noise_bc","low_bc")}
        inputs=base/"study_inputs/splitting_rules/main_protocol"
        src={key:require(inputs/tag/"data") for key,(_,tag) in jobs.items()}
        out.mkdir(parents=True,exist_ok=False)
        destinations={}
        for key,(name,_) in jobs.items():
            dest=stage_fit(name,out/name)
            (dest/"data").symlink_to(src[key],target_is_directory=True)
            destinations[key]=str(dest)
            depth=(args.leaves.bit_length()-1)//(2 if args.rule=="balance4" else 1)
            job=(args.replicate,args.size,args.rule,depth)
            subprocess.run([sys.executable,"-c","import run; run.initialize(); run.run_task("+repr(job)+")"],cwd=dest/"src",check=True,env=env)
        if args.leaves not in [4,16,64,256]:
            print(f"Completed the published low-noise binary-only capacity in {out}.");return
        high=stage_fit("higher_noise",out/"higher_noise")
        plan=json.loads((high/"plan.json").read_text());plan["sources"]=destinations
        (high/"plan.json").write_text(json.dumps(plan))
        job=(args.size,args.replicate,args.rule,args.leaves)
        subprocess.run([sys.executable,"-c","import fit; fit.task("+repr(job)+")"],cwd=high/"src",check=True,env=env)
    print(f"Wrote the new fits to {out}")

if __name__=="__main__":main()

