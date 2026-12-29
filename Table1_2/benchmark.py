#!/usr/bin/env python3
"""Run the 43-setting, 14-method benchmark on matched inputs."""
from pathlib import Path
import argparse, concurrent.futures, datetime, hashlib, json, os, shutil, subprocess, sys
PACKAGE=Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj): Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def package_digest():
    """Read the computational manifest digest saved when this workspace was prepared."""
    if PACKAGE.name == 'frame_inputs':
        # The frame runner stages a copy of this driver outside the workspace.
        digest = read(PACKAGE.parent / 'frame.json')['package_manifest_sha256']
    else:
        marker = PACKAGE.parent / 'READY'
        if not marker.is_file():
            raise ValueError('Missing workspace marker. Prepare a workspace with shared/paper.py prepare.')
        digest = marker.read_text().strip()
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Expected a SHA-256 digest from a prepared workspace.')
    return digest


def report_inputs():
    """Resolve the files read outside the run directory, independent of its location."""
    files = {name: PACKAGE / name for name in (
        "run_benchmarks.py", "summarize.py", "spherical_plots.py",
        "data/variances.json", "reference/replication_mse.csv",
    )}
    if PACKAGE.name == "frame_inputs":
        files["frame.json"] = PACKAGE.parent / "frame.json"
        files["reference/frame_designs.csv"] = PACKAGE / "reference/frame_designs.csv"
    return files


def verify_inputs(root, *, reports_only=False):
    """Check the frozen inputs before dispatch and again before regenerating plots."""
    manifest = root / "execution_manifest.json"
    if read(root / "RUN.json").get("execution_manifest_sha256") != sha(manifest):
        raise ValueError("execution_manifest.json changed or missing its checksum in RUN.json")
    files = read(manifest)
    if "report_inputs.json" not in files:
        raise ValueError("Missing report input checksums in the execution manifest")
    for rel, expected in files.items():
        if reports_only and rel != "report_inputs.json" and not rel.startswith("output/maps/"):
            continue
        path = root / rel
        if not path.is_file() or sha(path) != expected:
            raise ValueError("Run code/input changed or missing: " + rel)
    saved = read(root / "report_inputs.json")
    current = report_inputs()
    if saved.keys() != current.keys():
        raise ValueError("The report input list differs from the prepared run")
    for rel, path in current.items():
        if not path.is_file() or sha(path) != saved[rel]:
            raise ValueError("Report input changed or missing: " + rel)


def environment(root):
    e=os.environ.copy()
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: e[k]='1'
    e.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',FONTCONFIG_FILE=str(root/'tmp/fonts.conf'),MPLCONFIGDIR=str(root/'tmp/matplotlib'),NUMBA_CACHE_DIR=str(root/'tmp/numba'))
    return e

def prepare(args, *, fixed_three=False):
    import numpy as np
    from xml.sax.saxutils import escape
    package_hash = package_digest()
    cfg=read(PACKAGE/'config/benchmark.json'); index=read(PACKAGE/'data/index.json')
    cases=[c['case_id'] for c in cfg['cases']] if args.cases=='all' else args.cases.split(',')
    available={row['case_id'] for row in index}
    if args.cases=='all':cases=[cid for cid in cases if cid in available]
    if not set(cases)<=available:raise ValueError('Requested data unavailable in this prepared workspace')
    methods=cfg['methods'] if args.methods=='all' else args.methods.split(',')
    reps=list(range(20)) if args.replicate=='all' else [int(x) for x in args.replicate.split(',')]
    if len(set(reps))!=len(reps) or not set(reps)<=set(range(20)): raise ValueError('Replicate IDs must be distinct integers 0..19 or all')
    if not cases or len(set(cases))!=len(cases) or not set(cases)<={c['case_id'] for c in cfg['cases']}: raise ValueError('Unknown or duplicate case; use --list')
    if not methods or len(set(methods))!=len(methods) or not set(methods)<=set(cfg['methods']): raise ValueError('Unknown or duplicate method; use --list')
    if not (PACKAGE/'src/intrinsic_table.npy').is_file():
        raise FileNotFoundError('Use shared/paper.py prepare before fitting the benchmark.')
    root=Path(args.output).expanduser().resolve(); root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(PACKAGE/'src',root,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for p in ['data','results','attempts','progress','logs','tmp/matplotlib','tmp/numba','benchmark','runtime','output/maps']: (root/p).mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(root/'tmp/matplotlib')
    import matplotlib
    (root/'tmp/fonts.conf').write_text('<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd"><fontconfig><dir>'+escape(str(Path(matplotlib.get_data_path())/'fonts/ttf'))+'</dir><cachedir>'+escape(str(root/'tmp/font-cache'))+'</cachedir></fontconfig>')
    # R reference source is provided for verification, but not called by production fits.
    shutil.copytree(PACKAGE/'vendor',root/'vendor')
    cfg['cases']=[c for c in cfg['cases'] if c['case_id'] in cases];cfg['make_maps']=not args.no_maps
    if fixed_three:
        if set(methods) != {'frechet_boost','rr_frechet_boost'} or args.smoke:
            raise ValueError('Fixed-three runs require both full boosting paths')
        cfg['frechet_mtry']=[3]
    cfg['smoke_test']=args.smoke
    if args.smoke:
        cfg['tree'].update(templates=cfg['tree']['templates'][:1],estimators=[1,2,3],forest_estimators=[1,2,3],learning_rates=[.01],bootstrap=[.5],thresholds=[0.])
        cfg['display_stages']=[1,2,3]
        cfg['spatial']={k:(v[:1] if isinstance(v,list) else v) for k,v in cfg['spatial'].items()}
    write(root/'config.json',cfg)
    tasks=[];records=[]
    for row in index:
        if row['case_id'] not in cases or row['replication'] not in reps: continue
        src=PACKAGE/'data/inputs'/row['key']; dst=root/'data'/row['key'];dst.mkdir()
        for name,checksum in [('input.npz','input_sha256'),('folds.json','folds_sha256')]:
            if sha(src/name)!=row[checksum]: raise ValueError('Input checksum failed: '+str(src/name))
            shutil.copyfile(src/name,dst/name)
        meta=read(src/'metadata.json')
        if args.smoke: meta.update(stages=[1,2,3],forest_stages=[1,2,3],learning_rates=[.01])
        write(dst/'metadata.json',meta)
        with np.load(dst/'input.npz',allow_pickle=False) as d:
            X,y,tr,te=d['X'],d['y'],d['train'],d['test']
            assert X.shape==(row['n_train']+row['n_test'],3)
            np.testing.assert_array_equal(tr,np.arange(row['n_train']));np.testing.assert_array_equal(te,np.arange(row['n_train'],len(y)))
            assert np.isfinite(X).all() and np.isfinite(y).all()
            X.astype('<f8').ravel(order='F').tofile(dst/'X.bin');y.astype('<f8').tofile(dst/'y.bin')
        for method in cfg['methods']:
            if method in methods: tasks.append(dict(meta,method=method,task_id=len(tasks)))
        records.append(row)
    for c in cfg['cases']:
        src=PACKAGE/'data/maps'/c['case_id']; dst=root/'output/maps'/c['case_id']
        if cfg['make_maps'] and 0 in reps:
            shutil.copytree(src,dst)
            with np.load(dst/'reference.npz') as data: data['X'].astype('<f8').ravel(order='F').tofile(dst/'X.bin')
    write(root/'tasks.json',tasks)
    code=[p for p in root.rglob('*') if p.is_file() and p.suffix in ['.py','.R','.cpp']]
    inputs=[p for p in (root/'data').rglob('*') if p.is_file()]
    # Hash immutable display inputs only. Prediction CSVs in these directories
    # are generated by workers and are not part of the input set.
    maps = [folder / name for folder in sorted((root / "output/maps").iterdir())
            if folder.is_dir() for name in ("metadata.json", "reference.npz", "X.bin")]
    write(root / "report_inputs.json", {key: sha(p) for key, p in report_inputs().items()})
    files = code + inputs + maps + [root / "intrinsic_table.npy", root / "tasks.json",
                                    root / "config.json", root / "report_inputs.json"]
    manifest = root / "execution_manifest.json"
    write(manifest, {str(p.relative_to(root)): sha(p) for p in files})
    write(root / "RUN.json", dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          cases=cases, methods=methods, replications=reps, n_tasks=len(tasks), smoke_test=args.smoke,
          package_manifest_sha256=package_hash, execution_manifest_sha256=sha(manifest)))
    grid = "reduced-grid" if args.smoke else "full-grid"
    print(f"Prepared {len(tasks)} {grid} method evaluations in {root}", flush=True)
    if args.smoke:
        print("SMOKE TEST ONLY. Paper tolerance checks are disabled.", flush=True)
    return root

def completed(root,t):
    p=root/'results'/f'task-{t["task_id"]:06d}';c=p/'complete.json'
    if not c.exists(): return False
    data=read(c)
    if data['execution_manifest_sha256']!=sha(root/'execution_manifest.json'): raise ValueError('Run configuration changed')
    for name,h in data['files_sha256'].items():
        if sha(p/name)!=h: raise ValueError('Completed result changed: '+str(p/name))
    return True

def run(root,workers, *, summarize=True):
    import fcntl
    if read(root/'RUN.json').get('package_manifest_sha256') != package_digest():
        raise ValueError('Package checksum mismatch. Resume with the workspace used to prepare this run.')
    lock=(root/'runner.lock').open('a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError('Another runner owns this output folder')
    verify_inputs(root)
    tasks=read(root/'tasks.json');pending=[t for t in tasks if not completed(root,t)]
    # Partial directories are preserved. A user must explicitly choose a new output
    # directory if a worker failed after publishing incomplete files.
    for t in pending:
        if (root/'results'/f'task-{t["task_id"]:06d}').exists(): raise RuntimeError('Incomplete result exists; inspect it and use a fresh output directory')
    e=environment(root)
    def one(t):
        tid=t['task_id'];stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        log=root/'logs'/f'task-{tid:06d}-{stamp}.log'
        with log.open('x') as out:
            code=subprocess.call([sys.executable,'-B',str(root/'worker.py'),str(tid)],cwd=root,env=e,stdout=out,stderr=subprocess.STDOUT)
        return t,code,log
    done=len(tasks)-len(pending);failed=[]
    print(f'Running {len(pending)} pending tasks with {workers} workers',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,t) for t in sorted(pending,key=lambda t:(t['replication'],t['task_id']))]
        for f in concurrent.futures.as_completed(futures):
            t,code,log=f.result()
            if code: failed.append({'task_id':t['task_id'],'log':str(log.relative_to(root))})
            else: done+=1
            write(root/'status.json',dict(total=len(tasks),completed=done,failures=failed))
            print(f'{done}/{len(tasks)} complete: {t["case_id"]} rep{t["replication"]} {t["method"]}; exit {code}',flush=True)
    if failed: raise RuntimeError(f'{len(failed)} tasks failed; see status.json and logs')
    if summarize:
        verify_inputs(root, reports_only=True)
        subprocess.run([sys.executable,'-B',str(PACKAGE/'summarize.py'),str(root)],env=e,check=True)
    write(root/'RUN_COMPLETE.json',dict(tasks=len(tasks),smoke_test=read(root/'RUN.json')['smoke_test']))
    lock.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true');p.add_argument('--replicate',default='0',help='Zero-based IDs 0..19, comma separated, or all')
    p.add_argument('--cases',default='all');p.add_argument('--methods',default='all');p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',help='A new directory, or the existing run directory with --resume')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--resume',action='store_true',help='Continue exactly the already prepared run; filters are ignored')
    p.add_argument('--no-maps',action='store_true',help='Skip display-grid predictions, leaving benchmark scores unchanged')
    p.add_argument('--smoke',action='store_true',help='Explicit reduced-grid integration check, never a paper replication')
    a=p.parse_args()
    if a.list:
        cfg=read(PACKAGE/'config/benchmark.json');print('Settings:\n'+'\n'.join(c['case_id'] for c in cfg['cases']));print('\nMethods:\n'+'\n'.join(cfg['methods']));return
    if not a.output:p.error('--output is required')
    if a.workers<1:p.error('--workers must be positive')
    root=Path(a.output).expanduser().resolve() if a.resume else prepare(a)
    if not a.prepare_only: run(root,a.workers)
if __name__=='__main__':main()
