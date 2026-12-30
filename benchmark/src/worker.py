"""One complete inner-selection / outer-refit evaluation; no saved results used."""
from common import *
import argparse, subprocess, tempfile, time

def verify(task):
    for rel, h in json.loads((ROOT/'execution_manifest.json').read_text()).items():
        if rel.startswith('data/') and not rel.startswith('data/'+task['key']+'/'): continue
        # Only split zero consumes display data. The driver checks the whole map set.
        if rel.startswith("output/maps/") and (
                task["replication"] != 0 or not rel.startswith("output/maps/" + task["case_id"] + "/")):
            continue
        if digest(ROOT/rel) != h: raise ValueError('Run input/code changed: '+rel)

def worker(tid):
    import numpy as np
    import pandas as pd
    task = json.loads((ROOT/'tasks.json').read_text())[tid]
    verify(task)
    assert task['task_id'] == tid
    target = ROOT/'results'/f'task-{tid:06d}'
    if target.exists(): raise FileExistsError('Refusing to replace '+str(target))
    start = time.monotonic()
    d,tr,te,folds = load(task); X,y = d['X'],d['y']
    maproot = ROOT/'output/maps'/task['case_id']
    display = None
    if task['replication']==0 and CFG['make_maps']:
        meta = json.loads((maproot/'metadata.json').read_text())
        if meta['mode'] in ['exact_grid','exact_healpix','exact_locations']:
            display = np.load(maproot/'reference.npz')['X']
    if task['method'] in FRECHET:
        env = dict(os.environ, FRECHET_RUN_ROOT=str(ROOT))
        subprocess.run(['Rscript',str(ROOT/'code/run_task.R'),str(tid)],env=env,check=True)
        if display is not None:
            subprocess.run(['Rscript',str(ROOT/'code/predict_display.R'),str(tid)],env=env,check=True)
            np.savez_compressed(target/'display_predictions.npz', prediction=np.loadtxt(maproot/(task['method']+'.csv')))
    else:
        out = Path(tempfile.mkdtemp(prefix=f'task-{tid:06d}-',dir=ROOT/'attempts'))
        def freeze(best): savejson(out/'selection_frozen.json', dict(**best,frozen_before_final_test_scoring=True))
        def progress(count,total,best):
            savejson(ROOT/'progress'/f'task-{tid:06d}.json', dict(**task,completed_configs=count,total_configs=total,elapsed_seconds=time.monotonic()-start))
        if task['method'] == 'spherical_krr':
            from krr_search import search as fun
            m = None
        else:
            from models import load_models
            from fast_tree import install
            from spatial_adapter import accelerate
            from union_models import tree_search, spatial_search
            m = accelerate(install(load_models()))
            fun = tree_search if task['method'] in TREES else spatial_search
        pp,tp,best,search,curve,mp = fun(m,task,X,y,folds,tr,te,display,freeze,progress)
        pd.DataFrame(dict(local_index=te,truth=y[te],prediction=pp)).to_csv(out/'predictions.csv',index=False)
        pd.DataFrame(dict(local_index=tr,truth=y[tr],prediction=tp)).to_csv(out/'train_predictions.csv',index=False)
        if isinstance(search,dict): np.savez_compressed(out/'validation_scores.npz',**search)
        else: search.to_csv(out/'validation_search.csv',index=False)
        if curve is not None: curve.to_csv(out/'test_curve.csv',index=False)
        if mp is not None: np.savez_compressed(out/'display_predictions.npz',prediction=mp)
        row = dict(**{k:task[k] for k in ['task_id','method','key','case_id','replication','n_train','n_test','seed','inner_folds']},train_mse=float(np.mean((tp-y[tr])**2)),test_mse=float(np.mean((pp-y[te])**2)),validation_mse=best['valid_mse'],selected_params=best,seconds=time.monotonic()-start)
        savejson(out/'metrics.json',row); out.rename(target)
    # Independently verify written predictions, assigned test rows and final size.
    met = json.loads((target/'metrics.json').read_text()); pred = pd.read_csv(target/'predictions.csv')
    np.testing.assert_array_equal(pred.local_index,te)
    np.testing.assert_allclose(pred.truth,y[te],rtol=1e-12,atol=1e-12)
    assert np.isfinite(pred.prediction).all()
    np.testing.assert_allclose(np.mean((pred.prediction-pred.truth)**2),met['test_mse'],rtol=1e-11,atol=1e-12)
    assert met['selected_params']['final_fit_n']==len(tr)
    savejson(target/'complete.json',dict(task_id=tid,execution_manifest_sha256=digest(ROOT/'execution_manifest.json'),files_sha256={f.name:digest(f) for f in target.iterdir() if f.is_file()}))
    print('Completed',task['case_id'],task['replication'],task['method'],'MSE',met['test_mse'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task_id',type=int);worker(p.parse_args().task_id)
