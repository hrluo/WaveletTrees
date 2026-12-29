"""Refit the two Fréchet boosting paths for the fixed-three sensitivity study."""
import argparse
import csv
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmark'))
import run_benchmarks as engine

METHODS = ('frechet_boost','rr_frechet_boost')
NAMES = ('plain','rotated')


def refit(a, fixed):
    opts = argparse.Namespace(cases=a.cases,replicate=a.replicate,methods=','.join(METHODS),
                              output=a.output / ('fixed' if fixed else 'tuned'),no_maps=True,smoke=False)
    root = engine.prepare(opts, fixed_three=fixed)
    cfg = engine.read(root/'config.json')
    assert cfg['frechet_mtry'] == ([3] if fixed else [1,2,3])
    assert cfg['tree']['estimators'] == list(range(1,5001))
    assert cfg['tree']['learning_rates'] == [.01,.02,.05,.1]
    engine.run(root,a.workers,summarize=False)
    fits = {}
    for task in engine.read(root/'tasks.json'):
        assert engine.completed(root,task)
        folder = root/'results'/f"task-{task['task_id']:06d}"
        row = engine.read(folder/'metrics.json')
        par = engine.read(folder/'selection_frozen.json')
        if par['nodesize'] != 1 or par['mtry'] not in cfg['frechet_mtry'] or row['failures']:
            raise ValueError(row['key'])
        with (folder/'validation_pooled.csv').open() as f:
            candidates = list(csv.DictReader(f))
        assert len(candidates) == 20000 * len(cfg['frechet_mtry'])
        lowest = min(float(r['validation_mse']) for r in candidates)
        assert math.isclose(lowest,par['validation_mse'],rel_tol=1e-11,abs_tol=1e-13)
        key = row['case_id'],int(row['replication'])
        label = NAMES[METHODS.index(row['method'])]
        result = fits.setdefault(key,{})
        assert label not in result
        result[label] = row['test_mse']
    return fits


def save(path, rows):
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',default='all',help='Comma-separated settings or all')
    p.add_argument('--replicate',default='all',help='Comma-separated indices 0–19 or all')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--refit-tuned',action='store_true',help='Also recompute the tuned controls')
    a = p.parse_args()
    if a.workers<1: p.error('workers must be positive')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    fixed = refit(a,True)
    tuned = refit(a,False) if a.refit_tuned else None
    # Read reference scores only after every requested fit has finished.
    with (ROOT/'studies/benchmark/frechet/results/fixed3_paired_by_split.csv').open() as f:
        old = {(r['case_id'],int(r['replication'])):r for r in csv.DictReader(f)}
    if a.cases==a.replicate=='all': assert fixed.keys()==old.keys() and len(old)==860
    pairs, checks = [], []
    for key, v in sorted(fixed.items()):
        row = dict(case_id=key[0],replication=key[1],control='refitted' if tuned else 'saved')
        for method in NAMES:
            row[method+'_fixed3'] = v[method]
            row[method+'_tuned'] = tuned[key][method] if tuned else float(old[key][method+'_tuned'])
            row[method+'_fixed3_minus_tuned'] = v[method]-row[method+'_tuned']
        row['rotation_fixed3'] = v['rotated']-v['plain']
        pairs.append(row)
        for label in [k for k in row if k not in ('case_id','replication','control')]:
            published = float(old[key][label])
            checks.append(dict(case_id=key[0],replication=key[1],field=label,value=row[label],
                               reference=published,delta=row[label]-published,
                               agrees=math.isclose(row[label],published,rel_tol=2e-9,abs_tol=2e-10)))
    summaries = []
    for setting in sorted({k[0] for k in fixed}):
        for col in ('rotation_fixed3','plain_fixed3_minus_tuned','rotated_fixed3_minus_tuned'):
            v = [r[col] for r in pairs if r['case_id']==setting]
            summaries.append(dict(case_id=setting,contrast=col,n=len(v),mean=statistics.mean(v),
                      mcse=statistics.stdev(v)/math.sqrt(len(v)) if len(v)>1 else None))
    save(a.output/'paired_by_split.csv',pairs)
    save(a.output/'contrasts.csv',summaries)
    save(a.output/'comparisons.csv',checks)
    if not all(r['agrees'] for r in checks): raise ValueError('Inspect comparisons.csv')
    print(f"Verified {len(pairs)} matched pairs. Maximum error {max(abs(r['delta']) for r in checks):.6g}")


if __name__=='__main__':
    main()
