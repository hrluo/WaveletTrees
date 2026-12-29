"""Run-local configuration and immutable matched input loading."""
from pathlib import Path
import os, sys, json, hashlib
ROOT = Path(__file__).resolve().parent
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp/matplotlib')
os.environ['XDG_CACHE_HOME'] = str(ROOT/'tmp/cache')
os.environ['NUMBA_CACHE_DIR'] = str(ROOT/'tmp/numba')
os.environ['MPLBACKEND'] = 'Agg'
CFG = json.loads((ROOT/'config.json').read_text())
METHODS = CFG['methods']; TREES = METHODS[:4]; FRECHET = {m for m in METHODS if 'frechet' in m}
def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()
def savejson(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n'); tmp.replace(p)
def load(task):
    import numpy as np
    p = ROOT/'data'/task['key']
    d = np.load(p/'input.npz', allow_pickle=False)
    folds = [(np.array(x['train'],int),np.array(x['valid'],int)) for x in json.loads((p/'folds.json').read_text())]
    return d, d['train'], d['test'], folds
