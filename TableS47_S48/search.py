from kernels import ROOT, PACKAGE, KERNELS, WIDTHS, RIDGES, geometry, gram
import argparse, csv, hashlib, json, os, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from scipy.linalg.lapack import dpotrf,dpotrs

PLAN=json.loads((ROOT/'plan.json').read_text())
INDEX={row['key']:row for row in json.loads((PACKAGE/'data/index.json').read_text())}
TABLE=np.load(ROOT/'audit/intrinsic_table.npy',allow_pickle=False)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
def unit(a):return a/np.linalg.norm(a,axis=1)[:,None]

def solve(k,ridge,target):
    work=np.array(k,order='F',copy=True)
    work.ravel(order='K')[::len(work)+1]+=ridge
    factor,info=dpotrf(work,lower=1,clean=0,overwrite_a=1)
    if info:raise ValueError(f'Cholesky failed: {info}, ridge={ridge}')
    answer,info=dpotrs(factor,target,lower=1)
    if info:raise ValueError(f'Triangular solve failed: {info}')
    return answer

def center(y,enabled):
    scales=np.where(enabled,np.std(y,axis=0),1.)
    scales=np.where(scales>1e-12,scales,1.)
    sy=y/scales
    mu=sy.mean(axis=0)
    return sy-mu,mu,scales

def group_run(gid):
    start=time.monotonic()
    keys=PLAN['groups'][gid]; target=ROOT/'results'/f'group_{gid:03d}'
    if target.exists():
        done=json.loads((target/'complete.json').read_text())
        assert done['keys']==keys
        for name,sha in done['sha256'].items():assert digest(target/name)==sha
        return gid,len(keys),0.
    attempt=Path(tempfile.mkdtemp(prefix=f'g{gid:03d}_',dir=ROOT/'attempts'))
    block=PACKAGE/'data/inputs'
    values=[]
    for j,key in enumerate(keys):
        d=INDEX[key]; p=block/key
        assert digest(p/'input.npz')==d['input_sha256'] and digest(p/'folds.json')==d['folds_sha256']
        with np.load(p/'input.npz',allow_pickle=False) as fin:
            if j==0:
                X=unit(unit(fin['X'])); tr=fin['train']; te=fin['test']
                folds=[(np.asarray(f['train'],int),np.asarray(f['valid'],int)) for f in json.loads((p/'folds.json').read_text())]
            values.append(fin['y'])
    y=np.column_stack(values); enabled=np.array([INDEX[key]['scale_response'] for key in keys])
    q=len(keys);nf=len(folds)
    S=np.empty((4,8,6,nf,q))
    for i,(a,b) in enumerate(folds):
        yy,mu,scales=center(y[a],enabled)
        geo=geometry(X[a],X[a]);gval=geometry(X[b],X[a])
        for k in range(4):
            for h in range(8):
                K=gram(geo,k,h,TABLE); Kv=gram(gval,k,h,TABLE)
                co=np.column_stack([solve(K,r,yy) for r in RIDGES])
                yh=((Kv@co).reshape((len(b),len(RIDGES),q))+mu)*scales
                S[k,h,:,i,:]=np.mean((yh-y[b,None,:])**2,axis=0)
        del geo,gval,K,Kv
    assert np.isfinite(S).all()
    weights=np.array([len(b) for _,b in folds])
    means=np.average(S,axis=3,weights=weights) # kernel,width,ridge,response
    sel=np.empty((5,q,3),dtype=int)
    for j in range(q):
        for k in range(4):
            h,r=np.unravel_index(np.argmin(means[k,:,:,j]),(8,6));sel[k,j]=k,h,r
        h,r=np.unravel_index(np.argmin(means[0,:,:5,j]),(8,5));sel[4,j]=0,h,r
    joint=np.array([np.argmin([means[tuple(sel[k,j])+(j,)] for k in range(4)]) for j in range(q)])
    np.savez_compressed(attempt/'validation.npz',fold_mse=S,weights=weights)
    dump(attempt/'selection_frozen.json',dict(keys=keys,rows=['Gaussian','chordal32','chordal52','intrinsic32','originalGaussianGrid'],
            candidates=sel.tolist(),joint_family=joint.tolist(),frozen_before_test=True))
    yfit,mu,scales=center(y[tr],enabled)
    train_geo=geometry(X[tr],X[tr])
    preds=np.empty((5,len(te),q))
    # Limit memory for the independent 10,000-point simulation tests.
    active=sorted(set(tuple(s)[:2] for s in sel.reshape(-1,3)))
    for k,h in active:
        K=gram(train_geo,k,h,TABLE)
        co=[];dest=[]
        for r in range(len(RIDGES)):
            where=np.argwhere(np.all(sel==[k,h,r],axis=2))
            if len(where):
                columns=np.unique(where[:,1])
                A=solve(K,RIDGES[r],yfit[:,columns])
                for col,j in enumerate(columns):
                    dest.append((j,where[where[:,1]==j,0]));co.append(A[:,col])
        co=np.column_stack(co);js=[v[0] for v in dest]
        for i in range(0,len(te),512):
            idx=te[i:i+512]
            tmp=gram(geometry(X[idx],X[tr]),k,h,TABLE)
            yh=(tmp@co+mu[js])*scales[js]
            for col,(j,slots) in enumerate(dest):preds[slots,i:i+len(idx),j]=yh[:,col]
        del K
    assert np.isfinite(preds).all()
    np.savez_compressed(attempt/'test_predictions.npz',indices=te,truth=y[te],predictions=preds)
    mse=np.mean((preds-y[te])**2,axis=1)
    dump(attempt/'scores.json',dict(keys=keys,test_mse=mse.tolist(),n_train=len(tr),n_test=len(te)))
    dump(attempt/'complete.json',dict(keys=keys,seconds=time.monotonic()-start,sha256={p.name:digest(p) for p in attempt.iterdir()}))
    attempt.rename(target)
    return gid,q,time.monotonic()-start

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--groups',nargs='*',type=int);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();gids=args.groups if args.groups is not None else list(range(PLAN['n_groups']))
    # Prioritize larger map solves for balanced completion time.
    gids.sort(key=lambda i:-INDEX[PLAN['groups'][i][0]]['n_train'])
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=get_context('spawn')) as pool:
        fs={pool.submit(group_run,i):i for i in gids}
        for f in as_completed(fs):
            g,n,dt=f.result()
            print(json.dumps(dict(group=g,n=n,seconds=dt)),flush=True)
if __name__=='__main__':main()

