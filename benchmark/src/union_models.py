"""Select estimators on the combined grid using the seed for each candidate."""
from common import *
import numpy as np
import pandas as pd
from numba import njit
from models import tree_params,spatial_configs,fit_spatial
from fast_tree import owners,dot3

@njit(cache=True)
def predict_thresholds(X,root_normals,normals,left,right,counts,means,coeffs,thresholds):
    """The same Haar reconstruction for several thresholds in one routing pass."""
    roots=owners(X,root_normals);out=np.empty((len(thresholds),len(X)))
    for i in range(len(X)):
        node=roots[i]
        for t in range(len(thresholds)):out[t,i]=means[node]
        while left[node]>=0:
            l=left[node];r=right[node];go_left=dot3(X[i],normals[node])>=-1e-12
            n1=counts[l];n2=counts[r]
            factor=np.sqrt(n2/((n1+n2)*n1)) if go_left else -np.sqrt(n1/((n1+n2)*n2))
            for t in range(len(thresholds)):
                w=coeffs[node];shrink=max(abs(w)-thresholds[t],0.)
                w=shrink if w>=0 else -shrink
                out[t,i]+=w*factor
            node=l if go_left else r
    return out

def stream_path(m,method,X,y,Q,stages,params,extra,thresholds,seed,optimized=True):
    stages=np.asarray(stages);rng=np.random.default_rng(seed);n=len(y)
    boosted=method in ['boost','rrb'];offset=float(y.mean()) if boosted else 0.
    residual=y-offset;qsum=np.zeros((len(thresholds),len(Q)));out=[];at=0
    spca=m.RotForest_Sphere_SPCA() if method=='spca' else None
    verts=np.array([m._vertices[list(f)] for f in m._faces])
    normals=np.array([[m._unit_edge_normal(v[j],v[(j+1)%3]) for j in range(3)] for v in verts])
    absolute=np.asarray(thresholds)*params['sigma']*np.sqrt(2.*np.log(n))
    for stage in range(1,int(stages[-1])+1):
        if method=='boost':R=np.eye(3)
        elif method=='spca':R=spca._spca_rotation(X[rng.choice(n,int(extra*n),replace=True)])
        else:R=m.random_rotation_matrix(3,rng)
        Z=X@R.T;tree=m.SpherePartitionerUH(**params).fit(Z,residual if boosted else y);W=Q@R.T
        if boosted:
            residual-=extra*tree.predict(Z)
            if optimized:qsum+=predict_thresholds(W,normals,*tree.arrays,absolute)
            else:
                for ti,t in enumerate(thresholds):qsum[ti]+=tree.predict_w(W,node_threshold_scalar=t)
        else:qsum[0]+=tree.predict(W)
        if stage==stages[at]:
            out.append(offset+extra*qsum.copy() if boosted else qsum.copy()/stage);at+=1
    result=np.stack(out,axis=1);assert np.isfinite(result).all();return result

def stream_scores(m,method,X,y,Q,stages,params,extra,thresholds,seed,truth,response_scale,optimized=True):
    stages=np.asarray(stages);rng=np.random.default_rng(seed);n=len(y)
    boosted=method in ['boost','rrb'];offset=float(y.mean()) if boosted else 0.
    residual=y-offset;qsum=np.zeros((len(thresholds),len(Q)));out=np.empty((len(thresholds),len(stages)));at=0
    spca=m.RotForest_Sphere_SPCA() if method=='spca' else None
    verts=np.array([m._vertices[list(f)] for f in m._faces])
    normals=np.array([[m._unit_edge_normal(v[j],v[(j+1)%3]) for j in range(3)] for v in verts])
    absolute=np.asarray(thresholds)*params['sigma']*np.sqrt(2.*np.log(n))
    for stage in range(1,int(stages[-1])+1):
        if method=='boost':R=np.eye(3)
        elif method=='spca':R=spca._spca_rotation(X[rng.choice(n,int(extra*n),replace=True)])
        else:R=m.random_rotation_matrix(3,rng)
        Z=X@R.T;tree=m.SpherePartitionerUH(**params).fit(Z,residual if boosted else y);W=Q@R.T
        if boosted:
            residual-=extra*tree.predict(Z)
            if optimized:qsum+=predict_thresholds(W,normals,*tree.arrays,absolute)
            else:
                for ti,t in enumerate(thresholds):qsum[ti]+=tree.predict_w(W,node_threshold_scalar=t)
        else:qsum[0]+=tree.predict(W)
        if stage==stages[at]:
            pred=(offset+extra*qsum if boosted else qsum/stage)*response_scale
            out[:,at]=np.mean((pred-truth)**2,axis=1);at+=1
    assert np.isfinite(out).all();return out

def scale(y,enabled):
    if not enabled:return 1.
    s=float(np.std(y));return s if s>1e-12 else 1.

def source_order(union,original):
    order=original+[x for x in union if x not in original]
    return [order.index(x) for x in union]

def tree_search(m,task,X,y,folds,tr,te,display,freeze,progress):
    cfg=CFG['tree'];method=task['method'];seed=task['seed'];boosted=method in ['boost','rrb']
    stages=np.asarray(cfg['estimators'] if boosted else cfg['forest_estimators'])
    extras=cfg['learning_rates'] if boosted else cfg['bootstrap'] if method=='spca' else [1.]
    thresholds=cfg['thresholds'] if boosted else [0.]
    source=CFG['source_tree_grids'][next(c['source_run'] for c in CFG['cases'] if c['case_id']==task['case_id'])]
    original_extras=source['learning_rates'] if boosted else source['bootstrap'] if method=='spca' else [1.]
    ids=source_order(cfg['templates'],source['templates']);extra_ids=source_order(extras,original_extras)
    scales=[scale(y[a],task['scale_response']) for a,b in folds]
    sigmas=[m.estimate_rrb_noise_sigma(X[a],y[a]/s,random_state=seed+k) for k,((a,b),s) in enumerate(zip(folds,scales))]
    rows=[];best=None;done=0
    fold_scores=np.empty((len(cfg["templates"]),len(extras),len(folds),len(thresholds),len(stages)))
    checkpoint_error=0.
    for ci,template in enumerate(cfg['templates']):
        for ei,extra in enumerate(extras):
            total=np.zeros((len(thresholds),len(stages)));count=0
            for k,((a,b),s) in enumerate(zip(folds,scales)):
                candidate_seed=seed+k+1009*ids[ci]+37*extra_ids[ei]
                scores=stream_scores(m,method,X[a],y[a]/s,X[b],stages,tree_params(template,sigmas[k]),extra,thresholds,candidate_seed,y[b],s)
                fold_scores[ci,ei,k]=scores
                total+=scores*len(b);count+=len(b)
            scores=total/count;ti,ni=np.unravel_index(np.argmin(scores),scores.shape)
            if best is None or scores[ti,ni]<best['valid_mse']:
                best=dict(valid_mse=float(scores[ti,ni]),template_id=ci,template=template,n_estimators=int(stages[ni]),extra=extra,threshold=thresholds[ti])
            done+=1;progress(done,len(cfg['templates'])*len(extras),best)
    freeze(best)
    stages=np.array(sorted(set(CFG["display_stages"]+[best["n_estimators"]])))
    s=scale(y[tr],task['scale_response']);sigma=m.estimate_rrb_noise_sigma(X[tr],y[tr]/s,random_state=seed)
    # Saved test curves use the selected threshold/rate/template. Their minima never select a fit.
    p=stream_path(m,method,X[tr],y[tr]/s,np.concatenate([X[te],X[tr]]),stages,tree_params(best['template'],sigma),best['extra'],[best['threshold']],seed)[0]*s
    nt=len(te);pp,tp=p[:,:nt],p[:,nt:];j=int(np.flatnonzero(stages==best['n_estimators'])[0])
    best.update(final_fit_n=len(tr),final_noise_sigma=sigma,response_scale=s,path_max_estimators=int(max(stages)))
    curve=pd.DataFrame(dict(n_estimators=stages,test_mse=np.mean((pp-y[te])**2,axis=1),train_mse=np.mean((tp-y[tr])**2,axis=1),selected=stages==best['n_estimators']))
    # Display-grid prediction is a separate selected-prefix pass; test agreement is checked.
    mp=None
    if display is not None:
        q=stream_path(m,method,X[tr],y[tr]/s,np.concatenate([X[te],display]),[best['n_estimators']],tree_params(best['template'],sigma),best['extra'],[best['threshold']],seed)[0,0]*s
        np.testing.assert_allclose(q[:nt],pp[j],rtol=1e-11,atol=1e-11);mp=q[nt:]
    return pp[j],tp[j],best,dict(scores=fold_scores,fit_n=np.array([len(a) for a,b in folds]),n_valid=np.array([len(b) for a,b in folds]),response_scale=np.array(scales),noise_sigma=np.array(sigmas),checkpoint_max_absolute_error=np.array(checkpoint_error)),curve,mp

def spatial_search(m,task,X,y,folds,tr,te,display,freeze,progress):
    method=task['method'];rows=[];best=None;candidates=spatial_configs(method,CFG['spatial'])
    for ci,candidate in enumerate(candidates):
        total=0.;count=0
        for k,(a,b) in enumerate(folds):
            s=scale(y[a],task['scale_response']);error=''
            try:
                pred=fit_spatial(m,method,X[a],y[a]/s,candidate)(X[b])*s
                score=float(np.mean((pred-y[b])**2))
            except (ValueError,np.linalg.LinAlgError) as exc:score=float('inf');error=str(exc)
            rows.append(dict(config_id=ci,inner_fold=k,valid_mse=score,n_valid=len(b),fit_n=len(a),response_scale=s,error=error,**candidate))
            total+=score*len(b);count+=len(b)
        score=total/count
        if np.isfinite(score) and (best is None or score<best['valid_mse']):best=dict(valid_mse=score,config=candidate,config_id=ci)
        progress(ci+1,len(candidates),best)
    if best is None:raise ValueError('Every spatial candidate failed')
    freeze(best);s=scale(y[tr],task['scale_response']);predict=fit_spatial(m,method,X[tr],y[tr]/s,best['config'])
    def chunks(Q):return np.concatenate([predict(Q[k:k+2048])*s for k in range(0,len(Q),2048)])
    pp,tp=chunks(X[te]),chunks(X[tr]);mp=None if display is None else chunks(display)
    best.update(final_fit_n=len(tr),response_scale=s)
    return pp,tp,best,pd.DataFrame(rows),None,mp
