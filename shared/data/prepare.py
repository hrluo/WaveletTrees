"""Recover the matched designs from the eight processed maps, seed rules and frozen fold indices."""
from pathlib import Path
import hashlib, io, json, shutil, sys, zipfile
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
def digest(data):return hashlib.sha256(data).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def sphere(seed,n):
    x=np.random.default_rng(seed).normal(size=(n,3))
    return x/np.linalg.norm(x,axis=1)[:,None]
def definitions(work):
    gen=work/'benchmark/generators'
    sys.path[:0]=[str(gen),str(work/'benchmark/src')]
    import a_signals as a, b_signals as b, c_signals as c
    A=json.loads((gen/'a_standardization.json').read_text())['constants']
    B=json.loads((gen/'b_signals_definitions.json').read_text())
    C=json.loads((gen/'c_signals_definitions.json').read_text())
    functions=[a.make_signal_1(),a.make_signal_2(),lambda x:np.asarray(a.target_f(a.car_to_sph(x)))]
    def raw(x,s):
        j=int(s[1])
        if s[0]=='A':return functions[j-1](x)
        if s[0]=='B':return b.raw_signal(x,j,B['atoms'])
        return c.raw_signal(x,j)
    def truth(x,s):
        v=A[s] if s[0]=='A' else (B if s[0]=='B' else C)['normalization'][s[1]]
        return (raw(x,s)-v['mean'])/v['sd']
    return raw,truth

def unpack_indices(data):
    v=np.frombuffer(data,dtype='<i2')
    lengths=v[:7].astype(int)
    assert lengths.sum()==len(v)-7
    fields=[np.cumsum(x,dtype=np.int64) for x in np.split(v[7:],lengths.cumsum()[:-1])]
    folds=[dict(train=fields[i].tolist(),valid=fields[i+1].tolist()) for i in (1,3,5)]
    return fields[0],(json.dumps(folds,separators=(',',':'))+'\n').encode()

def benchmark(root,truth,simulations_only=False):
    from .design_checks import load_reference, verify_design
    base=root/'benchmark/data'
    extra=root/'analysis_inputs'
    for p in ('aligned','rotated_grid','noise'):(extra/p).mkdir(parents=True)
    shutil.copyfile(HERE/'grid.npz',extra/'aligned/grid.npz')
    grid=np.load(HERE/'grid.npz')['coordinates']
    plans=json.loads((HERE/'redraw_plan.json').read_text())
    rotation={}
    for g,base_seed in [('C',914701),('AB',913701)]:
        for r in range(20):
            R=Rotation.random(random_state=np.random.default_rng(base_seed+r)).as_matrix()
            rotation[g,r]=R
            (grid@R).astype('<f8').ravel(order='F').tofile(extra/f'rotated_grid/{g}_{r:02d}.bin')
    with zipfile.ZipFile(HERE/'designs.zip') as z, np.load(HERE/'display_grid.npz') as display:
        metadata=json.loads(z.read('metadata.json'))
        index=json.loads(z.read('index.json'))
        reference=load_reference(index)
        if simulations_only:
            index=[row for row in index if '_noise' in row['case_id']]
        maps={}
        checks=[]
        for row in index:
            key=row['key'];case=row['case_id'];r=row['replication']
            d=base/'inputs'/key;d.mkdir(parents=True)
            n=row['n_train'];size=n+row['n_test']
            train=np.arange(n);test=np.arange(n,size)
            if '_noise' in case:
                sig,noise=case.split('_noise');rho=float(noise);g='C' if sig.startswith('C') else 'AB'
                ids=np.arange(size)
                X=sphere((2026112000 if g=='C' else 2026111900)+r,size)
                y=truth(X@rotation[g,r].T,sig)
                draws=np.stack([np.random.default_rng(np.random.SeedSequence(
                    [plans['noise_master_seed'],plans['signals'].index(sig),r,h])).normal(size=n) for h in range(20)])
                (y[train][None,:]+rho*draws).astype('<f8').tofile(extra/f'noise/{key}.bin')
                y[train]+=rho*np.random.default_rng((713301 if g=='C' else 712301)+r).normal(size=n)
                folds=z.read('folds/'+str(r))
            else:
                name=case.split('_')[0]
                if name not in maps:
                    with np.load(io.BytesIO(z.read(f'maps/{name}.npz'))) as m:maps[name]=dict(m)
                    if 'truth' not in maps[name]:
                        from .local_inputs import verify
                        maps[name]['truth']=np.load(verify(name),allow_pickle=False)
                ref=maps[name];ids,folds=unpack_indices(z.read('splits/'+key))
                X=ref['X'][ids];y=ref['truth'][ids]
            if r==0:
                folder=base/'maps'/case;folder.mkdir(parents=True)
                if '_noise' in case:
                    ref=dict(X=display['X'],truth=display[sig],longitude=display['longitude'],latitude=display['latitude']) if g=='C' else dict(X=X[test],truth=y[test])
                np.savez_compressed(folder/'reference.npz',**ref)
                dump(folder/'metadata.json',metadata[case])
            assert len(set(ids))==size and X.shape==(size,3) and np.isfinite(y).all()
            assert digest(folds)==row['folds_sha256'],key
            for split in json.loads(folds):
                assert sorted(split['train']+split['valid'])==train.tolist()
            (d/'folds.json').write_bytes(folds)
            dump(d/'metadata.json',metadata[key])
            np.savez_compressed(d/'input.npz',X=X,y=y,original_indices=ids,train=train,test=test)
            check=verify_design(d/'input.npz',row,reference)
            checks.append(check)
            # The runner checks the local container. Preserve both digests in the audit.
            row['input_sha256']=check['actual_sha256']
    dump(base/'input_verification.json',checks)
    dump(base/'index.json',index)
    counts={s:sum(c['status']==s for c in checks) for s in ('identical','repacked','roundoff')}
    print(f'Verified all five arrays in {len(index)} matched designs. {counts}',flush=True)
    from krr_kernels import make_table
    p=root/'benchmark/src/intrinsic_table.npy';np.save(p,make_table())
    target=root/'study_inputs/benchmark/krr/design';target.mkdir(parents=True)
    shutil.copyfile(p,target/p.name)

def splitting(root,raw):
    for label,groups in [('low_a','A'),('low_bc','BC')]:
        folder=root/'study_inputs/splitting_rules/main_protocol'/label/'data';folder.mkdir(parents=True)
        def signal(x):return np.array([raw(x,s+str(i)) for s in groups for i in (1,2,3)])
        cal=sphere(2026120704,15300);Y=signal(cal);sd=np.std(Y,axis=1)
        np.savez_compressed(folder/'calibration.npz',X=cal,truth=Y,signal_sd=sd)
        for n,gap in zip([288,990,3870,15300],[15,8,4,2]):
            lon,lat=np.meshgrid(np.deg2rad(np.arange(0,360,gap)),np.deg2rad(np.arange(-80,90,gap)))
            Q=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=-1).reshape(-1,3)
            np.savez_compressed(folder/f'test_n{n}.npz',Q=Q,truth=signal(Q),shape=np.array(lon.shape))
            for r in range(20):
                rng=np.random.default_rng(np.random.SeedSequence([2026120703,n,r]))
                X=sphere(rng,n);Y=signal(X);z=rng.normal(size=n);noise=.1*sd[:,None]*z
                np.savez_compressed(folder/f'rep{r:02d}_n{n}.npz',X=X,truth=Y,noise=noise,y=Y+noise,standard_normal_errors=z)
    print('Recreated both splitting-rule designs at all four sample sizes.',flush=True)

def prepare(root,simulations_only=False):
    raw,truth=definitions(root)
    benchmark(root,truth,simulations_only)
    splitting(root,raw)

