"""Controlled B3 diagnostic. From the study folder: python experiment.py NEW_OUTPUT."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[2] / "benchmark"
STAGES = (1, 5, 10)
ARMS = ("fixed", "rotated")
GROUPS = ("mixed", "single", "all")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(out):
    out.mkdir(parents=True, exist_ok=False)
    engine = out / "engine"
    engine.mkdir()
    for name in ["fast_tree.py", "union_models.py", "models.py", "common.py", "reference_models.py"]:
        shutil.copyfile(PACKAGE / "src" / name, engine / name)
    shutil.copyfile(PACKAGE / "config/benchmark.json", engine / "config.json")
    sys.path.insert(0, str(engine))
    sys.dont_write_bytecode = True
    for key in ["OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[key] = "1"
    import common  # directs compiled-kernel and font caches into this run
    import numpy as np
    import pandas as pd
    from scipy.spatial.transform import Rotation
    from models import load_models, tree_params
    from fast_tree import install, predict_arrays
    from union_models import predict_thresholds
    sys.path.append(str(PACKAGE/"generators"))
    from b_signals import raw_signal

    jobs = json.loads((HERE/"jobs.json").read_text())
    jobs = sorted([j for j in jobs if j["signal"]=="B3" and j["method"]=="boost"],key=lambda j:j["rep"])
    assert [j["rep"] for j in jobs] == list(range(20))
    if "WAVELET_FRESH_BENCHMARK" in os.environ:
        path=Path(os.environ["WAVELET_FRESH_BENCHMARK"])/"selected_parameters.csv"
        frame=pd.read_csv(path)
        rows=frame[(frame.case_id=="B3_noise0.3")&(frame.method=="boost")].set_index("replication")
        for job in jobs:
            row=rows.loc[job["rep"]]
            assert int(row.seed)==job["seed"]
            job["params"]=json.loads(row.parameters)
    opts = [j["params"] for j in jobs]
    template_id = Counter(a["template_id"] for a in opts).most_common(1)[0][0]
    rate = Counter(a["extra"] for a in opts).most_common(1)[0][0]
    template = next(a["template"] for a in opts if a["template_id"]==template_id)
    cutoff = float(np.median([a["threshold"]*a["template"]["sigma_multiplier"]*
                              a["final_noise_sigma"]*np.sqrt(2*np.log(a["final_fit_n"])) for a in opts]))
    assert template_id==2 and rate==.1 and template["tau"]==0 and template["sigma_multiplier"]==1
    assert all(a["response_scale"]==1 and a["final_fit_n"]==1000 for a in opts)
    sigma = float(np.median([a["final_noise_sigma"] for a in opts]))
    params = tree_params(template, sigma)
    scalar_cutoff = cutoff/(sigma*np.sqrt(2*np.log(1000)))
    design = dict(signal="B3", noise_ratio=.3, replications=20, train_locations=1000,
                  evaluated_stages=STAGES, template_id=template_id, template=template, learning_rate=rate,
                  effective_cutoff=cutoff, sigma=sigma, reconstruction_multiplier=scalar_cutoff,
                  first_orientation="identity", later_orientations="fixed identity vs. original QR draws 2 through 10",
                  group_definition="On the aligned grid, mixed means at least two distinct noiseless B3 values within the shared first-stage terminal leaf.")
    (out/"design.json").write_text(json.dumps(design, indent=2)+"\n")
    manifest = json.loads((PACKAGE/"data/index.json").read_text())
    inputs = {a["key"]:a for a in manifest}
    field = json.loads((PACKAGE/"generators/b_signals_definitions.json").read_text())
    center, sd = (field["normalization"]["3"][key] for key in ("mean","sd"))
    def truth(x):
        return (raw_signal(x,3,field["atoms"])-center)/sd

    grid_path = HERE/"canonical_grid.npz"
    with np.load(grid_path) as archive:
        grid = archive["coordinates"]
        target = archive["B3"]
    assert len(grid)==12288
    np.testing.assert_allclose(truth(grid),target,rtol=0,atol=1e-12)
    model = install(load_models())
    vertices = np.array([model._vertices[list(face)] for face in model._faces])
    roots = np.array([[model._unit_edge_normal(v[i],v[(i+1)%3]) for i in range(3)] for v in vertices])

    # Use raw leaf means for training residuals,
    # soft-thresholded Haar reconstruction for predictions on the evaluation grid.
    def step(tree, train_points, grid_points, residual, total, audit):
        updated = residual-rate*tree.predict(train_points)
        detail = predict_thresholds(grid_points,roots,*tree.arrays,np.array([cutoff]))[0]
        if audit:
            np.testing.assert_allclose(detail,tree.predict_w(grid_points, node_threshold_scalar=scalar_cutoff),
                                       atol=1e-12,rtol=1e-12)
        return updated,total+detail

    pred = np.empty((20,2,3,len(grid)))
    leaf_ids = np.empty((20,len(grid)),dtype=np.int32)
    is_mixed = np.empty((20,len(grid)),dtype=bool)
    matrices = np.empty((20,9,3,3))
    regions, leaf_records, coverage = [], [], []
    for r,job in enumerate(jobs):
        key = job["key"]
        path = PACKAGE/"data/inputs"/key/"input.npz"
        assert digest(path)==inputs[key]["input_sha256"]
        with np.load(path) as data:
            x,y,tr,te=(data[k] for k in ("X","y","train","test"))
        assert len(tr)==1000 and len(te)==10000 and not np.intersect1d(tr,te).size
        q = Rotation.random(random_state=np.random.default_rng(913701+r)).as_matrix()
        u = grid@q
        np.testing.assert_allclose(truth(u@q.T),target,atol=2e-10)
        np.testing.assert_allclose(truth(x[te]@q.T),y[te],atol=2e-10)
        X=x[tr]; response=y[tr]; offset=response.mean(); init=response-offset
        first=model.SpherePartitionerUH(**params).fit(X,init)
        normals,left,right,count,mean,coef=first.arrays
        # The production traversal returns the terminal entry in its 'means' array
        # for unthresholded leaf predictions. Supply node IDs to obtain identical routing.
        def leaf(points):
            return predict_arrays(points,roots,normals,left,right,count,np.arange(len(mean),dtype=float),
                                  coef,0.,False).astype(np.int32)
        ids=leaf(u); leaf_ids[r]=ids
        np.testing.assert_array_equal(np.bincount(leaf(X), minlength=len(mean))[left<0],count[left<0])
        np.testing.assert_array_equal(mean[ids],first.predict(u))
        mixed=np.zeros(len(mean),dtype=bool)
        assert (left[ids]<0).all()
        for node in np.unique(ids):
            v=target[ids==node]; levels=np.unique(v)
            mixed[node]=(len(levels)>1)
            leaf_records.append(dict(replication=r,leaf=node,grid_points=len(v),training_points=count[node],
                                     distinct_levels=len(levels),mixed=bool(mixed[node])))
        is_mixed[r]=mixed[ids]
        masks=(is_mixed[r],~is_mixed[r],np.ones(len(u),bool))
        assert all(m.any() for m in masks)
        coverage.append(dict(replication=r,mixed_leaves=mixed.sum(),single_leaves=len(np.unique(ids))-mixed.sum(),
                             mixed_points=masks[0].sum(),single_points=masks[1].sum(),seed=job["seed"]))
        resid0,total0=step(first,X,u,init,np.zeros(len(u)),True)
        rng=np.random.default_rng(job["seed"]); model.random_rotation_matrix(3,rng)  # replaced stage-one draw
        matrices[r]=[model.random_rotation_matrix(3,rng) for _ in range(9)]
        for arm,name in enumerate(ARMS):
            residual=resid0.copy(); total=total0.copy()
            pred[r,arm,0]=offset+rate*total
            for stage in range(2,11):
                frame=np.eye(3) if name=="fixed" else matrices[r,stage-2]
                xt=X@frame.T; xtest=u@frame.T
                tree=model.SpherePartitionerUH(**params).fit(xt,residual)
                residual,total=step(tree,xt,xtest,residual,total, r in (0,19))
                if stage in STAGES:pred[r,arm,STAGES.index(stage)]=offset+rate*total
            for idx,stage in enumerate(STAGES):
                sq=(pred[r,arm,idx]-target)**2
                for region,mask in zip(GROUPS,masks):
                    regions.append(dict(replication=r,region=region,stage=stage,arm=name,
                                        grid_points=int(mask.sum()),mse=float(sq[mask].mean())))
        np.testing.assert_array_equal(pred[r,0,0],pred[r,1,0])
    np.testing.assert_allclose(matrices@matrices.transpose(0,1,3,2),np.broadcast_to(np.eye(3),matrices.shape),atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(matrices),1,atol=1e-12)
    assert np.isfinite(pred).all()
    np.savez_compressed(out/"paired_predictions.npz",prediction=pred,truth=target,coordinates=grid,
                        first_leaf=leaf_ids,mixed=is_mixed,later_rotations=matrices,
                        stages=STAGES,arms=ARMS)
    pd.DataFrame(regions).to_csv(out/"regional_mse_by_replication.csv",index=False)
    pd.DataFrame(coverage).to_csv(out/"region_sizes.csv",index=False)
    pd.DataFrame(leaf_records).to_csv(out/"first_leaves.csv",index=False)
    print(f"Verified {len(jobs)} matched designs, 380 fitted trees, and identical stage-one predictions on {20*len(grid):,} grid evaluations.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    run(p.parse_args().output.resolve())

