"""Memory-bounded image tree fits."""
import contextlib
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def pixels(file):
    with Image.open(file) as f:
        a = np.asarray(f)
    if a.ndim == 3:
        a = a[:,:,0]
    return a.astype(float)/np.iinfo(a.dtype).max


def save(path, values):
    with path.open("xb") as stream:
        Image.fromarray(np.rint(np.clip(values,0,1)*255).astype("uint8")).save(stream,format="PNG")


def tree_class(src, relative):
    spec = importlib.util.spec_from_file_location("image_learner",src/relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ImagePartitionerUH


def fit_tree(cls, image, b, midpoint=False, soft=0.):
    opts = dict(cut_at_largest_contrast=not midpoint, cut_at_midpoint=midpoint,
                use_osla=False, max_level=None, prune_threshold_scalar=b)
    if soft:
        opts["node_threshold_scalar"] = soft
    learner = cls(**opts)
    with open(os.devnull,"w") as quiet, contextlib.redirect_stdout(quiet):
        rec = learner.fit_and_predict(image)
    if rec.shape != image.shape or not np.isfinite(rec).all():
        raise ValueError("Nonfinite or malformed tree prediction")
    return rec, learner.tree_depth


def boost(cls, x, y, b, stages, rate, midpoint=False, soft=0.):
    # Update the GBRI fit without storing each tree.
    start = time.monotonic()
    pred = np.full(x.shape, x.mean())
    residual, test = x-pred, y-pred
    history = []
    for _ in range(stages):
        base, depth = fit_tree(cls,residual,b,midpoint,soft)
        update = rate*base
        residual -= update
        test -= update
        pred += update
        history.append([np.mean(residual**2),np.mean(test**2),time.monotonic()-start,depth])
    return pred, history


def denoise(src, x, method, regime, stages, seed, quick):
    if method.startswith(("boost_","gbr_")):
        parts = method.split("_")
        b = float(next(t.replace("prune","").replace("early","") for t in parts
                       if t.startswith(("prune","early"))))
        soft = next((float(t[4:]) for t in parts if t.startswith("soft")),0.)
        path = "oct/IPUH.py" if regime=="oct" else "bsds_relative/IPUH.py"
        if "cs1" in parts:
            path = "bsds_relative/IPUHCS.py"
        if soft:
            path = "bsds/IPUHsoft.py"
        cls = tree_class(src,path)
        shifts = ([(0,0),(0,1),(1,0),(1,1),(0,-1),(-1,0),(-1,-1),(1,-1),(-1,1)]
                  if "cs1" in parts else [(0,0)])
        # Use the uint8 PNG intensity scale for BSDS before computing the first residual.
        scale = 1. if regime=="oct" else 255.
        x = x*scale
        acc = np.zeros_like(x)
        for i,j in shifts:
            u = np.roll(x,(i,j),axis=(0,1))
            pred, _ = boost(cls,u,u,b,stages,.05,soft=soft)
            acc += np.roll(pred,(-i,-j),axis=(0,1))
        return acc/(len(shifts)*scale)
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp)/"x.bin", Path(tmp)/"estimate.bin"
        x.astype("<f8").tofile(a)
        cmd = ["Rscript","--vanilla",str(HERE/"model.R"),str(src.resolve()),method,
               str(x.shape[1]),str(x.shape[0]),str(a),str(b),str(seed),"quick" if quick else "full"]
        subprocess.run(cmd,cwd=tmp,check=True)
        z = np.fromfile(b,"<f8").reshape(x.shape)
        # Reproduce the image export of the R drivers. SHAH and WARP images
        # outside [0,1] were stretched by imager. BART was clipped explicitly.
        if method != "BART" and (z.min() < 0 or z.max() > 1):
            z = (z-z.min())/np.ptp(z)
        return np.floor(255*np.clip(z,0,1)+.5)/255
