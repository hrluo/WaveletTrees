"""Figure 1. Fit balanced and unbalanced Haar trees on the star image."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

import argparse
import contextlib
import hashlib
import io
import json
import os
import zipfile
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'FigS1_S4a'
sys.path.insert(0,str(HERE))

def fit(x,mid,seed,sources,b):
    with contextlib.redirect_stdout(io.StringIO()):
        if sources is None:
            from UHtree import ImagePartitionerUH
            model = ImagePartitionerUH(x,cut_at_midpoint=mid,seed=seed)
            model.create_data_dependent_partitions()
            y = model.reconstruct_image()
        else:
            from models import tree_class
            cls = tree_class(sources,'astro/UHtreeimage.py')
            model = cls(seed=seed,cut_at_midpoint=mid,cut_at_largest_contrast=not mid,
                        use_osla=False,prune_threshold_scalar=b)
            y = model.fit_and_predict(x)
    if not np.isfinite(y).all() or y.shape!=x.shape: raise ValueError('Invalid reconstruction')
    parts = {l:sorted(v) for l,v in model.partitions.items() if v}
    for level,nodes in parts.items():
        taken = np.zeros(x.shape,dtype=int)
        for (r,s),(c,d) in nodes:
            if not 0<=r<s<=32 or not 0<=c<d<=32: raise ValueError('Invalid cell')
            taken[r:s,c:d] += 1
        if taken.max()>1: raise ValueError(f'Overlapping child rectangles at level {level}')
        if level==0: assert taken.min()==1
    return y,parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.sources=HERE
    a.cutoff=.2
    out = a.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    os.environ.update(MPLCONFIGDIR=str(out/'plot-cache'),MPLBACKEND='Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    paper.inventory()
    with zipfile.ZipFile(paper.SHARED/'inputs.zip') as z, np.load(io.BytesIO(z.read('data/astronaut.npz')),allow_pickle=False) as values:
        x = values['star']
        crop = values['full'][:32,24:56]
        np.testing.assert_allclose(x,(crop-crop.min())/np.ptp(crop),atol=2e-16,rtol=0)
    report = {}
    recon = {}
    for mode,folder in [('notebook',None)]+([('greedy',a.sources)] if a.sources else []):
        dest = out/mode
        dest.mkdir()
        fig,axes = plt.subplots(2,5,figsize=(11,4.6),layout='constrained')
        for row,label in enumerate(('BH','UH')):
            y,parts = fit(x,label=='BH',0,folder,a.cutoff)
            y0,parts0 = fit(x,label=='BH',0,folder,a.cutoff)
            np.testing.assert_array_equal(y,y0)
            assert parts==parts0
            other,_ = fit(x,label=='BH',1,folder,a.cutoff)
            sensitivity = float(np.max(abs(other-y)))
            if folder is not None and sensitivity!=0: raise ValueError('Unexpected greedy seed effect')
            key = mode+'_'+label
            recon[key] = y
            report[key] = dict(seed=0,depth=max(parts),max_change_seed_one=sensitivity,
                               cutoff=a.cutoff if folder else None,
                               array_sha256=hashlib.sha256(y.astype('<f8').tobytes()).hexdigest())
            with (dest/(label+'_cells.json')).open('x') as f: json.dump(parts,f,default=int)
            for col,depth in enumerate((1,2,4,8,None)):
                ax = axes[row,col]
                ax.imshow(x if depth else y,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                if depth:
                    for l,cells in parts.items():
                        if l>depth: continue
                        for (r,s),(c,d) in cells:
                            ax.add_patch(Rectangle((c-.5,r-.5),d-c,s-r,ec='#bc2525',fc='none',lw=.68))
                ax.set_title(label+('   ·   depth '+str(depth) if depth else '   ·   reconstruction'),fontsize=10)
                ax.axis('off')
        fig.savefig(dest/'comparison.png',dpi=170)
        plt.close(fig)
    np.savez_compressed(out/'predictions.npz',**recon)
    (out/"diagnostics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":main()
