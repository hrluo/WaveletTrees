"""Fresh image runs. Saved MSEs identify the reported evaluation cells and serve as comparisons only."""
import argparse, csv, io, json, sys, zipfile, random
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.local_inputs import verify
SRC=ROOT/'models/images'
sys.path.insert(0,str(SRC))
from models import denoise, tree_class, fit_tree, boost, save
from ti import denoise as ti
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def read_image(z,name):
    with Image.open(io.BytesIO(z.read(name))) as f:
        a=np.asarray(f)
        if a.ndim==3:a=a[:,:,0]
        return a.astype(float)/np.iinfo(a.dtype).max

def pair(z,kind,i,n,seed):
    if kind=='oct':
        return read_image(z,f'oct/{i}/1.png'),read_image(z,f'oct/{i}/average.png')
    y=read_image(z,f'bsds/{i}.jpg')
    ratio=float(n)
    sd=ratio*y.std(ddof=1) if kind=='relative' else ratio/255.
    stream=np.random.SeedSequence([seed,int(i),int(kind=='relative'),round(1000*ratio)])
    x=y+np.random.default_rng(stream).normal(scale=sd,size=y.shape)
    return np.rint(255*np.clip(x,0,1))/255,y

def plan(fig):
    with zipfile.ZipFile(ROOT/'results/scores.zip') as z:
        if fig=='S1':
            d=pd.read_csv(z.open('images/oct.csv'),dtype=str)
            d['noise_type']='oct';d['noise']=''
        else:d=pd.read_csv(z.open('images/bsds.csv'),dtype=str)
    if fig=='S3':
        d=d[(d.noise_type=='relative')&(d.image=='293029')&d.noise.isin(['0.2','0.4'])&d.method.isin(['BMA_cs2','boost_cs0_prune0.2'])]
    if fig=='S4':
        d=d[(d.noise_type=='fixed')&d.noise.isin(['5','15','25'])&d.method.isin(['BMA_cs1','boost_early0.2'])]
    return d

def run(a):
    rows=plan(a.figure)
    for name in ['image','method','noise','noise_type']:
        vals=getattr(a,name)
        if vals:
            if not set(vals)<=set(rows[name]):raise ValueError(f'Unavailable {name}. See --list.')
            rows=rows[rows[name].isin(vals)]
    if rows.empty:raise ValueError('Empty job')
    if a.list:print(rows.groupby(['noise_type','noise','method']).size().to_string());return
    source=verify('oct' if a.figure=='S1' else 'bsds')
    if a.published_input:panel_source=verify('s3')
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    rows.to_csv(out/'design.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    stages=a.stages or 500
    with zipfile.ZipFile(source) as z,(out/'scores.csv').open('x') as fp:
        wr=csv.writer(fp)
        wr.writerow(['noise_type','image','noise','method','test_mse','published','change','clean_sd'])
        for t in rows.itertuples():
            x,y=pair(z,t.noise_type,t.image,t.noise,a.seed)
            if a.published_input:
                with zipfile.ZipFile(panel_source) as panels:
                    x=read_image(panels,f'{t.noise}/noisy.png')
            random.seed(a.seed); np.random.seed(a.seed)
            pred=ti(x) if t.method=='TI' else denoise(SRC,x,t.method,t.noise_type,stages,a.seed,a.quick_bart)
            if pred.shape!=y.shape or not np.isfinite(pred).all():raise ValueError(t)
            pred=np.rint(np.clip(pred,0,1)*255)/255
            mse=np.mean((pred-y)**2)
            wr.writerow([t.noise_type,t.image,t.noise,t.method,mse,t.test_mse,mse-float(t.test_mse),y.std(ddof=1)])
            fp.flush()
            if a.panels or a.figure=='S3':
                prefix=f'{t.noise_type}_{t.image}_{t.noise}_'
                save(out/(prefix+t.method+'.png'),pred)
                if not (out/(prefix+'noisy.png')).exists():save(out/(prefix+'noisy.png'),x)
    scores=pd.read_csv(out/'scores.csv',float_precision='round_trip')
    if a.figure=='S4':
        w=scores.pivot(index=['image','noise'],columns='method',values='test_mse')
        if {'BMA_cs1','boost_early0.2'}<=set(w):
            w['bma_minus_boost']=w.BMA_cs1-w['boost_early0.2']
            complete=w.dropna()
            complete.to_csv(out/'paired.csv')
            (1000*complete.bma_minus_boost).groupby(level='noise').agg(
                pairs='size',boost_wins=lambda v:(v>0).sum(),median_x1000='median').to_csv(out/'S4_summary.csv')
    if a.figure in ("S1","S2"):
        from matplotlib.backends.backend_pdf import PdfPages
        with PdfPages(out/(a.figure+".pdf")) as pdf:
            if a.figure=="S1":
                fig,ax=plt.subplots(figsize=(10,5.5),layout="constrained")
                for i,(method,g) in enumerate(scores.groupby("method")):
                    ax.scatter(g.image.astype(int),1000*g.test_mse,label=method,marker="o" if i<6 else "D",s=24)
                ax.set(title="OCT denoising",xlabel="Slice",ylabel="Test MSE × 1,000",xticks=sorted(scores.image.astype(int).unique()))
                ax.legend(frameon=False,bbox_to_anchor=(1.01,1),loc="upper left",fontsize=8)
                pdf.savefig(fig)
                plt.close(fig)
            else:
                for (kind,noise),g in scores.groupby(["noise_type","noise"]):
                    methods=list(g.groupby("method"))
                    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
                    ax.boxplot([1000*df.test_mse for name,df in methods],orientation="horizontal",
                               tick_labels=[name for name,df in methods],flierprops=dict(markersize=2))
                    ax.set(title=f"BSDS   |   {kind} noise {noise:g}",xlabel="Test MSE × 1,000",xscale="log")
                    ax.grid(axis="x",alpha=.18)
                    pdf.savefig(fig)
                    plt.close(fig)
    if a.figure=="S4" and (out/"paired.csv").is_file() and len(complete):
        sd=scores.groupby(["image","noise"]).clean_sd.first()
        data=complete.assign(clean_sd=sd.reindex(complete.index)).reset_index()
        groups=list(data.groupby("noise"))
        fig,axs=plt.subplots(1,len(groups),figsize=(4*len(groups),4),squeeze=False,layout="constrained")
        for ax,(noise,g) in zip(axs[0],groups):
            ax.axhline(0,c=".45",lw=.8)
            ax.scatter(g.clean_sd,g.bma_minus_boost*1000,s=14,alpha=.7)
            ax.set(title=f"σ = {noise:g}/255   |   {len(g)} pairs",xlabel="Clean image SD")
        axs[0,0].set_ylabel("1,000 × (BMA MSE − Boost MSE)")
        fig.savefig(out/"S4.pdf")
        plt.close(fig)
    if a.figure=='S3' and len(scores)==4:
        fig,axs=plt.subplots(2,3,figsize=(10,6),layout='constrained')
        for row,n in enumerate(('0.2','0.4')):
            for ax,m in zip(axs[row],('noisy','BMA_cs2','boost_cs0_prune0.2')):
                ax.imshow(plt.imread(out/f'relative_293029_{n}_{m}.png'),cmap='gray',vmin=0,vmax=1)
                title=f'Noisy, ρ = {n}'
                if m!='noisy':
                    method='BMA' if m=='BMA_cs2' else 'Boost'
                    mse=scores[(scores.noise==float(n))&(scores.method==m)].test_mse.item()
                    title=f'{method}, MSE = {mse*1000:.2f} × 10⁻³'
                ax.set_title(title);ax.axis('off')
        fig.savefig(out/'S3.pdf');plt.close(fig)
    scores.groupby(['noise_type','noise','method'],dropna=False).test_mse.agg(['size','mean','std','sem']).to_csv(out/'summary.csv')
    print('Scored',len(scores),'image fits')

def astronaut(a):
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    y=np.load(ROOT/'data/astronaut.npz')['full']
    x=np.clip(y+np.random.RandomState(a.seed).normal(0,.3218430060710398,y.shape),0,1)
    save(out/'noisy.png',x)
    random.seed(a.seed);np.random.seed(a.seed)
    cls=tree_class(SRC,'astro/UHtreeimage.py')
    stages=a.stages or 300
    rows=[];single=[]
    for method in ('BH','UH'):
        mid=method=='BH'
        cuts=[.08,.1,.2,.25,.3]+([.09,.11] if mid else [])
        for b in ([.25] if a.quick else [.6,.55,.5,.45,.4,.35,.3,.25,.2,.15,.1]+([.11,.09,.12,.08] if mid else [.38,.42,.39,.41])):
            pred,depth=fit_tree(cls,x,b,mid)
            single.append([method,b,np.mean((x-pred)**2),np.mean((y-pred)**2),depth])
        for b in ([.25] if a.quick else cuts):
            _,hist=boost(cls,x,y,b,stages,.1,midpoint=mid)
            rows.extend([[method,b,j,tr,te,depth] for j,(tr,te,_,depth) in enumerate(hist,1)])
    cols=['tree','pruning','stage','train_mse','test_mse','depth']
    curves=pd.DataFrame(rows,columns=cols)
    curves.to_csv(out/'S4a.csv',index=False)
    pd.DataFrame(single,columns=[c for c in cols if c!='stage']).to_csv(out/'single.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,(tree,g) in zip(axes,curves.groupby('tree')):
        for b,h in g.groupby('pruning'):ax.plot(h.stage,h.test_mse,label=str(b))
        ax.set(title=tree,xlabel='Learners',ylabel='Test MSE');ax.legend()
    fig.savefig(out/'S4a.pdf');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('figure',choices=['S1','S2','S3','S4','S4a'])
    p.add_argument('--output',type=Path);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--list',action='store_true');p.add_argument('--quick-bart',action='store_true')
    p.add_argument('--quick',action='store_true',help='Two stages and one pruning level per tree in S4a')
    p.add_argument('--published-input',action='store_true',help='Refit the methods on the two noisy images displayed in Figure S3')
    p.add_argument('--panels',action='store_true');p.add_argument('--stages',type=int)
    for term in ('method','image','noise','noise-type'):p.add_argument('--'+term,nargs='+')
    a=p.parse_args()
    if a.published_input and a.figure!='S3':p.error('--published-input is specific to S3')
    if not a.output and not a.list:p.error('--output is required')
    if not 0<=a.seed<2**31 or (a.stages is not None and a.stages<1):p.error('Invalid seed or stage count')
    if a.figure=='S4a':
        if a.list:print('BH and UH single trees and boosting, 12 boosting curves, 300 stages by default.')
        else:
            if a.quick and not a.stages:a.stages=2
            astronaut(a)
    else:
        if a.quick:p.error('--quick is for S4a only. Use --stages or --quick-bart.')
        run(a)

