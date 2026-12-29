"""Compact image and splitting-rule displays from the numerical evidence."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BLUE='#185D87'

def images(work,out,plots):
    out.mkdir()
    base=work/'images'
    oct_scores=pd.read_csv(base/'oct.csv',float_precision='round_trip')
    bsds=pd.read_csv(base/'bsds.csv',float_precision='round_trip')
    assert len(oct_scores)==180 and len(bsds)==16368
    for name,df,keys in [('S1',oct_scores,['method']),('S2',bsds,['noise_type','noise','method'])]:
        if df.duplicated(['image',*keys]).any():raise ValueError('Duplicate image records')
        df.groupby(keys).test_mse.agg(['size','mean','std','sem','median']).to_csv(out/(name+'.csv'))
    from PIL import Image
    import zipfile
    examples=[]
    from data.local_inputs import have_panels,verify
    # The table reports the same recorded scores with or without local pixel checks.
    for rho in (0.2,0.4):
        for method in ('BMA_cs2','boost_cs0_prune0.2'):
            mse=bsds[(bsds.image==293029)&(bsds.noise_type=='relative')&
                     (bsds.noise==rho)&(bsds.method==method)].test_mse.item()
            examples.append(dict(image=293029,noise=rho,method=method,test_mse=mse,
                                 mse_x1000=1000*mse,caption=f'{1000*mse:.2f}e-3'))
    if have_panels():
        with zipfile.ZipFile(verify('bsds')) as clean, zipfile.ZipFile(verify('s3')) as panels:
            with Image.open(clean.open('bsds/293029.jpg')) as im:
                truth=np.asarray(im,dtype=float)/255
            assert truth.shape==(256,256)
            for row in examples:
                with Image.open(panels.open(f"{row['noise']}/{row['method']}.png")) as im:
                    fit=np.asarray(im,dtype=float)/255
                assert fit.shape==truth.shape
                measured=float(np.mean((fit-truth)**2))
                np.testing.assert_allclose(measured,row['test_mse'],rtol=0,atol=1e-14)
        source="Verified the four reported MSEs by scoring the denoised images displayed in Figure S3 against the clean BSDS image."
    else:
        source="Used the reported MSEs for Figure S3. Pixel verification requires both the six panels from the supplement and the clean BSDS image."
    (out/'S3_source.txt').write_text(source+'\n')
    pd.DataFrame(examples).to_csv(out/'S3_example.csv',index=False)
    w=bsds[(bsds.noise_type=='fixed')&bsds.noise.isin([5,15,25])].pivot(index=['image','noise'],columns='method',values='test_mse')
    pair=(w.BMA_cs1-w['boost_early0.2']).dropna()
    ref=pd.read_csv(base/'S4.csv',float_precision='round_trip').set_index(['image','noise_numerator'])
    assert len(pair)==len(ref)==598
    np.testing.assert_allclose(pair.reindex(ref.index),ref.bma_minus_boost,atol=1e-14)
    ref['difference_x1000']=1000*pair.reindex(ref.index).to_numpy()
    ref.to_csv(out/'S4_pairs.csv')
    summary=ref.groupby(level='noise_numerator').difference_x1000.agg(
        pairs='size',boost_wins=lambda v:(v>0).sum(),median_x1000='median')
    summary.to_csv(out/'S4_summary.csv')
    curves=pd.read_csv(base/'S4a.csv',float_precision='round_trip')
    assert curves.groupby(['tree','pruning']).size().tolist()==[300]*12
    best=curves.loc[curves.groupby(['tree','pruning']).test_mse.idxmin()]
    best.to_csv(out/'S4a_descriptive_minima.csv',index=False)
    if not plots:return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out/'images.pdf') as pdf:
        for title,df in [('S1   OCT',oct_scores)]+[(f'S2   BSDS   ·   {k} noise {n:g}',x) for (k,n),x in bsds.groupby(['noise_type','noise'])]:
            groups=list(df.groupby('method'))
            fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
            ax.boxplot([z.test_mse for _,z in groups],orientation='horizontal',tick_labels=[m for m,_ in groups],
                       patch_artist=True,boxprops={'facecolor':'#D6E9EF'},medianprops={'color':BLUE,'linewidth':1.7},
                       flierprops={'markersize':2})
            ax.set(title=title,xlabel='Image-level test MSE');ax.grid(axis='x',alpha=.15);ax.invert_yaxis()
            pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(10,3.4),sharey=True,layout='constrained')
        for ax,(n,x) in zip(axs,ref.reset_index().groupby('noise_numerator')):
            ax.axhline(0,c='.45',lw=.7);ax.scatter(x.noiseless_image_sd,x.difference_x1000,s=8,color=BLUE,alpha=.6)
            ax.set(title=f'σ = {n}/255   ·   {len(x)} pairs',xlabel='Clean image SD')
        axs[0].set_ylabel('1,000 × (BMA MSE − Boost MSE)');fig.suptitle('S4   Paired BSDS comparisons')
        pdf.savefig(fig);plt.close(fig)
        fig,axs=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
        for col,(tree,df) in enumerate(curves.groupby('tree')):
            s=pd.read_csv(ROOT/f'results/single_{tree}.csv',float_precision='round_trip').sort_values('Prune threshold scalar')
            axs[0,col].plot(s.iloc[:,0],s['Test MSE'],'o-',ms=3,color=BLUE)
            axs[0,col].set(title=tree+'   ·   single tree',xlabel='Pruning scalar',ylabel='Test MSE')
            for b,g in df.groupby('pruning'):
                axs[1,col].plot(g.stage,g.test_mse,lw=1.1,label=f'{b:g}',ls='--' if b in [.09,.11] else '-')
            axs[1,col].set(title=tree+'   ·   boosting',xlabel='Learners',ylabel='Test MSE',yscale='log')
            axs[1,col].legend(ncol=2,fontsize=8)
        fig.suptitle('S4a   Astronaut   ·   dashed lines show additional sensitivity runs')
        pdf.savefig(fig);plt.close(fig)

def splits(work,out,plots):
    out.mkdir()
    base=work/'studies/splitting_rules/main_protocol/results'
    v=pd.read_csv(base/'common_replication_mse.csv')
    ix=['signal','n','L','model','noise_sd_ratio','rule']
    tab=v.groupby(ix).mse.agg(['size','mean','sem'])
    ref=pd.read_csv(base/'common_method_components.csv').set_index(ix).sort_index()
    assert (tab['size']==20).all() and len(tab)==2592
    np.testing.assert_allclose(tab['mean'],ref.mse,atol=1e-10)
    np.testing.assert_allclose(tab['sem'],ref.mse_mcse,atol=1e-10)
    np.testing.assert_allclose(ref.squared_bias+ref.variance,ref.mse,atol=1e-10)
    tab.to_csv(out/'test_mse.csv')
    w=v.pivot(index=ix[:-1]+['replication'],columns='rule',values='normalized_mse')
    diff=pd.DataFrame({a+'_minus_'+b:w[a]-w[b] for a,b in [('balance','adapt'),('balance4','adapt'),('balance4','balance')]})
    diff.groupby(level=list(range(5))).agg(['mean','sem']).to_csv(out/'paired.csv')
    low=pd.read_csv(base/'low_components.csv').rename(columns={'nominal_leaves_per_root':'L','method':'rule'})
    allrows=pd.concat([low[ix+['mse','squared_bias','variance','mse_mcse']],ref.reset_index().query('noise_sd_ratio > 0.1')[ix+['mse','squared_bias','variance','mse_mcse']]])
    assert len(allrows)==3168 and not allrows.duplicated(ix).any()
    allrows.to_csv(out/'all_capacities.csv',index=False)
    if plots:
        from .spherical_plots import plot_bias_variance
        plot_bias_variance(out, allrows)
