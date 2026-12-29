"""Figures S101–S109b and Table S57. Splitting rules across signals, sample sizes, capacities and noise levels."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    import numpy as np
    import pandas as pd
    from pypdf import PdfReader,PdfWriter
    from matplotlib import pyplot as plt
    paper.copy(report,out,["numerical/tableS57.csv","splitting/all_capacities.csv","splitting/test_mse.csv",
                           "splitting/paired.csv","synthesis/split_nine_signal.csv","synthesis/split_noise_interactions.csv"])
    df=pd.read_csv(out/"all_capacities.csv")
    pdf=PdfReader(report/"splitting/bias_variance.pdf")
    groups=list(df.groupby(["signal","noise_sd_ratio"]))
    assert len(groups)==len(pdf.pages)==27
    for i,((signal,rho),part) in enumerate(groups):
        if rho==.1:
            f=PdfWriter()
            f.add_page(pdf.pages[i])
            with (out/f"FigS{101+i//3}_{signal}.pdf").open("xb") as g:
                f.write(g)
    for suffix,src,field in [("a","split_nine_signal","noise_sd_ratio"),("b","split_noise_interactions","noise_high")]:
        d=pd.read_csv(out/(src+".csv"))
        d=d[d.contrast.isin(["balance_minus_adapt","balance4_minus_adapt"])]
        fig,axes=plt.subplots(4,4,figsize=(13,10),layout="constrained")
        for r,((model,contrast),part) in enumerate(d.groupby(["model","contrast"])):
            for ax,(n,h) in zip(axes[r],part.groupby("n")):
                ax.axhline(0,c=".5",lw=.8)
                for j,(noise,z) in enumerate(h.groupby(field)):
                    z=z.sort_values("L")
                    x=np.arange(len(z))
                    ax.errorbar(x+.075*(j-1),z["mean"],yerr=z.mcse,fmt="o-",capsize=2,ms=3,label=f"ρ = {noise:g}")
                    ax.set_xticks(x,z.L)
                if not r:ax.set_title(f"n = {n:,}")
                if ax==axes[r,0]:ax.set_ylabel(model+"\n"+contrast.replace("_"," "),fontsize=9)
                if r==3:ax.set_xlabel("Leaves per root")
                ax.tick_params(labelsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside lower center",frameon=False,fontsize=10,ncol=3)
        fig.suptitle(("Normalized MSE gap" if suffix=="a" else "Change in gap from ρ = 0.1")+" across nine signals ± paired MCSE")
        fig.savefig(out/f"FigS109{suffix}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    paper.study(__doc__, draw, ('splits',), plots=True)
