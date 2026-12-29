"""Figures S93–S100 and Tables S49–S56. Bias, variance and response redraws. S93a has its own folder."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    import pandas as pd
    import numpy as np
    from matplotlib import pyplot as plt
    paper.copy(report,out,[f"numerical/tableS{i}.csv" for i in range(49,57)])
    paper.copy(report,out,["aligned","redraws"])
    for fig,tab in [(93,49),(94,50),(95,51),(96,52),(97,54),(98,55),(99,56),(100,56)]:
        data=pd.read_csv(out/f"tableS{tab}.csv")
        if tab<54:
            methods=[c[:-len("_squared_bias")] for c in data if c.endswith("_squared_bias")][:2]
            data=data.rename(columns=lambda c:c.removeprefix("first_minus_second_"))
            pairs=[(" minus ".join(methods),data)]
        elif tab<56:
            pairs=[(a+" minus "+b,p) for (a,b),p in data.groupby(["first","second"])]
        else:
            pairs=[("Prediction variance / noise variance" if fig==99 else "Fréchet minus wavelet",data)]
        chart,axes=plt.subplots(len(pairs),3,figsize=(12,4.5*len(pairs)),squeeze=False,layout="constrained")
        for row,(name,part) in enumerate(pairs):
            for ax,(rho,g) in zip(axes[row],part.groupby("noise_ratio")):
                g=g.sort_values("signal")
                assert len(g)==9
                y=np.arange(9)
                if fig==99:
                    ax.set_xscale("log")
                    for d,m in [(-.13,"wavelet"),(.13,"frechet")]:
                        ax.scatter(g[m+"_over_noise_variance"],y+d,label=m)
                else:
                    ax.axvline(0,c=".6",lw=.8)
                    fields=["difference"] if fig==100 else ["squared_bias","variance","mse"]
                    for i,m in enumerate(fields):
                        ax.errorbar(g[m],y+.21*(i-(len(fields)-1)/2),xerr=g[m+"_mcse"],
                                    fmt="o",ms=3.5,capsize=2,label=m.replace("_"," "))
                ax.set_yticks(y,g.signal)
                ax.invert_yaxis()
                ax.grid(axis="x",alpha=.18)
                ax.set_title(f"{name.replace('_',' ')}\nρ = {rho:g}",fontsize=10)
                ax.set_xlabel("Variance ratio" if fig==99 else "Paired difference ± MCSE")
            handles,labels=axes[row,0].get_legend_handles_labels()
        figlabels=["Fréchet" if item=="frechet" else item.replace("mse","MSE") for item in labels]
        chart.legend(handles,figlabels,loc="outside lower center",frameon=False,ncol=3,fontsize=9)
        chart.savefig(out/f"FigS{fig}.pdf")
        plt.close(chart)


if __name__ == "__main__":
    paper.study(__doc__, draw, ('designs',), plots=False)
