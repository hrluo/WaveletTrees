"""Figure S110 and Tables S60–S66. Random frames, controlled Galactic tilts and latitude bands."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

def draw(report, out):
    import pandas as pd
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    paper.copy(report,out,[f"numerical/tableS{i}.csv" for i in range(60,67)])
    paper.copy(report,out,["galactic","synthesis/frame_designs.csv","supplement/frames_fixed3.csv","supplement/frames_tuned.csv"])
    d=pd.read_csv(out/"frame_designs.csv")
    d=d[(d.grid=="tuned") & ~d.frame.isin(["F1","F2","F3"])]
    d=d.copy()
    d["longitude"]=d.frame.str.startswith("L45").astype(int)*45
    d["angle"]=d.frame.str.extract("T([0-9]+)",expand=False).fillna("0").astype(int)
    names={"boost":"Boost","rrb":"RR Boost","frechet_forest":"Fréchet Forest","frechet_boost":"Fréchet Boost"}
    with PdfPages(out/"FigS110.pdf") as book:
        for splits,angles in [(20,[0,30]),(1,[0,15,30,45])]:
            data=d[(d.method.isin(names)) & (d.replication<splits) & d.angle.isin(angles)]
            summary=data.groupby(["case_id","method","longitude","angle"]).mse.agg(["size","mean","sem"]).reset_index()
            assert summary["size"].eq(splits).all() and len(summary)==8*7*len(angles)
            summary.to_csv(out/f"tilts_{splits}_splits.csv",index=False)
            fig,axes=plt.subplots(4,2,figsize=(11,11),layout="constrained")
            for ax,(case,v) in zip(axes.flat,summary.groupby("case_id")):
                for i,((m,lon),s) in enumerate(v.groupby(["method","longitude"])):
                    ax.errorbar(s.angle+(i-3)*.56,s["mean"],yerr=s["sem"] if splits>1 else None,
                                fmt="D" if lon else "o",color=f"C{list(names).index(m)}",
                                label=f"{names[m]}, {lon}°",ms=4,capsize=2)
                ax.set_xticks(angles)
                ax.set_title(case.replace("_"," ").replace("spatial block","blocked"),fontsize=10)
                ax.set_ylabel("Test MSE")
                ax.set_xlabel("Tilt (degrees)")
            h,labels=axes[0,0].get_legend_handles_labels()
            fig.legend(h,labels,loc="outside lower center",ncol=4,frameon=False,fontsize=8)
            fig.suptitle("Galactic tilt    |    "+("20 matched splits ± MCSE" if splits==20 else "First split"))
            book.savefig(fig)
            plt.close(fig)
        angles=pd.read_csv(report/"galactic/haslam_13_angles.csv")
        fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
        for i,(method,s) in enumerate(angles.groupby(angles.columns[1])):
            ax.errorbar(s.angle+(i-2)*.8,s.mean_mse,yerr=s.mcse,fmt="o-",ms=3,capsize=2,label=method.replace("_"," "))
        ax.set(xticks=sorted(angles.angle.unique()),xlabel="Tilt (degrees)",ylabel="Test MSE (K²)",
               title="Blocked Haslam    |    Four matched splits ± MCSE")
        ax.legend(frameon=False)
        book.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    paper.study(__doc__, draw, ('frames',), plots=False)
