"""Figure 2. Spherical mesh refinement and four candidate split rules."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper

import argparse
import os
import numpy as np

def mesh(out):
    import matplotlib.pyplot as plt
    sys.path.insert(0,str(paper.SHARED/"models"))
    from reference_models import _vertices, _faces
    tri=[_vertices[list(t)] for t in _faces]
    fig=plt.figure(figsize=(11,6.5),layout="constrained")
    unit=lambda x:x/np.linalg.norm(x)
    for depth in range(3):
        ax=fig.add_subplot(2,3,depth+1,projection="3d")
        ax.view_init(21,34);ax.set_box_aspect((1,1,1));ax.set_axis_off()
        ax.set_proj_type("ortho")
        nxt=[]
        for a,b,c in tri:
            x,y,z=unit(a+b),unit(b+c),unit(c+a)
            nxt.extend([np.array(t) for t in [(a,x,z),(b,y,x),(c,z,y),(x,y,z)]])
            if (a+b+c)@np.array([.774,.522,.358])<-.1:continue
            for u,v in ((a,b),(b,c),(c,a)):
                t=np.linspace(0,1,30)[:,None];arc=u*(1-t)+v*t
                arc/=np.linalg.norm(arc,axis=1)[:,None]
                ax.plot(*arc.T,color="#185a78",lw=1.2-.27*depth)
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),title=f"{len(tri)} triangles")
        tri=nxt



    # A planar schematic of the same candidate constructions.
    grid=fig.add_gridspec(2,4)
    vertices=np.array([[0.,0.],[1.,0.],[.42,.77]])
    points=np.array([[.29,.12],[.39,.38],[.44,.15],[.54,.46],[.68,.19]])
    sides=[(vertices[j],vertices[(j+1)%3],vertices[(j+2)%3]) for j in range(3)]
    mids=[(a+b)/2 for a,b,c in sides]
    for j,(name,caption) in enumerate([("balance","1 candidate"),("balance4","1 candidate"),
                                        ("adapt","3 candidates"),("adapt_vertex","at most 3 per point")]):
        ax=fig.add_subplot(grid[1,j])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.plot(*np.vstack([vertices,vertices[0]]).T,c="#20455a",lw=1.4)
        ax.scatter(*points.T,color="#153643",s=20,zorder=3)
        lines=[]
        if j==1:
            lines=list(zip(mids,mids[1:]+mids[:1]))
        else:
            for i,(a,b,c) in enumerate(sides):
                if j==0 and i!=np.argmax([np.linalg.norm(v-u) for u,v,w in sides]): continue
                for foot in ([a+(b-a)*np.dot(p-a,b-a)/np.dot(b-a,b-a) for p in points] if j==3 else [mids[i]]):
                    lines.append((c,foot))
        for a,b in lines:
            ax.plot(*np.stack([a,b]).T,"--",color="#b3421e",lw=1 if j<3 else .7)
        ax.set_title(name+"\n"+caption,fontsize=11)
    fig.savefig(out/"Fig2.pdf")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    paper.inventory()
    a.output.mkdir(parents=True)
    os.environ.update(MPLBACKEND="Agg")
    mesh(a.output)
