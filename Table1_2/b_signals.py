"""Prespecified synthetic signals; no fitted results enter their construction."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'src'))
from models import load_models

NAMES={1:'Sharp oblique bands',2:'Bands and multiscale caps',3:'Sparse rotated spherical Haar atoms'}

def unit(x):
    x=np.asarray(x,dtype=float)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def sphere(rng,n):return unit(rng.normal(size=(n,3)))

def geometry():
    m=load_models()
    atoms=[]
    rng=np.random.default_rng(703190)
    for j,(depth,amp) in enumerate(zip([0,0,1,1,1],[1.,-.9,.8,-.7,.6])):
        v=m._vertices[list(m._faces[[0,7,11,15,18][j]])].copy()
        for d in range(depth):
            a,b,c=np.roll(v,-((j+d)%3),axis=0)
            midpoint=unit(a+b)
            v=np.array([a,midpoint,c]) if j%2==0 else np.array([midpoint,b,c])
        a,b,c=np.roll(v,-(j%3),axis=0)
        midpoint=unit(a+b)
        left=np.array([a,midpoint,c]);right=np.array([midpoint,b,c])
        pl=m.spherical_triangle_area(*left)/(4*np.pi)
        pr=m.spherical_triangle_area(*right)/(4*np.pi)
        atoms.append(dict(vertices=v.tolist(),left=left.tolist(),right=right.tolist(),
                          probability_left=pl,probability_right=pr,amplitude=amp,
                          rotation=Rotation.random(random_state=rng).as_matrix().tolist(),depth=depth))
    return atoms

def triangle_mask(X,v):
    a,b,c=np.asarray(v)
    return np.logical_and.reduce([np.sum(X*unit(np.cross(u,w)),axis=1)>=-1e-12 for u,w in [(a,b),(b,c),(c,a)]])

def raw_signal(X,signal,atoms):
    if signal==1:
        normals=unit([[1.,.4,-.3],[-.2,1.,.7],[.6,-.5,1.]])
        return sum(a*(np.abs(X@n)<w) for n,w,a in zip(normals,[.10,.15,.20],[1.8,-1.4,1.0]))+.1*(X[:,0]+.5*X[:,1]*X[:,2])
    if signal==2:
        normals=unit([[1.,.4,-.3],[-.2,1.,.7]])
        centers=unit([[.3,.8,.5],[-.6,.6,-.4],[.1,-.5,.86]])
        f=1.3*np.where(X@normals[0]>.10,1.,-1.)+.9*(np.abs(X@normals[1])<.15)
        for center,r,a in zip(centers,[.30,.45,.60],[1.8,-1.4,1.]):f+=a*(X@center>np.cos(r))
        return f+.1*(X[:,0]+.5*X[:,1]*X[:,2])
    if signal==3:
        f=np.zeros(len(X))
        for atom in atoms:
            Z=X@np.asarray(atom['rotation']).T
            inside=triangle_mask(Z,atom['vertices'])
            left=np.asarray(atom['left']);normal=unit(np.cross(left[1],left[2]))
            go_left=np.sum(Z*normal,axis=1)>=-1e-12
            pl,pr=atom['probability_left'],atom['probability_right']
            f+=atom['amplitude']*(np.sqrt(pr/(pl*(pl+pr)))*(inside&go_left)-np.sqrt(pl/(pr*(pl+pr)))*(inside&~go_left))
        return f
    raise ValueError(signal)

