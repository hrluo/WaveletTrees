"""Correlation-normalized KRR kernels for unit vectors; one shared bandwidth grid."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import numpy as np
from scipy.special import jv
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT.parent / "frozen_inputs"
KERNELS = ("gaussian_chordal","matern32_chordal","matern52_chordal","matern32_intrinsic")
WIDTHS = np.array([.05,.1,.2,.3,.5,1.,2.,3.])
RIDGES = np.array([1e-6,1e-4,.01,.1,1.,10.])
TABLE_SIZE = 16385

def intrinsic_values(angles, order=32, panel=1.0):
    """Infinite spherical Matérn spectrum. Integrate its Poisson generating function.
    l(l+1)+kappa^2=(l+1/2)^2+b^2; the Laplace transform of t^2 J2(bt)
    is 3 b^2 / (s^2+b^2)^(5/2). Per-width scalar constants cancel on normalization.
    """
    angles = np.asarray(angles)
    edges = np.unique(np.r_[0., np.geomspace(1e-10, 1., 36), np.arange(1.,140.,panel),140.])
    nodes, weights = roots_legendre(order)
    t = ((edges[:-1,None]+edges[1:,None])/2 + np.diff(edges)[:,None]*nodes/2).ravel()
    w = (np.diff(edges)[:,None]*weights/2).ravel()
    q = np.exp(-t)
    b = np.sqrt(3/WIDTHS**2 - .25)
    numer = w * t**2 * np.exp(-t/2) * (-np.expm1(-2*t))
    masses = jv(2, b[:,None]*t[None,:]) * numer
    floor = (-np.expm1(-t))**2
    norm = masses @ (floor**(-1.5))
    out = np.empty((len(WIDTHS), len(angles)))
    for i in range(0,len(angles),128):
        a = angles[i:i+128]
        den = floor[:,None] + q[:,None]*(4*np.sin(a/2)**2)
        out[:,i:i+len(a)] = (masses @ (den**(-1.5))) / norm[:,None]
    return out

def make_table():
    angles = np.linspace(0., np.pi, TABLE_SIZE)
    values = intrinsic_values(angles)
    spline = CubicSpline(angles,values,axis=1,bc_type=((1,np.zeros(len(WIDTHS))),(1,np.zeros(len(WIDTHS)))))
    step = angles[1]
    # Horner coefficients in the local normalized coordinate (angle-angle_i)/step.
    table = np.ascontiguousarray(spline.c.transpose(2,1,0) * np.array([step**3,step**2,step,1.]))
    return table

@njit(cache=False)
def intrinsic_matrix(angles, table):
    out = np.empty_like(angles)
    n = table.shape[0]
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            x = angles[i,j]*(n/np.pi)
            k = min(int(x),n-1)
            f = x-k
            c = table[k]
            out[i,j] = ((c[0]*f+c[1])*f+c[2])*f+c[3]
    return out

def geometry(x,z):
    cos = x @ z.T
    np.clip(cos,-1.,1.,out=cos)
    angle = np.arccos(cos,out=cos)
    chord = 2*np.sin(.5*angle)
    return angle,chord

def gram(geo, kind, width_id, tables):
    angle, chord = geo
    width = WIDTHS[width_id]
    if kind == 3:
        return intrinsic_matrix(angle,tables[width_id])
    if kind == 0:
        return np.exp(-.5*(chord/width)**2)
    z = chord*((np.sqrt(3.) if kind==1 else np.sqrt(5.))/width)
    poly = (1+z) if kind == 1 else (1+z+z*z/3)
    return poly*np.exp(-z)

