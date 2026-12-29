"""Fixed analytic fields motivated by Galactic morphology, independent of tree geometry."""
import numpy as np
from scipy.spatial.transform import Rotation
NAMES={1:'Warped bright belt',2:'Belt with multiscale clouds',3:'Filaments and regional texture'}

def sphere(rng,n):
    X=rng.normal(size=(n,3));return X/np.linalg.norm(X,axis=1)[:,None]

def cloud(X,lon,lat,long_sd,short_sd,tilt):
    c=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    e=np.array([-np.sin(lon),np.cos(lon),0.]);n=np.cross(c,e)
    across=-np.sin(tilt)*e+np.cos(tilt)*n
    # Elliptical spherical lobe. Near its center the specified widths are
    # tangent-plane Gaussian standard deviations; the formula is smooth globally.
    return np.exp((X@c-1)/long_sd**2-.5*(short_sd**-2-long_sd**-2)*(X@across)**2)

def raw_signal(X,signal):
    lon=np.arctan2(X[:,1],X[:,0]);lat=np.arcsin(np.clip(X[:,2],-1,1))
    center=.08*np.sin(2*lon)+.035*np.sin(5*lon+.3)
    width=.11+.035*(1+np.sin(lon-.4))/2
    amplitude=.7+5*np.exp((np.cos(lon-.6)-1)/.48**2)+2.5*np.exp((np.cos(lon+1.6)-1)/.65**2)
    background=.12+.025*X[:,0]+.02*X[:,1]*X[:,2]
    belt=amplitude*np.exp(-.5*((lat-center)/width)**4)
    if signal==1:
        return background+belt
    if signal==2:
        field=background+.55*belt
        # lon, lat, long width, short width, tangent tilt, amplitude (radians)
        for lo,la,a,b,t,h in [(-2.4,-.06,.42,.15,.3,3.),(-1.65,.08,.26,.09,-.6,5.),(-.6,-.08,.55,.16,.5,2.5),(.35,.12,.30,.10,-.4,7.),(1.1,-.12,.22,.08,.8,4.),(2.2,.10,.48,.12,-.5,3.5)]:
            field+=h*cloud(X,lo,la,a,b,t)
        return field
    if signal==3:
        field=background+.45*amplitude*np.exp(-.5*((lat-center)/.17)**2)
        for amp,phase,offset,width,focus in [(2.8,0.,.12,.065,.8),(2.,1.2,-.13,.085,-1.5),(1.5,-.6,.03,.11,2.1)]:
            curve=offset+.11*np.sin(2*lon+phase)+.04*np.sin(4*lon-phase)
            gate=.2+.8*np.exp((np.cos(lon-focus)-1)/.8**2)
            field+=amp*gate*np.exp(-.5*((lat-curve)/width)**2)
        envelope=np.exp(-.5*((lat-center)/.22)**2)*(.5+.5*np.tanh(3*np.cos(lon-.4)))
        field+=envelope*(.35*np.sin(7*lon+8*lat)+.20*np.cos(12*lon-9*lat))
        return field
    raise ValueError(signal)

