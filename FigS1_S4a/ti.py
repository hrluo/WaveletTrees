"""Translation-invariant Haar denoising by averaging all dyadic shifts.

This independent implementation uses no saved predictions or scores.
The exact program used for the reported TI fits is unavailable.
"""
import numpy as np


def split(x, step, axis):
    y = np.roll(x,-step,axis)
    return (x+y)/np.sqrt(2.), (x-y)/np.sqrt(2.)


def combine(lo, hi, step, axis):
    # Half the adjoint averages the two sampling phases in this direction.
    return (lo+hi+np.roll(lo-hi,step,axis))/(2*np.sqrt(2.))


def soft(x, t):
    return np.sign(x)*np.maximum(np.abs(x)-t,0.)


def threshold(x):
    # MAD of the finest diagonal coefficients, without subsampling.
    hh = split(split(x,1,1)[1],1,0)[1]
    sigma = np.median(np.abs(hh-np.median(hh)))/0.6744897501960817
    return sigma*np.sqrt(2*np.log(x.size))


def denoise(x, levels=4, cutoff=None):
    x = np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or levels<1 or any(d%2**levels for d in x.shape):
        raise ValueError('Use a finite image divisible on both axes by 2**levels')
    t = threshold(x) if cutoff is None else float(cutoff)
    if not np.isfinite(t) or t<0:
        raise ValueError('A finite nonnegative threshold is required')
    a = x
    details = []
    for j in range(levels):
        step = 2**j
        lo,hi = split(a,step,1)
        a,lh = split(lo,step,0)
        hl,hh = split(hi,step,0)
        details.append((step,soft(lh,t),soft(hl,t),soft(hh,t)))
    for step,lh,hl,hh in reversed(details):
        a = combine(combine(a,lh,step,0),combine(hl,hh,step,0),step,1)
    return a


def verify():
    """Cross-check against explicit decimation, inverse shifts and averaging."""
    def decimated(x, levels, t):
        if levels==0: return x
        a,b,c,d = x[::2,::2],x[::2,1::2],x[1::2,::2],x[1::2,1::2]
        ll = decimated((a+b+c+d)/2,levels-1,t)
        lh = soft((a+b-c-d)/2,t)
        hl = soft((a-b+c-d)/2,t)
        hh = soft((a-b-c+d)/2,t)
        z = np.empty_like(x)
        z[::2,::2],z[::2,1::2] = (ll+lh+hl+hh)/2,(ll+lh-hl-hh)/2
        z[1::2,::2],z[1::2,1::2] = (ll-lh+hl-hh)/2,(ll-lh-hl+hh)/2
        return z
    rng = np.random.default_rng(801)
    x = rng.normal(size=(32,48))
    x[4:18,7:21] += 5
    for levels in (1,2,3,4):
        target = np.zeros_like(x)
        for i in range(2**levels):
            for j in range(2**levels):
                z = decimated(np.roll(x,(i,j),(0,1)),levels,.73)
                target += np.roll(z,(-i,-j),(0,1))/4**levels
        val = denoise(x,levels,.73)
        np.testing.assert_allclose(target,val,atol=3e-14,rtol=0)
        np.testing.assert_allclose(denoise(x,levels,0),x,atol=3e-14,rtol=0)
        y = denoise(x,levels)
        np.testing.assert_allclose(denoise(np.roll(x,(7,-3),(0,1)),levels),np.roll(y,(7,-3),(0,1)),atol=3e-14,rtol=0)
        np.testing.assert_allclose(y.mean(),x.mean(),atol=3e-14,rtol=0)
        print(f'{levels} levels, {4**levels} shifts, maximum absolute error {np.max(abs(target-val)):.3g}')


if __name__=='__main__':
    verify()
