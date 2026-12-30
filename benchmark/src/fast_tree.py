"""Compiled evaluation of the binary adapt tree with fast-math disabled.

The implementation uses the same root assignment, three edge-midpoint
candidates, empirical Haar coefficients, stopping rules, leaf predictions
and soft-threshold reconstruction as the Python reference.
"""
from pathlib import Path
import sys, math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
import numpy as np
from numba import njit

@njit(cache=True)
def pair_sum(a):
    n=len(a)
    if n<8:
        result=-0.0
        for j in range(n):result+=a[j]
        return result
    if n<=128:
        accum=a[:8].copy()
        j=8
        while j<n-(n%8):
            for k in range(8):accum[k]+=a[j+k]
            j+=8
        result=((accum[0]+accum[1])+(accum[2]+accum[3]))+((accum[4]+accum[5])+(accum[6]+accum[7]))
        while j<n:result+=a[j];j+=1
        return result
    cut=n//2;cut-=cut%8
    return pair_sum(a[:cut])+pair_sum(a[cut:])

@njit(cache=True)
def normalized(v):
    return v/math.sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])

@njit(cache=True)
def edge_normal(a,b):
    return normalized(np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]))

@njit(cache=True)
def dot3(a,b):return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2]

@njit(cache=True)
def owners(X,normals):
    out=np.full(len(X),-1,np.int64)
    for i in range(len(X)):
        for j in range(20):
            if dot3(X[i],normals[j,0])>=-1e-12 and dot3(X[i],normals[j,1])>=-1e-12 and dot3(X[i],normals[j,2])>=-1e-12:
                out[i]=j;break
        if out[i]<0:raise ValueError('Unassigned sphere point')
    return out

@njit(cache=True)
def fit_arrays(X,y,root_vertices,root_normals,max_depth,min_points,sigma,tau):
    n=len(y);capacity=2*n+20
    verts=np.empty((capacity,3,3));normals=np.zeros((capacity,3))
    left=np.full(capacity,-1,np.int64);right=left.copy()
    counts=np.zeros(capacity,np.int64);depths=np.zeros(capacity,np.int64)
    means=np.zeros(capacity);coeffs=np.zeros(capacity)
    starts=np.zeros(capacity,np.int64);ends=starts.copy()
    order=owners(X,root_normals);perm=np.empty(n,np.int64);tmp=perm.copy()
    at=0
    for j in range(20):
        verts[j]=root_vertices[j];starts[j]=at
        for i in range(n):
            if order[i]==j:perm[at]=i;at+=1
        ends[j]=at
    stack=np.empty(capacity,np.int64)
    for j in range(20):stack[j]=19-j
    top=20;used=20
    while top:
        top-=1;node=stack[top];start=starts[node];end=ends[node];count=end-start;counts[node]=count
        yy=np.empty(count)
        for k in range(count):yy[k]=y[perm[start+k]]
        means[node]=pair_sum(yy)/count if count else 0.
        if depths[node]>=max_depth or count<=min_points:continue
        best_edge=-1;best_w=0.;best_nleft=0;best_normal=np.zeros(3)
        for edge in range(3):
            a=verts[node,edge];b=verts[node,(edge+1)%3];c=verts[node,(edge+2)%3]
            mid=normalized(a+b);normal=edge_normal(mid,c)
            nleft=0
            for k in range(start,end):
                if dot3(X[perm[k]],normal)>=-1e-12:nleft+=1
            nright=count-nleft
            if min(nleft,nright)<min_points:continue
            yl=np.empty(nleft);yr=np.empty(nright);il=0;ir=0
            for k in range(start,end):
                idx=perm[k]
                if dot3(X[idx],normal)>=-1e-12:yl[il]=y[idx];il+=1
                else:yr[ir]=y[idx];ir+=1
            w=math.sqrt(nleft*nright/count)*(pair_sum(yl)/nleft-pair_sum(yr)/nright)
            if abs(w)<=tau*sigma:continue
            if best_edge<0 or abs(w)>abs(best_w):
                best_edge=edge;best_w=w;best_normal=normal;best_nleft=nleft
        if best_edge<0:continue
        l=used;r=used+1;used+=2
        left[node]=l;right[node]=r;normals[node]=best_normal;coeffs[node]=best_w
        a=verts[node,best_edge];b=verts[node,(best_edge+1)%3];c=verts[node,(best_edge+2)%3];mid=normalized(a+b)
        verts[l,0]=a;verts[l,1]=mid;verts[l,2]=c
        verts[r,0]=mid;verts[r,1]=b;verts[r,2]=c
        il=start;ir=start+best_nleft
        for k in range(start,end):
            idx=perm[k]
            if dot3(X[idx],best_normal)>=-1e-12:tmp[il]=idx;il+=1
            else:tmp[ir]=idx;ir+=1
        perm[start:end]=tmp[start:end]
        starts[l]=start;ends[l]=start+best_nleft;starts[r]=ends[l];ends[r]=end
        depths[l]=depths[node]+1;depths[r]=depths[l]
        stack[top]=r;stack[top+1]=l;top+=2
    return normals[:used].copy(),left[:used].copy(),right[:used].copy(),counts[:used].copy(),means[:used].copy(),coeffs[:used].copy()

@njit(cache=True)
def predict_arrays(X,root_normals,normals,left,right,counts,means,coeffs,threshold,wavelet):
    roots=owners(X,root_normals);out=np.empty(len(X))
    for i in range(len(X)):
        node=roots[i];value=means[node]
        while left[node]>=0:
            l=left[node];r=right[node];go_left=dot3(X[i],normals[node])>=-1e-12
            if wavelet:
                w=coeffs[node];shrink=max(abs(w)-threshold,0.)
                w=shrink if w>=0 else -shrink
                n1=counts[l];n2=counts[r]
                if go_left:value+=w*math.sqrt(n2/((n1+n2)*n1))
                else:value-=w*math.sqrt(n1/((n1+n2)*n2))
            node=l if go_left else r
        out[i]=value if wavelet else means[node]
    return out


def install(m):
    root_vertices=np.array([m._vertices[list(f)] for f in m._faces])
    root_normals=np.array([[m._unit_edge_normal(v[j],v[(j+1)%3]) for j in range(3)] for v in root_vertices])
    class FastSpherePartitionerUH:
        def __init__(self,*,max_depth=5,min_points=10,method='balance',sigma=.01,tau=1.):
            if method!='adapt':raise ValueError('Compiled adapter supports only the binary adapt rule')
            self.max_depth,self.min_points,self.method,self.sigma,self.tau=max_depth,min_points,method,sigma,tau
        def fit(self,X,y):
            X=m._as_sphere_points(X);y=np.asarray(y,float)
            if y.shape!=(len(X),) or not np.isfinite(y).all():raise ValueError('Invalid response')
            self.n=len(y)
            self.arrays=fit_arrays(X,y,root_vertices,root_normals,self.max_depth,self.min_points,self.sigma,self.tau)
            return self
        def predict(self,X):
            X=m._as_sphere_points(X)
            return predict_arrays(X,root_normals,*self.arrays,0.,False)
        def predict_w(self,X,node_threshold_scalar=0.):
            if node_threshold_scalar<0:raise ValueError('Negative threshold')
            X=m._as_sphere_points(X)
            threshold=node_threshold_scalar*self.sigma*np.sqrt(2.*np.log(self.n))
            return predict_arrays(X,root_normals,*self.arrays,threshold,True)
    m.SpherePartitionerUH=FastSpherePartitionerUH
    return m
