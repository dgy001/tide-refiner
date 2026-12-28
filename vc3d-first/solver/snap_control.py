"""Numerical adaptation of Erwin Nieuwlaar's snap_meshes.py (MIT).
Keep the original normal sign, tie selection, rounding and smoothing. Use
the same local block reader as Pin in place of zarr multiprocessing.
"""
from pathlib import Path
import warnings,sys
import numpy as np
from scipy import ndimage as ndi
from grid import require
def directions(a):
    p=a.astype('f8')
    ok=p[...,0]>=0
    def tangent(k):
        d=np.diff(p,axis=k)
        v=ok.swapaxes(0,k)
        step=d.swapaxes(0,k)
        good=v[1:]&v[:-1]
        t=np.zeros_like(p).swapaxes(0,k)
        delta=step*good[...,None]
        t[1:]+=delta;t[:-1]+=delta
        den=np.zeros_like(v,'i4')
        den[1:]+=good;den[:-1]+=good
        return (t/np.maximum(1,den)[...,None]).swapaxes(0,k)
    n=np.cross(tangent(1),tangent(0))
    size=np.linalg.norm(n,axis=2)
    return (n/np.maximum(1.e-6,size)[...,None]).astype('f4'),ok&(size>1.e-6)
def profile(vol,point,n,radius=15):
    s=np.arange(-radius,radius+1,dtype='f4')
    v=point.astype('f4')[:,None,::-1]+n.astype('f4')[:,None,::-1]*s[None,:,None]
    x=v.reshape(-1,3)
    ok=(x>=0).all(1)&(x<np.array(vol.shape,dtype=float)-.5).all(1)
    ix=np.flatnonzero(ok)
    q=np.rint(x[ix]).astype('i4')
    ids=np.ravel_multi_index(tuple((q//vol.chunks).T),vol.mshape)
    order=np.argsort(ids,kind='stable')
    out=np.zeros(len(x),'u1')
    for group in np.split(order,1+np.where(np.diff(ids[order])!=0)[0]):
        if not len(group):continue
        page=vol.block(int(ids[group[0]]))
        if page is None:continue
        vals=page.reshape(vol.chunks)[tuple((q[group]%vol.chunks).T)]
        out[ix[group]]=vals>0
    return out.reshape(len(v),len(s))
def centers(p):
    m=p.shape[1]//2
    q=p.astype('i2')
    changes=np.diff(np.pad(q,((0,0),(1,1))),axis=1)
    j,r=np.where(changes>0);k,t=np.where(changes<0)
    require(np.array_equal(j,k),'mismatched intervals')
    z=r+t-1-2*m
    seq=np.lexsort((r,abs(z),j))
    d=np.full(len(p),np.nan,'f4')
    if not len(seq):return d
    hit=seq[np.r_[True,np.diff(j[seq])!=0]]
    selected=j[hit]
    base=z[hit]*.5
    at=np.clip(np.rint(base+m),1,2*m-1).astype(int)
    blur=ndi.convolve1d(q,[1,2,1],axis=1,mode='constant')
    a,b,c=(blur[selected,at+k].astype(float)for k in [-1,0,1])
    den=a+c-2*b
    shift=np.divide(.5*(a-c),den,out=np.zeros_like(den),where=den!=0.)
    d[selected]=np.where(abs(shift)>.5,base,.5*(base+at-m+shift))
    return d
def normalized(a,sigma):
    good=np.isfinite(a)
    v=ndi.gaussian_filter(np.where(good,a,0.).astype('f4'),sigma)
    s=ndi.gaussian_filter(good.astype('f4'),sigma)
    return np.divide(v,s,out=np.full_like(v,np.nan),where=s>1.e-3)
def regularize(d,sigma):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(np.lib.stride_tricks.sliding_window_view(np.pad(d,2,constant_values=np.nan),(5,5)),axis=(2,3))
    x=np.where(abs(d-med)>6.,np.float32(np.nan),d)
    fill=normalized(x,max(1.,sigma))
    z=normalized(np.where(np.isfinite(x),x,fill),sigma)
    return np.where(np.isfinite(z)&np.isfinite(fill),np.clip(z,-15.,15.),0.)
def proposals(a,v,settings=(1.,.55,.3,1.5)):
    n,ok=directions(a)
    y=profile(v,a[ok],n[ok])
    d=np.full(a.shape[:2],np.nan,'f4')
    d[ok]=centers(y)
    result={}
    for sigma in settings:
        amt=regularize(d,sigma)
        z=a.copy()
        z[ok]+=amt[ok,None]*n[ok]
        require(np.all(z[ok]>=0.),'correction outside coordinates')
        result['snap%g'%sigma]=z
    return result,dict(n=n,raw=d,ok=ok,samples=y)

