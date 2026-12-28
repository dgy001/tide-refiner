"""Constrained search within a verified proposal. Optional small repairs of existing contacts."""
from pathlib import Path
import numpy as np,time,sys,os,ctypes as c
import grid as g,safer as sentry,sweep
from grid import require
from forge import compilecpp,I,P,ptr
def solve(x,y,start,extra=None,*,radius=0.,prize=0.,length=0.,other=.3,steps=3):
    xyz=[np.ascontiguousarray(q,'<f4')for q in (x,y,start)]
    a,b=xyz[:2];q=xyz[2].copy()
    for t in (a,b,q):
        require(t.shape==a.shape and t.ndim==3 and t.shape[2]==3 and
                np.array_equal(t[...,0]>=0.,a[...,0]>=0.)and np.isfinite(t).all(),'charts')
    active=(q!=b).any(2).astype('u1')
    if extra is not None:
        require(extra.shape==active.shape and not np.any(extra&(a[...,0]<0.)),'outside mask')
        active[extra]|=2
    p=np.array([radius,prize,length,other,steps],'f8')
    require(np.isfinite(p).all()and np.min(p)>=0. and radius<=15. and 1<=steps<=20 and int(steps)==steps,'limits')
    prev=sentry.check(a,q)[1]
    require(not prev['denied'],'initial admission')
    if not np.any(active):return q,{}
    stats=np.zeros(32,'f8')
    k=compilecpp('sentinel').pin_adjust
    k.argtypes=[I,I,P,P,P,P,P,P];k.restype=I
    code=k(*a.shape[:2],ptr(a),ptr(b),ptr(q),ptr(active),ptr(p),ptr(stats))
    require(code==0,'constrained solver status '+str(code))
    post=sentry.check(a,q)[1]
    require(not any(post[k]for k in ('denied','new_same','new_mixed','deeper','cutoffs','closer','hidden')),'global audit mismatch')
    require(not ((q!=start).any(2)&(active==0)).any(),'unexpected move')
    return q,dict(train=p.tolist(),values=stats[:5+int(steps)].tolist(),audit=post)
