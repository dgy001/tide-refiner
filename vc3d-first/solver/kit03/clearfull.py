"""Use a distinct intersection test and count pairs with measurable separation."""
from pathlib import Path
import sys,os,time
import numpy as np
import grid as g,sweep
from grid import require
from forge import compilecpp,I,P,ptr
NAMES='old now added removed deeper old_length new_length apart near_added disagreement old_wind new_wind ambiguous strong missed false_new near extra_length worsened improved'.split()
def table(x,y):
    q=np.ascontiguousarray(x,'<f4');r=np.ascontiguousarray(y,'<f4')
    require(np.isfinite(q).all() and np.isfinite(r).all()and q.ndim==3 and q.shape==r.shape and q.shape[-1]==3
        and np.array_equal(q[...,0]>=0,r[...,0]>=0),'valid charts')
    fun=compilecpp('clearfull').measure_axis
    fun.argtypes=[I,I,P,P,P];fun.restype=I
    val=np.zeros(64,'f8')
    require(fun(*q.shape[:2],ptr(q),ptr(r),ptr(val))==0,'axis audit')
    return {group:dict(zip(NAMES,v.tolist()))for group,v in zip(('same','mixed','native'),val[:60].reshape(3,20))}
def pairs(data):
    x=np.ascontiguousarray(data,'<f8')
    require(x.ndim==4 and x.shape[1:]==(2,3,3) and np.isfinite(x).all(),'two triangles')
    fun=compilecpp('clearfull').twins
    fun.argtypes=[I,P,P];fun.restype=I
    dest=np.zeros((len(x),4),'f8')
    require(fun(len(x),ptr(x),ptr(dest))==0,'test pairs')
    return dest
def tests():
    rng=np.random.default_rng(2035)
    v=rng.normal(0,8,(100000,2,3,3))+[1700.,2000.,3500.]
    a=pairs(v)
    require(((a[:,0]<0)==(a[:,1]>0)).all(),'separation versus clipping')
    k=a[:,2]==1
    require(np.max(abs(a[k,1]-a[k,3]))<1e-7,'segment')
    b=pairs(v[:,::-1,::-1])
    require(np.max(abs(a[:,:2]-b[:,:2]))<1.e-7,'ordering')
    print('cross-check',len(a),int(k.sum()),int((a[:,1]>0.).sum()),np.max(abs(a[k,1]-a[k,3])))
    former=np.array([[[0,0,0],[4,0,0],[0,4,0]],[[1.,1.,-1.],[1.,1.,1.],[2.,2.,0.]]])
    data=np.stack([former,former,former,former,former])
    data[1,1,:,2]+=3
    data[2,1,:,2]=0.
    data[3,1,:,2]+=1.
    data[4,1,:,2]+=.001
    res=pairs(data)
    require(abs(res[0,1]-np.sqrt(2.))<1e-8 and (res[1:4,1]==0.).all()and res[4,1]>1.,'known intersections')
