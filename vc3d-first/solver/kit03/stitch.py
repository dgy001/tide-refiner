"""Shared-vertex margin and extended component census for TIFXYZ edits."""
from pathlib import Path
import numpy as np,sys,os,time
import grid as g
from grid import require
import corals,nearby,tight,tightseek
def rays(z,ids):
    p=z.reshape(-1,3)[ids].astype(float)
    match=ids[:,0,:,None]==ids[:,1,None,:]
    require(np.all(match.sum((1,2))==1),'single anchor only')
    j=np.arange(len(match))
    a,i,k=np.nonzero(match)
    require(np.all(a==j),'anchor order')
    org=p[j,0,i]
    first=np.stack([p[j,0,(i+t)%3]-org for t in (1,2)],axis=1)
    second=np.stack([org-p[j,1,(k+t)%3]for t in (1,2)],axis=1)
    d=np.concatenate([first,second],1)
    return d/np.maximum(1.e-12,np.linalg.norm(d,axis=2,keepdims=True))
def cone(z,ids):
    if not len(ids):return np.empty(0)
    d=rays(z,ids)
    ax=[d[:,k]for k in range(4)]
    ax.extend(d[:,k]+d[:,j]for k in range(4)for j in range(k))
    for k in range(4):
        a,b,c=d[:,k],d[:,(k+1)%4],d[:,(k+2)%4]
        h=np.cross(a-b,a-c)
        ax.extend([h,-h])
    n=np.stack(ax,axis=1)
    n/=np.maximum(1.e-12,np.linalg.norm(n,axis=2,keepdims=True))
    return np.maximum(0.,np.matmul(n,d.swapaxes(1,2)).min(2).max(1))
def anchor_mask(width,t):
    ids=corals.corners(width,t[:,:2].astype(int))
    same=(ids[:,0,:,None]==ids[:,1,None,:]).sum((1,2))
    require(np.all(same<2),'shared edge')
    return ids,same>0
def extended(x,z,wide=None,edge=None):
    if wide is None:wide=corals.pairs(x,z)
    a=nearby.pairs(x,z) if edge is None else edge.copy()
    ix,shared=anchor_mask(x.shape[1],a)
    # For group clearance only. Both common units have threshold 1.
    # Store in units of .10 voxel, so that old component criteria still apply.
    for j,v in enumerate((x,z)):
        ang=cone(v,ix[shared])
        require(not np.any((ang>1.e-8)&(a[shared,2+j]>1.e-8)),'inconsistent common-vertex crossing')
        a[shared,4+j]=ang*20.
    return np.vstack([wide,a])
def solve(x,y,scope,mode='repair'):
    start,trace=tight.admit_full(x,y)
    n=0
    if mode=='limit':
        z,stats=tightseek.solve(x,y,start,steps=3)
    else:
        extra=np.zeros_like(scope)
        for t in (corals.pairs(x),nearby.pairs(x)):
            ids=corals.corners(x.shape[1],t[:,:2].astype(int))
            extra.ravel()[ids]=True
        extra&=scope
        n=int(extra.sum())
        rad,prize,price,other,steps={'repair':(4.,60.,8.,.34,8),'wide':(6.,160.,15.,.34,9),
              'light':(2.,30.,4.,.34,7)}[mode]
        z,stats=tightseek.solve(x,y,start,extra,radius=rad,prize=prize,length=price,other=other,steps=steps)
    require(np.array_equal(z[~scope],x[~scope]),'changed outside scope')
    return z,dict(trace=trace,search=stats,n=n)
