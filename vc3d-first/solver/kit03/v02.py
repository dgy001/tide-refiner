"""Sentry 0.2. Return a new same-grid TIFXYZ with an audit and a review list."""
from pathlib import Path
import sys,os,argparse,tempfile,time
import numpy as np,tifffile
import grid as g,pinio,sweep,safer,sentinel,corals,clearfull
from grid import require
ROOT=Path(__file__).resolve().parent
TAGS=('limit','repair')
def support(x):return x[...,0]>=0.
def geometry(x):
    return dict(shape=list(x.shape),valid=int(support(x).sum()),sha=g.digest(x))
def validate(x,y,mask):
    require(x.shape==y.shape and x.ndim==3 and x.shape[2]==3 and 2<=min(x.shape[:2]) and x.shape[0]*x.shape[1]<=1_000_000,'two registered 2D charts with at most one million grid addresses required')
    require(x.dtype==y.dtype==np.float32 and mask.dtype==np.bool_ and mask.shape==x.shape[:2],'float32 charts and aligned scope')
    require(np.array_equal(support(x),support(y)) and np.isfinite(x).all()and np.isfinite(y).all(),'finite registered charts with matching valid vertices')
    require(not np.any(mask&~support(x))and np.array_equal(x[~mask],y[~mask]),'a proposed edit lies outside the editable region')
def variant(x,y,mask,mode):
    validate(x,y,mask)
    require(mode in TAGS,'choose limit or repair')
    flags,initial=safer.check(x,y)
    base,trace=safer.admit_full(x,y)
    require(trace[0]==initial,'replicate active audit')
    if mode=='repair':
        t=corals.pairs(x)
        ids=corals.corners(x.shape[1],t[:,:2].astype(int))
        extra=np.zeros(mask.shape,bool)
        extra.ravel()[ids]=True
        extra&=mask
        q,search=sentinel.solve(x,y,base,extra,radius=4.,prize=60.,length=8.,other=.34,steps=8)
        n=int(extra.sum())
    else:
        q,search=sentinel.solve(x,y,base,steps=3)
        n=0
    validate(x,q,mask)
    return q,dict(raw=initial,rounds=trace,search=search,extra=n),flags
