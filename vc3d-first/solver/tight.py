"""Validate the modified chart against all of its other cells. Check endpoints only."""
import sys,time,os
from pathlib import Path
import numpy as np
import grid as g
from grid import require
from forge import compilecpp,ptr,I,P
from scipy.ndimage import minimum_filter
import pinio
FIELDS='moved cells denied cutoffs side orientation pairs new_same new_mixed existing max_strain min_dot min_cosine max_area deepening deeper max_motion flips closer hidden'.split()
CONFIG=(.24,.32,.52,1.90,.25)
def check(before,after,policy=CONFIG):
    require(g.sha(Path(__file__).parent/'windcheck/selfcross.cpp')=='c00976996670b277352db501b5cbe27b28ab7b984104dedfbe8f55b7055da5a5','windcheck pin')
    a=np.ascontiguousarray(before,dtype='<f4')
    b=np.ascontiguousarray(after,dtype='<f4')
    require(a.ndim==3 and a.shape[2]==3 and min(a.shape[:2])>=2 and a.shape==b.shape and a.size<=600000000,'mesh')
    for x in (a,b):
        require(np.isfinite(x).all() and x.max()<=1.e5 and x.min()>=-1.,'unbounded field')
    cfg=np.ascontiguousarray(policy,'f8')
    require(cfg.shape==(5,)and np.all(np.isfinite(cfg)),'admission parameters')
    flag=np.zeros(a.shape[:2],'u1');stats=np.zeros(20,'f8')
    lib=compilecpp('tight')
    k=lib.pin_audit;k.argtypes=[I,I,P,P,P,P,P];k.restype=I
    rc=k(*a.shape[:2],ptr(a),ptr(b),ptr(cfg),ptr(flag),ptr(stats))
    require(rc==0 and np.isfinite(stats).all(),'audit failed or support changed')
    return flag,dict(zip(FIELDS,stats[:len(FIELDS)].tolist()))

def admit_full(x,y,mode='fade'):
    require(x.dtype==y.dtype==np.float32 and x.shape==y.shape,'grid mismatch')
    current=y.copy()
    factor=np.ones(x.shape[:2],'f4')
    delta=y.astype(float)-x
    same=(x==y).all(2)
    trace=[]
    for it in range(28):
        mark,stat=check(x,current)
        trace.append(stat)
        if stat['denied']==0:
            require(not any(stat[k]for k in ('new_same','new_mixed','deeper','cutoffs','closer','hidden')),'missed intersection')
            return current,trace
        mask=(mark>0)&~same
        require(mask.any(),'missing violation')
        if it>=26:factor[:]=0.
        else:
            factor[mask]*=.72 if it<12 else 0.
            if mode=='fade':
                for _ in range(3):factor=np.minimum(factor,minimum_filter(factor,3,mode='nearest')+.30)
            elif mode!='local':raise ValueError(mode)
        current=(x+delta*factor[...,None]).astype('f4')
    raise ArithmeticError('audit failed')

