"""Validate the modified chart against all of its other cells. Check endpoints only."""
import sys,time,os
from pathlib import Path
import numpy as np
import grid as g
from grid import require
from nearest import compilecpp,ptr,I,P
from scipy.ndimage import minimum_filter
import pinio
FIELDS='moved cells denied cutoffs side orientation pairs new_same new_mixed existing max_strain min_dot min_cosine max_area deepening deeper max_motion flips'.split()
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
    lib=compilecpp('sentry')
    k=lib.pin_audit;k.argtypes=[I,I,P,P,P,P,P];k.restype=I
    rc=k(*a.shape[:2],ptr(a),ptr(b),ptr(cfg),ptr(flag),ptr(stats))
    require(rc==0 and np.isfinite(stats).all(),'audit failed or support changed')
    return flag,dict(zip(FIELDS,stats[:len(FIELDS)].tolist()))
def admit(raw,hint,tile,*,mode='fade',policy=CONFIG):
    # Endpoint audit is independent of the displacement source. Only roll back
    # flagged vertices and attenuate close neighbors. Re-evaluate each update.
    a=pinio.extract(raw,hint)
    require(np.array_equal(tile[...,0]>=0,a[...,0]>=0)and tile.dtype==np.float32,'edit support')
    delta=tile.astype('f8')-a
    factor=np.ones_like(a[...,0])
    same=(a==tile).all(2)
    current=tile.copy()
    trace=[]
    for it in range(28):
        flags,log=check(raw,pinio.merge(raw,hint,current),policy)
        trace.append(log)
        if log['denied']==0:
            require(not any(log[k] for k in ('new_same','new_mixed','deeper','cutoffs')),'missed witness')
            return current,trace
        s,t=pinio.sections(raw.shape,hint)
        bad=np.zeros(factor.shape,'u1')
        bad[t]=flags[s]
        mask=(bad>0)&~same
        require(mask.any(),'inconsistent gate')
        if it>=26:factor[:]=0.
        else:
            factor[mask]*=.72 if it<12 else 0.
            if mode=='fade':
                for _ in range(3):
                    cap=minimum_filter(factor,size=3,mode='nearest')
                    factor=np.minimum(factor,cap+.30)
            elif mode!='local':raise ValueError(mode)
        current=(a+delta*factor[...,None]).astype('f4')
    raise ArithmeticError('audit did not settle')
def selftest():
    # Two separate, nonadjacent panels intersect only if one moves. A surface
    # must not be approved merely because the other panel lies outside the tile.
    a=np.full((65,77,3),-1.,dtype='f4')
    y,x=np.indices((13,13))
    a[15:28,15:28]=np.stack([20.*x+100,20.*y+100,np.full_like(x,200)],2)
    u,v=np.indices((3,5))
    a[49:52,58:63]=np.stack([20.*v+184,np.full_like(v,212),u*8.+201.3],2)
    hint=np.array([21,21])
    start=pinio.extract(a,hint)
    same,first=check(a,a);require(not same.any()and first['moved']==0,'identity')
    b=start.copy();b[18:23,18:23,2]+=6.
    flag,met=check(a,pinio.merge(a,hint,b))
    require(met['new_same']>0 and met['new_mixed']>0 and met['denied']>0,'missed stationary obstruction')
    require(check(start,b)[1]['denied']==0,'cropped guard should miss obstruction')
    z,trace=admit(a,hint,b)
    require(trace[-1]['new_same']==trace[-1]['new_mixed']==trace[-1]['denied']==0,'failed rollback')
    require(not np.array_equal(start,z),'entire edit discarded')
    f=start.copy()
    f[20,20,0]-=35.
    tag,report=check(start,f)
    require(report['side'] and report['flips']and report['cutoffs'],'missing metric violations')
    f=start.copy();f[20,20]=-1
    try:check(start,f)
    except ValueError:pass
    else:raise AssertionError('accepted a hole')
    v=start.copy();v[20,20,2]+=.9
    require(check(start,v)[1]['denied']==0,'small deformation')
    print('endpoint tests passed, initial added',met['new_same'],met['new_mixed'],'audit rounds',len(trace),'residual',trace[-1]['denied'])
if __name__=='__main__':
    sys.addaudithook(g.deny);selftest()

