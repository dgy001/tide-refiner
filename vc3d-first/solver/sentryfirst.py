"""A two-order merge for two registered 20-voxel TIFXYZ charts. No truth data or point requests."""
import os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.ndimage import distance_transform_edt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'kit03'))
import grid as g,pinio,tight,protect,stitch,truss,corals,knot,v02
from grid import require
from scipy.ndimage import minimum_filter
def two(x,base,y):
    # Limit the desired change against both the raw and already repaired charts.
    z=y.copy()
    delta=y.astype(float)-base;scale=np.ones(y.shape[:2],'f8')
    for i in range(42):
        f,a=tight.check(base,z)
        h,b=tight.check(x,z)
        if not(a['denied']or b['denied']):return z
        mask=((f|h)!=0)&(base!=z).any(2)
        require(mask.any(),'no editable violations')
        if i>=40:scale[:]=0.
        else:
            scale[mask]*=.69 if i<12 else 0.
            for _ in range(3):scale=np.minimum(scale,minimum_filter(scale,3,mode='nearest')+.30)
        z=(base+delta*scale[...,None]).astype('f4')
    raise ValueError('dual gate')
def key(ledger,y,q):
    _,hit,sep,r=ledger.assess(q)
    score=(-r['n_sep'],-r['n_free'],r['n_num'],-r['a_sep'],-r['a_free'],r['a_num'],float(np.sum((q.astype('f8')-y)**2)))
    return score,hit,sep
def combine(x,y,scope,joint,then):
    ledger=knot.Ledger(x,scope)
    options=[joint,then]
    metrics=[key(ledger,y,a)for a in options]
    selected=min(range(2),key=lambda i:metrics[i][0]);other=1-selected
    best=options[selected];alt=options[other]
    score,hit,sep=metrics[selected];_,h,s=metrics[other]
    need=ledger.eligible&((hit&~h)|(~sep&s))
    rec=dict(choice=('Joint','Two')[selected],attempts=0,steps=0)
    if need.any():
        # Keep surviving improvements of the alternate order near the source witnesses.
        target=np.zeros_like(scope)
        target.ravel()[ledger.ids[need].ravel()]=True
        dist=distance_transform_edt(~target)
        for width in (3.,7.,1.):
            mix=np.clip((width+2.-dist)*.5,0.,1.)*scope
            z=(best+(alt.astype(float)-best)*mix[...,None]).astype('f4')
            v=truss.retract(x,best,z)
            candidate=key(ledger,y,v)[0]
            rec['attempts']+=1
            if candidate<score:
                best=v;score=candidate;rec['steps']+=1
    protect.validate(x,best,scope)
    require(not tight.check(x,best)[1]['denied'],'merge audit')
    return best,rec
def first(x,y,scope):
    protect.validate(x,y,scope)
    if not scope.any():return x.copy(),dict(choice='Empty',steps=0,attempts=0)
    joint=protect.variant(x,y,scope,'joint')[0]
    restored=protect.variant(x,x,scope,'joint')[0]
    then=two(x,restored,joint)
    return combine(x,y,scope,joint,then)
