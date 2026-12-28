"""Two unmarked whole-grid fits. Fits use only registered drafts and binary volume data."""
from pathlib import Path
import sys,time,os
import numpy as np
import grid as g,quadrefit,qresid,channel,snap_control
from grid import require
DIGEST={'full':'acff2b301ac76a17297800fd13f6ed0318c0cd0240e20daa7bf46fef63cb66c5','node':'57499ad11082963c03ba7f716a2c63f282c0a84ba0049aaddd8c524f1843b6dd'}
def weights(tag):
    f=Path(__file__).resolve().parent/('quad-'+tag+'.json')
    require(g.sha(f)==DIGEST[tag],'model hash')
    return g.read(f)
def correction(q,tag):
    model=weights(tag)
    u=q.solve(slash=1.)if tag=='full'else np.zeros(q.nn)
    names,X,sign=qresid.matrix(q,u,model['mode'])
    require(model['features']==names and model['sgn']==sign.tolist(),'feature schema')
    pred=qresid.prediction(model['slope'],X,names,sign)
    return qresid.correct(q,u,pred,gain=1.,sd=0.,clip=3.),q.surface(u)
def variants(x,m,v):
    a=x.copy();a[~m]=-1.
    n,ok=snap_control.directions(a)
    d=np.full(m.shape,np.nan,'f4')
    if ok.any():d[ok]=snap_control.centers(snap_control.profile(v,a[ok],n[ok]))
    for t,s in [('Snap1',1.),('Snap055',.55),('Snap15',1.5)]:
        q=x.copy()
        if ok.any():q[ok]+=snap_control.regularize(d,s)[ok,None]*n[ok]
        bad=ok&(q<0).any(2);q[bad]=x[bad]
        yield t,q
def volume(q,vol):
    vol.batch=max(1,100*2**20//vol.raw)
    ps=q.scan(vol);vol.cache.clear()
    return q.connect(ps)
def compute(x,y,m,v,primary=True):
    if not m.any():return x.copy()
    q=volume(quadrefit.Quad(x,y,m),v)
    result,_=correction(q,'full'if primary else'node')
    return result
