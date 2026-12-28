"""Local one-click mesh correction. This module does not load a reference mesh."""
from pathlib import Path
from time import perf_counter
import numpy as np
import grid as g
from grid import require
import beam,arcfit,pinio,brush,decision,tight,hook,snap_control,stratum
from bearing import estimate
from scipy.ndimage import minimum_filter
BASE=('Input','Gaussian','SnapLocal','SnapBind','SnapHook')
TRIALS=('Beam','BeamHook','Arc','Pin')
SLOPE='78fc7d14e5a49d3eeb86473a88fc08e720c4dd17c035ae7fb90f040e78f22054'
def weights(path=None):
    path=Path(path) if path else Path(__file__).with_name('arc-slope.json')
    require(g.sha(path)==SLOPE,'weights changed')
    return g.read(path)
def snap(x,mask,vol):
    """Compute the common proposal once. Keep a vertex if it would leave positive XYZ."""
    cut=x.copy();cut[~mask]=-1.
    n,ok=snap_control.directions(cut)
    d=np.full(cut.shape[:2],np.nan,'f4')
    y=x.copy()
    if not ok.any():return y,0
    d[ok]=snap_control.centers(snap_control.profile(vol,cut[ok],n[ok]))
    a=snap_control.regularize(d,.30)
    y[ok]+=a[ok,None]*n[ok]
    outside=ok&(y<0).any(2)
    y[outside]=x[outside]
    require(np.isfinite(y).all()and np.array_equal(y[...,0]>=0,x[...,0]>=0),'snap support')
    return y,int(outside.sum())
def admit(x,hint,tile):
    # Local fade schedule from beam_guard.admit, with a full-grid audit at every step.
    a=pinio.extract(x,hint)
    require(np.array_equal(a[...,0]>=0,tile[...,0]>=0)and tile.dtype==np.float32,'edit support')
    delta=tile.astype('f8')-a
    scale=np.ones_like(a[...,0])
    same=(a==tile).all(2);cur=tile.copy()
    s,t=pinio.sections(x.shape,hint)
    for it in range(28):
        flags,log=tight.check(x,pinio.merge(x,hint,cur))
        if log['denied']==0:
            require(not any(log[k]for k in ('new_same','new_mixed','deeper','cutoffs','closer','hidden')),'missed witness')
            return cur,it+1
        bad=np.zeros(scale.shape,'u1');bad[t]=flags[s]
        mask=(bad>0)&~same
        require(mask.any(),'inconsistent gate')
        if it>=26:scale[:]=0.
        else:
            scale[mask]*=.72 if it<12 else 0.
            for _ in range(3):scale=np.minimum(scale,minimum_filter(scale,3,mode='nearest')+.30)
        cur=(a+delta*scale[...,None]).astype('f4')
    raise ArithmeticError('audit failed')
def recover(x,hint,f,cur,target):
    info=dict(tried=False,kept=False)
    if f.good and decision.point_error(cur,f.q)>1.35:
        tile,note=hook.refine(x,hint,f,cur,target)
        info.update(tried=True,calls=note['calls'],iterations=note['admission'])
        if decision.point_error(tile,f.q)<decision.point_error(cur,f.q):
            info['kept']=True
            return tile,info
    return cur,info
def inputs(x,y,hint,q):
    return brush.Frame(pinio.extract(x,hint),q),pinio.extract(y,hint)
def local(a,b):
    r=brush.norm(np.moveaxis(np.indices(a.shape[:2]),0,2)-pinio.PAD)
    taper=np.clip((10.5-r)/2.,0.,1.)
    return (a+(b.astype(float)-a)*taper[...,None]).astype('f4')
def solve(x,hint,f,guide,profiles,model,methods=BASE+TRIALS):
    """Only observable quantities. The caller may supply a binary-volume profile cache."""
    want=set(methods)
    require(want and not want.difference(BASE+TRIALS),'method')
    out={};log={};start=perf_counter()
    def save(name,tile,extra=None,ts=None):
        if name not in want:return
        if ts is None:ts=start
        require(tile.dtype==np.float32 and np.isfinite(tile).all()and np.array_equal(tile[...,0]>=0,f.ok),'support changed')
        log[name]=dict(seconds=perf_counter()-ts,sha=g.digest(tile),**(extra or {}))
        out[name]=tile
    save('Input',f.tile)
    if 'SnapLocal'in want:
        ts=perf_counter()
        a,n=admit(x,hint,local(f.tile,guide))
        save('SnapLocal',a,dict(fade=n),ts)
    if not f.good:
        for tag in methods:
            if tag not in out:save(tag,f.tile,dict(abstention='no stable local projection'))
        return out,log
    if 'Gaussian'in want:
        ts=perf_counter()
        a,n=admit(x,hint,f.emit(np.zeros_like(f.a),bind=1.8))
        save('Gaussian',a,dict(fade=n),ts)
    def pair(first,last,tile,ts):
        cur,n=admit(x,hint,tile)
        save(first,cur,dict(fade=n),ts)
        if last in want:
            z,detail=recover(x,hint,f,cur,tile)
            save(last,z,dict(fade=n,**detail),ts)
    if want.intersection(('SnapBind','SnapHook')):
        ts=perf_counter()
        taper=np.clip((10.5-f.r)/2.,0.,1.)*f.region
        disp=(guide.astype(float)-f.a)*taper[...,None]
        pair('SnapBind','SnapHook',f.emit(disp,bind=1.8),ts)
    if want.intersection(('Beam','BeamHook')):
        ts=perf_counter()
        fit=beam.Fit(f,guide,profiles,extent=10.5)
        pair('Beam','BeamHook',f.emit(fit.solve(marker=1.8),bind=1.8),ts)
    if want.intersection(('Arc','Pin')):
        ts=perf_counter()
        v,idx,names,X=arcfit.features(f,guide,profiles)
        require(names==model['features'],'feature order')
        z=arcfit.correct(f,v,idx,estimate(model['slope'],X,names),**model['settings'])
        pair('Arc','Pin',z,ts)
    require(set(out)==want,'solver')
    return out,log
