"""One-point proposals. Inputs are an existing mesh, local evidence, a coarse hint and one XYZ."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import idct
from pathlib import Path
import time
import grid as g,basis,brush,pinio,sentry,stratum
from grid import require
from bearing import estimate
from nearest import Index
STEPS=np.array([-12.,-8.,-6.,-4.,-3.,-2.,-1.,0.,1.,2.,3.,4.,5.,6.,8.,10.,12.,14.,16.,19.,22.,26.,30.,34.])
def curve(model,features,names):
    require(names==model['names']and model['steps']==STEPS.tolist(),'model inputs')
    rows=np.zeros((len(features),len(STEPS)))
    for key,tree in model['basis'].items():
        rows[:,int(key)]=estimate(tree,features,names)
    val=idct(rows,axis=1,norm='ortho')
    val-=val[:,STEPS==0.]
    return val
def select(values,cap=4.,penalty=.006):
    score=values-penalty*abs(STEPS)
    score[:,abs(STEPS)>cap]=-1.e6
    return STEPS[np.argmax(score,axis=1)]
def weighted(f,ix,d,*,sigma=.75,outer=9.7,feather=2.):
    m=np.zeros_like(f.r);m[ix]=1.
    x=np.zeros_like(f.r);x[ix]=d
    shift=gaussian_filter(x,sigma)/np.maximum(.01,gaussian_filter(m,sigma))
    return np.clip((outer-f.r)/feather,0.,1.)*shift
def point_error(tile,q):
    with Index(tile,flip=True)as loc:
        d=float(loc.hit(np.atleast_2d(q),limit=88.)[0,3])
    return min(d,90.)
def bind(f,x,w,component=.0):
    y=x[...,None]*f.axis
    if component>0:
        t=np.exp(-.5*(f.r/component)**2)[...,None]
        y=y*(1.-t)+f.shift*t
    return f.emit(y,bind=w)
def safe_candidates(raw,hint,f,suggestions,target=1.35,policy=sentry.CONFIG):
    best=None;log=[]
    for name,tile in suggestions:
        application,trace=sentry.admit(raw,hint,tile,policy=policy)
        error=point_error(application,f.q)
        diagnostic=dict(profile=name,fit=error,entry=trace[0],exit=trace[-1],iterations=len(trace))
        log.append(diagnostic)
        if best is None or best[0]>error:best=error,name,application
        if error<=target:break
    require(best is not None,'no candidates')
    err,key,y=best
    return y,dict(chosen=key,mark=err,requested_shift=f.distance,attempts=log,status='inspect' if err<=2. else 'partial'if err<=5. else 'unresolved')
def safe(raw,hint,f,x,schedule=(1.2,1.65,2.10,2.7),*,target=1.35):
    proposals=(('bind%g'%w,bind(f,x,w))for w in schedule)
    return safe_candidates(raw,hint,f,proposals,target)
def solve(raw,hint,q,model,*,vol=None,packet=None,cap=4.,penalty=.006,sigma=.75):
    t=time.monotonic()
    src=pinio.extract(raw,hint)
    f=brush.Frame(src,q)
    if not f.good:
        return src,dict(status='no_local_projection',elapsed=time.monotonic()-t,attempts=[])
    if packet is None:
        snap,keys=stratum.snap(f,vol);packet=stratum.decode(f,snap)
    ix,names,X,geom=basis.columns(f,packet)
    scores=curve(model,X,names)
    move=select(scores,cap,penalty)
    x=weighted(f,ix,move,sigma=sigma)
    tile,note=safe(raw,hint,f,x)
    note.update(elapsed=time.monotonic()-t,address=(f.uv+np.asarray(hint)-pinio.PAD).tolist())
    return tile,note

