"""Estimate a final normal residual from observable sheet evidence and one anchor.
All frame coordinates, all measurements and all end conditions are target-free.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import brush,beam,pinio,basis,decision
from bearing import estimate
from grid import require
def dot(a,b):return np.sum(a*b,axis=-1)
def features(f,y,ribbon):
    fit=beam.Fit(f,y,ribbon,extent=10.5)
    initial=fit.solve(marker=1.8)
    d=f.exact(initial,sigma=1.8)
    v=f.emit(initial,bind=1.8)
    ix,col,X,_=basis.columns(f,ribbon,full=False)
    idx=np.ravel_multi_index(ix,f.r.shape)
    raw=f.axis
    obs=fit.profile
    n=f.r.size
    keys=list(col);extra=[]
    def add(k,z):
        require(k not in keys,'feature name collision')
        keys.append(k)
        extra.append(z[ix])
    def smooth(z,sd):
        return gaussian_filter(f.region*z,sd,mode='constant')/np.maximum(.01,gaussian_filter(f.region.astype('f8'),sd,mode='constant'))
    sn=dot(fit.d,raw)
    dd=dot(d,raw)
    ref=dot(f.shift,raw)
    base=fit.transport(d)
    def project(z):
        wt=fit.c.ravel()
        vals=fit.index.ravel()
        return (np.bincount(vals,(fit.c*z[:,None]).ravel(),minlength=n)/np.maximum(.05,np.bincount(vals,wt,minlength=n))).reshape(f.r.shape)
    def detail(k,z):
        add(k,z)
        for s in (.82,2.2):add(k+str(s),smooth(z,s))
    for k,z in [('Draft',sn),('Phase',dd),('Gain',dd-sn),('Against',dd-ref)]:detail(k,z)
    tip=dot(f.local,d)
    add('Tangential',np.sqrt(np.maximum(0.,dot(d,d)-dd*dd)))
    add('Approach',tip)
    add('Step',dd-dot(f.shift,f.av))
    axis,s,a,b=brush.frame(v.astype(float))
    adjusted=s*f.orientation
    add('Normal',dot(raw,adjusted))
    add('NearAngle',dot(f.av,adjusted))
    add('Crease',dot(s,axis))
    add('Depart',dot(adjusted-raw,brush.normalize(f.a-f.origin)))
    add('Shifted',dot(f.a-f.origin,adjusted+f.av))
    add('Dilation',brush.norm(np.cross(a,b))/(1.+brush.norm(np.cross(f.row,f.col))))
    for sd in (.76,1.65,3.):
        delta=np.stack([smooth(z,sd)for z in np.moveaxis(v.astype(float),-1,0)],-1)-v
        add('Bend'+str(sd),dot(delta,adjusted))
        add('Blend'+str(sd),smooth(dd,sd)-dd)
        add('Var'+str(sd),np.sqrt(np.maximum(0.,smooth(dd**2,sd)-smooth(dd,sd)**2)))
    for scale in (1.7,3.75,7.5):
        drift,support=fit.target(base,scale)
        detail('drift'+str(scale),project(drift*support))
        detail('hits'+str(scale),project(support))
    d0=fit.nodes[None,:]-base[:,None]
    for off in (-12,-6,-3,0,3,6,12):
        power=(obs*np.exp(-.5*((d0-off)/1.9)**2)).sum(1)
        add('pulse'+str(off),project(power))
        add('smoothpulse'+str(off),smooth(project(power),1.6))
    for sd in (2.5,6.):
        w=obs*np.exp(-.5*(d0/sd)**2)
        den=w.sum(1);mu=(w*d0).sum(1)/np.maximum(den,.1)
        var=(w*d0**2).sum(1)/np.maximum(den,.1)-mu**2
        for typ,p in [('dev',mu),('width',var),('strength',den)]:
            add(typ+str(sd),project(p))
    A=np.ascontiguousarray(np.column_stack([X,*extra]),'f4')
    require(np.isfinite(A).all()and len(keys)==A.shape[1],'local predictor')
    return v,idx,keys,A
def correct(f,v,index,prediction,*,shrink=.8,clip=3.,sigma=.58):
    z=decision.weighted(f,np.unravel_index(index,f.r.shape),np.clip(prediction,-clip,clip)*shrink,outer=10.,feather=1.7,sigma=sigma)
    return f.emit((v.astype(float)-f.a)+f.axis*z[...,None],bind=1.8)
def move(f,v,index,keys,X,model):
    require(keys==model['features'],'predictor columns')
    return correct(f,v,index,estimate(model['mean'],X,keys),**model['parameters'])
