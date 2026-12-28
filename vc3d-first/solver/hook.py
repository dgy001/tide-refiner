"""Recover a reviewed anchor that a conservative step limiter could not reach."""
from pathlib import Path
import grid as g,pinio,brush,beam,coupled,decision,tight
import numpy as np,os,sys,time
from grid import require
class Mark(coupled.Patch):
    def bind(self,f,hint,mode):
        ids=f.cells+np.array(hint)-pinio.PAD
        w=f.weights
        ok=(w>1.e-9)
        if mode=='best':
            z=pinio.extract(self.base,hint)
            frame=brush.Frame(z,f.q)
            if frame.good:
                ids=frame.cells+np.array(hint)-pinio.PAD
                w=frame.weights;ok=w>1.e-9
        ids=ids[ok]
        self.weights=w[ok].copy()
        self.weights/=self.weights.sum()
        pos=np.cumsum(self.sel.ravel()).reshape(self.sel.shape)-1
        rows=tuple(ids.T)
        if not self.sel[rows].all():return False
        self.ids=pos[rows]
        self.wish=f.q-self.weights@self.raw[self.ids]
        return True
    def evaluate(self,d,args):
        v,grad=super().evaluate(d,args[:7])
        residual=self.weights@d.reshape(-1,3)[self.ids]-self.wish
        grad.reshape(-1,3)[self.ids]+=2.*args[7]*self.weights[:,None]*residual
        return v+args[7]*residual.dot(residual),grad
def lift(f,hint,x,raw,goal,*,size=4.45,limit=35.,side=.64):
    radius=np.zeros(x.shape[:2],'f8')
    a,b=pinio.sections(radius.shape,hint)
    d0=brush.norm(pinio.extract(raw,hint).astype('f8')-f.a)
    d1=brush.norm(pinio.extract(goal,hint).astype('f8')-f.a)
    envelope=np.maximum.reduce([np.clip((1.-(f.r/size)**2),0.,1.)*(5.+f.distance)+4.,
               d0+.06,d1+1.8])
    valid=f.region&(f.r<size)&(d0<limit-.07)
    radius[a]=np.where(valid,np.minimum(limit,envelope),0.)[b]
    return radius
def schedule(tag):
    # Displacement, fidelity to requested update, shape, collisions, new, smoothness,
    # secondary diagonal, and barycentric mark penalty.
    if tag=='pin':
        return [((.08,.2,1.,.15,2.,.009,.48,2.5),57),
                ((.04,.08,6.,.1,12.,.004,.7,3.5),75),
                ((.012,.06,18.,.1,24.,.002,.75,4.),95)]
    if tag=='tug':
        return [((.006,.04,1.,.1,1.,.015,.6,1.),98),
                ((.003,.05,4.,.4,6.,.003,.7,5.),136),
                ((.0005,.03,16.,.5,24.,.0005,.7,4.),178)]
    if tag=='firm':
        return [((.17,.3,.7,.06,1.,.01,.44,3.),72),
                ((.04,.1,6.,.1,12.,.008,.7,4.),115),
                ((.01,.1,20.,.14,24.,.002,.7,5.),138)]
    if tag=='free':
        return [((.08,.1,.5,1.,1.,.035,.48,2.),80),
                ((.003,.03,2.,1.,3.,.005,.6,2.),156),
                ((.0006,.01,7.,1.,10.,.001,.76,2.),212)]
    raise ValueError(tag)
def relax(x,z,q,mode='rollback'):
    # Only step back toward a state already valid on the original sheet.
    delta=q.astype(float)-z
    drive=np.ones(q.shape[:2])
    for i in range(20):
        flags,stats=tight.check(x,q)
        if not stats['denied']:return q,i
        hit=(flags>0)&(q!=z).any(2)
        require(hit.any(),'no available repair')
        if mode=='reject':return z,i
        drive[hit]*=0. if mode=='reset'or i>=10 else .83
        q=(z+delta*drive[...,None]).astype('f4')
    return z,20
def refine(x,hint,f,guarded,proposal,*,size=4.45,style='pin',mode='original',initial='safe',clip='rollback'):
    z=pinio.merge(x,hint,guarded)
    target=pinio.merge(x,hint,proposal)
    rad=lift(f,hint,x,z,target,size=size)
    if not rad.any():return guarded,dict(calls=0,admission=-1)
    with Mark(x,z,target,rad,gap=.22)as p:
        if not p.bind(f,hint,mode):return guarded,dict(calls=0,admission=-1)
        d=p.u if initial=='safe'else p.clip(p.y)
        if initial=='half':d=.5*(p.u+d)
        v,trace=p.optimize(d,schedule(style))
        q=p.export(v)
        ideal=decision.point_error(pinio.extract(q,hint),f.q)
        good,n=relax(x,z,q,clip)
        tile=pinio.extract(good,hint)
        return tile,dict(calls=int(p.calls),admission=n,before_audit=ideal)

