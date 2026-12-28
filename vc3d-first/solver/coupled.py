"""Solve small nonlinear displacement problems on a connected contact and its collar."""
from pathlib import Path
import sys,os,time,functools,ctypes as c
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_dilation
import grid as g
from grid import require
from forge import compilecpp,I,F,P,ptr
import tight,corals
@functools.lru_cache(None)
def api():
    x=compilecpp('coupled')
    x.saddle_make.argtypes=[I,I,P,P,P,P,F,P];x.saddle_make.restype=P
    x.saddle_cost.argtypes=[P,P,P,P,P];x.saddle_cost.restype=F
    x.saddle_free.argtypes=[P];x.saddle_free.restype=None
    return x
def norm(x):return np.linalg.norm(x,axis=-1)
class Patch:
    def __init__(self,x,base,goal,radius,gap=.30):
        self.handle=None
        require(x.ndim==3 and x.shape[-1]==3 and x.shape==base.shape==goal.shape and x.dtype==base.dtype==goal.dtype==np.float32,'registered charts')
        require(np.array_equal(x[...,0]>=0,base[...,0]>=0)and np.array_equal(x[...,0]>=0,goal[...,0]>=0),'support')
        require(radius.shape==x.shape[:2] and (radius>=0.).all()and np.isfinite(radius).all()and radius.max()<=35. and .12<=gap<=1.,'radius')
        args=[np.ascontiguousarray(a)for a in (x,base,goal,radius.astype(float))]
        sel=radius>0.
        require(not np.any(sel&(x[...,0]<0.))and sel.any(),'active')
        require(np.all(norm((base[sel]-x[sel]).astype(float))<=radius[sel]+.001),'start outside radius')
        self.sel=sel;self.raw=x[sel].astype(float);self.base=base
        self.u=(base[sel]-self.raw).ravel()
        self.y=(goal[sel]-self.raw).ravel()
        self.r=radius[sel].astype(float)
        self.info=np.zeros(8,'i8');self.api=api()
        self.handle=self.api.saddle_make(*sel.shape,*map(ptr,args),float(gap),ptr(self.info))
        require(self.handle and self.info[0]==len(self.r),'region model')
        self.calls=0
        self.last=np.zeros(18)
        self.gradient=0.
    def close(self):
        if self.handle:self.api.saddle_free(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def __del__(self):self.close()
    def evaluate(self,d,cfg):
        d=np.ascontiguousarray(d,'f8')
        params=np.ascontiguousarray(cfg,'f8')
        require(self.handle and d.shape==self.u.shape and params.shape==(7,)and np.isfinite(d).all(),'cost dimensions')
        self.calls+=1
        grad=np.empty_like(d)
        f=self.api.saddle_cost(self.handle,ptr(d),ptr(grad),ptr(params),ptr(self.last))
        require(np.isfinite(f)and np.isfinite(grad).all()and abs(f-self.last[11])<1e-6,'energy')
        self.gradient=np.linalg.norm(grad)
        return f,grad
    def clip(self,d):
        v=d.reshape(-1,3)
        return (v*np.minimum(1.,self.r/np.maximum(1.e-9,norm(v)))[:,None]).ravel()
    def export(self,d):
        v=self.base.copy()
        v[self.sel]=self.raw+self.clip(d).reshape(-1,3)
        return v
    def optimize(self,d,runs):
        trace=[]
        for settings,nit in runs:
            f0,_=self.evaluate(d,settings)
            v=minimize(self.evaluate,d,args=(settings,),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=nit,ftol=1.e-13,gtol=1.e-7,maxcor=9,maxls=22))
            d=self.clip(v.x)
            f,_=self.evaluate(d,settings)
            trace.append(dict(initial=f0,after=f,calls=int(v.nfev),nit=int(v.nit),last=self.last.tolist()))
        return d,trace
def field(x,b,scope,ids,rad,inner=1):
    mask=np.zeros(x.shape[:2],bool)
    mask.ravel()[ids]=True
    delta=np.zeros(mask.shape)
    active=mask.copy()
    if inner:
        grown=binary_dilation(mask,structure=np.ones((3,3),bool),iterations=inner)
        delta[grown]=.60*rad
        active=grown
    active&=scope
    delta[mask]=rad
    delta[~active]=0.
    delta[active]=np.maximum(delta[active],norm((x[active]-b[active]).astype(float))+.012)
    return delta
def gradient_test():
    from bifold import examples
    rng=np.random.default_rng(811)
    for rank,x,y,b,m,spec in examples([-3,-4]):
        t=corals.pairs(x,b)
        _,ls,_=corals.split(x,t,m,'all')
        cluster=max(ls,key=lambda q:q['count'])
        print('begin',rank,g.guard('.',12.3))
        results=[]
        with Patch(x,b,y,field(x,b,m,cluster['component'],5.,1))as patch:
            print('model',patch.info)
            for a in range(6):
                d=patch.u+rng.standard_normal(len(patch.u))*.57
                direction=rng.standard_normal(len(d))
                for args in ((.1,.04,1.,0.,0.,.11,.25),(.0,0.,0.,1.,1.,0.,.5),(.03,.1,10.,1.,15.,.002,.45)):
                    f,q=patch.evaluate(d,args)
                    eps=1.e-5
                    diff=(patch.evaluate(d+eps*direction,args)[0]-patch.evaluate(d-eps*direction,args)[0])/(2.*eps)
                    true=q.dot(direction)
                    delta=abs(diff-true)/max(1.,abs(diff),abs(true))
                    results.append(delta)
                    if delta>1e-4:print('bad',a,diff,true,delta,args)
            print('errors',np.quantile(results,[0,.5,.9,1]))
        print('end',rank,g.guard('.',12.3))
def stages():
    return [((.014,.02,.5,1.,1.5,.01,.38),80),((.001,.06,5.,1.,6.,.001,.36),130)]
if __name__=='__main__':
    sys.addaudithook(g.deny);gradient_test()

