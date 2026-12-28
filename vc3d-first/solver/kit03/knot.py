"""Find a joint change which releases an entire group of crossings."""
import os,sys,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,binary_dilation
import grid as g,stitch,corals,nearby,tight,coupled
from forge import compilecpp,I,P,ptr
from grid import require
def query(q,ix):
    a=np.ascontiguousarray(q,'f4')
    k=np.ascontiguousarray(ix,'i4')
    require(a.ndim==3 and a.shape[-1]==3 and k.shape==(len(k),2),'addresses')
    r=np.empty((len(k),3),'f8')
    fn=compilecpp('batch').known_contacts
    fn.argtypes=[I,I,P,I,P,P];fn.restype=I
    rc=fn(*a.shape[:2],ptr(a),len(k),ptr(k),ptr(r))
    require(not rc and np.isfinite(r).all(),'known contacts')
    return r
class Ledger:
    def __init__(self,x,mask):
        self.t=stitch.extended(x,x)
        ids=corals.corners(x.shape[1],self.t[:,:2].astype(int))
        self.ix=self.t[:,:2].astype('i4')
        self.eligible=mask.ravel()[ids].any((1,2))
        self.native=self.t[:,9]>0.
        self.ids=ids
        self.groups={}
        for name in ('all','native'):
            a,ls,tot=corals.split(x,self.t,mask,name)
            mapping=np.flatnonzero(self.native)if name=='native'else np.arange(len(self.t))
            for r in ls:r['links']=mapping[r['links']]
            self.groups[name]=ls
        chk=query(x,self.ix)
        require(np.allclose(chk[:,0],self.t[:,2],atol=1.e-7)and np.array_equal(chk[:,2]>0.,self.t[:,6]>0.),'source identity')
    def assess(self,q):
        out=query(q,self.ix)
        n=(out[:,0]>1.e-8)|(out[:,2]>0.)
        ok=(out[:,1]>=.1)&~n
        stats={}
        for name,pick in (('a',self.eligible),('n',self.eligible&self.native)):
            todo=self.groups['all'if name=='a'else'native']
            gaps=[bool(ok[r['links']].all())for r in todo]
            residual=[int(n[r['links']].sum())for r in todo]
            stats.update({name+'_sep':int(sum(gaps)),name+'_free':int(sum(i==0 for i in residual)),
                name+'_num':int(n[pick].sum()),name+'_mm':float(out[pick,0].sum()),name+'_ok':int(ok[pick].sum())})
        return out,n,ok,stats
def guesses(p,x,tag,seed):
    if tag=='zero':return np.zeros_like(p.u)
    if tag=='base':return p.u
    if tag=='snap':return p.clip(p.y)
    if tag.startswith('noise'):
        rng=np.random.default_rng(seed)
        return p.clip(rng.standard_normal(p.u.shape)*float(tag[5:]))
    if tag.startswith('smooth'):
        sd=float(tag[6:])
        ok=x[...,0]>=0
        den=gaussian_filter(ok.astype('f8'),sd,mode='constant')
        a=gaussian_filter(np.where(ok[...,None],x.astype('f8'),0.),(sd,sd,0.),mode='constant')
        u=(a[p.sel]/den[p.sel,None]-p.raw)
        return p.clip(u.ravel())
    raise ValueError(tag)
