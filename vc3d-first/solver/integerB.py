"""Full native face census using exact binary32 inputs, including one-common-vertex pairs.
Fast path uses a common 128-bit-safe integer lattice. If a coordinate is too fine,
only its incident triangles require the arbitrary precision fallback.
"""
import numpy as np
import ctypes as ct
from kit03.forge import compilecpp,I,P,ptr
import triB as rat
from grid import require
def broad(p,ix):
    if not len(ix):return np.empty((0,2),'i4')
    fn=compilecpp('rational').exact_filter;L=ct.c_int64
    fn.argtypes=[I,P,I,P,P,L,P];fn.restype=L
    info=np.zeros(1,'i8')
    z=np.empty((4096,2),'i4')
    while True:
        n=fn(len(p),ptr(p),len(ix),ptr(ix),ptr(z),len(z),ptr(info))
        require(0<=n<5000000,'exact native filter')
        if n<=len(z):return z[:n]
        z=np.empty((n,2),'i4')
def contacts(x):
    require(x.dtype==np.float32 and np.isfinite(x).all(),'expected binary32')
    valid=x[...,0]>=0
    v=x[valid].astype('f8')
    require((v>=0.).all()and np.max(v,initial=0.)<1.e5,'unsupported coordinates')
    h,w=valid.shape
    live=valid[:-1,:-1]&valid[:-1,1:]&valid[1:,:-1]&valid[1:,1:]
    y,c=np.where(live)
    loc=(y*w+c)[:,None,None]
    corners=(loc+np.array([[[0,1,w],[1,w+1,w]]])).reshape(-1,3)
    keys=(loc*4+np.array([2,3])).ravel()
    face=np.ascontiguousarray((np.cumsum(valid.ravel())-1)[corners],'i4')
    out={k:set()for k in ('interior','overlay','touch','zero')}
    if not len(face):return out
    exponent=int(np.floor(np.log2(99999999999./max(1.,v.max()))))
    raw=np.ldexp(v,exponent)
    ok=np.all(raw==np.rint(raw),axis=1)
    a=np.ascontiguousarray(np.rint(raw),'i8')
    regular=ok[face].all(1)
    tri=v[face]
    nearzero=np.all(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])==0.,axis=1)
    regular&=~nearzero
    def add(i,j,label):
        if label:out[label].add((int(keys[min(i,j)]),int(keys[max(i,j)])))
    common=np.flatnonzero(regular)
    ix=np.ascontiguousarray(face[common],'i4')
    candidates=broad(a,ix)
    for l,r in candidates:
        f,b=ix[l],ix[r]
        add(common[l],common[r],rat.classify(a[f].tolist(),a[b].tolist(),len(set(f)&set(b))))
    if not regular.all():
        # A shared power of two is exact even for subnormal binary32 coordinates.
        # Bounding boxes require no arithmetic on the coordinates.
        def points(i):return [tuple(int(t)for t in q)for q in np.ldexp(tri[i],149)]
        zero=np.zeros(len(face),bool)
        for i in np.flatnonzero(nearzero):
            if not any(rat.normal(points(i))):
                out['zero'].add(int(keys[i]));zero[i]=True
        low=tri.min(1);high=tri.max(1);ids=np.arange(len(face))
        for i in np.flatnonzero(~regular&~zero):
            hit=((low<=high[i])&(high>=low[i])).all(1)
            for j in np.flatnonzero(hit&~zero&(regular|(ids>i))):
                add(i,j,rat.classify(points(i),points(j),len(set(face[i])&set(face[j]))))
    return out
def diff(old,new):
    a={}
    for name,base in old.items():
        b=new[name]
        for k,v in [('old',base),('now',b),('added',b-base),('removed',base-b)]:a['exact_'+name+'_'+k]=len(v)
    return a
