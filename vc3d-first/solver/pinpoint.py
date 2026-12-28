"""Resolve a world mark on a named sheet. Grid hints are intentionally coarse."""
import numpy as np
from bearing import I,S,T,mul,dot,length,unit
from grid import require

def gather(a,ij):
    r,c=ij.T
    ok=(r>=0)&(r<a[0].shape[0])&(c>=0)&(c<a[0].shape[1])
    r=np.where(ok,r,0);c=np.where(ok,c,0)
    v=np.column_stack([x[r,c]for x in a]).astype(float)
    return np.where(ok[:,None],v,-1.)

def stencils(ij,xyz):
    y,x=ij.T
    good=np.isfinite(ij).all(1)
    shape=np.array(xyz[0].shape)
    good&=(ij>=0).all(1)&(ij<=shape-1).all(1)
    top=np.minimum(np.where(good[:,None],ij,0).astype(np.int32),shape-2)
    f,h=(np.where(good[:,None],ij,0.)-top).T
    # Correct parity at the bottom and right edges.
    cut=(gather(xyz,top)[:,0]>=0)&(gather(xyz,top+1)[:,0]>=0)
    lower=np.where(cut,False,f+h>1)
    base=top+lower[:,None]
    row=base+np.array([1,0])
    col=base+np.array([0,1])
    row[lower]=top[lower]+[1,0];col[lower]=top[lower]+[0,1]
    # Winding of far half is reversed in coefficients and geometry.
    a=base.copy();b=row.copy();c=col.copy()
    a0=1.-f-h;b0=f.copy();c0=h.copy()
    a0[lower]=f[lower]+h[lower]-1.
    b0[lower]=1.-h[lower];c0[lower]=1.-f[lower]
    pos=cut&(f>=h)
    c[pos]=top[pos]+1
    a0[pos]=1.-f[pos];b0[pos]=f[pos]-h[pos];c0[pos]=h[pos]
    neg=cut&(f<h)
    b[neg]=top[neg]+1
    a0[neg]=1.-h[neg];b0[neg]=f[neg];c0[neg]=h[neg]-f[neg]
    return (a,b,c),(a0,b0,c0),good

def sample(a,uv,edge=45.):
    (ia,ib,ic),(wa,wb,wc),good=stencils(uv,a)
    x=gather(a,ia);y=gather(a,ib);z=gather(a,ic)
    good&=(x[:,0]>=0)&(y[:,0]>=0)&(z[:,0]>=0)
    normal=np.cross(y-x,z-x)
    # Ordering is (BR,BL,TR) on the far half of the fallback diagonal.
    flip=(ib[:,1]<ia[:,1])
    normal[flip]*=-1.
    good&=(length(normal)>1.e-7)
    for t in [x-y,x-z,y-z]:good&=length(t)<=edge
    points=mul(wa,x)+mul(wb,y)+mul(wc,z)
    return np.where(good[:,None],points,0.),np.where(good[:,None],unit(normal),0.),good

def face_normal(a,uv,point,backup,width=1.):
    v=[]
    for direction in [[width,0],[0,width]]:
        f,_,vf=sample(a,uv+direction,60.)
        b,_,vb=sample(a,uv-direction,60.)
        v.append(np.where(vf[:,None],f,point)-np.where(vb[:,None],b,point))
    normal=np.cross(*v)
    return np.where((length(normal)>1.e-6)[:,None],unit(normal),backup)

def targets(xyz,uv,edge=45.,smooth=True):
    p={};n={};ok=np.ones(len(uv),bool)
    for k in (I,S,T):
        v,u,m=sample(xyz[k],uv,edge=edge)
        if smooth:u=face_normal(xyz[k],uv,v,u)
        ok&=m
        p[k]=v;n[k]=u
    return p,n,ok
def quantize(uv,width=4):
    return (np.floor(uv/width)*width+width//2).astype('i4')

def locate(a,hint,q,radius=4):
    """Euclidean closest point over a patch of actual triangles. No labels."""
    N=len(hint)
    off=(np.indices((2*radius,2*radius)).transpose(1,2,0).reshape(-1,2)-radius)
    group=np.repeat(np.arange(N),len(off))
    top=(hint[:,None,:]+off).reshape(-1,2)
    mark=q[group]
    x=gather(a,top);y=gather(a,top+[1,0]);z=gather(a,top+1);w=gather(a,top+[0,1])
    cut=(x[:,0]>=0)&(z[:,0]>=0)
    corner=[(0,0),(1,0),(1,1),(0,1)]
    P=[x,y,z,w]
    best=np.full(len(group),np.inf)
    which=np.zeros((len(group),2))
    for first,second,last,side in [(0,1,2,cut),(0,2,3,cut),(0,1,3,~cut),(2,3,1,~cut)]:
        a0,b,c=[P[k] for k in (first,second,last)]
        u=b-a0;v=c-a0
        avail=side&(a0[:,0]>=0)&(b[:,0]>=0)&(c[:,0]>=0)&(length(u)<=45.)&(length(v)<=45.)&(length(v-u)<=45.)
        if not avail.any():continue
        t=mark-a0
        U=dot(u,u);V=dot(v,v);B=dot(u,v)
        D=U*V-B*B
        avail&=D>1.e-14
        m=dot(t,u);n=dot(t,v)
        ra=np.array(corner[first]);dr=np.array(corner[second])-ra;dc=np.array(corner[last])-ra
        def update(f,h,inside):
            y=t-mul(f,u)-mul(h,v)
            d=dot(y,y)
            win=inside&(d<best)
            best[win]=d[win]
            which[win]=top[win]+ra+f[win,None]*dr+h[win,None]*dc
        f=(m*V-n*B)/np.maximum(D,1.e-14)
        h=(n*U-m*B)/np.maximum(D,1.e-14)
        update(f,h,avail&(f>=0)&(h>=0)&(f+h<=1.))
        zero=np.zeros(len(f))
        update(np.clip(m/np.maximum(U,1.e-14),0,1),zero,avail)
        update(zero,np.clip(n/np.maximum(V,1.e-14),0,1),avail)
        j=np.clip(dot(t-u,v-u)/np.maximum(dot(v-u,v-u),1.e-14),0,1)
        update(1.-j,j,avail)
    ids=np.argmin(best.reshape(N,-1),1)+np.arange(N)*len(off)
    return which[ids],np.sqrt(best[ids])

def marks(xyz,hints,q,arm=T):
    require(hints.ndim==2 and hints.shape==(len(q),2) and hints.dtype.kind in 'iu','use coarse integer hints')
    require(q.shape==(len(hints),3)and np.isfinite(q).all(),'xyz')
    uv,d=locate(xyz[arm],hints,q)
    p,n,ok=targets(xyz,uv)
    ok&=np.isfinite(d)&(length(q-p[T])<=16.)&(length(q-p[T])>1.e-3)
    return (p,n,uv,q),ok

