"""One-point baselines and the common local frame. World XYZ in M7 voxel centers."""
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from grid import require
import pinpoint,pinio
from bearing import turn,mul,dot,length,unit,cut
PAD=pinio.PAD
EDGE=45.
def norm(a):return np.linalg.norm(a,axis=-1)
def normalize(a):return a/np.maximum(1.e-8,norm(a))[...,None]
def gradient(a):
    ok=a[...,0]>=0
    diff=np.diff(a,axis=0)
    good=ok[1:]&ok[:-1]&(norm(diff)<=EDGE)
    step=np.where(good[...,None],diff,0.)
    ret=np.zeros_like(a)
    ret[1:]+=step;ret[:-1]+=step
    count=np.zeros_like(ok,'f8')
    count[1:]+=good;count[:-1]+=good
    return ret/np.maximum(1.,count)[...,None]
def frame(a):
    e=gradient(a);f=gradient(a.swapaxes(0,1)).swapaxes(0,1)
    n=normalize(np.cross(e,f))
    smooth=normalize(ndi.gaussian_filter(n,(.8,.8,0),mode='constant'))
    n=np.where((norm(n)>.5)[...,None],n,smooth)
    return n,smooth,e,f
def sample(field,u):
    return ndi.map_coordinates(field,np.array(u).reshape(2,1),order=1,mode='nearest',prefilter=False)[0]
def interpolated(field,u):
    return np.asarray([sample(t,u)for t in np.moveaxis(field,-1,0)])
def projection(a,q,hint):
    t=np.moveaxis(a,-1,0)
    h=np.asarray(hint,'i4')[None,:]
    u,d=pinpoint.locate(t,h,q[None,:])
    if not np.isfinite(d[0]):return None
    uv=u[0].copy()
    pt,f,ok=pinpoint.sample(t,u)
    # Point on an edge shared with an absent cell. Find a limiting face on the valid side.
    if not ok[0]or abs(norm(pt[0]-q)-d[0])>2.e-5:
        offset=(np.indices((3,3)).reshape(2,-1).T-1)*1.e-6
        around=u+offset
        p0,n0,k=pinpoint.sample(t,around)
        rank=np.where(k,norm(p0-q),np.inf)
        i=int(np.argmin(rank))
        if not k[i]or rank[i]>d[0]+2.e-4:return None
        uv=around[i];pt=p0[i:i+1];f=n0[i:i+1]
    ids,weights,ok=pinpoint.stencils(uv[None,:],t)
    if not ok[0]:return None
    cells=np.stack([ij[0]for ij in ids])
    weights=np.array([w[0]for w in weights])
    require(np.max(abs(np.einsum('i,ij->j',weights,a[tuple(cells.T)])-pt[0]))<1.e-7,'mark position')
    return uv,pt[0],f[0],cells,weights
def connected(a,valid,pivots):
    # Fixed material component. Do not send a brush across an index discontinuity.
    from collections import deque
    hit=np.zeros_like(valid)
    q=deque()
    for r,c in pivots:
        if valid[r,c] and not hit[r,c]:
            hit[r,c]=True;q.append((int(r),int(c)))
    while q:
        i,j=q.popleft()
        for r,c in [(i-1,j),(i+1,j),(i,j-1),(i,j+1)]:
            if r<0 or c<0 or r>=len(hit)or c>=hit.shape[1] or hit[r,c]or not valid[r,c]:continue
            d=a[r,c]-a[i,j]
            if d.dot(d)<=EDGE**2:
                hit[r,c]=True;q.append((r,c))
    return hit
class Frame:
    def __init__(self,v,q):
        h,w=v.shape[:2]
        require(v.dtype==np.float32 and (h,w)==(2*PAD+1,2*PAD+1) and np.isfinite(v).all(),'tile')
        self.tile=v
        self.q=np.array(q,float)
        require(self.q.shape==(3,)and np.isfinite(self.q).all(),'target')
        raw=self.a=v.astype(float)
        self.ok=raw[...,0]>=0.
        hit=projection(raw,self.q,[PAD,PAD])
        self.good=hit is not None
        if not self.good:return
        self.uv,self.origin,self.tri,self.cells,self.weights=hit
        self.shift=self.q-self.origin
        self.distance=float(norm(self.shift))
        self.good=bool(.0001<self.distance<=33.)
        if not self.good:return
        yx=np.moveaxis(np.indices((h,w)),0,2)
        self.dyx=yx-self.uv
        self.r=norm(self.dyx)
        self.space=norm(raw-self.origin)/20.
        self.region=connected(raw,self.ok&(self.r<15.),self.cells)
        self.n,self.smooth,self.row,self.col=frame(raw)
        center=interpolated(self.smooth,self.uv)
        if norm(center)<1.e-6:center=self.tri
        if center.dot(self.tri)<0:center=-center
        self.normal=normalize(center)
        self.orientation=1. if self.normal.dot(self.shift)>=0 else -1.
        self.av=self.normal*self.orientation
        self.local=self.n*self.orientation
        self.axis=self.smooth*self.orientation
        self.pin=int(np.argmax(self.weights))
    def exact(self,disp,sigma=1.12):
        # A minimum-norm smooth correction with one equality at the selected triangle.
        ii=tuple(self.cells.T);w=self.weights
        residual=self.shift-np.sum(w[:,None]*disp[ii],axis=0)
        shape=np.exp(-.5*(self.r/sigma)**2)*self.region
        return disp+shape[...,None]*residual/max(1.e-8,np.sum(w*shape[ii]))
    def emit(self,disp,*,exact=True,bind=1.12):
        if not self.good:return self.tile.copy()
        require(disp.shape==self.tile.shape and np.isfinite(disp).all(),'field')
        if exact:disp=self.exact(disp,bind)
        out=np.where(self.region[...,None],self.a+disp,self.a)
        return np.where(((out>=0).all(2)&self.ok)[...,None],out,self.a).astype('f4')
    def brush(self,name='rigid',width=4.,exact=True):
        if not self.good:return self.tile.copy()
        r=self.r
        if name=='rigid':d=self.shift
        elif name=='world':d=self.shift;r=self.space
        elif name=='normal':
            d=self.axis*self.av.dot(self.shift)
        elif name=='slope':
            d=self.axis*self.av.dot(self.shift)
            r=self.space
        elif name=='frame':
            d=turn(np.broadcast_to(self.av,(r.size,3)),self.axis.reshape(-1,3),np.broadcast_to(self.shift,(r.size,3))).reshape(self.a.shape)
        else:raise ValueError(name)
        # Compact taper outside 10 cells. Pad remains exactly fixed.
        taper=np.clip((14.-self.r)/4.,0.,1.)
        weight=np.exp(-.5*(r/width)**2)*taper
        return self.emit(d*weight[...,None],exact=exact)

