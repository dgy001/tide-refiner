"""Keep the hit face, including at a vertex or half missing quad."""
import numpy as np
from grid import require
def length(x):return np.linalg.norm(x,axis=-1)
V=np.array([[0,0],[0,1],[1,0],[1,1]])
F=np.array([[0,1,2],[3,2,1],[0,1,3],[0,3,2]])
D=V[F]
def bary(uv,face,rowlen):
    base=face//4
    ij=np.column_stack([base//rowlen,base%rowlen])
    kind=face%4
    delta=uv-ij
    r,s=delta.T
    # The opposite half in order (BR,BL,TR) has y=r, x=s.
    weights=np.empty((len(r),3))
    for k,(a,b,c)in enumerate([(1.-s-r,s,r),(s+r-1.,1.-s,1.-r),(1.-s,s-r,r),(1.-r,s,r-s)]):
        m=kind==k
        weights[m]=np.column_stack((a[m],b[m],c[m]))
    require(np.all(np.isfinite(weights)) and np.min(weights,initial=0)>=-1e-7 and np.max(weights,initial=0)<=1.0000001,'barycentric range')
    return ij[:,None,:]+D[kind],weights
def follow(a,uv,face,edge=45.):
    ij,w=bary(uv,face,a.shape[1])
    f=a[ij[...,0],ij[...,1]].astype('f8')
    valid=(f>=0).all(axis=(1,2)) & np.isfinite(f).all(axis=(1,2))
    for k in range(3):valid&=length(f[:,k]-f[:,k-1])<=edge
    valid&=length(np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0]))>1.e-7
    return np.einsum('ij,ijk->ik',w,f),valid

