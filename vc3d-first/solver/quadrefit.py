"""A no-click sub-triangle fit of an entire VC3D mesh to a surface prediction.
Each real sheet triangle contributes a quadrature rule at fixed material positions.
Measurements are along interpolated normals. The unknowns live on vertices.
"""
from pathlib import Path
import numpy as np,os,sys
from scipy import sparse
from scipy.ndimage import gaussian_filter as gaussian
import grid as g,brush
from grid import require
HALF=26
def dot(a,b):return np.sum(a*b,axis=-1)
def norm(a):return np.sqrt(dot(a,a))
def unit(a):return a/np.maximum(norm(a),1.e-10)[...,None]
def triangle_rule():
    cols=[[1/3]*3];mass=[.225]
    for t,v in [(.470142064105115,.132394152788506),(.101286507323456,.125939180544827)]:
        for i in range(3):
            row=[t]*3;row[i]=1.-2.*t
            cols.append(row);mass.append(v)
    return np.array(cols),np.array(mass)
def matrix(ids,c,n):
    return sparse.csr_matrix((c.ravel(),ids.ravel(),np.arange(0,ids.size+1,ids.shape[1],dtype='i4')),shape=(len(ids),n))
def average(samples,ids,w):return np.einsum('ij,ijk->ik',w,samples[ids],optimize=False)
def valid_faces(a,m):
    h,w=m.shape
    origin=np.arange(h*w).reshape(h,w)[:-1,:-1].ravel()
    use=np.flatnonzero(m.ravel())
    loc=np.cumsum(m.ravel())-1
    coord=a.reshape(-1,3)
    quads=origin[:,None]+np.array([0,1,w,w+1])
    live=m.ravel()[quads]
    ok=live.sum(1)>=3
    quads=quads[ok];live=live[ok]
    faces=[];area=[];side=[]
    for j,corners in enumerate([[0,1,2],[3,2,1],[0,1,3],[0,3,2]]):
        here=live[:,corners].all(1)
        ix=quads[here][:,corners]
        weight=np.where(live[here].all(1),.5,1.)
        p,q,r=coord[ix].transpose(1,0,2)
        length=np.maximum.reduce([norm(p-q),norm(q-r),norm(r-p)])
        v=norm(np.cross(q-p,r-p))
        keep=(length<=45.)&(v>=2.)
        faces.append(loc[ix[keep]])
        area.append(weight[keep]*v[keep]/800.)
        side.append(np.full(keep.sum(),1 if j<2 else 2,'u1'))
    return use,np.concatenate(faces),np.concatenate(area),np.concatenate(side)
def edge_lap(a,m):
    loc=(np.cumsum(m.ravel())-1).reshape(m.shape)
    js=[]
    for k in range(2):
        key=np.swapaxes(loc,0,k);v=np.swapaxes(m,0,k);p=np.swapaxes(a,0,k)
        here=v[1:]&v[:-1]&(norm(p[1:]-p[:-1])<39.)
        js.append(np.column_stack([key[1:][here],key[:-1][here]]))
    v=np.concatenate(js);w=np.broadcast_to([1.,-1.],v.shape)
    diff=matrix(v,w,int(m.sum()))
    return (diff.T@diff).tocsr()
class Quad:
    def __init__(self,x,y,m):
        self.x=x;self.y=y;self.m=m
        require(x.shape==y.shape and m.shape==x.shape[:2]and m.dtype==np.bool_ and np.all(m<=(x[...,0]>=0)),'registration')
        require(np.array_equal(y[~m],x[~m]),'scope')
        a=x.astype(float);a[~m]=-1.
        self.n,self.avg,self.er,self.ec=brush.frame(a)
        self.laplacian=edge_lap(a,m)
        self.active,face,area,side=valid_faces(a,m)
        self.nn=len(self.active);self.shape=m.shape
        self.axis=self.avg[m];self.xyz=a[m]
        self.move=y[m].astype(float)-self.xyz
        self.offset=dot(self.axis,self.move)
        self.n0=norm(self.move)
        self.row=self.er[m];self.col=self.ec[m]
        B,W=triangle_rule();count=len(B)
        # Include a direct sample at every node for the vertex ablation.
        self.id=np.vstack([np.repeat(np.arange(self.nn)[:,None],3,axis=1),np.repeat(face,count,axis=0)]).astype('i4')
        self.w=np.vstack([np.broadcast_to([1.,0.,0.],(self.nn,3)),np.tile(B,(len(face),1))])
        self.area=np.r_[np.ones(self.nn),np.repeat(np.clip(area,.01,1.),count)*np.tile(W,len(face))]
        self.side=np.r_[np.zeros(self.nn,'u1'),np.repeat(side,count)]
        self.positions=average(self.xyz,self.id,self.w)
        self.vec=unit(average(self.axis,self.id,self.w))
        self.area[norm(self.vec)<.99]=0.
        self.base=dot(self.vec,average(self.move,self.id,self.w))
        self.np=len(self.positions)
        self.c=dot(self.axis[self.id],self.vec[:,None])*self.w
        self.A=matrix(self.id,self.c,self.nn)
        self.A.eliminate_zeros()
        self.At=self.A.T.tocsr();self.M=abs(self.At)
        self.mass=matrix(self.id,self.w,self.nn).T.tocsr()
    def scan(self,volume):
        vals=np.empty((self.np,2*HALF+1),'u1')
        vox=np.maximum(0.,np.minimum(np.array(volume.shape)-1.,self.positions[:,::-1]))
        chunks=np.ravel_multi_index(tuple((vox//volume.chunks).astype(int).T),volume.mshape)
        ix=np.argsort(chunks,kind='stable')
        for a in range(0,len(ix),22000):
            ind=ix[a:a+22000]
            z=volume.scan(self.positions[ind],self.vec[ind],HALF)
            vals[ind]=np.rint(np.clip(z,0.,1.)*255.).astype('u1')
        return vals
    def connect(self,vals):
        require(vals.shape==(self.np,2*HALF+1)and vals.dtype==np.uint8,'sampling')
        self.samples=vals
        return self
    def moment(self,center,sigma,*,kind='mean'):
        # Evaluate a Gaussian-windowed mean shift at each quadrature point.
        span=int(np.ceil(3.3*sigma));r=np.arange(-span,span+1)
        out=np.zeros((self.np,3))
        for i in range(0,self.np,20000):
            sl=slice(i,i+20000)
            current=center[sl,None]
            j=np.rint(current).astype('i4')+r
            signal=self.samples[sl][np.arange(len(current))[:,None],np.clip(j+HALF,0,2*HALF)]
            u=j-current
            power=signal*np.exp((-0.5/sigma**2)*u**2)*(np.abs(j)<=HALF)/255.
            den=power.sum(1);inv=1./np.maximum(den,1.e-10)
            mean=(power*u).sum(1)*inv
            spread=np.maximum(0.,(power*u**2).sum(1)*inv-mean**2)
            out[sl,0]=mean;out[sl,1]=den;out[sl,2]=spread
        mean,den,v=out.T
        weight=np.clip(den/2.35,0.,1.)
        if kind=='sharp':weight*=np.clip((1.-v/sigma**2)*1.8,.05,1.)
        if kind=='wide':weight=np.clip(den/1.0,0.,1.)
        return mean,weight,den,v
    def solve(self,*,levels=(3.6,2.7,2.4,2.1),ridge=.095,tension=.024,trust=6.,vertex=.09,slash=.5,
              style='mean',seed='snap',bend=0.,field=.0):
        target=self.area*np.select([self.side==0,self.side==1],[vertex,2.*slash],2.*(1.-slash))
        base=self.base if seed=='snap'else np.zeros_like(self.base)
        origin=self.offset if seed=='snap'else np.zeros_like(self.offset)
        u=np.zeros(self.nn)
        L=self.laplacian
        diag=ridge+tension*L.diagonal()+bend*2.+field*L.diagonal()
        fixed=field*(L@origin)
        for scale in levels:
            d=self.A@u
            v,wt,_,_=self.moment(base+d,scale,kind=style)
            w=wt*target
            f=self.At@(w*(d+v))-fixed
            D=np.maximum(.001,self.M@w+diag)
            for _ in range(5):
                grad=f-self.At@(w*(self.A@u))-ridge*u-(tension+field)*(L@u)
                if bend:grad-=bend*(L@(L@u))*.125
                u=np.clip(u+grad/D,-trust,trust)
        if seed=='raw':return u-self.offset
        return u
    def surface(self,u):
        z=self.y.copy();d=self.y[self.m].astype(float)+u[:,None]*self.axis
        bad=(d<0.).any(1);d[bad]=self.y[self.m][bad]
        require(np.isfinite(d).all(),'nonfinite output')
        z[self.m]=d
        return z
    def field(self,z):
        v=np.zeros(self.shape+z.shape[1:],dtype=z.dtype)
        v[self.m]=z
        return v
    def smooth(self,z,sd):
        return gaussian(self.field(z),sd,mode='constant')[self.m]/np.maximum(.01,gaussian(self.m.astype(float),sd,mode='constant')[self.m])
    def pool(self,z,wt):
        return (self.mass@(wt*z))/np.maximum(.001,self.mass@wt)
