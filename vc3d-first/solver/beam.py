"""Infer corrective vertex offsets from sub-edge observed surface profiles."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.ndimage import gaussian_filter1d
import grid as g,pinio,brush,stratum
from grid import require
def dot(x,y):return np.sum(x*y,axis=-1)
def weights(mapping,live):
    uv=mapping['uv'][live]
    y,x=uv.astype(int).T
    i,j=(uv-np.stack([y,x],axis=1)).T
    u=y*(2*pinio.PAD+1)+x
    return u,i,j
def bary(frame,mapping,mask):
    width=frame.a.shape[1]
    u,i,j=weights(mapping,mask)
    ids=u[:,None]+np.asarray([0,1,width,width+1])[None,:]
    ok=frame.ok.ravel()[ids]
    m=np.where(ok[:,0]&ok[:,3],np.minimum(i,j),np.maximum(0.,i+j-1.))
    val=np.stack((1.-i-j+m,j-m,i-m,m),axis=1)
    require(np.all(val>=0.)and np.max(abs((val*ok).sum(1)-1.),initial=0)<.001,'off-grid sample')
    return ids,val
def mat(ids,values,n):
    s=csr_matrix((values.ravel(),ids.ravel(),np.arange(0,ids.size+1,4)),shape=(len(ids),n))
    s.eliminate_zeros()
    return s
class Fit:
    def __init__(self,f,snap,p,*,extent=10.6):
        require(f.good and snap.shape==f.tile.shape,'registered input')
        self.f=f
        self.region=f.region&(f.r<extent)
        self.taper=np.clip((extent-f.r)/2.,0.,1.)*self.region
        self.d=(snap.astype(float)-f.a)*self.taper[...,None]
        good=p['valid']&(p['r']<extent)
        ids,coeff=bary(f,p,good)
        self.index=ids
        pix=p['q'][good]
        n=p['n'][good]
        self.profile=p['x'][good]
        raw=f.a.reshape(-1,3)
        require(np.max(np.abs(np.einsum('ij,ijk->ik',coeff,raw[ids])-pix),initial=0)<.005,'chart sampling')
        self.axis=f.axis
        transfer=dot(self.axis.reshape(-1,3)[ids],n[:,None,:])
        self.linear=mat(ids,coeff*transfer,raw.shape[0])
        self.transpose=self.linear.T.tocsr()
        self.base=np.sum(coeff*dot(self.d.reshape(-1,3)[ids],n[:,None,:]),axis=1)
        self.stamp=np.stack([ids[:,0]//f.a.shape[1],ids[:,0]%f.a.shape[1]],1)
        self.irad=1./float(stratum.FINE**2)
        self.nt=raw.shape[0]
        self.taper_flat=self.taper.ravel()
        self.n=n;self.c=coeff
        self.nodes=np.arange(-stratum.HALF,stratum.HALF+1,dtype='f4')
        self.ix=np.arange(len(ids))[:,None]
        self.sample_weight=np.ones(len(ids))
        self.corner=coeff.max(1)>=.999
        self.r=p['r'][good]
        self.u=f.uv
        self.pinzz=dot(f.shift,f.av)
        rr=np.arange(self.nt).reshape(f.r.shape)
        parts=[]
        for ax in (0,1):
            a=np.take(rr,np.arange(rr.shape[ax]-1),axis=ax).ravel()
            b=np.take(rr,np.arange(rr.shape[ax]-1)+1,axis=ax).ravel()
            test=(self.region.ravel()[a]&self.region.ravel()[b])&(brush.norm(raw[a]-raw[b])<40.)
            parts.append(np.stack([a[test],b[test]],axis=1))
        ix=np.concatenate(parts,axis=0)
        d=csr_matrix((np.tile([1.,-1.],len(ix)),ix.ravel(),np.arange(0,ix.size+1,2)),shape=(len(ix),self.nt))
        self.diff=(d.T@d).tocsr()
        self.diagonal=self.diff.diagonal()
    def transport(self,v):
        return np.sum(self.c*dot(v.reshape(-1,3)[self.index],self.n[:,None,:]),axis=1)
    def target(self,z,sigma,*,margin=3.3,kind='mean'):
        span=int(np.ceil(sigma*margin))
        index=np.rint(z).astype('i4')[:,None]+np.arange(-span,span+1,dtype='i4')
        np.clip(index,-stratum.HALF,stratum.HALF,out=index)
        w=self.profile[self.ix,index+stratum.HALF]
        u=index-z[:,None]
        scale=1./(sigma*sigma)
        a=w*np.exp(-.5*scale*u*u)
        den=a.sum(1)
        mean=np.sum(a*u,axis=1)/np.maximum(1.e-9,den)
        if kind=='mean':return mean, np.minimum(1.,den/2.35)
        var=np.maximum(0.,np.sum(a*u*u,axis=1)/np.maximum(1.e-9,den)-mean**2)
        if kind=='flat':return mean,np.minimum(1.,den)
        if kind=='sharp':return mean,np.clip((1.-var*scale)*den/1.8,0.,1.)
        if kind=='newton':return mean/np.clip(1.-var*scale,.5,1.),np.clip((1.-var*scale)*den/2.,0.,1.)
        raise ValueError(kind)
    def apply(self,shift,carry=None):
        v=self.d if carry is None else carry
        return v+self.axis*shift.reshape(self.f.r.shape)[...,None]
    def solve(self,*,nsteps=(3.6,2.7,2.4,2.1),ridge=.095,tension=.024,shrink=.0,trust=6.,kind='mean',
              marker=0.,weight_corner=1.,smoothing=0.,eps=1.e-6):
        # EM on the ribbon of trilinear volume support. Each sample sees the
        # interpolated displacement of its carrier triangle, not the nearest node.
        # The M-step is a weighted least-squares solve with bounded relaxation.
        f=self.f
        theta=np.zeros(self.nt)
        offset=self.d
        if marker:
            offset=f.exact(self.d,marker)*self.taper[...,None]
        base=self.transport(offset)
        center=dot(offset,f.axis).ravel()
        scale=np.where(self.corner,weight_corner,1.)*self.irad
        per=self.taper_flat
        ridge_field=ridge+np.where(per>eps,1./np.maximum(.03,per)**2-1.,1.e5)
        if marker:
            class_pin=np.exp(-.5*(f.r.ravel()/.9)**2)
            ridge_field+=class_pin*8.
        force=shrink*center+smoothing*(self.diff@center)
        diag=self.diagonal
        A=self.linear
        M=self.transpose
        for sigma in nsteps:
            pred=A@theta
            residual,support=self.target(base+pred,sigma,kind=kind)
            ww=scale*support
            diag0=ridge_field+(tension+smoothing)*diag+shrink
            diag1=diag0+(abs(M)@ww)
            goal=M@(ww*(residual+pred))-force
            for _ in range(5):
                grad=goal-(ridge_field+shrink)*theta-(tension+smoothing)*(self.diff@theta)-M@(ww*(A@theta))
                theta=np.clip(theta+grad/np.maximum(.001,diag1),-trust,trust)*per
        return self.apply(theta,offset)

