"""Read-only charts and new TIFXYZ tiles. Top left is always row, column."""
import json,uuid
from pathlib import Path
import numpy as np,tifffile
import grid as g
from grid import require

def tif(path):
    p=Path(path)
    meta=g.read(p/'meta.json')
    require(np.asarray(meta['scale']).shape==(2,)and np.allclose(meta['scale'],[.05,.05],atol=1.e-6,rtol=0),'This release is calibrated at a reciprocal pitch of 0.05.')
    def read(k):return tifffile.imread(p/(k+'.tif'),maxworkers=1)
    planes=[read(k)for k in 'xyz']
    require(all(v.dtype.kind=='f' and v.dtype.itemsize==4 and v.ndim==2 and v.shape==planes[0].shape for v in planes),'aligned float32 XYZ channels required')
    a=np.stack(planes,-1)
    good=np.isfinite(a).all(2)&(a>=0).all(2)
    if (p/'mask.tif').exists():
        mask=read('mask');h,w=good.shape
        require(mask.ndim==2 and mask.shape[0]%h==0 and mask.shape[1]%w==0,'raster mask does not align')
        good&=(mask>0).reshape(h,mask.shape[0]//h,w,mask.shape[1]//w).all((1,3))
    require(good.any(),'empty grid')
    return np.where(good[...,None],a,-1.).astype('<f4')
PAD=20
def extract(a,hint,pad=PAD):
    y,x=hint
    v=np.full((2*pad+1,2*pad+1,3),-1,'f4')
    s,t=sections(a.shape,hint,pad)
    v[t]=a[s]
    return v
def sections(shape,hint,pad=PAD):
    i=np.asarray(hint,dtype='i8')
    start=i-pad;end=i+pad+1
    low=np.maximum(start,0);high=np.minimum(end,shape[:2])
    require(np.all(low<high),'outside')
    sel=lambda a,b:tuple(slice(int(x),int(y))for x,y in zip(a,b))
    return sel(low,high),sel(low-start,high-start)
def merge(a,hint,b,pad=PAD):
    require(b.shape==(2*pad+1,2*pad+1,3) and b.dtype==np.float32,'tile')
    s,t=sections(a.shape,hint,pad)
    v=a.copy()
    v[s]=b[t]
    require(np.array_equal(extract(v,hint,pad),b),'outside change')
    return v
def write(p,a,tag='pin',gen=False):
    a=np.ascontiguousarray(a,'<f4')
    ok=(a>=0).all(2)
    require(a.ndim==3 and a.shape[2]==3 and ok.any()and (a[~ok]==-1).all()and np.isfinite(a).all(),'valid TIFXYZ')
    p=Path(p);p.mkdir(parents=True)
    for k,v in zip('xyz',np.moveaxis(a,2,0)):
        tifffile.imwrite(p/(k+'.tif'),np.ascontiguousarray(v),metadata=None)
    tifffile.imwrite(p/'mask.tif',ok.astype('u1')*255,metadata=None)
    if gen:tifffile.imwrite(p/'generations.tif',ok.astype('<u2'),metadata=None)
    key=str(uuid.uuid5(uuid.NAMESPACE_URL,'urn:pin:'+str(tag)+':'+g.digest(a)))
    v=a[ok]
    meta=dict(type='seg',format='tifxyz',uuid=key,scale=[.05,.05],bbox=[v.min(0).tolist(),v.max(0).tolist()],source='Sentry 0.3')
    if gen:meta['max_gen']=1
    g.write(p/'meta.json',meta)
    require(np.array_equal(tif(p),a),'different after export')
    return key

