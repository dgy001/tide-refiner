"""Offline-only M7 access. Verify compressed pages on MANBp and unpacked pages on 0172."""
from pathlib import Path
import ctypes as c,hashlib,os,sys,time
from collections import OrderedDict
import numcodecs
import numpy as np
import grid as g
from nearest import compilecpp,ptr,I,F,P
from grid import require
numcodecs.blosc.set_nthreads(1)
class Volume:
    def __init__(self,path,receipt=None):
        self.d=Path(path).resolve()
        doc=g.read(self.d/'.zarray')
        require(doc.get('zarr_format')==2 and np.dtype(doc['dtype'])==np.uint8 and doc.get('fill_value')in (None,0)
                and not doc.get('filters')and doc.get('order')=='C','uint8 C-order binary Zarr v2 required')
        self.sep=doc.get('dimension_separator','.')
        require(self.sep in ('/','.'),'unsupported Zarr keys')
        comp=doc.get('compressor')
        require(not comp or comp.get('id')in ('blosc','zstd','gzip','zlib'),'unsupported codec')
        self.unpack=numcodecs.get_codec(comp).decode if comp else bytes
        self.shape=tuple(doc['shape']);self.chunks=tuple(doc['chunks'])
        require(len(self.shape)==len(self.chunks)==3 and all(type(k)==int and 0<k<2**24 for k in (*self.shape,*self.chunks)),'volume dimensions')
        self.raw=int(np.prod(self.chunks))
        require(self.raw<=2**26 and max(self.chunks)<=1024,'page size limit')
        self.meta=np.array(self.shape+self.chunks,'i4')
        self.mshape=tuple((n+b-1)//b for n,b in zip(self.shape,self.chunks))
        self.total=int(np.prod(self.mshape))
        require(0<self.total<1.e7,'too many pages')
        self.manifest=g.read(receipt)['pages']if receipt else None
        if self.manifest and '.zarray'in self.manifest:
            require(g.sha(self.d/'.zarray')==self.manifest['.zarray'][1],'array metadata')
        self.batch=max(1,(144*1024*1024)//self.raw)
        self.refs={};self.cache=OrderedDict()
        lib=compilecpp('channel')
        args=[P,I,P,P,I,F,P]
        lib.pin_required.argtypes=args;lib.pin_required.restype=I
        lib.pin_profiles.argtypes=args+[P];lib.pin_profiles.restype=I
        self.api=lib
    def block(self,i):
        if i in self.cache:
            self.cache.move_to_end(i);return self.cache[i]
        s=self.sep.join(map(str,np.unravel_index(i,self.mshape)))
        p=self.d/s
        if not p.exists():
            require(self.manifest is None or s not in self.manifest,'missing registered M7 page '+s)
            self.refs[s]=None;return None
        require(p.is_file() and p.resolve().is_relative_to(self.d),'invalid volume path')
        raw=p.read_bytes()
        val=hashlib.sha256(raw).hexdigest()
        page=np.frombuffer(self.unpack(raw),dtype='u1')
        require(page.size==self.raw,'incorrect M7 page length')
        if self.manifest is not None:
            require(s in self.manifest,'unregistered page '+s)
            check=self.manifest[s]
            if isinstance(check,list):require(check==[len(raw),val],'compressed M7 hash '+s)
            else:require(check==g.digest(page),'M7 data hash '+s)
        self.cache[i]=page;self.refs[s]=val
        if len(self.cache)>self.batch:self.cache.popitem(last=False)
        return page
    def scan(self,p,n,half,spacing=1.,record=False):
        a=np.ascontiguousarray(p,'f8');d=np.ascontiguousarray(n,'f8')
        require(0<half<=256 and isinstance(half,int) and 0<spacing<10 and a.shape==d.shape
                and a.ndim==2 and a.shape[1]==3 and len(a)<10**7 and np.all(np.isfinite(a))
                and np.all(np.isfinite(d))and np.max(abs(a),initial=0)<1.e7 and np.max(abs(d),initial=0)<=1.0001,'profile coordinates')
        dest=np.zeros((len(a),2*half+1),'f4')
        if not len(a):return (dest,{}) if record else dest
        args=self.meta,len(a),ptr(a),ptr(d),half,float(spacing)
        args=ptr(args[0]),*args[1:]
        pids=np.zeros(self.total,'u1')
        require(self.api.pin_required(*args,ptr(pids))==0,'page discovery')
        take=np.flatnonzero(pids)
        present=[];keys=[]
        for i in take:
            s=self.sep.join(map(str,np.unravel_index(i,self.mshape)))
            if (self.d/s).exists():present.append(int(i))
            else:require(self.block(i)is None,'page missing')
            if record:keys.append(s)
        for start in range(0,len(present),self.batch):
            ids=present[start:start+self.batch]
            # Holding references here also protects evicted pages until the native call returns.
            loaded=[self.block(i)for i in ids]
            refs=(P*self.total)()
            for i,b in zip(ids,loaded):refs[i]=ptr(b)
            require(self.api.pin_profiles(*args,refs,ptr(dest))==0,'profile kernel')
            del loaded
        require(np.max(dest,initial=0)<=1.000001 and np.min(dest,initial=0)>=0,'profile out of range')
        if record:return dest,{s:self.refs[s]for s in keys}
        return dest
def registered(d):
    r=d/'m7all-receipt.json'
    if not r.exists():r=d/'m7.json'
    return Volume(d/'m7.zarr/0',r)
def check():
    # Use integer, half-pixel, random, inter-page and zero-border samples.
    vol=registered(Path(os.environ['V'])/'data')
    rng=np.random.default_rng(9494)
    a=rng.uniform([1571,1790,3051],[1799,2073,3401],(300,3))
    a[:50]=np.round(a[:50]);a[50:100]=np.floor(a[50:100])+.5
    a[100:140,2]=3071.4;a[140:175,0]=1727.25
    a[:3]=[[-1,10,3100],[9999,2000,3400],[-450,-450,3051]]
    d=rng.normal(size=a.shape);d/=np.linalg.norm(d,axis=1)[:,None]
    d[100:170,2]=0.
    t=time.monotonic()
    y,keys=vol.scan(a,d,6,record=True)
    print('samples',y.shape,'mean',y.mean(),'pages',len(keys),'elapsed',time.monotonic()-t)
    def point(ijk):
        m=tuple(ijk//vol.chunks)
        ii=np.ravel_multi_index(m,vol.mshape)
        block=vol.block(ii)
        return int(block is not None and block.reshape(vol.chunks)[tuple(ijk%vol.chunks)]!=0)
    err=[]
    for j in range(len(a)):
        for k in (-6,0,5):
            z=(a[j]+d[j]*k)[::-1];base=np.floor(z).astype(int);t=z-base
            expected=0.
            if np.all((base>=0)&(base+1<vol.shape)):
                for xy in np.ndindex(2,2,2):expected+=np.prod(np.where(xy,t,1.-t))*point(base+xy)
            err.append(abs(y[j,k+6]-expected))
    print('maximum difference',max(err),'nonzero',np.count_nonzero(y))
    require(max(err)<1e-6 and np.count_nonzero(y)>40,'independent sampling mismatch')
if __name__=='__main__':
    sys.addaudithook(g.deny)
    check()

