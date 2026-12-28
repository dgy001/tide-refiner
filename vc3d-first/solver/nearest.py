"""Tiny Python adapter for the nearest-triangle evaluator. No learned parameters."""
import grid as g
from grid import require
from pathlib import Path
import ctypes as c,platform,subprocess,os,sys,shutil,hashlib,uuid,functools
import numpy as np
ROOT=Path(__file__).resolve().parent
I,F,P=c.c_int,c.c_double,c.c_void_p
def ptr(a):return None if a is None else P(a.ctypes.data)
@functools.lru_cache(None)
def compilecpp(module='near'):
    deps={'near':['vellum/surface.cpp','signet/tri.cpp'],'sentry':['windcheck/selfcross.cpp'],
        'passage':[],'channel':[],'springs':[],'circuit':[],'forest':[],'lace':[],'lift':[]}
    d=Path(os.environ.get('PIN_BUILD',Path.cwd()/'objects'))
    d.mkdir(parents=True,exist_ok=True)
    source=ROOT/(module+'.cpp')
    files=[source,*[ROOT/k for k in deps[module]]]
    compiler=shutil.which(os.getenv('CXX','c++'))
    require(compiler,'C++17 compiler needed')
    compiler_version=subprocess.check_output([compiler,'--version']).decode()
    cfg=['-std=c++17','-O3','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin'else '-shared']
    base=''.join(g.sha(f)for f in files)+str(cfg)+compiler_version+platform.machine()
    fingerprint=hashlib.sha256(base.encode()).hexdigest()
    dest=d/(module+'-'+fingerprint[:20]+('.dylib' if sys.platform=='darwin'else '.so'))
    note=dest.with_suffix('.json')
    if not dest.exists():
        tmp=d/(uuid.uuid4().hex+dest.suffix)
        subprocess.run([compiler,*cfg,str(source),'-o',str(tmp)],check=True)
        tmp.rename(dest)
        g.write(note,dict(build=fingerprint,digest=g.sha(dest),compiler=compiler_version,flags=cfg))
    record=g.read(note)
    require(record['build']==fingerprint and record['digest']==g.sha(dest),'mismatched binary')
    return c.CDLL(str(dest.resolve()))
@functools.lru_cache(None)
def api():
    lib=compilecpp()
    for f,args,ret in [(lib.surface_new,[I,I,P,F,I,P,P],P),(lib.surface_del,[P],None),(lib.pin_hits,[P,I,P,P,F,P],I)]:
        f.argtypes=args;f.restype=ret
    return lib
class Index:
    def __init__(self,a,cap=45.,flip=True,weights=False):
        self.raw=None
        self.xyz=v=np.ascontiguousarray(a,'<f4')
        require(v.ndim==3 and v.shape[2]==3 and min(v.shape[:2])>=2 and v.size<1<<30 and np.isfinite(v).all(),'surface')
        self.mass=np.empty(v.shape[:2]+(4,),'f8')if weights else None
        size=c.c_int64()
        self.api=api()
        self.raw=self.api.surface_new(*v.shape[:2],ptr(v),cap,int(flip),ptr(self.mass),c.byref(size))
        require(self.raw,'could not build index')
        self.faces=size.value
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def close(self):
        if self.raw:self.api.surface_del(self.raw);self.raw=None
    def __del__(self):self.close()
    def hit(self,q,n=None,limit=60.):
        q=np.ascontiguousarray(q,'f8')
        if n is not None:n=np.ascontiguousarray(n,'f8')
        require(self.raw and q.ndim==2 and q.shape[1]==3 and np.isfinite(q).all()and len(q)<2**29,'bad xyz')
        require(n is None or (q.shape==n.shape and np.isfinite(n).all()),'bad normals')
        out=np.empty((len(q),8),'f8')
        require(self.api.pin_hits(self.raw,len(q),ptr(q),ptr(n),limit,ptr(out))==0,'query failed')
        return out
if __name__=='__main__':
    sys.addaudithook(g.deny)
    a,b=np.indices((24,26))
    q=np.stack((a*10.,b*10.,5.+a+b),-1)
    r=np.random.default_rng(3147)
    points=r.uniform((.1,.2),(22.9,24.8),(1100,2))
    p=np.column_stack((points*10.,points.sum(1)+5.))
    n=np.array([-.1,-.1,1.]);n/=np.linalg.norm(n)
    xyz=p+n*r.uniform(-10,10,(len(p),1))
    for f in (False,True):
        with Index(q,flip=f,weights=True)as v:
            h=v.hit(xyz)
            require(np.max(abs(points-h[:,5:7]))<1e-8,'uv')
            require(np.max(abs(p-h[:,:3]-xyz))<1e-8,'xyz')
            require(np.max(abs(h[:,3]-np.linalg.norm(xyz-p,axis=1)))<1e-8,'distance')
            print(f,v.faces,v.mass[...,3].sum(),'all good')

