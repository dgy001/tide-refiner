"""Independent all-face sweep for the supplied demonstration surfaces."""
import sys,os,shutil,platform,subprocess,hashlib,uuid,functools
from pathlib import Path
import numpy as np
from nearest import I,F,P,ptr
from grid import require
import ctypes as c,grid as g
ROOT=Path(__file__).resolve().parent
NAMES='before_faces before_pairs after_faces after_pairs before before_mixed after after_mixed added added_mixed removed removed_mixed deeper deeper_mixed'.split()
@functools.lru_cache(None)
def load(native=False):
    d=Path(os.environ.get('PIN_BUILD',Path.cwd()/'objects'))
    d.mkdir(exist_ok=True,parents=True)
    src=ROOT/'sweep.cpp'
    wind=g.sha(ROOT/'windcheck/selfcross.cpp')
    require(wind=='c00976996670b277352db501b5cbe27b28ab7b984104dedfbe8f55b7055da5a5','narrow phase changed')
    compiler=shutil.which(os.getenv('CXX','c++'))
    require(compiler,'C++17 compiler')
    flags=['-std=c++17','-O3','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin'else '-shared']
    version=subprocess.check_output([compiler,'--version'])
    key=hashlib.sha256(version+(g.sha(src)+str(flags)+wind+platform.machine()).encode()).hexdigest()
    dest=d/('sweep-'+key[:16]+('.dylib'if sys.platform=='darwin'else '.so'))
    receipt=dest.with_suffix('.json')
    if not dest.exists():
        tmp=d/(uuid.uuid4().hex+dest.suffix)
        subprocess.run([compiler,*flags,str(src),'-o',str(tmp)],check=True)
        tmp.rename(dest)
        g.write(receipt,dict(key=key,binary=g.sha(dest)))
    require(g.read(receipt)==dict(key=key,binary=g.sha(dest)),'invalid local build')
    k=getattr(c.CDLL(str(dest.resolve())),'obj_sweep' if native else 'pin_sweep')
    k.argtypes=[I,I,P,P,F,P];k.restype=I
    return k
def count(a,b,cap=60.):
    x=np.ascontiguousarray(a,'<f4');q=np.ascontiguousarray(b,'<f4')
    require(x.shape==q.shape and x.ndim==3 and x.shape[-1]==3 and np.isfinite(x).all()and np.isfinite(q).all(),'XYZ')
    require(x.shape[0]*x.shape[1]<=2_000_000,'full census size limit')
    out=np.zeros(16,'i8')
    code=load()(*x.shape[:2],ptr(x),ptr(q),float(cap),ptr(out))
    require(code==0,'sweep error')
    return dict(zip(NAMES,map(int,out)))
def quality(a,b):
    # Compute independent endpoint face/edge properties on faces touched by a change.
    require(a.shape==b.shape and np.array_equal(a[...,0]>=0,b[...,0]>=0),'support change')
    m=(a!=b).any(2)
    require(np.all((a[...,0]>=0)|~m),'void changed')
    shape=a.shape[:2]
    v=np.indices(shape)
    orig=a.astype(float);out=b.astype(float)
    stats=dict(changes=int(m.sum()),moved_max=0.,cut45=0,cut60=0,flip=0,min_cos=1.,min_projected=1.,max_area=1.,strain=0.)
    norm=lambda x:np.linalg.norm(x,axis=-1)
    if not m.any():return stats
    stats['moved_max']=float(np.max(norm(out[m]-orig[m]),initial=0.))
    for trans in (0,1):
        p=orig.swapaxes(0,trans);q=out.swapaxes(0,trans)
        live=(p[...,0]>=0);moved=m.swapaxes(0,trans)
        good=live[:-1]&live[1:]&(moved[1:]|moved[:-1])
        old=norm(p[1:][good]-p[:-1][good])
        cur=norm(q[1:][good]-q[:-1][good])
        keep=old<=60.
        # Only sides belonging to an actual face are constrained by the edit gate.
        neighbors=np.zeros_like(good)
        both=live[1:]|live[:-1]
        neighbors[:,1:]|=both[:,:-1];neighbors[:,:-1]|=both[:,1:]
        keep&=neighbors[good]
        if keep.any():stats['strain']=max(stats['strain'],float(np.max(abs(cur[keep]/np.maximum(1e-8,old[keep])-1))))
    offsets=[(0,0),(1,0),(0,1),(1,1)]
    def corners(v):
        h,w=a.shape[:2]
        return [v[y:y+h-1,x:x+w-1]for y,x in offsets]
    p,q,h=corners(orig),corners(out),corners(m)
    for omit in range(4):
        t=[i for i in range(4)if i!=omit]
        active=np.logical_and.reduce([p[i][...,0]>=0 for i in t])&np.logical_or.reduce([h[i]for i in t])
        def face(z):
            i,j,k=[z[r][active]for r in t]
            return np.cross(j-i,k-i),np.maximum.reduce([norm(j-i),norm(k-i),norm(k-j)])
        A,x=face(p);B,y=face(q)
        stats['cut45']+=int(np.count_nonzero((x<=45.)!=(y<=45.)))
        stats['cut60']+=int(np.count_nonzero((x<=60.)!=(y<=60.)))
        keep=(x<=60.)|(y<=60.)
        if not keep.any():continue
        A=A[keep];B=B[keep]
        d=np.einsum('ij,ij->i',A,B)
        sa=norm(A);sb=norm(B)
        stats['flip']+=int((d<=0.).sum())
        stats['min_cos']=min(stats['min_cos'],float(np.min(d/np.maximum(1e-15,sa*sb))))
        stats['min_projected']=min(stats['min_projected'],float(np.min(d/np.maximum(1e-15,sa**2))))
        stats['max_area']=max(stats['max_area'],float(np.max(sb/np.maximum(1e-15,sa))))
    return stats
def assert_clean(r):
    require(not any(r[k] for k in ['flip','cut45','cut60','added','added_mixed','deeper','deeper_mixed']),'crossing or connectivity regression')
    require(r['min_cos']>=.519999 and r['min_projected']>=.319999 and r['max_area']<=1.900001 and r['strain']<=.240001,'distortion regression')

