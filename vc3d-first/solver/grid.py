"""Shared local TIFXYZ readers. No reference reader, network or training code."""
from pathlib import Path
import hashlib,os,sys,json,shutil,subprocess,csv
import numpy as np
import tifffile
HERE=Path(__file__).resolve().parent
ARMS=('input','sharp-safe-04','tide-04')
NAMES=('original','sharp','tide')
UNIT=4
VIEW=24

def require(d,s):
    if not d:raise ValueError(s)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:f.write(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def table(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def deny(ev,args):
    if ev in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline use only')
def guard(path,reserve=12.25):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    free=shutil.disk_usage(p).free/2**30
    require(free>=reserve,'insufficient disk headroom')
    if sys.platform=='darwin':
        require(int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level']))==1,'memory pressure')
    return round(free,3)
def grids(paths,match=False):
    expect=read(HERE/'sources.json')['full']if match else None
    out={};identity={};shape=None
    for name,arm,path in zip(NAMES,ARMS,paths,strict=True):
        path=Path(path)
        meta=read(path/'meta.json')
        require(len(meta['scale'])==2 and np.allclose(meta['scale'],[.05,.05],atol=1e-6,rtol=0),'Gen19 pitch required')
        parts=[]
        for a in 'xyz':
            f=path/(a+'.tif')
            require(f.is_file(),'missing '+a)
            try:v=tifffile.memmap(f,mode='r')
            except ValueError:v=tifffile.imread(f,key=0)
            if shape is None:shape=v.shape
            require(v.dtype==np.dtype('<f4') and v.ndim==2 and v.flags.c_contiguous and v.shape==shape,'use aligned float32 XYZ channels')
            require(min(shape)>=3 and v.size<2**31,'grid dimension limit')
            parts.append(v)
        out[arm]=parts
        identity[arm]=dict(shape=list(shape),xyz=[digest(a)for a in parts])
        if match:
            require(identity[arm]=={k:expect[name][k]for k in ('shape','xyz')},'channel hash '+arm)
    for k in range(0,shape[0],32):
        block=slice(k,k+32)
        source=out[ARMS[0]][0][block]
        valid=source>=0
        for arm in ARMS:
            for v in out[arm]:
                a=v[block]
                require(np.all(np.where(valid,(a>=0)&(a<1.e6),a==-1)),'invalid, shifted or missing grid support')
    return out,identity
def extent(shape,unit=UNIT):return tuple((k-2)//unit+1 for k in shape)
def block_ids(uv,shape,unit=UNIT):
    rows,cols=shape;h,w=extent(shape,unit)
    require(np.isfinite(uv).all() and uv.min()>=-1e-6 and np.all(uv.max(0)<=np.asarray([rows,cols])-1+1e-6),'out-of-chart UV')
    y,x=np.floor(uv/unit).astype('i4').T
    return np.clip(y,0,h-1)*w+np.clip(x,0,w-1)
def view_index(sub,shape):
    _,w=extent(shape)
    return (sub//w//(VIEW//UNIT))*extent(shape,VIEW)[1]+(sub%w//(VIEW//UNIT))
def private_charts(q):
    return [q/'gen19',q/'palisade/prod1/sharp-safe-04.tifxyz',q/'palisade/prod1/tide-04.tifxyz']

