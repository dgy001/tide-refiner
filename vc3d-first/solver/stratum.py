"""Local material ribbons from observed binary volume samples. No truth data."""
from pathlib import Path
import numpy as np,os,time,sys,hashlib
from scipy import ndimage as ndi
import grid as g,channel,brush,pinio
from grid import require
FINE=4
HALF=46
SIDE=13
PAD=pinio.PAD
def grid(f):
    a=f.a
    # Subdivide each cell along its actual faces. Edges and vertices with
    # incident triangles are retained from both sides, including next to holes.
    shape=2*FINE*SIDE+1
    z=np.arange(shape)/FINE+PAD-SIDE
    uv=np.stack(np.meshgrid(z,z,indexing='ij'),2)
    y,x=uv.transpose(2,0,1)
    n=np.moveaxis(f.axis,-1,0)
    valid=ndi.map_coordinates(f.region.astype(float),[y,x],order=1,prefilter=False)
    vec=lambda b:np.stack([ndi.map_coordinates(field,[y,x],order=1,prefilter=False) for field in b],2)
    normals=brush.normalize(vec(n))
    # Piecewise triangle interpolation for positions. Exactly supported
    # vertices are valid even when a selected half-cell is missing.
    i=y.astype(int);j=x.astype(int)
    r=y-i;s=x-j
    tl=a[i,j];tr=a[i,j+1];bl=a[i+1,j];br=a[i+1,j+1]
    cut=(tl[...,0]>=0)&(br[...,0]>=0)
    u=np.where(cut,np.minimum(s,r),np.maximum(0.,r+s-1.))
    p=np.zeros_like(tl)
    live=np.zeros_like(y)
    for v,w in [(tl,1.-r-s+u),(bl,r-u),(tr,s-u),(br,u)]:
        p+=w[...,None]*v
        live+=w*(v[...,0]>=0)
    dist=brush.norm(uv-f.uv)
    good=(live>.999)&(valid>.48)&(dist<=12.25)&(brush.norm(normals)>.99)
    return dict(uv=uv,q=p,n=normals,r=dist,valid=good)
def snap(f,volume):
    if not f.good:return dict(active=False,data=np.empty(0,'u1')),{}
    maps=grid(f);valid=maps['valid']
    points=maps['q'][valid];beams=maps['n'][valid]
    y,keys=volume.scan(points,beams,HALF,record=True)
    rec=dict(active=True,data=np.rint(np.clip(y,0,1)*255.).astype('u1'))
    return rec,keys
def decode(f,b):
    require(bool(b['active'])==f.good,'frame mismatch')
    if not f.good:return None
    loc=grid(f)
    active=loc['valid']
    x=np.zeros(active.shape+(2*HALF+1,),'f4')
    require(b['data'].shape==(active.sum(),x.shape[2]),'profile shape')
    x[active]=b['data']*(1./255.)
    loc['x']=x
    return loc
def packet(f,event,home,*,volume=None,save=True):
    base=home/event
    p=base.with_suffix('.npz');doc=base.with_suffix('.json')
    init=dict(source=g.digest(f.tile),target=f.q.tolist(),pitch=FINE,width=SIDE,depth=HALF,
              code=[g.sha(Path(__file__).parent/k)for k in ('stratum.py','channel.cpp','channel.py','brush.py','pinpoint.py')])
    if doc.exists():
        info=g.read(doc)
        require(info['settings']==init and g.sha(p)==info['sha'],'changed packet')
        b=dict(np.load(p,allow_pickle=False))
    else:
        require(volume is not None,'read-only packet store')
        b,keys=snap(f,volume)
        if save:
            require(not p.exists(),'partial packet')
            np.savez_compressed(p,**b)
            g.write(doc,dict(settings=init,sha=g.sha(p),keys=keys))
    return decode(f,b)
def build_train():
    import roster
    sel=Path('train02');out=Path('ribbon02');out.mkdir(exist_ok=True)
    require(g.sha(sel/'complete.json')==g.read('pin-A.json')['selection'],'training selection')
    volume=channel.registered(roster.folder('man'))
    t=time.monotonic();hashes={}
    for site,rank in roster.series('train'):
        d=sel/roster.name(site,rank)
        a,_=roster.original(site,rank)
        requests=g.read(d/'requests.json')
        print('read',rank,g.guard(out,12.42),flush=True)
        for r in requests:
            key=r['event']
            require(r['phase']=='train'and r['xyz'][2]>=2850. and r['site']=='man','development domain')
            hint=r['row'],r['col']
            f=brush.Frame(pinio.extract(a,hint),r['xyz'])
            b=packet(f,key,out,volume=volume)
            hashes[key]=g.sha(out/(key+'.json'))
        print('done',rank,len(hashes),'elapsed',round(time.monotonic()-t,2),'free',g.guard(out,12.36),'unique pages',len(volume.refs),flush=True)
    marker=out/'complete.json'
    if not marker.exists():g.write(marker,hashes)
    require(g.read(marker)==hashes,'index changed')
    print('complete',g.sha(marker))
if __name__=='__main__':
    sys.addaudithook(g.deny)
    build_train()

