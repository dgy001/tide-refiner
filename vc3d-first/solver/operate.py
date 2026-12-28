"""Offline repair of VC3D TIFXYZ surfaces. Write new registered copies only."""
from pathlib import Path
import os,sys,tempfile,time,argparse,hashlib
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[variable]='1'
ROOT=Path(__file__).resolve().parent
if len(sys.argv)>1 and sys.argv[1]=='merge':
    import sentryfirst
import numpy as np,tifffile
import grid as g,pinio,integerB,fieldview
from grid import require
def destination(dest,parents):
    require(not dest.exists()and not dest.is_symlink(),'Choose a new output directory.')
    for folder in parents:
        require(not dest.resolve().is_relative_to(folder.resolve())and not folder.resolve().is_relative_to(dest.resolve()),'Choose an output away from the inputs.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    g.guard(dest,12.25)
def load(src):
    meta=g.read(src/'meta.json')
    scale=np.asarray(meta.get('scale',[]))
    require(scale.shape==(2,)and np.allclose(scale,.05,rtol=0.,atol=1.e-6),'Requires a 20-voxel TIFXYZ.')
    planes=[]
    for k in 'xyz':
        v=tifffile.imread(src/(k+'.tif'),maxworkers=1)
        require(v.ndim==2 and v.dtype.kind=='f'and v.dtype.itemsize==4 and np.isfinite(v).all(),'Use aligned finite float32 planes.')
        require(min(v.shape)>1 and v.size<=1_000_000,'Use a 2D chart with at most one million addresses.')
        planes.append(v)
    a=np.ascontiguousarray(np.stack(planes,2),'<f4')
    m=a[...,0]>=0.
    require(np.all(a[m]>=0)and np.all(a[~m]==-1),'XYZ holes must all be -1.')
    mask=src/'mask.tif'
    if mask.is_file():
        b=tifffile.imread(mask,maxworkers=1);h,w=m.shape
        require(b.ndim==2 and b.shape[0]%h==b.shape[1]%w==0,'Misaligned mask.')
        m&=(b>0).reshape(h,b.shape[0]//h,w,b.shape[1]//w).all((1,3))
        a[~m]=-1.
    require(m.any()and a[m].max(initial=0)<1.e5,'Empty or unsupported coordinates.')
    return a
def save_grid(root,a,title):
    target=root/'candidate.tifxyz'
    pinio.write(target,a,title)
    b=load(target)
    require(np.array_equal(a,b),'read-back mismatch')
    return b
def audit(x,q):
    one=integerB.contacts(x);two=integerB.contacts(q)
    delta=integerB.diff(one,two)
    return delta,one,two
def pair_list(root,x,q,one,two):
    rows=[]
    w=x.shape[1]
    for tag in ('interior','overlay','touch'):
        old=one[tag];new=two[tag]
        for ia,ib in sorted(old|new):
            state='removed'if(ia,ib)not in new else('added'if(ia,ib)not in old else'remains')
            a,b=divmod(ia//4,w);c,d=divmod(ib//4,w)
            rows.append(dict(state=state,kind=tag,row1=a,col1=b,face1=ia%4,row2=c,col2=d,face2=ib%4))
    if rows:g.dump(root/'contacts.csv',rows)
def end(root,dest):
    names={str(f.relative_to(root)):g.sha(f)for f in sorted(root.rglob('*'))if f.is_file()}
    g.write(root/'digests.json',names)
    require(not dest.exists()and not dest.is_symlink(),'The output path was taken during execution.')
    g.guard(dest,12.02)
    root.rename(dest)
    print('Open',dest/'review.html')
def nearest(x,q):
    from nearest import Index
    with Index(x,cap=45.,flip=True)as ix:r=float(ix.hit(np.asarray(q,'f8').reshape(1,3),limit=100.)[0,3])
    return min(r,100.)
def record_point(root,x,y,hint,q,profile,model,method,extra):
    import pointfix as pf,brush,tight
    require(method in ('Pin','BeamHook','SnapHook','SnapLocal'),'correction variant')
    f,b=pf.inputs(x,y,hint,q)
    out,log=pf.solve(x,hint,f,b,profile,model,methods=(method,))
    patch=out[method]
    z=pinio.merge(x,hint,patch)
    flags,test=tight.check(x,z)
    require(not test['denied'],'changed patch failed the endpoint gate')
    actual=save_grid(root,z,method)
    error,old,new=audit(x,actual)
    pair_list(root,x,actual,old,new)
    size=np.linalg.norm(actual.astype(float)-x,axis=-1)
    changed=np.flatnonzero(size>0.)
    order=changed[np.argsort(-size.ravel()[changed],kind='stable')]
    largest=[]
    for i in order[:12]:
        r,c=map(int,np.unravel_index(i,size.shape))
        largest.append([r,c,float(size[r,c]),*map(float,actual[r,c])])
    info=dict(mode=method,before=nearest(x,q),after=nearest(actual,q),
              changed=int(len(changed)),peak=float(size.max()),largest=largest,
              xyz=list(map(float,q)),hint=list(map(int,hint)),input=g.digest(x),guide=g.digest(y),
              output=g.digest(actual),stable_projection=f.good,guard=test,solver=log[method],
              profile_source=extra,**error)
    info['review_required']=bool(info['after']>5. or any(error['exact_'+k+'_added']for k in ('interior','touch','overlay','zero')))
    g.write(root/'report.json',info)
    tifffile.imwrite(root/'motion.tif',size.astype('f4'),metadata=None)
    fieldview.pin(root,f,patch,profile,hint,info)
    print(f"{method} mark {info['before']:.3f} to {info['after']:.3f} voxels. Changed vertices {len(changed)}. New interior pairs {error['exact_interior_added']}.")
    return info
def point(q):
    import channel,pointfix as pf,stratum
    paths=[q.original,q.m7]+[d for d in (q.points,q.guide)if d]
    destination(q.new,paths)
    x=load(q.original)
    if q.points:
        doc=g.read(q.points)
        require(str(doc.get('vc_pointcollections_json_version'))=='1','VC3D point collections v1 required.')
        rows=list(doc['collections'].values())
        require(len(rows)==1 and len(rows[0]['points'])==1,'Expected one collection with one XYZ mark.')
        xyz=next(iter(rows[0]['points'].values()))['p']
        if q.cell is None:
            require('anchor2d'in rows[0],'Supply --cell ROW COLUMN in grid coordinates.')
            cx,cy=rows[0]['anchor2d']
            require(all(isinstance(v,(int,float))and float(v).is_integer()for v in (cx,cy)),'Use a grid hint, or specify --cell.')
            q.cell=[int(cy),int(cx)]
    else:xyz=q.xyz
    require(q.cell is not None,'Supply --cell ROW COLUMN in grid coordinates.')
    hint=tuple(q.cell)
    require(all(-2<=v<=x.shape[i]+1 for i,v in enumerate(hint)),'Hint is outside the chart.')
    vol=channel.Volume(q.m7);vol.batch=1
    xyz=np.asarray(xyz,'f8')
    require(xyz.shape==(3,)and np.isfinite(xyz).all()and (xyz>=0).all()and (xyz[::-1]<vol.shape).all(),'Click must be in the supplied ZYX volume.')
    outside=int((x[x[...,0]>=0][:,::-1]>=np.array(vol.shape)).any(1).sum())
    require(outside<int((x[...,0]>=0).sum()),'Entire chart outside volume. Check the frame.')
    if outside:print('Cropped M7. Check the click and neighborhood carefully. Vertices outside',outside,flush=True)
    start=time.perf_counter()
    if q.guide:
        y=load(q.guide)
        require(x.shape==y.shape and np.array_equal(x[...,0]>=0,y[...,0]>=0),'Registered guide with the original mask required.')
    else:y=pf.snap(x,x[...,0]>=0,vol)[0]
    frame,_=pf.inputs(x,y,hint,xyz)
    r,keys=stratum.snap(frame,vol)
    vol.cache.clear()
    profiles=stratum.decode(frame,r)
    note=dict(source='local M7',pages=vol.refs,seconds=time.perf_counter()-start,precomputed_guide=bool(q.guide))
    with tempfile.TemporaryDirectory(dir=q.new.parent,prefix='.pin-')as d:
        dest=Path(d)/'new';dest.mkdir()
        record_point(dest,x,y,hint,xyz,profiles,None,q.method,note)
        end(dest,q.new)
def record_merge(root,x,y,m):
    import sentryfirst as sf,protect,tight
    protect.validate(x,y,m)
    start=time.perf_counter()
    proposed,s=sf.first(x,y,m)
    elapsed=time.perf_counter()-start
    actual=save_grid(root,proposed,'Sentry First')
    report,items=protect.summarize(x,actual,m,must_be_accepted=False)
    flags,_=tight.check(x,y)
    require(not report['active']['denied'],'full endpoint audit failed')
    preview,rows,counts=protect.mapdata(x,y,actual,flags)
    if items:g.dump(root/'groups.csv',items)
    if rows:g.dump(root/'inspect.csv',rows)
    extra=(y==x).all(2)&(actual!=x).any(2)
    if extra.any():
        r,c=np.nonzero(extra)
        g.dump(root/'additional.csv',[dict(row=i,column=j,x=actual[i,j,0],y=actual[i,j,1],z=actual[i,j,2],
             distance=float(np.linalg.norm(actual[i,j].astype(float)-x[i,j])))for i,j in zip(r,c)])
    for name,a in [('review',preview),('additional',extra.astype('u1')*255),('editable',m.astype('u1')*255)]:
        tifffile.imwrite(root/(name+'.tif'),a,metadata=None)
    error,old,new=audit(x,actual)
    pair_list(root,x,actual,old,new)
    mixed=[report['uncapped'][k]for k in ('same','mixed')]+[report['adjacent']['all']]
    trouble=bool(any(v['added']or v['deeper']for v in mixed)or any(error['exact_'+k+'_added']for k in ('interior','touch','overlay','zero')))
    info=dict(mode='First',input=g.digest(x),guide=g.digest(y),output=g.digest(actual),editable=g.digest(m),
              seconds=elapsed,choice=s,movement=counts,details=report,audit=error,review_required=trouble)
    g.write(root/'report.json',info)
    fieldview.merge(root,x,m,preview,items,info)
    print('Sentry First removed',error['exact_interior_removed'],'and introduced',error['exact_interior_added'],'native interior pairs.')
    return info
def merge(q):
    destination(q.new,[q.original,q.proposal])
    x=load(q.original);y=load(q.proposal)
    require(x.shape==y.shape,'Expected identical grid shapes.')
    m=(x!=y).any(2)
    if q.full:m=x[...,0]>=0
    if q.editable:
        img=tifffile.imread(q.editable,maxworkers=1)
        require(img.shape==m.shape and img.dtype.kind in 'iub','Integer mask at grid resolution required.')
        m=(x[...,0]>=0)&(img>0)
    with tempfile.TemporaryDirectory(dir=q.new.parent,prefix='.sentry-')as d:
        dest=Path(d)/'new';dest.mkdir()
        record_merge(dest,x,y,m)
        end(dest,q.new)
def main():
    sys.addaudithook(g.deny)
    parser=argparse.ArgumentParser(description=__doc__)
    s=parser.add_subparsers(dest='action',required=True)
    a=s.add_parser('click',help='One reviewed point in local voxel XYZ.')
    for k in ('original','m7','new'):a.add_argument(k,type=Path)
    v=a.add_mutually_exclusive_group(required=True)
    v.add_argument('--points',type=Path,help='One VC3D point collection in this chart frame.')
    v.add_argument('--xyz',type=float,nargs=3,metavar=('X','Y','Z'))
    a.add_argument('--cell',nargs=2,type=int,metavar=('ROW','COLUMN'),help='Approximate material address in mesh steps.')
    a.add_argument('--guide',type=Path,help='Aligned Snap draft. Otherwise computed from M7.')
    a.add_argument('--method',choices=('SnapHook',),default='SnapHook')
    b=s.add_parser('merge',help='Two same-grid 20-voxel TIFXYZ charts.')
    for k in ('original','proposal','new'):b.add_argument(k,type=Path)
    group=b.add_mutually_exclusive_group()
    group.add_argument('--editable',type=Path)
    group.add_argument('--full',action='store_true',help='Allow repairs of old crossings on every valid vertex.')
    opts=parser.parse_args()
    (point if opts.action=='click'else merge)(opts)
if __name__=='__main__':main()
