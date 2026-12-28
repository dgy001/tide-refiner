"""Sentry 0.3. Return a new same-grid TIFXYZ with an audit and a review list."""
from pathlib import Path
import sys,os,argparse,tempfile,time
import numpy as np,tifffile
import grid as g,pinio,sweep,tight,corals,clearfull,nearby,stitch,truss
from grid import require
ROOT=Path(__file__).resolve().parent
TAGS=('limit','repair','joint')
def support(x):return x[...,0]>=0.
def geometry(x):
    return dict(shape=list(x.shape),valid=int(support(x).sum()),sha=g.digest(x))
def validate(x,y,mask):
    require(x.shape==y.shape and x.ndim==3 and x.shape[2]==3 and 2<=min(x.shape[:2]) and x.shape[0]*x.shape[1]<=1_000_000,'two registered 2D charts with at most one million grid addresses required')
    require(x.dtype==y.dtype==np.float32 and mask.dtype==np.bool_ and mask.shape==x.shape[:2],'float32 charts and aligned scope')
    require(np.array_equal(support(x),support(y)) and np.isfinite(x).all()and np.isfinite(y).all(),'finite registered charts with matching valid vertices')
    require(not np.any(mask&~support(x))and np.array_equal(x[~mask],y[~mask]),'a proposed edit lies outside the editable region')
def variant(x,y,mask,mode):
    validate(x,y,mask)
    require(mode in TAGS,'choose limit, repair or joint')
    flags,initial=tight.check(x,y)
    q,rec=stitch.solve(x,y,mask,'limit'if mode=='limit'else'repair')
    require(rec['trace'][0]==initial,'replicate active audit')
    edits=[]
    if mode=='joint':
        q,edits,logs=truss.assemble(x,y,q,mask,'balanced',early=True,relax=True)
    validate(x,q,mask)
    return q,dict(raw=initial,rounds=rec['trace'],search=rec['search'],extra=rec['n'],joint=edits),flags
def summarize(x,z,mask,*,must_be_accepted=False):
    active=tight.check(x,z)[1]
    indicators=sweep.quality(x,z)
    table=corals.pairs(x,z)
    census=clearfull.table(x,z)
    edge=nearby.pairs(x,z)
    combined=stitch.extended(x,z,table,edge)
    local={}
    details=[];rollup=[]
    for key in ('all','native'):
        subset,ls,tot=corals.split(x,table,mask,key)
        rt=[census['native']]if key=='native'else [census['same'],census['mixed']]
        require(int(np.sum(subset[:,2]>1e-8))==int(sum(a['old']for a in rt))and int(np.sum(subset[:,3]>1e-8))==int(sum(a['now']for a in rt)),'two contact lists disagree')
        subset,ls,tot=corals.split(x,combined,mask,key)
        t=edge[edge[:,9]>0.]if key=='native'else edge
        r=nearby.quick(t)
        local[key]=dict(zip(('old','now','removed','added','old_length','new_length','added_length'),r))
        local[key]['deeper']=int(np.sum((t[:,2]>1.e-8)&(t[:,3]>t[:,2]+.25)))
        if must_be_accepted:
            require(not local[key]['added'] and not local[key]['deeper'],'adjacent failure')
        for r in ls:
            j=int(r['component'].min());idx=np.unravel_index(j,mask.shape);p=x[idx]
            details.append(dict(kind=key,**{k:v for k,v in r.items()if k not in ('component','links')},
                 sample_row=int(idx[0]),sample_column=int(idx[1]),x=float(p[0]),y=float(p[1]),z=float(p[2])))
        rollup.append(dict(kind=key,**tot))
    if must_be_accepted:
        validate(x,z,mask)
        require(not any(active[k]for k in ('denied','new_same','new_mixed','deeper','closer','hidden','cutoffs')),'active audit failed')
        sweep.assert_clean(dict(indicators,added=census['same']['added'],added_mixed=census['mixed']['added'],
                                deeper=census['same']['deeper'],deeper_mixed=census['mixed']['deeper']))
        for d in census.values():
            require(not any(d[k]for k in ('added','deeper','near_added','false_new','ambiguous','disagreement')),'uncapped full audit failed')
    return dict(active=active,shape=indicators,uncapped=census,adjacent=local,clusters=rollup),details
def mapdata(x,y,q,flags):
    moved=(y!=x).any(2)
    altered=(q!=y).any(2)
    held=altered&~(q!=x).any(2)
    requested=y.astype(float)-x;actual=q.astype(float)-x
    den=np.sum(requested**2,axis=2)
    rate=np.sum(requested*actual,axis=2)/np.maximum(1.e-18,den)
    deviation=np.linalg.norm(actual-requested*np.clip(rate,0.,1.)[...,None],axis=2)
    outside=altered&~held&((deviation>.001)|~moved)
    raster=np.zeros(flags.shape,'u1')
    raster[moved]=64;raster[altered]=144;raster[outside]=208;raster[held]=255
    dist=np.linalg.norm(actual-requested,axis=2)
    ids=np.flatnonzero(altered)
    rows=[]
    for idx in ids[np.argsort(-dist.ravel()[ids],kind='stable')[:500]]:
        r,c=np.unravel_index(idx,flags.shape)
        rows.append(dict(row=int(r),column=int(c),old_x=x[r,c,0],old_y=x[r,c,1],old_z=x[r,c,2],
             draft_x=y[r,c,0],draft_y=y[r,c,1],draft_z=y[r,c,2],
             returned_x=q[r,c,0],returned_y=q[r,c,1],returned_z=q[r,c,2],
             distance_to_proposal=float(dist[r,c]),reason=int(flags[r,c]),review=int(raster[r,c])))
    return raster,rows,dict(requested=int(moved.sum()),different=int(altered.sum()),held=int(held.sum()),redirection=int(outside.sum()),
             unrequested=int((altered&~moved).sum()),squared_error=float(np.sum(dist**2)))
def apply(src,proposal,dest,*,mode='limit',region=None,reserve=.3):
    started=time.monotonic()
    require(np.isfinite(reserve)and reserve>=0.,'disk headroom')
    require(not dest.exists()and not dest.is_symlink()and all(not dest.resolve().is_relative_to(b.resolve())for b in (src,proposal)),'choose a new output outside both inputs')
    g.guard(dest,reserve+.06)
    x=pinio.tif(src);y=pinio.tif(proposal)
    require(x.shape==y.shape,'same chart dimensions required')
    mask=(x!=y).any(2)
    if region:
        require(mode in ('repair','joint'),'an extra editable region is only used in repair mode')
        plane=tifffile.imread(region,maxworkers=1)
        require(plane.shape==mask.shape and plane.dtype.kind in 'bui','integer material mask at native vertex resolution')
        mask=(plane>0)&support(x)
    q,process,flags=variant(x,y,mask,mode)
    elapsed=time.monotonic()-started
    preview,rows,numbers=mapdata(x,y,q,flags)
    g.guard(dest,reserve+.05)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.sentry-')as d:
        out=Path(d)/'check';surface=out/'accepted.tifxyz'
        pinio.write(surface,q,'sentry-'+mode)
        saved=pinio.tif(surface)
        require(np.array_equal(saved,q),'XYZ roundtrip')
        report,components=summarize(x,saved,mask,must_be_accepted=True)
        raw,prior=summarize(x,y,mask)
        if rows:g.dump(out/'inspect.csv',rows)
        unasked=(x==y).all(2)&(saved!=x).any(2)
        if unasked.any():
            rr=[]
            for i,j in zip(*np.nonzero(unasked)):
                a=x[i,j];b=saved[i,j]
                rr.append(dict(row=int(i),column=int(j),old_x=a[0],old_y=a[1],old_z=a[2],
                    new_x=b[0],new_y=b[1],new_z=b[2],displacement=float(np.linalg.norm(a.astype(float)-b))))
            g.dump(out/'additional.csv',rr)
        if components:
            components.sort(key=lambda a:(a['kind'],a['separated'],-a['residual'],a['id']))
            g.dump(out/'regions.csv',components)
            g.dump(out/'draft-regions.csv',prior)
        for name,a in [('review',preview),('additional',unasked.astype('u1')*255),('reasons',flags),('editable',mask.astype('u1')*255)]:
            f=out/(name+'.tif')
            tifffile.imwrite(f,a,metadata=None)
            require(np.array_equal(tifffile.imread(f),a),'raster roundtrip')
        receipt=dict(version='Sentry 0.3',mode=mode,input=geometry(x),proposal=geometry(y),output=geometry(saved),
            changes=numbers,raw=raw,accepted=report,editing_seconds=elapsed,total_seconds=time.monotonic()-started,
            individual_contact_vertex_budget=process['extra'],joint_releases=process['joint'],editable=g.digest(mask),
            review={'0':'untouched or void','64':'accepted as proposed','144':'reduced along proposal',
                    '208':'repair outside the proposal segment','255':'held in place'},
            reason_bits={'1':'triangle support','2':'edge strain','4':'orientation or area','8':'contact or separation'})
        g.write(out/'report.json',receipt)
        g.write(out/'search.json',process)
        g.guard(out,reserve)
        require(not dest.exists()and not dest.is_symlink(),'destination appeared')
        out.rename(dest)
    count=report['clusters'][1]
    print('CHECKED',mode,dest,'vertices',receipt['output']['valid'],'old native groups in scope',count['groups'],
          'cleared',count['cleared'],'separated',count['separated'],flush=True)
    return receipt
if __name__=='__main__':
    sys.addaudithook(g.deny)
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('original','proposal','new'):p.add_argument(name,type=Path)
    p.add_argument('--mode',choices=TAGS,default='limit',help='joint permits simultaneous release with an editable collar. Limit stays on proposal segments')
    p.add_argument('--editable',type=Path,help='in repair or joint, approve extra moves inside this mask, even on unchanged vertices')
    p.add_argument('--reserve',type=float,default=.3)
    opts=p.parse_args()
    apply(opts.original,opts.proposal,opts.new,mode=opts.mode,region=opts.editable,reserve=opts.reserve)

