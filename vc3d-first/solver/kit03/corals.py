"""Group transverse triangle pairs by shared material vertices. No scores at prediction time."""
import numpy as np,ctypes as c,sys,os,time
from pathlib import Path
import grid as g
from grid import require
from forge import compilecpp,P,I,ptr
from scipy.sparse import coo_matrix,csgraph
from scipy.ndimage import binary_dilation
def pairs(x,y=None):
    a=np.ascontiguousarray(x,'<f4')
    b=a if y is None else np.ascontiguousarray(y,'<f4')
    require(a.ndim==3 and a.shape[-1]==3 and np.isfinite(a).all()and np.isfinite(b).all()and a.shape==b.shape
                 and np.array_equal(a[...,0]>=0,b[...,0]>=0),'matched charts')
    data=np.empty((4096,10),'f8')
    k=compilecpp('corals').all_pairs;k.argtypes=[I,I,P,P,P,c.c_int64];k.restype=c.c_int64
    while True:
        n=k(*a.shape[:2],ptr(a),ptr(b),ptr(data),len(data))
        require(0<=n<=2000000,'pair list outside limit')
        if n<=len(data):return data[:n].copy()
        data=np.empty((n,10),'f8')
def corners(w,k):
    return (k//4)[...,None]+np.array([[0,1,w+1],[0,w+1,w],[0,1,w],[1,w+1,w]])[k%4]
def linked(ids):
    if not len(ids):return np.zeros(0,int)
    i=ids.reshape(len(ids),-1);n=int(i.max())+1
    a=np.repeat(i[:,0],i.shape[1]-1);b=i[:,1:].ravel()
    t=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)).tocsr()
    _,labels=csgraph.connected_components(t,directed=False)
    return np.unique(labels[i[:,0]],return_inverse=True)[1].reshape(-1)
def split(x,table,mask,kind='all'):
    width=x.shape[1]
    require(mask.shape==x.shape[:2]and mask.dtype==np.bool_,'scope')
    if kind=='native':table=table[table[:,9]>0.]
    elif kind!='all':raise ValueError(kind)
    old=(table[:,2]>1.e-8)|(table[:,6]>0.)
    now=(table[:,3]>1.e-8)|(table[:,7]>0.)
    ix=corners(width,table[:,:2].astype(int))
    t=np.flatnonzero(old)
    tags=linked(ix[t]);eligible=mask.ravel()[ix].any((1,2));put=(~old)&now
    affected=np.zeros(mask.size,bool)
    affected[ix[put]]=True
    nearby=binary_dilation(affected.reshape(mask.shape),structure=np.ones((3,3),bool),iterations=1).ravel()
    rows=[]
    for j in np.unique(tags):
        m=t[tags==j]
        if not eligible[m].any():continue
        k=np.unique(ix[m]);ys,xs=np.unravel_index(k,mask.shape)
        lose=bool(nearby[k].any())
        removed=~now[m]
        clear=bool(removed.all() and not lose)
        margin=float(np.min(table[m,5]))
        rows.append(dict(id=int(j),row=int(ys.min()),column=int(xs.min()),height=int(np.ptp(ys))+1,width=int(np.ptp(xs))+1,
             vertices=len(k),inside=int(mask.ravel()[k].sum()),count=len(m),length=float(table[m,2].sum()),
             remaining=int((~removed).sum()),residual=float(table[m,3].sum()),cleared=int(clear),
             separated=int(clear and margin>=.10),margin=margin,added_nearby=int(lose),component=k,links=m))
    return table,rows,dict(old=int((old&eligible).sum()),active=int((now&eligible).sum()),added=int(put.sum()),
            groups=len(rows),cleared=sum(r['cleared']for r in rows),separated=sum(r['separated']for r in rows),
            old_length=float(table[eligible,2].sum()),length=float(table[eligible,3].sum()),
            old_vertices=len(np.unique(ix[old&eligible])),affected=len(np.unique(ix[now&eligible])),
            cured_vertices=sum(r['vertices']for r in rows if r['cleared']),cured_pairs=sum(r['count']for r in rows if r['cleared']))
def main(dest,names):
    from gate_trial import sources
    from clearance import get
    dest.mkdir()
    summary=[];detail=[]
    for rank,x,y,q,obs in sources():
        print('start',rank,g.guard(dest,12.33))
        for name in names:
            z=get(name,x,y,q,rank)
            t=pairs(x,z)
            for kind in ('native','all'):
                _,ls,s=split(x,t,x[...,2]>=2380.,kind)
                summary.append(dict(rank=rank,method=name,kind=kind,**s))
                for item in ls:
                    detail.append(dict(rank=rank,method=name,kind=kind,**{k:v for k,v in item.items()if k not in ['component','links']}))
            np.savez_compressed(dest/('%+d-%s.npz'%(rank,name.replace('/','-'))),table=t)
        print('end',rank,g.guard(dest,12.31))
    g.dump(dest/'per-rank.csv',summary);g.dump(dest/'detail.csv',detail)
    for kind in ('native','all'):
        for key in names:
            r=[d for d in summary if d['kind']==kind and d['method']==key]
            print(kind,key,*[round(sum(x[k]for x in r),3)for k in ('groups','cleared','separated','old','active','added','old_length','length','old_vertices','affected','cured_pairs')])
if __name__=='__main__':
    sys.addaudithook(g.deny);main(Path(sys.argv[1]),sys.argv[2:])

