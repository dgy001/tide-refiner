"""Sign-equivariant residuals. Only features of an unlabeled mesh and its volume."""
from pathlib import Path
import numpy as np
import grid as g,quadrefit as qf,brush,bearing
from grid import require
from scipy.ndimage import distance_transform_edt
from quadrefit import dot,norm,unit
def matrix(q,u,style='full'):
    odd=[];names=[];blocks=[]
    def add(k,z,parity=0):
        require(k not in names and len(z)==q.nn and z.ndim==1,'feature shape')
        odd.append((-1.)**parity);names.append(k);blocks.append(z)
    def group(k,z,parity,sd=(.9,2.3)):
        add(k,z,parity)
        for v in sd:add(k+str(v),q.smooth(z,v),parity)
    def spread(k,z):
        group(k,z,1)
        for v in (1.,2.5):
            sm=q.smooth(z,v)
            add(k+' residual '+str(v),z-sm,1)
            add(k+' variation '+str(v),np.sqrt(np.maximum(0.,q.smooth(z*z,v)-sm*sm)))
    model=q.surface(u).astype(float)
    model[~q.m]=-1.
    current=model[q.m]
    n,axis,row,col=brush.frame(model)
    real=axis[q.m];r=row[q.m];c=col[q.m]
    edge=distance_transform_edt(q.m)[q.m]
    add('edge',np.minimum(edge,15.))
    add('normal coherence',dot(q.axis,q.n[q.m]))
    add('current coherence',dot(real,n[q.m]))
    add('alignment',dot(q.axis,real))
    add('directed area',np.abs(dot(q.axis,np.cross(r,c))))
    for name,dr,dc in [('before',q.row,q.col),('after',r,c)]:
        a=norm(dr);b=norm(dc)
        add(name+' min',np.minimum(a,b));add(name+' max',np.maximum(a,b))
        add(name+' shear',abs(dot(dr,dc))/np.maximum(1.,a*b))
        add(name+' area',norm(np.cross(dr,dc)))
    spread('snap',q.offset)
    spread('edit',u+q.offset)
    if style!='nodes':spread('residual',u)
    for sd in (.68,1.6,4.):
        def bend(pos):
            avg=np.column_stack([q.smooth(a,sd)for a in pos.T])
            return dot(avg-pos,q.axis)
        add('bow'+str(sd),bend(q.xyz),1)
        add('newbow'+str(sd),bend(current),1)
    use=np.where(q.side==0,.065,1.)*q.area
    center=q.base+q.A@u
    area=q.mass@use
    if style!='nodes':add('samples',area)
    for scale in (1.8,3.2,6.):
        mean,w,den,var=q.moment(center,scale)
        key=str(scale)
        for name,field,parity in [('gradient',mean,1),('mass',den,0),('width',var,0)]:
            group('center '+name+key,field[:q.nn],parity,(1.1,))
            if style=='nodes':continue
            z=q.pool(field,use*w)
            group('area '+name+key,z,parity,(1.,2.5))
            if parity:
                m=q.M@(use*w)
                group('dual'+key,(q.At@(mean*use*w))/np.maximum(.05,m),1,(1.4,))
                add('scatter'+key,np.maximum(0.,q.pool(mean**2,use*w)-z*z))
        if style!='nodes':
            for s in (1,2):
                b=use*(q.side==s)
                add('diagonal'+str(s)+' '+key,q.pool(mean,b*w),1)
    # Signed and unsigned parts of a vertex profile. No absolute orientation needed.
    t=np.arange(-qf.HALF,qf.HALF+1)[None,:]-center[:q.nn,None]
    z=q.samples[:q.nn].astype('f8')/255.
    for center in (0.,2.,4.,7.,12.,18.):
        a=np.sum(z*np.exp(-.5*((t-center)/1.35)**2),1)
        b=np.sum(z*np.exp(-.5*((t+center)/1.35)**2),1)
        key=str(center)
        add('power '+key,a+b)
        if center:group('imbalance '+key,a-b,1,(1.2,))
    X=np.ascontiguousarray(np.column_stack(blocks),'f4')
    require(np.isfinite(X).all(),'feature value')
    return names,X,np.asarray(odd,'f4')
def prediction(model,X,names,sign):
    v=bearing.estimate(model,X,names)
    u=bearing.estimate(model,X*sign,names)
    return .5*(v-u)
def correct(q,u,pred,gain=1.,sd=.6,clip=3.):
    amt=np.clip(pred*gain,-clip,clip)
    v=q.smooth(amt,sd)if sd else amt
    return q.surface(u+v)
