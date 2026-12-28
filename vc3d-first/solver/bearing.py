"""Proposal and low-dimensional geometry features. One mark and three aligned charts only."""
import numpy as np
import grid as g
from grid import ARMS,require
I,S,T=ARMS
def dot(a,b):return np.einsum('ij,ij->i',a,b)
def length(a):return np.sqrt(dot(a,a))
def unit(a):return a/np.maximum(length(a)[:,None],1.e-7)
def mul(s,a):return s[:,None]*a
def turn(source,dest,d):
    v=np.cross(source,dest)
    c=dot(source,dest)
    t=np.cross(v,d)
    return d+np.where((c>-.9)[:,None],t+np.cross(v,t)/np.maximum(.1,1+c)[:,None],0.)
def cut(v,cap=15.9):
    return mul(np.minimum(1.,cap/np.maximum(1.e-8,length(v))),v)
def decode(mark):
    # All signs are aligned with the mark in a local normal frame.
    a,n,uv,q=mark
    r=q-a[T]
    sign=np.where(dot(r,n[I])<0.,-1.,1.)
    return a,n,uv,q,r,sign
def geometry(mark,group,p,n,uv):
    a,no,center,q,r,sg=decode(mark)
    # p and n are queried only at grid locations. group associates points with marks.
    G=group
    heading=mul(sg[G],n[I])
    orig=mul(sg,no[I])
    anchor=lambda x:dot(x,orig)[G]
    local=lambda x:dot(x,heading)
    du=uv-center[G]
    L=length(du)
    ds=p[I]-a[I][G]
    w=length(ds)/20.
    field=turn(no[I][G],n[I],(q-a[I])[G])
    vec=field+(p[I]-p[T])
    trans=turn(no[T][G],n[T],r[G])
    gauss5=mul(np.exp(-.5*(L/5.)**2),cut(vec))
    proj=local(gauss5)
    # First four quantities specify the scale and direction of the given edit.
    x=dict(radius=L,material=w,mark=length(r)[G],displacement=anchor(r),original=anchor(q-a[I]),
           projected=proj,
           coord0=abs(du[:,0]),coord1=abs(du[:,1]),stretch=w/np.maximum(.1,L),
           normal_change=dot(n[I],no[I][G]),chord0=dot(unit(ds),orig[G]),chord1=local(unit(ds)),
           original_radius=length(q-a[I])[G],turn=dot(trans,heading),
           proposal=local(vec),proposal_size=length(vec))
    for k,label in [(T,'flow'),(S,'sharp')]:
        base=a[k]-a[I]
        now=p[k]-p[I]
        x.update({label+'_'+j:z for j,z in dict(
           start=anchor(base),local=local(now),change=local(now)-anchor(base),
           anchor_size=length(base)[G],size=length(now),
           turn=dot(no[k],no[I])[G],tilt=dot(n[k],n[I]),twist=dot(no[k][G],n[k]),
           gradient0=dot(no[k][G]-no[I][G],unit(ds))*sg[G],
           gradient1=dot(n[k]-n[I],unit(ds))*sg[G],
           predicted=local(p[k]-p[T]+turn(no[k][G],n[k],(q-a[k])[G])),
           restored=local(now)-local(p[T]-p[I])).items()})
    x.update(disagree_start=length(a[T]-a[S])[G],disagree=length(p[T]-p[S]),
             side=local(p[T]-p[S])-anchor(a[T]-a[S]),
             shear=dot(unit(ds),unit((q-a[I])[G])),slip=dot(unit(ds),unit(r[G])),
             tilt=dot(n[S],n[T]),trend=dot(no[T][G]-no[I][G],n[T]-n[I]))
    matrix=np.ascontiguousarray(np.column_stack(list(x.values())),'f4')
    require(np.isfinite(matrix).all(),'nonfinite geometry')
    return matrix,list(x),heading,gauss5,vec,trans,L
def estimate(model,z,names,limit=None):
    columns={c:i for i,c in enumerate(names)}
    out=np.full(len(z),float(model['intercept']),'f8')
    for t in model['trees'][:limit]:
        ix=np.zeros(len(z),'u1')
        for d,(k,b)in enumerate(t['test']):
            ix|=(z[:,columns[k]]>b).astype('u1')<<d
        out+=np.array(t['leaves'])[ix]
    require(np.isfinite(out).all(),'bad predicted score')
    return out
def proposal(model,z,names,h,proj,depth=None):
    shift=estimate(model,z,names,depth)
    # Learned residual about the normal projection of a five-step frame brush.
    return mul(np.clip(dot(h,proj)+shift,-15.9,15.9),h)

