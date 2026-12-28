"""Observed geometry and local M7 signals in a sign frame defined by the annotation."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,map_coordinates,distance_transform_edt
from grid import require
import brush,passage as v,stratum as s
def dot(a,b):return np.sum(a*b,axis=-1)
def columns(f,observed,*,full=True):
    require(f.good,'unavailable chart')
    mask=f.region & (f.r<10.25)
    ix=np.where(mask)
    cluster=f.region.astype('f8')
    normal=f.axis
    heading=f.av
    target=float(f.av.dot(f.shift))
    zero=np.zeros_like(f.r)
    vec=f.a-f.origin
    unit=brush.normalize(vec)
    field={}
    def add(k,val):
        require(k not in field,'field name '+k)
        data=np.broadcast_to(val,f.r.shape)[ix]
        require(np.isfinite(data).all(),'bad value '+k)
        field[k]=data
    def blur(val,sigma):
        a=gaussian_filter(cluster,sigma,mode='constant')
        scalar=val.ndim==2
        r=gaussian_filter((val*cluster if scalar else val*cluster[...,None]),sigma if scalar else (sigma,sigma,0),mode='constant')
        return r/np.maximum(1.e-6,a if scalar else a[...,None])
    def current(x):return brush.sample(x,f.uv)
    def centered(k,x):
        add(k,x)
        add(k+'_anchor',current(x));add(k+'_difference',x-current(x))
    add('radius',f.r);add('xyz_radius',f.space)
    add('anchor_size',f.distance);add('anchor_signed',target)
    add('anchor_tangent',np.sqrt(max(0.,f.distance**2-target**2)))
    add('elevation',dot(unit,heading));add('end_slope',dot(unit,normal))
    add('angle',dot(normal,heading))
    add('stretch',f.space/np.maximum(.2,f.r))
    add('slope_disagreement',dot(unit,heading+normal))
    add('predicted_bend',dot(vec,heading+normal)*.5)
    add('tangent_distance',dot(f.shift,normal))
    add('lateral',dot(unit,f.shift));add('lean',dot(unit,f.shift-target*heading))
    add('abc_error',dot(f.tri*f.orientation-heading,unit))
    add('brush',np.exp(-.125*f.r**2)*target)
    add('uv_abs0',abs(f.dyx[...,0]));add('uv_abs1',abs(f.dyx[...,1]))
    edge=distance_transform_edt(f.ok)
    add('extent',np.minimum(edge,10.))
    a,b=f.row,f.col
    lengths=np.stack([brush.norm(a),brush.norm(b)])
    centered('edge_max',lengths.max(0))
    centered('edge_min',lengths.min(0))
    centered('strain',brush.norm(np.cross(a,b))*.0025)
    centered('skew',abs(dot(brush.normalize(a),brush.normalize(b))))
    centered('dif',dot(f.local,normal))
    for i,size in enumerate([.85,2.4,5.2]):
        name='geo'+str(i)
        sm=blur(f.a,size)
        u=blur(normal,size)
        centered(name+'_curv',dot(sm-f.a,normal))
        centered(name+'_variation',brush.norm(u))
        add(name+'_along',dot(unit,u-normal))
        add(name+'_scatter',dot(normal,brush.normalize(u)))
        add(name+'_width',gaussian_filter(cluster,size))
        if i==1:
            centered('err_normal',dot(sm-f.a,f.local))
            add('turn_center',dot(f.local,heading))
    n_geo=len(field)
    if not full:
        return ix,list(field),np.ascontiguousarray(np.column_stack(list(field.values())),'f4'),n_geo
    p=observed
    signal=v.unary(p['x'])
    lowpass=gaussian_filter(p['x'],(.9,.9,1.8))
    radius=p['r']
    valid=p['valid']
    # Use locally aligned peaks and contrasts. Anchor confidence is visible to
    # the operator and predictor, regardless of the correction's actual success.
    def coarse(a,sd=1.32):
        return v.vertices(a[...,None],p,sd)[...,0]
    depth=np.arange(-s.HALF,s.HALF+1)
    l0=s.HALF
    for name,d in [('home',0),('goal',int(np.clip(round(target),1,40))),('near',4),('next',9),('back',-6)]:
        center=l0+d
        a=lowpass[...,center]
        z=lowpass[...,center-4]
        zz=lowpass[...,center+4]
        ave=coarse(a)
        centered('mask_'+name,ave)
        add('slope_'+name,coarse(zz-z))
        add('relief_'+name,coarse(a-.5*(zz+z)))
        if name in ('home','goal'):
            add('wide_'+name,coarse(a,3.2))
            add('detail_'+name,coarse(p['x'][...,center]))
    for name,begin,end in [('pre',-21,-6),('core',-4,5),('other',6,24),('far',14,34)]:
        a=lowpass[...,l0+begin:l0+end]
        peak=coarse(a.max(-1))
        centered('ridge_'+name,peak)
        add('mass_'+name,coarse(a.mean(-1)))
        add('max_depth_'+name,coarse(begin+a.argmax(-1).astype('f4')))
    def along(z,offset,scale=1.):
        k=np.rint(z+offset).astype(int).clip(-s.HALF,s.HALF)
        return coarse(np.take_along_axis(lowpass,(l0+k)[...,None],axis=2)[...,0],scale)
    cfg=[('route',{}),('zero',dict(goal=0.)),('safe',dict(stiffness=.25,pull=.001,leak=.02)),
         ('loose',dict(stiffness=.038,pull=.01,leak=.065))]
    paths={}
    for label,kw in cfg:
        track=v.travel(f,p,signal,**kw)
        tr=v.vertices(track,p)
        depth=track[...,0]
        paths[label]=tr[...,0]
        for j,key in enumerate(['path','mode','uncertainty','local','positive','peak']):
            add(label+'_'+key,tr[...,j])
        if label in ('route','zero'):
            support=along(depth,0)
            add('support_'+label,support)
            add('contrast_'+label,support-.5*(along(depth,-4)+along(depth,4)))
            add('slope_'+label,along(depth,3)-along(depth,-3))
            add('relief_path_'+label,along(depth,0)-coarse(lowpass[...,l0]))
            add('wide_path_'+label,blur(tr[...,0],1.2))
            add('variance_path_'+label,blur(tr[...,0]**2,1.5)-blur(tr[...,0],1.5)**2)
            add('difference_path_'+label,coarse(abs(depth-target)))
    for label in ['zero','safe','loose']:add('branch_'+label,paths['route']-paths[label])
    add('bound',paths['route']*np.exp(-.5*(f.r/4.)**2))
    add('coherence',np.std(np.stack(list(paths.values())),0))
    return ix,list(field),np.ascontiguousarray(np.column_stack(list(field.values())),'f4'),n_geo

