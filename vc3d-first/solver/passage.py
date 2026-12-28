"""Conditional depth paths. Read one reviewed point, one surface and registered M7."""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from nearest import compilecpp,I,P,F,ptr
from grid import require
import brush,stratum as s
PAD=s.PAD
LO=-26
HI=40
def unary(x,sigma=.72,blur=1.08,side=.56):
    # Reward center support, suppress thick ambiguous plateaus.
    smooth=gaussian_filter(x,(sigma,sigma,blur),mode='nearest')
    if side:
        wider=gaussian_filter1d(smooth,3.5,axis=-1,mode='nearest')
        smooth=smooth*(1.+side)-side*wider
    return np.ascontiguousarray(smooth[...,s.HALF+LO:s.HALF+HI+1],'f4')
def travel(f,p,signal,*,goal=None,stiffness=.102,pull=.006,temp=.64,leak=.045,limit=5):
    valid=np.ascontiguousarray(p['valid'],'u1')
    h,w,d=signal.shape
    require(h==w and valid.shape==(h,w)and d==HI-LO+1 and signal.dtype==np.float32 and signal.flags.c_contiguous,'profile layout')
    center=(f.uv-PAD+s.SIDE)*s.FINE
    move=float(f.av.dot(f.shift)) if goal is None else float(goal)
    out=np.zeros((h,w,6),'f4')
    lib=compilecpp('passage')
    k=lib.pin_travel
    k.argtypes=[I,I,I,P,P,F,F,F,F,F,F,F,I,P];k.restype=I
    code=k(h,d,LO,ptr(valid),ptr(signal),*center,move,stiffness,pull,temp,leak,int(limit),ptr(out))
    require(code==0 and np.isfinite(out).all(),'tracking')
    return out
def vertices(m,p,sigma=1.2):
    den=p['valid'].astype('f4')
    smooth=gaussian_filter(den,sigma)
    q=gaussian_filter(m*den[...,None],(sigma,sigma,0))/np.maximum(1.e-5,smooth[...,None])
    out=np.zeros((2*PAD+1,2*PAD+1,q.shape[-1]),'f8')
    out[PAD-s.SIDE:PAD+s.SIDE+1,PAD-s.SIDE:PAD+s.SIDE+1]=q[::s.FINE,::s.FINE]
    return out
def flat(f,z,*,width=5.,mode='mean',scale=1.,strict=False):
    field=z[...,0] if mode=='mean'else z[...,1]
    if strict:field=np.clip(field,0.,f.distance)
    compat=np.clip((11.-f.r)/2.5,0.,1.)
    confidence=np.exp(-.5*(f.r/width)**2)
    amount=field*scale*confidence*compat
    return f.emit(amount[...,None]*f.axis)
def track(f,p,**kw):
    if not f.good:return f.tile.copy()
    signal=unary(p['x'])
    latent=travel(f,p,signal,**kw)
    v=vertices(latent,p)
    return flat(f,v)

