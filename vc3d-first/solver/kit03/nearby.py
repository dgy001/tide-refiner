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
    k=compilecpp('nearby').edge_pairs;k.argtypes=[I,I,P,P,P,c.c_int64];k.restype=c.c_int64
    while True:
        n=k(*a.shape[:2],ptr(a),ptr(b),ptr(data),len(data))
        require(0<=n<=2000000,'pair list outside limit')
        if n<=len(data):return data[:n].copy()
        data=np.empty((n,10),'f8')
def quick(t):
    a=t[:,2]>1e-8;b=t[:,3]>1e-8
    return (int(a.sum()),int(b.sum()),int((a&~b).sum()),int((~a&b).sum()),float(t[:,2].sum()),float(t[:,3].sum()),float(t[~a,3].sum()))
