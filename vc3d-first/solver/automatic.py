"""Refit an unmarked TIFXYZ grid to a local M7 prediction. Same grid, separate output."""
from pathlib import Path
import subprocess,sys,os,argparse,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np,tifffile
import grid as g,pinio,channel,pointfix,autofit,operate
from grid import require
HERE=Path(__file__).resolve().parent
def run(a):
    start=time.perf_counter()
    operate.destination(a.new,[a.original,a.m7])
    x=operate.load(a.original)
    m=x[...,0]>=0.
    if a.editable:
        r=tifffile.imread(a.editable,maxworkers=1)
        require(r.shape==m.shape and r.dtype.kind in 'uib','An integer mask must match the material grid.')
        m&=r>0
    require(m.any(),'Empty editable region.')
    vol=channel.Volume(a.m7)
    outside=int((x[m][:,::-1]>=np.array(vol.shape)).any(1).sum())
    require(outside<int(m.sum()),'Entire edit lies outside the M7 volume. Check the frame.')
    require(not outside or a.zero_pad,'Some vertices lie outside the supplied ZYX volume. Check the frame. For a known crop with a zero exterior, pass --zero-pad.')
    if outside:print('Warning. Treating the exterior of the supplied volume as zero. Vertices outside',outside,flush=True)
    if m.sum()>25000:print('Single-block fit. Consider a smaller editable mask if memory is limited.',flush=True)
    vol.batch=1
    guide,restored=pointfix.snap(x,m,vol)
    v=autofit.compute(x,guide,m,vol,primary=(a.model=='full'))
    require(np.array_equal(x[~m],v[~m])and np.array_equal(x[...,0]>=0,v[...,0]>=0),'scope error')
    a.new.mkdir()
    vol.cache.clear()
    pinio.write(a.new/'requested.tifxyz',v,'quadrature')
    tifffile.imwrite(a.new/'allowed.tif',m.astype('u1')*255,metadata=None)
    g.write(a.new/'fit.json',dict(input=g.digest(x),snap=g.digest(guide),negative_snap_rollbacks=restored,
        draft=g.digest(v),editable=g.digest(m),model=a.model,weights=autofit.DIGEST[a.model],
        elapsed=time.perf_counter()-start,pages=vol.refs,vertices_outside=outside,zero_pad=a.zero_pad))
    del x,v,guide,vol
    g.guard(a.new,12.15)
    subprocess.run([sys.executable,'-Bu',HERE/'operate.py','merge',a.original,a.new/'requested.tifxyz',
             a.new/'protected','--editable',a.new/'allowed.tif'],check=True)
    print('Review the protected candidate in',a.new/'protected')
if __name__=='__main__':
    sys.addaudithook(g.deny)
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('original','m7','new'):p.add_argument(n,type=Path)
    p.add_argument('--editable',type=Path,help='Grid-resolution mask. Otherwise allow the full valid surface.')
    p.add_argument('--model',choices=('full','node'),default='full')
    p.add_argument('--zero-pad',action='store_true',help='Accept a cropped M7 that does not contain every editable vertex. Off-volume response is zero.')
    run(p.parse_args())
