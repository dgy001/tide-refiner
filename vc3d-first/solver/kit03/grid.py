"""Shared local TIFXYZ readers. No reference reader, network or training code."""
from pathlib import Path
import hashlib,os,sys,json,shutil,subprocess,csv
import numpy as np
import tifffile
HERE=Path(__file__).resolve().parent
ARMS=('input','sharp-safe-04','tide-04')
NAMES=('original','sharp','tide')
UNIT=4
VIEW=24

def require(d,s):
    if not d:raise ValueError(s)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:f.write(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def table(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def deny(ev,args):
    if ev in ('socket.connect','socket.getaddrinfo','socket.sendto'):raise RuntimeError('offline use only')
def guard(path,reserve=12.25):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    free=shutil.disk_usage(p).free/2**30
    require(free>=reserve,'insufficient disk headroom')
    if sys.platform=='darwin':
        require(int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level']))==1,'memory pressure')
    return round(free,3)
