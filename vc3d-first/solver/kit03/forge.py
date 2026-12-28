"""Compile a local geometry library in a separate, content-addressed directory."""
import grid as g
from grid import require
from pathlib import Path
import ctypes as c,platform,subprocess,os,sys,shutil,hashlib,uuid,functools
import numpy as np
ROOT=Path(__file__).resolve().parent
I,F,P=c.c_int,c.c_double,c.c_void_p
def ptr(a):return None if a is None else P(a.ctypes.data)
@functools.lru_cache(None)
def compilecpp(module='near'):
    core=['sentry.cpp','windcheck/selfcross.cpp','contact.hpp']
    deps={k:core for k in ['objfull','corals','clearfull','safer']}
    deps['sentinel']=['safer.cpp',*core]
    deps['tight']=['link.hpp',*core]
    deps['tightseek']=['tight.cpp','link.hpp',*core]
    deps['coupled']=['conic.hpp','link.hpp',*core]
    deps['batch']=['link.hpp',*core]
    deps['nearby']=core
    deps['rational']=[]
    deps['entangle']=['sweep.cpp','windcheck/selfcross.cpp']
    d=Path(os.environ.get('PIN_BUILD',Path.cwd()/'objects'))
    d.mkdir(parents=True,exist_ok=True)
    source=ROOT/(module+'.cpp')
    files=[source,*[ROOT/k for k in deps[module]]]
    compiler=shutil.which(os.getenv('CXX','c++'))
    require(compiler,'C++17 compiler needed')
    compiler_version=subprocess.check_output([compiler,'--version']).decode()
    cfg=['-std=c++17','-O3','-ffp-contract=off','-fPIC','-dynamiclib' if sys.platform=='darwin'else '-shared']
    base=''.join(g.sha(f)for f in files)+str(cfg)+compiler_version+platform.machine()
    fingerprint=hashlib.sha256(base.encode()).hexdigest()
    dest=d/(module+'-'+fingerprint[:20]+('.dylib' if sys.platform=='darwin'else '.so'))
    note=dest.with_suffix('.json')
    if not dest.exists():
        tmp=d/(uuid.uuid4().hex+dest.suffix)
        subprocess.run([compiler,*cfg,str(source),'-o',str(tmp)],check=True)
        tmp.rename(dest)
        g.write(note,dict(build=fingerprint,digest=g.sha(dest),compiler=compiler_version,flags=cfg))
    record=g.read(note)
    require(record['build']==fingerprint and record['digest']==g.sha(dest),'mismatched binary')
    return c.CDLL(str(dest.resolve()))
