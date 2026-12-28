"""Multi-vertex release of a crossing group. No reference labels at proposal time."""
import os,sys,time
from pathlib import Path
import numpy as np
import grid as g, stitch, coupled, knot, tight, corals
from grid import require
def recipe(name='medium'):
    if name=='fast':return coupled.stages()
    if name=='short':return [((.014,.05,1.,1.,1.5,.01,.52),72),((.001,.06,5.,1.,6.,.001,.48),112)]
    if name=='medium':return [((.014,.02,.5,1.,1.5,.01,.42),92),((.001,.05,5.,1.,5.,.001,.56),146),((.0004,.04,18.,4.,13.,.0004,.68),145)]
    if name=='late':return [((.0004,.04,32.,5.,22.,.0005,.7),182)]
    if name=='untie':return [((.03,.02,.09,1.,.7,.003,.48),105),((.002,.05,1.,1.,2.,.0005,.5),120),((.0003,.05,6.,1.,7.,.0002,.72),210)]
    if name=='stretch':return [((.1,.02,.07,1.,1.,.003,.44),100),((.001,.1,.5,1.,1.,.0005,.5),130),((.0005,.08,5.,1.,4.,.0004,.52),200),((.0002,.08,15.,2.,15.,.0003,.66),190)]
    raise ValueError(name)
def retract(x,z,q):
    # A proposed release may involve an adjacent group. Restore offending
    # vertices to a previously valid endpoint and test again.
    v=q.copy();touch=(q!=z).any(2)
    for _ in range(12):
        f,s=tight.check(x,v)
        if not s['denied']:return v
        bad=(f!=0)&touch
        if not bad.any():break
        v[bad]=z[bad];touch[bad]=False
    return z
def radius_map(x,b,scope,region,ledger,rad,inner,restrict):
    radius=coupled.field(x,b,scope,region['component'],rad,inner)
    if restrict:
        avoid=np.ones(len(ledger.t),bool)
        avoid[region['links']]=False
        exclude=ledger.ids[avoid].reshape(-1)
        radius.ravel()[exclude]=0.
    return radius
def proposals(x,z,y,scope,ledger,region,rad,inner,restrict,tags,gap=.3,schedule='medium'):
    r=radius_map(x,z,scope,region,ledger,rad,inner,restrict)
    if not np.any(r):return
    if np.sum(r>0.)>650: return
    with coupled.Patch(x,z,y,r,gap=gap)as p:
        for tag in tags:
            seed=knot.guesses(p,x,tag,region['id'])
            u,_=p.optimize(seed,recipe(schedule))
            q=p.export(u)
            yield tag,q
def assess(x,z,q,ledger,baseline,links,relax):
    center,prior,opened,stats=baseline
    flags,audit=tight.check(x,q)
    changed=0
    if audit['denied'] and relax:
        v=retract(x,z,q)
        if not np.array_equal(v,z):
            q=v
            changed=1
            flags,audit=tight.check(x,q)
    out,n,ok,summary=ledger.assess(q)
    delta={k:round(summary[k]-v,5)for k,v in stats.items()}
    local=(q!=z).any(2)
    mv=np.linalg.norm(q[local].astype(float)-x[local],axis=1)
    loss=np.linalg.norm(q[local].astype(float)-z[local],axis=1)
    row=dict(before=int(prior[links].sum()),after=int(n[links].sum()),clear=int(ok[links].all()),lost=int((opened&~ok).sum()),
         back=int((~prior&n).sum()),retract=changed,changed=int(local.sum()),motion=float(np.max(mv,initial=0.)),
         wide=int((mv>8.).sum()),step=float(np.max(loss,initial=0.)),cost=float(np.sum(loss**2)),**delta,**audit)
    return q,row
def choices(style):
    if style=='cautious':return [(7,1,True,['base','smooth1.5'],.3,'medium'),(10,1,True,['smooth2.5','base'],.3,'stretch')]
    if style=='bulk':return [(12,2,False,['base','smooth1.5','smooth3.5'],.32,'medium'),(16,2,False,['smooth1.5','smooth3.5'],.32,'stretch')]
    if style=='narrow':return [(12,1,True,['base','smooth1.5','smooth3.5'],.32,'medium'),(15,2,True,['smooth1.5','smooth3.5'],.32,'stretch')]
    if style=='all':return choices('cautious')+choices('narrow')+choices('bulk')
    if style=='balanced':return [(9,1,True,['base','smooth1.5'],.3,'fast'),(12,2,True,['smooth2.5'],.32,'medium'),(13,2,False,['smooth1.5','smooth3.5'],.32,'medium')]
    raise ValueError(style)
def bestkey(s):
    # Minimize length and collateral displacement after prioritizing releases.
    return (-s['n_sep'],-s['a_sep'],s['n_num'],s['a_num'],s['cost'],s['step'])
def valid(s):
    if s['denied']or s['lost']or s['back']:return False
    return s['a_sep']>0 or s['n_sep']>0
def assemble(x,y,b,scope,style,*,early=False,relax=False,verbose=False):
    ledger=knot.Ledger(x,scope)
    z=b.copy();logs=[];edits=[]
    original=ledger.assess(b)
    for region in sorted(ledger.groups['all'],key=lambda r:(-r['count'],r['id'])):
        baseline=ledger.assess(z)
        links=region['links']
        if baseline[2][links].all():continue
        best=None
        for rad,inner,restrict,tags,gap,schedule in choices(style):
            st=time.monotonic()
            for tag,v in proposals(x,z,y,scope,ledger,region,rad,inner,restrict,tags,gap,schedule):
                q,s=assess(x,z,v,ledger,baseline,links,relax)
                row=dict(id=region['id'],mode=tag,rad=rad,inner=inner,restrict=int(restrict),gap=gap,
                       schedule=schedule,seconds=time.monotonic()-st,**s,selected=0)
                logs.append(row)
                if valid(row)and (best is None or bestkey(row)<bestkey(best[1])):best=(q,row)
                st=time.monotonic()
            if best is not None and best[1]['clear']and early:break
        if best is not None:
            z,row=best
            row['selected']=1
            if verbose:print('selected',*(row[k]for k in ('id','rad','inner','restrict','mode','n_sep','a_sep','n_num','a_num','changed')),flush=True)
            edits.append(dict(group=int(row['id']),rad=row["rad"],mode=row['mode'],before=row['before'],after=row['after'],
                         moved=row['changed'],max_voxels=row['motion']))
    require(np.array_equal(x[~scope],z[~scope])and not tight.check(x,z)[1]['denied'],'bad combined result')
    post=ledger.assess(z)
    require(not (post[1]&~original[1]).any()and not (original[2]&~post[2]).any(),'regression')
    return z,edits,logs
