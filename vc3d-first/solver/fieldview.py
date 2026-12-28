"""Static local review. No browser networking, no point labels apart from the input click."""
import base64,html,zlib,struct
import numpy as np
from pathlib import Path
def png(pixels):
    pix=np.ascontiguousarray(pixels,dtype='u1')
    assert pix.ndim==3 and pix.shape[-1]==3
    h,w=pix.shape[:2]
    def chunk(name,b):return struct.pack('>I',len(b))+name+b+struct.pack('>I',zlib.crc32(name+b))
    b=b''.join(b'\x00'+row.tobytes()for row in pix)
    raw=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b,9))+chunk(b'IEND',b'')
    return 'data:image/png;base64,'+base64.b64encode(raw).decode()
def page(out,heading,subhead,boxes,body,footer):
    badges=''.join('<section><b>'+html.escape(str(b))+'</b><small>'+html.escape(label)+'</small></section>'for label,b in boxes)
    text='''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>'''+html.escape(heading)+'''</title><style>
:root{color-scheme:light;--ink:#132d32;--m:#496269;--bg:#f5f5ed;--teal:#006c64}
*{box-sizing:border-box}body{margin:auto;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif;max-width:1100px;padding:34px 5vw}
header{border-top:3px solid var(--teal);padding:16px 0 6px}small{display:block;font-size:.82rem;color:var(--m)}header small{font-weight:650;letter-spacing:.13em}
h1,h2,b{letter-spacing:-.035em}h1{font-size:clamp(28px,5vw,43px);margin:12px 0 4px;line-height:1.08}h2{font-size:1.35rem;margin:28px 0 8px}
p{max-width:90ch;margin:6px 0 14px}.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(152px,1fr));border-block:1px solid #bbcac4;gap:12px;margin:16px 0;padding:15px 0}
b{font-size:1.5rem;font-weight:620;font-variant-numeric:tabular-nums;color:var(--teal)}
.figure{background:#10242d;border-radius:6px;overflow:auto;margin-top:15px}
svg{display:block;width:100%;min-width:560px;font:15px ui-monospace,monospace}
footer{margin-top:26px;padding-top:14px;color:var(--m);border-top:1px solid #c4d0cc;font-size:14px}
table{font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;width:100%;font-size:.91rem}td,th{padding:7px;border-bottom:1px solid #cbd5d3}th:first-child,td:first-child{text-align:left}
.scroll{overflow:auto}a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:3px}
</style><header><small>SCROLL SURFACES &nbsp; / &nbsp; LOCAL EDIT REVIEW</small><h1>'''+html.escape(heading)+'</h1><p>'+html.escape(subhead)+'</p></header><p><strong>Review every proposal before applying it.</strong> Geometry checks cannot confirm sheet identity, text or untouched neighboring charts. Compare the source and candidate in CT.</p><div class="metrics">'+badges+'</div>'+body+'<footer>'+footer+'</footer></html>'
    with (out/'review.html').open('x')as f:f.write(text)
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>'for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>'for v in r)+'</tr>'for r in rows)+'</tbody></table></div>'
def profiles(f,final,mapping):
    import beam,stratum as st
    ok=mapping['valid']
    shape=ok.shape
    ids,w=beam.bary(f,mapping,ok)
    delta=np.einsum('ij,ijk->ik',w,(final.astype(float)-f.a).reshape(-1,3)[ids])
    view=mapping['n'][ok]
    dep=np.sum(delta*view,axis=1)
    depth=np.zeros(shape);lateral=np.zeros(shape)
    depth[ok]=dep
    lateral[ok]=np.linalg.norm(delta-dep[:,None]*view,axis=1)
    center=(f.uv-st.PAD+st.SIDE)*st.FINE
    data=[]
    for dim in (0,1):
        idx=int(np.clip(np.rint(center[dim]),0,shape[dim]-1))
        sliced=lambda a:a.swapaxes(0,dim)[idx]
        confidence=sliced(mapping['x']).T[::-1]
        live=sliced(ok)
        colors=np.clip([16,36,45]+confidence[...,None]*np.array([190.,180.,154.]),0.,255.)
        colors[:,~live]=[35,52,59]
        y=sliced(depth);a=sliced(lateral)
        L=73;T=67;W=786;H=213
        xx=lambda u:L+W*(u+.5)/len(y)
        yy=lambda d:T+H*(st.HALF+.5-d)/(st.HALF*2+1)
        mark=xx(center[1-dim]);zero=yy(0.)
        name=('Column trace','Row trace')[dim]
        svg=[f'<svg viewBox="0 0 888 338" aria-label="{name}" role="img" xmlns="http://www.w3.org/2000/svg">',
             f'<text x="19" y="30" fill="#f4f8f5" font-weight="600">{name}</text>',
             f'<text x="{L}" y="54" fill="#a6bfc4">Oriented normal offset (voxels)</text>',
             '<text x="537" y="30" fill="#ffe17c">– – Input</text><text x="672" y="30" fill="#45f2d1">━━ Returned</text>',
             f'<image href="{png(colors)}" x="{L}" y="{T}" width="{W}" height="{H}" preserveAspectRatio="none"/>',
             f'<path fill="none" stroke="#f4947b" stroke-dasharray="3 4" stroke-width="1.5" d="M{mark:.2f} {T}v{H}"/>']
        for k in (-40,-20,0,20,40):
            pos=yy(k)
            svg.append(f'<text x="{L-12}" y="{pos+5:.2f}" text-anchor="end" fill="#b7c9cb">{k}</text>')
            if k:svg.append(f'<path d="M{L} {pos:.2f}h{W}" stroke="#cbdddd" stroke-opacity=".16"/>')
        for k in (-12,-8,-4,0,4,8,12):
            z=xx((k+st.SIDE)*st.FINE)
            svg.append(f'<text x="{z:.1f}" y="304" text-anchor="middle" fill="#b7c9cb">{k}</text>')
        for r in np.flatnonzero(live[:-1]&live[1:]):
            x0=xx(r);x1=xx(r+1)
            if r%2==0:svg.append(f'<path d="M{x0:.2f} {zero:.2f}H{x1:.2f}" stroke="#ffe17c" stroke-width="2.6"/>')
            line=f'M{x0:.2f} {yy(y[r]):.2f}L{x1:.2f} {yy(y[r+1]):.2f}'
            svg.extend([f'<path d="{line}" stroke="#14383b" stroke-opacity=".9" stroke-width="4.1"/>',f'<path d="{line}" stroke="#45f2d1" stroke-width="2.3"/>'])
        svg.append('<text x="463" y="326" text-anchor="middle" fill="#b7c9cb">Material steps from coarse hint</text></svg>')
        data.append('<div class="figure">'+''.join(svg)+'</div>')
    return ''.join(data),float(lateral.max(initial=0.))
def pin(out,f,final,mapping,hint,record):
    point='  ·  '.join(f'{a:.3f}'for a in f.q)
    top=f'Click XYZ {point}. Coarse row {hint[0]} and column {hint[1]}. Each measurement below uses the actual returned chart.'
    cards=[('Before · voxels',f"{record['before']:.2f}"),('After · voxels',f"{record['after']:.2f}"),('Changed vertices',record['changed']),('New native crossings',record['exact_interior_added'])]
    if f.good:
        figs,lat=profiles(f,final,mapping)
        txt='<h2>Evidence at the click</h2><p>Light areas show the M7 response sampled on the input normals. The red vertical line gives the projected material position of the click. Each trace uses the nearest quarter-cell row or column.</p>'+figs+f'<p>The green line shows the normal component of the displacement. The largest tangential component in these profile samples is {lat:.2f} voxels. The line can hide sideways motion. Check the raw volume and adjacent turns before accepting.</p>'
    else:txt='<h2>No stable projection</h2><p>The algorithm returned the source coordinates. Recheck the hint, point and coordinate frame.</p>'
    txt+='<h2>Review the largest moves</h2>'
    entries=record['largest']
    if entries:txt+=table(('Row','Column','Δ voxels','Output X','Output Y','Output Z'),[[v[0],v[1]]+[f'{a:.2f}'for a in v[2:]]for v in entries])
    else:txt+='<p>No vertices changed.</p>'
    page(out,'One-point correction',top,cards,txt,'Distances are from the supplied point to the full chart, subject to the 45-voxel triangle rule and a 100-voxel reporting cap. M7 is a model response. No unobserved reference, text or operator time is measured here. See <a href="report.json">report.json</a> for all geometry checks.')
def merge(out,x,m,preview,details,record):
    groups=[v for v in details if v['kind']=='native']
    groups.sort(key=lambda r:(r['separated'],-r['residual'],r['id']))
    live=x[...,0]>=0
    rgb=np.full(live.shape+(3,),[15,31,40],'u1')
    rgb[live]=[74,93,95];rgb[m]=[94,120,125]
    for val,col in [(64,[57,164,148]),(144,[225,180,91]),(208,[219,112,68]),(255,[238,226,205])]:rgb[preview==val]=col
    h,w=live.shape
    scale=min(765/w,423/h);x0=444-w*scale/2;y0=28
    shapes=[]
    for v in groups:
        cx=x0+(v['sample_column']+.5)*scale;cy=y0+(v['sample_row']+.5)*scale
        col='#e4ff91'if v['separated']else'#ff9489'
        shapes.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="6" stroke="{col}" fill="none" stroke-width="1.8"><title>Group {v["id"]} at row {v["sample_row"]}, column {v["sample_column"]}</title></circle>')
    img=f'<div class="figure"><svg role="img" aria-label="Material addresses" viewBox="0 0 888 {y0*2+h*scale:.2f}" xmlns="http://www.w3.org/2000/svg"><image href="{png(rgb)}" x="{x0:.2f}" y="{y0}" width="{scale*w:.3f}" height="{scale*h:.3f}" preserveAspectRatio="none" style="image-rendering:pixelated"/>'+''.join(shapes)+'</svg></div>'
    body='<h2>Material addresses</h2><p>Teal marks accepted edits. Gold shows reductions, orange shows redirections and ivory shows rollbacks. Lime circles mark separated old groups. Coral circles need review. Each ring marks one member of the group.</p>'+img
    if groups:
        body+='<h2>Native crossing groups</h2><p>Unresolved groups appear first. The complete lists include other triangulations.</p>'+table(('ID','Row','Column','Old pairs','Left','Margin','Separated'),[[r['id'],r['sample_row'],r['sample_column'],r['count'],r['remaining'],f"{r['margin']:.3f}",'yes'if r['separated']else'no']for r in groups[:50]])
    nums=record['movement'];audit=record['audit']
    cards=[('Old groups separated',f"{sum(v['separated']for v in groups)} / {len(groups)}"),('Native pairs removed',audit['exact_interior_removed']),('New native pairs',audit['exact_interior_added']),('Extra vertices moved',nums['unrequested'])]
    top='The candidate combines two orders of repair. Retain the original. Inspect any edited vertices outside the initial proposal before use.'
    page(out,'Proposed edit review',top,cards,body,'Native triangles use the slash diagonal of complete quads, including long edges. Margin is a clearance in voxels or 20 times the cone margin at a shared point. The check compares endpoints within the chart. See <a href="report.json">report.json</a>.')
