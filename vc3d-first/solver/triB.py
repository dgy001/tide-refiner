"""Pure integer and rational predicates from kit03/rational.py. Kept separate from OBJ I/O."""
from fractions import Fraction
from grid import require
def sub(a,b):return (a[0]-b[0],a[1]-b[1],a[2]-b[2])
def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def dot(a,b):return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def normal(a):return cross(sub(a[1],a[0]),sub(a[2],a[0]))
def interval(a,d,k):
    vals=[Fraction(p[k]) for p,j in zip(a,d)if j==0]
    for i in range(3):
        if d[i]*d[i-1]<0:
            vals.append(Fraction(a[i][k]*d[i-1]-a[i-1][k]*d[i],d[i-1]-d[i]))
    if not vals:return None
    return min(vals),max(vals)
def classify(a,b,shared=0):
    n,m=normal(a),normal(b)
    require(any(n)and any(m),'degenerate')
    h=cross(n,m)
    p=[dot(sub(q,b[0]),m)for q in a]
    r=[dot(sub(q,a[0]),n)for q in b]
    if not any(h):
        if any(p):return ''
        closed=False
        for t in (a,b):
            for i in range(3):
                w=cross(sub(t[i],t[i-1]),n)
                f=[dot(w,s)for s in a];q=[dot(w,s)for s in b]
                width=min(max(f),max(q))-max(min(f),min(q))
                if width<0:return ''
                if width==0:closed=True
        if closed:return 'touch'if not shared else''
        return 'overlay'
    k=next(i for i in range(3)if h[i])
    u=interval(a,p,k);v=interval(b,r,k)
    if u is None or v is None:return ''
    lo=max(u[0],v[0]);hi=min(u[1],v[1])
    if hi<lo:return ''
    if hi>lo and min(p)<0<max(p)and min(r)<0<max(r):return 'interior'
    if shared==0 or (shared==1 and hi>lo):return 'touch'
    return ''
