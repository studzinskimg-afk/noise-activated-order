"""Global enclosure of max(F_C-F_B) via rational convex bounds.
Run from project root with .venv/bin/python -B src/check_peak.py.
Floating roots only suggest candidate tangents and feasible points.
"""
from functools import lru_cache
from fractions import Fraction as Q
from math import isqrt
from check_optimization import optimizers,mp,sqrt,P

scale = 10**32
def rat(x):
    return Q(int(x*scale),scale)

def floor_root(x):
    return Q(isqrt((x.numerator*scale**2)//x.denominator),scale)

def ceil_root(x):
    return floor_root(x)+Q(1,scale)

@lru_cache(None)
def scores(t):
    return optimizers(mp.mpf(t.numerator)/t.denominator)[0]

def prove_lower():
    t=Q('0.69306741013728153')
    _,p,q=scores(t)['C']
    p=rat(p)
    q=(2+p)/3
    assert 0<3*p-q<2 and 3*q-p==2
    c=(p+q+2*((1+t)*floor_root(q*(1-p))+(1-t)*floor_root(p*(1-q))))/8
    l,r=Q(0),Q(1)
    for _ in range(120):
        k=(l+r)/2
        if P(k,t)>0:
            l=k
        else:
            r=k
    assert 0<l<r<1 and 3-4*t*t>0
    zlo=(4*(1-t*t)+2*t*(l-1/l))/(1+(3-4*t*t)*r*r)
    zhi=(4*(1-t*t)+2*t*(r-1/r))/(1+(3-4*t*t)*l*l)
    assert 0<zlo<=zhi<1
    m=ceil_root((1-zlo)*(1-l*l*zlo))
    qhi=zhi*(1+t*r+t*t*r*r-3*l*l*zlo/4)
    b=(1+m+2*ceil_root(qhi))/8
    return t*(c-b)

@lru_cache(None)
def C_upper(t):
    _,p,q=scores(t)['C']
    a,b=rat(sqrt(q/(1-p))),rat(sqrt(p/(1-q)))
    assert a>0 and b>0
    corners=[(Q(0),Q(0)),(Q(1),Q(1)),(Q(1,4),Q(3,4)),(Q(3,4),Q(1,4))]
    return max((p+q+(1+t)*(a*(1-p)+q/a)+(1-t)*(b*(1-q)+p/b))/8 for p,q in corners)

def B_lower(m):
    _,p,q=scores(m)['B']
    x,y=rat((3*p-q)/6),rat((3*q-p)/6)
    assert 0<x<y<Q(1,3)
    p,q=3*(3*x+y)/4,3*(x+3*y)/4
    a,b=q*(1-p),p*(1-q)
    h=3*floor_root(x*y*(1-3*x)*(1-3*y))-27*(y-x)**2/16
    assert h*h<=a*b
    den=ceil_root(a*(1+m)**2+b*(1-m)**2+2*h*(1-m*m))
    def lower(t):
        num=a*(1+t)*(1+m)+b*(1-t)*(1-m)+2*h*(1-t*m)
        assert num>=0
        return (p+q)/8+num/(4*den)
    return lower

def prove_upper(a,b,target):
    m=(a+b)/2
    line=B_lower(m)
    ga,gb=C_upper(a)-line(a),C_upper(b)-line(b)
    slope=(gb-ga)/(b-a)
    inter=ga-a*slope
    maximum=max(a*ga,b*gb)
    if slope<0 and a<-inter/(2*slope)<b:
        maximum=max(maximum,-inter**2/(4*slope))
    if maximum<target:
        return 1
    assert b-a>Q(1,10**18)
    return prove_upper(a,m,target)+prove_upper(m,b,target)

def check_uniqueness(left, right, lower_bound):
    """Certify the signs and uniform curvature estimates in Sec. S3.H."""
    v0, v1, p0, p1 = Q(69,100), Q(7,10), Q(3,8), Q(2,5)
    assert v0 < left < right < v1 and lower_bound > Q(1,50)
    for v in (v0,v1):
        for p in (p0,p1):
            # Bound both signs of the C-face derivative by directed rounding.
            A, B = (2+p)*(1-p), p*(1-p)
            assert 0 < p < Q(1,2)
            lo = 4/ceil_root(Q(3))-(1+v)*(2*p+1)/floor_root(A)+(1-v)*(1-2*p)/ceil_root(B)
            hi = 4/floor_root(Q(3))-(1+v)*(2*p+1)/ceil_root(A)+(1-v)*(1-2*p)/floor_root(B)
            assert lo <= hi and (lo > 0 if p == p0 else hi < 0)
    # a decreases and b increases on this p interval.
    assert Q(2,3)**2 < (2+p1)*(1-p1)/3 < (2+p0)*(1-p0)/3 < Q(3,4)**2
    assert Q(1,4)**2 < p0*(1-p0)/3
    assert (1+2*p1)/(6*Q(2,3)) == Q(9,20)
    assert (1-2*p0)/(6*Q(1,4)) == Q(1,6)
    assert (1+v0)/Q(3,4)**3 > 4
    assert (Q(9,20)+Q(1,6))**2/4 < Q(1,10) < 2*Q(1,50)/v1**3
    print("Unique peak: certified C-face signs and curvature bound on [0.69,0.70].")

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

if __name__=='__main__':
    lo,hi=Q('0.0201195199951701'),Q('0.0201195199951702')
    low=prove_lower()
    assert low>lo
    n=prove_upper(Q(0),Q(1),hi)
    left,right=Q('0.69306741013728'),Q('0.69306741013729')
    m=prove_upper(Q(0),left,low)+prove_upper(right,Q(1),low)
    check_uniqueness(left,right,lo)
    print(f'Every maximizer lies in ({float(left):.14f},{float(right):.14f}), verified on {m} exterior subintervals')
    print(f'{float(lo):.16f} < max(F_C-F_B) < {float(hi):.16f}, verified on {n} rational subintervals')
