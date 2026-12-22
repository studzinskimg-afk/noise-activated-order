"""Rational endpoint bounds for one qubit inverter, with no numerical optimization."""
from fractions import Fraction as Q
from math import isqrt


def root_under(x):
    assert x >= 0
    return Q(isqrt((x * 10**32).__floor__()), 10**16)


def root_over(x):
    return root_under(x) + Q(1, 10**16)


def ordered_upper(v, k0):
    def poly(k):
        return ((16*v**6-8*v**4-3*v**2)*k**5+(16*v**3-6*v)*k**4
                +(30*v**2-40*v**4)*k**3-(16*v**3+4*v)*k**2
                +(21*v**2-16)*k+10*v)

    l, u = Q(k0), Q(k0)+Q(1,10**9)
    assert 0 < l < u < 1 and poly(l)>0>poly(u)
    # The numerator is increasing, the denominator is positive.
    def numerator(k):
        return 4*(1-v*v)+2*v*(k-1/k)
    den = [1+(3-4*v*v)*k*k for k in (l,u)]
    assert min(den)>0
    zl, zu = numerator(l)/max(den), numerator(u)/min(den)
    assert 0 < zl < zu < 1
    qb = zu*(1+v*v*u*u+v*u)-Q(3,4)*l*l*zl*zl
    return Q(1,4)+v*(1+root_over((1-zl)*(1-l*l*zl))+2*root_over(qb))/8


def fixed_lower(v, e):
    x, y = Q(1,10), Q(1)
    p,q = (3*x+y)/4,(x+3*y)/4
    a,b = root_under(q*(1-p)),root_under(p*(1-q))
    h = -Q(3,16)*(y-x)**2
    assert a>0 and b>0 and h<0 and 0<=e<=Q(1,100)
    return Q(1,4)+v/8*(p+q+2*((1+v)*((1-e)*a+e*h/b)+(1-v)*((1-e)*b+e*h/a)))


for v0, k0, top, bottom in [('0.4','0.304573331','0.41452','0.42039'),
                            ('0.9','0.983313238','0.67837','0.68343')]:
    v=Q(v0)
    upper=ordered_upper(v,k0)
    lower=fixed_lower(v,Q(1,100))
    assert upper<Q(top) and lower>Q(bottom) and Q(bottom)-Q(top)>Q(1,200)
    print(f"v={v0}, B below {top}, fixed above {bottom}, gap above 1/200")
print("Both rational bounds passed. Concavity after division by v covers the interval.")
