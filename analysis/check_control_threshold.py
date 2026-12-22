"""Independent sign error for the two-path readout in S1 and S11."""
from pathlib import Path
import math
import sys
import cvxpy as cp
import numpy as np
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_measurement import averages, blocks, swap, pauli_difference

PC = (1-math.sqrt(1520/2829))/2


def check_algebra():
    v = sp.symbols("v",positive=True)
    D,F = 2+4*v,4*v-2
    r = sp.sqrt(3)*D/10
    A,C = D/r-r*F,D*r-F/r
    hm = 16*(1-v**2)/D
    diff = A*C/(A/r+r*C)-hm
    den = (2*v+1)*(18*v**4+36*v**3-48*v**2+9*v+98)
    assert sp.cancel(diff*den+12*poly(v))==0
    assert sp.cancel(2-hm-2*(4*v**2+2*v-3)/(2*v+1))==0
    p, h = sp.symbols("p h")
    pairs = [(7*(1-p)/4, p/4), (7*p/4, (1-p)/4)]
    H = sum(16*a*b/(3*a-b) for a,b in pairs)
    E = sum(3*(a+b)**2/(3*a-b) for a,b in pairs)
    u = p*(1-p)
    assert sp.cancel(E-H-1) == 0
    assert sp.cancel(H-560*u/(484*u-21)) == 0
    Q = sp.Matrix([[(3*h-17)/2, sp.sqrt(3)*h],
                   [sp.sqrt(3)*h, (4*h-11)/2]])
    assert sp.expand(Q.det()-(187-101*h)/4) == 0
    threshold = (1-sp.sqrt(sp.Rational(1520,2829)))/2
    assert sp.simplify(H.subs(p,threshold)-sp.Rational(187,101)) == 0


def solve(expr, constraints, secondary=False):
    problem = cp.Problem(cp.Maximize(expr),constraints)
    score = problem.solve(solver="CLARABEL",max_threads=1, max_iter=500,
                          tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10)
    residual = max(float(np.max(c.violation())) for c in constraints)
    assert problem.status in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE)
    assert residual < 1e-7
    status = problem.status
    if secondary:
        alt = problem.solve(solver="SCS",eps=2e-9,max_iters=100000,warm_start=False)
        diff = abs(alt-score)
        assert problem.status == cp.OPTIMAL and diff<1e-7, (problem.status, diff)
        status += f"/SCS_{problem.status}_diff_{diff:.2g}"
    return float(score), status, residual


def full(p, delta):
    # Two independent binary decisions on the same ordered purification.
    # All coefficients are real, so taking the real part preserves feasibility.
    def tr_last(m):
        return m[::2,::2]+m[1::2,1::2]
    I = np.eye(2)
    U = cp.Variable((16,16),symmetric=True)
    W = cp.Variable((4,4),symmetric=True)
    M = cp.kron(U,I)
    cons = [U >> 0,W >> 0,tr_last(U)==cp.kron(W,I),tr_last(W)==I]
    P = [(np.eye(32)+s*swap)/2 for s in [1,-1]]
    D = [q@delta@q for q in P]
    score = .5
    for j in (0,1):
        E = cp.Variable((32,32),symmetric=True)
        cons += [E >> 0,M-E >> 0]
        score += cp.trace((2*E-M)@((1-p)*D[j]+p*D[1-j]))/4
    return solve(score,cons)


def reduced(v,p):
    x,y,z,w = [cp.Variable(nonneg=True) for i in range(4)]
    M,N = blocks("B",x,y,z,w)
    cons = [x+z<=1,y+w<=1]
    R = 16-10*(x+z)-6*(y+w)
    for r in (1-p,p):
        L = np.diag([(1+v)*r,(1-v)*(1-r)])
        Z = cp.Variable((2,2))
        cons += [cp.bmat([[M,Z],[Z.T,N]]) >> 0]
        R += 2*math.sqrt(3)*cp.trace(L@Z)
    return solve(.5+R*v/48,cons,secondary=True)


def poly(v):
    return 9*v**4-32*v**3-74*v**2-8*v+49


def threshold(v):
    if poly(v)>=0:
        return .5
    D,F = 2+4*v,4*v-2
    a,b = 1+v,1-v
    r = min(1.,math.sqrt(3)*D/10)
    A,C = D/r-r*F,D*r-F/r
    hc = A*C/(A/r+r*C)
    u = 3*a*b*hc/((3*a+b)**2*hc-16*a*b*D)
    assert 0<u<=.25+1e-13
    return (1-math.sqrt(max(0.,1-4*u)))/2


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    from scipy.optimize import brentq
    check_algebra()
    v0 = brentq(poly,.68,.69)
    assert abs(threshold(.75)-PC)<1e-13
    print("cvxpy",cp.__version__,"numpy",np.__version__,"solver CLARABEL")
    print(f"v0={v0:.12f}, p_c(3/4)={PC:.12f}")
    print("v  p_c  p  B  full  reduced  full_minus_B  max_residual  full_status  reduced_status")
    for v in (.25,.60,.68,.68832,.69,.70,.75,.85,.945,.99):
        a,b = averages(v)
        delta = 2*(a-b)
        np.testing.assert_allclose(delta,pauli_difference(v),atol=1e-14)
        pc = threshold(v)
        baseline, bs, br = reduced(v,.5)
        if v>v0:
            D = 2+4*v
            r = min(1.,math.sqrt(3)*D/10)
            exact = .5+v*(10-10*r*r+2*math.sqrt(3)*D*r)/48
            assert abs(baseline-exact)<2e-8
            baseline = exact
        print(f"baseline v={v} {bs} residual={br:.2g}",flush=True)
        probes = {0.,pc*.7,pc,min(.5,pc+.04)}
        if v==.75:
            probes.update([21/484,1/22,.05,.1,.12,.13,PC-.001,PC+.001,.25,.5])
        for p in sorted(probes):
            f,fs,fr = full(p,delta)
            r,rs,rr = reduced(v,p)
            print(f"{v} {pc:.9f} {p:.10f} {baseline:.11f} {f:.11f} {r:.11f} {f-baseline:+.3e} {max(fr,rr):.2e} {fs} {rs}",flush=True)
            assert abs(f-r)<2e-8
            if p==0 and v==.75:
                assert abs(f-2043/2560)<2e-8
            if p>=pc:
                assert abs(f-baseline)<2e-8
            elif p<=.7*pc and v not in (.68832,.99):
                assert f>baseline+1e-9
    print("All symbolic and numerical checks passed.")
