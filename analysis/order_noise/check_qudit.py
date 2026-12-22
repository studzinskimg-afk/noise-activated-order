"""Numerical checks of two-path inversion with a noisy parity report, d >= 3.

Run with Python and the study's requirements. No working-directory assumptions.
All displayed fidelities and their differences are scaled by d**2. A hidden
distribution is (alpha,beta,beta,delta). The sign error is called rho.
"""

from itertools import product
from math import sqrt
import sys
import warnings

import clarabel
import cvxpy as cp
import numpy as np
import scs


SECTORS = ("+", "-", "h")
LABEL = {"+": (1,), "-": (-1,), "h": (-1, 1)}
PAIRS = tuple(product(SECTORS, repeat=2))
RT3 = sqrt(3)
TOL = 3e-7


def projector(i, j, parity):
    """Project onto symmetry parity of the distinguished wire and slot j."""
    if i != "h":
        return np.array([[float(LABEL[i][0] == parity)]])
    u = np.array([1., RT3 if j == 1 else -RT3])/2
    P = np.outer(u, u)
    return P if parity == -1 else np.eye(2)-P


def scores(d, alpha, beta, rho):
    """S5 Haar integrals on each block, restricted to each true parity.

    A reported sign selects a decoder. For its full ordered extension, apply
    the classical error weights to the parity projections of the payoff.
    """
    assert d >= 3 and alpha >= 0 and beta >= 0 and alpha + 2*beta <= 1
    assert 0 <= rho <= .5
    delta = 1-alpha-2*beta
    dim = {"+": d*(d+1)*(d+2)//6, "-": d*(d-1)*(d-2)//6, "h": d*(d*d-1)//3}
    assert sum(dim[i]*len(LABEL[i]) for i in SECTORS) == d**3
    costs = {}
    for i, k in PAIRS:
        signs = np.kron(LABEL[i], LABEL[k])
        W = delta * (dim[i]/d**3)*np.eye(len(signs))
        if i == k:
            omega = np.eye(len(LABEL[i])).ravel()
            W += alpha*np.outer(omega, omega)
        for j, s in product((1, 2), (-1, 1)):
            rank = d*(d+s)/2
            W += beta*(dim[i]/(d*rank))*np.kron(projector(i, j, s), projector(k, j, s))
        assert np.max(np.abs(W*(signs[:, None] != signs[None, :]))) < 1e-14
        for report in (+1, -1):
            weights = np.where(signs == report, 1-rho, rho)
            costs[report, i, k] = W*weights[:, None]
    return costs


def support(i, k):
    """Allowed support in (i,k) for the singular x=1,y=0 ordered marginal.

    A PSD summand of a marginal vanishes on the latter's kernel. Remove
    these forced null directions before the fixed-prefix SDP.
    """
    columns = []
    for j, s in enumerate(LABEL[k]):
        vals, vecs = np.linalg.eigh(projector(i, 1, s))
        for u in vecs[:, vals > .5].T:
            columns.append(np.kron(u, np.eye(len(LABEL[k]))[j]))
    return np.column_stack(columns) if columns else None


def full_model(fixed_prefix=False):
    """All nine multiplicity pairs per report, with common ordered marginal."""
    x, y = cp.Variable(), cp.Variable()
    constraints = [x >= 0, x <= 1, y >= 0, y <= 1]
    if fixed_prefix:
        constraints += [x == 1, y == 0]
    objective = 0
    costs = {}
    for r in (+1, -1):
        block = {}
        for i,k in PAIRS:
            n = len(LABEL[i])*len(LABEL[k])
            Q = support(i,k) if fixed_prefix else np.eye(n)
            if Q is None:
                block[i,k] = cp.Constant(np.zeros((n,n)))
            else:
                Y = cp.Variable((Q.shape[1],Q.shape[1]),symmetric=True)
                constraints.append(Y >> 0)
                block[i,k] = Q @ Y @ Q.T
            costs[r,i,k] = cp.Parameter((n,n))
            objective += cp.sum(cp.multiply(costs[r,i,k],block[i,k]))
        for i in SECTORS:
            plus = x*projector(i,1,1) + y*projector(i,1,-1)
            for s in (-1,1):
                total = 0
                for k in SECTORS:
                    if s in LABEL[k]:
                        j, m = LABEL[k].index(s), len(LABEL[k])
                        total += block[i,k][j::m,j::m]
                constraints.append(total == (plus if s == 1 else np.eye(len(LABEL[i]))-plus))
    problem = cp.Problem(cp.Maximize(objective),constraints)

    def bind(d, alpha, beta, rho):
        for key,W in scores(d,alpha,beta,rho).items():
            costs[key].value = W
        return problem
    return bind


def loss_model():
    """Independent Gram-loss optimization. Costs on each parity are separate."""
    x, y = cp.Variable(), cp.Variable()
    p, q = (3*x+y)/4, (x+3*y)/4
    z = RT3*(q-p)/2
    constraints = [x >= 0, x <= 1, y >= 0, y <= 1]
    ep = cp.Parameter()
    objective = ep*p
    costs = []
    for _ in range(2):
        X = cp.Variable((4,4),symmetric=True)  # a, g, h, b
        U = cp.Variable((2,2),symmetric=True)
        V = cp.Variable((2,2),symmetric=True)
        constraints += [X >> 0, U >> 0, V >> 0,
                        X[:2,:2]+U == cp.bmat([[1-p,-z],[-z,1-q]]),
                        X[2:,2:]+V[::-1,::-1] == cp.bmat([[q,z],[z,p]])]
        terms = cp.hstack([X[0,0]+X[2,2]-2*X[0,2], U[0,0], V[1,1],
                           V[0,0], X[1,1], X[1,3], X[3,3]])
        k = cp.Parameter(7)
        costs.append(k)
        objective -= k @ terms
    problem = cp.Problem(cp.Maximize(objective),constraints)

    def bind(d, alpha, beta, rho):
        assert beta > 0
        t = .25+alpha/(2*beta)
        c = d/(d+2)
        ep.value = 1/(d*(d+2))
        for w, k in zip((1-rho,rho), costs):
            k.value = np.array([w*t,w*(2*t-.5/d),w*(2*t+.5/d),
                                (1-w)*ep.value,(1-w)/(4*c),-(1-w)/2,(1-w)*c/4])
        return problem
    return bind


def solve(prob):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = prob.solve(solver="CLARABEL",max_threads=1,max_iter=500,warm_start=False,
                           tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10)
    residual = max(float(np.max(c.violation())) for c in prob.constraints)
    status = prob.status
    assert status in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE) and residual < 1e-7, (status,residual)
    if status == cp.OPTIMAL_INACCURATE:
        alt = prob.solve(solver="SCS",eps=1e-10,max_iters=200000,warm_start=False)
        err = abs(alt-value)
        resid = max(float(np.max(c.violation())) for c in prob.constraints)
        assert prob.status==cp.OPTIMAL and err < 1e-7 and resid < 1e-7
        status += f"(SCS_{prob.status},diff={err:.3g},res={resid:.3g})"
    return float(value), residual, status, [str(w.message) for w in caught]


def fixed(d, alpha, beta, rho, calibrated):
    """Closed formula at x=1,y=0 and direct evaluation of both extensions."""
    eps, c = 1/(d*(d+2)), d/(d+2)
    base = 1+2*alpha+1.5*beta+1.5*beta*eps
    vals = scores(d, alpha, beta, rho)
    raw = 0.
    loss = 0.
    for sign, w in [(1,1-rho),(-1,rho)]:
        # Coefficients scaled by 2*beta, finite even when beta is zero.
        t0 = alpha+beta/2
        U = w*(t0-beta/d)-1.5*beta*(1-w)/c
        V = w*(t0+beta/d)-1.5*beta*(1-w)*(d-2)/d
        K = 2*w*t0-3*beta*(1-w)
        if calibrated:
            s = 1 if 2*U+abs(K)>=0 else abs(K)/(-2*U)
            h = 1 if K>=0 else -1
            if V+U*s*s+abs(K)*s < 0:
                s, h = 0., 0.
        else:
            s, h = (1,1) if sign==1 else (c,-1)
        loss += (4*w*t0+6*beta*eps*(1-w)-U*s*s-V*h*h-K*s*h)/4
        # Construct the ordered Gram extensions rather than using the loss.
        a = np.array([s,-RT3*h,RT3*s,h])/2
        u = sqrt(max(0,1-s*s))*np.array([1,RT3])/2
        v = sqrt(max(0,1-h*h))*np.array([-RT3,1])/2
        raw += vals[sign,"+","+"][0,0]+vals[sign,"-","-"][0,0]
        for k,r in [("h",a),("-",u),("+",v)]:
            raw += r @ vals[sign,"h",k] @ r
    assert abs(raw-(base-loss)) < 2e-13, (raw,base-loss)
    if not calibrated:
        slope = (alpha+beta/2)*((1+c)**2+2*(1-c*c)) - beta*(1-c*c)/d
        slope += 1.5*beta*(1+c)**2/c
        assert abs(raw-(base-rho*slope/4))<2e-13
    return raw


def clean_score(d,alpha,beta):
    if not beta:
        return 1+2*alpha
    eps = 1/(d*(d+2))
    t = alpha+beta/2
    h = 2*beta*eps/t
    r = (h-2+sqrt((2-h)**2+12))/2
    return 1+2*alpha+1.5*beta+(2*beta*eps*(r*r+2)-t*(r-1)**2)/(r*r+3)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    print("Python",sys.version.split()[0],"NumPy",np.__version__,"CVXPY",cp.__version__,
          "Clarabel",clarabel.__version__,"SCS",scs.__version__)
    full, prefix, loss = full_model(), full_model(True), loss_model()
    print("All scores are d^2 F. Prefix optimizes both decoders at x=1,y=0.")
    print("Fixed retains the two ideal decoders. B is the full problem with random sign.")
    print("Reported residual is the largest constraint violation in each row.")
    print("Status order full/prefix, then B (first row per distribution), then loss (beta>0).")
    print(" d    alpha     beta      rho           B        full      prefix       fixed  |full-loss| |prefix-form|  residual  status")
    count, warnings_seen = 0, 0
    peak = np.zeros(3)
    for d in (3,4,8):
        for alpha,beta in [(0.,.5),(.25,.25),(.4,.15),(.5625,.1875),(.81,.09),(.9801,.0099),(1.,0.),(.25,0.),(0.,0.)]:
            B, rb, sb, wb = solve(full(d,alpha,beta,.5))
            base = 1+2*alpha+1.5*beta
            eps = 1/(d*(d+2))
            if beta:
                assert base+beta*eps-TOL <= B <= base+beta*eps*(1+3*eps)+TOL
                slope = fixed(d,alpha,beta,0,False)-fixed(d,alpha,beta,.5,False)
                cross = .5*(fixed(d,alpha,beta,0,False)-B)/slope
                assert 0<cross<.5
                values = (0.,cross/2,cross,2*cross,.13,.35,.5)
            else:
                values = (0.,.25,.5)
            for row,rho in enumerate(values):
                f = solve(full(d,alpha,beta,rho))
                g = solve(prefix(d,alpha,beta,rho))
                test = [f,g]
                if row==0:
                    test.append((B,rb,sb,wb))
                raw = fixed(d,alpha,beta,rho,False)
                adapted = fixed(d,alpha,beta,rho,True)
                if beta:
                    j = solve(loss(d,alpha,beta,rho))
                    test.append(j)
                    err = abs(f[0]-base-2*beta*j[0])
                else:
                    err = abs(f[0]-base)
                gap = abs(g[0]-adapted)
                residual = max(t[1] for t in test)
                peak = np.maximum(peak,[err,gap,residual])
                status = "/".join(t[2] for t in test)
                print(f"{d:2d} {alpha:8.4f} {beta:8.4f} {rho:9.6f} {B:11.8f} {f[0]:11.8f} {g[0]:11.8f} {raw:11.8f} {err:12.3g} {gap:13.3g} {residual:9.3g}  {status}")
                for t in test:
                    for warning in t[3]:
                        print(" Warning:",warning)
                        warnings_seen += 1
                assert max(err,gap)<TOL
                assert f[0]>=B-TOL and f[0]>=g[0]-TOL and g[0]>=raw-TOL
                assert f[0]<=clean_score(d,alpha,beta)+TOL
                if rho==0:
                    assert abs(f[0]-clean_score(d,alpha,beta))<TOL
                if rho==.5:
                    assert abs(f[0]-B)<TOL
                elif beta:
                    assert f[0]>B
                    if row==1:
                        assert raw>B
                    if row==2:
                        assert abs(raw-B)<TOL
                    if row==3:
                        assert raw<B
                count += 1
    print("Rows",count,"warnings",warnings_seen)
    print("Max |full-loss|, |prefix-form|, residual:",*(f"{x:.3g}" for x in peak))
    print("All checks passed. Floating-point comparisons do not prove strictness.")


if __name__=="__main__":
    main()
