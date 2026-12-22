"""Cross-check noisy parity readout in two-call qubit inversion.

Run with Python assertions enabled. Uses Gaussian Haar quadrature on the six
qubit wires, with independent decoder extensions and one ordered marginal.
A separate small SDP and direct evaluation check the proposed trace norms.
All numerical comparisons here are consistency checks only.
"""
import math
import sys
import cvxpy as cp
import numpy as np
from scipy.optimize import brentq

I = np.eye(2)


def haar_scores():
    # U = [[a,b],[-b*,a*]] with |a|^2 uniform, phases independent uniform.
    # Frequencies at most six. Surviving monomials have radial degree <=3.
    result = np.zeros((3, 64, 64), complex)
    phases = np.exp(2j*np.pi*np.arange(7)/7)
    for r in ((1-1/math.sqrt(3))/2, (1+1/math.sqrt(3))/2):
        for a in math.sqrt(r)*phases:
            for b in math.sqrt(1-r)*phases:
                u = np.array([[a,b],[-b.conjugate(),a.conjugate()]])
                target = np.outer(u.conj().ravel(), u.ravel()).reshape(2,2,2,2)
                gate = np.outer(u.T.conj().ravel(),u.T.ravel())
                noise = np.eye(4)/2
                for j,slots in enumerate((np.kron(noise,noise),
                        (np.kron(gate,noise)+np.kron(noise,gate))/2,np.kron(gate,gate))):
                    # P, two labeled slots, F, followed by corresponding bra.
                    result[j] += np.einsum('abcd,ij->aibcjd',target,slots).reshape(64,64)/392
    assert np.max(abs(result.imag)) < 1e-14
    assert np.max(abs(result[0]-np.eye(64)/32)) < 1e-14
    return result.real


def trace_last(M):
    return M[::2,::2]+M[1::2,1::2]


def full(omega, error):
    # Complex conjugation preserves the score and constraints. Use real PSDs.
    # error=None means conventional fixed order, with no parity decomposition.
    if error is None:
        pay = [omega]
    else:
        slot_swap = np.eye(64)[np.arange(64).reshape(2,4,4,2).swapaxes(1,2).ravel()]
        assert np.max(abs(omega@slot_swap-slot_swap@omega)) < 1e-14
        P = [(np.eye(64)+sign*slot_swap)/2 for sign in (1,-1)]
        pay = [(1-error)*P[j]@omega@P[j]+error*P[1-j]@omega@P[1-j] for j in (0,1)]
        assert np.max(abs(sum(pay)-omega)) < 1e-14
    A = cp.Variable((4,4),symmetric=True)
    B = cp.Variable((16,16),symmetric=True)
    W = [cp.Variable((64,64),symmetric=True) for _ in pay]
    cons = [A >> 0,B >> 0,trace_last(A)==I,trace_last(B)==cp.kron(A,I)]
    for w in W:
        cons += [w >> 0,trace_last(w)==cp.kron(B,I)]
    prob = cp.Problem(cp.Maximize(sum(cp.sum(cp.multiply(w,k)) for w,k in zip(W,pay))),cons)
    f = prob.solve(solver="SCS",eps=1e-9,max_iters=60000,verbose=False)
    info = prob.solver_stats.extra_stats["info"]
    assert prob.status == cp.OPTIMAL, info
    residual = max(np.max(np.abs(c.violation())) for c in cons)
    mineig = min(np.linalg.eigvalsh(w.value)[0] for w in W+[A,B])
    assert max(residual,abs(info["gap"]),info["res_pri"],info["res_dual"]) < 5e-8
    return f, prob.status, info["res_pri"], info["res_dual"], info["gap"], mineig, residual


def reduced(v,e):
    # x,y are the total symmetric probabilities of the Letter.
    x,y = cp.Variable(),cp.Variable()
    p,q = (3*x+y)/4,(x+3*y)/4
    z = math.sqrt(3)*(q-p)/2
    M = cp.bmat([[1-p,-z],[-z,1-q]])
    N = cp.bmat([[q,z],[z,p]])
    cons = [x>=0,x<=1,y>=0,y<=1]
    score = p+q
    pairs = [((1+v)*s,(1-v)*(1-s)) for s in (1-e,e)]
    for a,b in pairs:
        Z = cp.Variable((2,2))
        cons += [cp.bmat([[M,Z],[Z.T,N]]) >> 0]
        score += 2*(a*Z[0,0]+b*Z[1,1])
    prob = cp.Problem(cp.Maximize(.25+v*score/8),cons)
    f = prob.solve(solver="CLARABEL",max_threads=1,tol_gap_abs=1e-9,
                   tol_gap_rel=1e-9,tol_feas=1e-9)
    stat = prob.status
    assert stat in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE)
    residual = max(np.max(np.abs(c.violation())) for c in cons)
    assert residual < 5e-8
    X,Y = (float(np.clip(var.value,0,1)) for var in (x,y))
    P,Q = (3*X+Y)/4,(X+3*Y)/4
    h = math.sqrt(X*Y*(1-X)*(1-Y))-3*(Y-X)**2/16
    norms = sum(math.sqrt(max(0,a*a*Q*(1-P)+b*b*P*(1-Q)+2*a*b*h)) for a,b in pairs)
    direct = .25+v*(P+Q+2*norms)/8
    assert abs(direct-f)<5e-8, (v,e,direct,f)
    return direct,stat,residual


def ordered_root(v):
    # Independent reference from S3.F, including the two endpoints.
    if v in (0.,1.):
        return .25+.5*v
    poly = [16*v**6-8*v**4-3*v**2,16*v**3-6*v,30*v**2-40*v**4,
            -16*v**3-4*v,21*v**2-16,10*v]
    k = brentq(lambda j:np.polyval(poly,j),0.,1.,xtol=1e-15)
    z = (4*(1-v*v)+2*v*(k-1/k))/(1+(3-4*v*v)*k*k)
    u,t = k*math.sqrt(z),math.sqrt(z)
    Q = t*t+v*v*u*u+v*t*u-.75*z*u*u
    return .25+v*(1+math.sqrt((1-z)*(1-u*u))+2*math.sqrt(Q))/8


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    print("python",sys.version.split()[0],"numpy",np.__version__,"cvxpy",cp.__version__)
    print("Full primal: SCS, eps 1e-9. Reduced: CLARABEL, tolerances 1e-9.")
    print("v e B full reduced full-B |full-red| full_status primal_res dual_res gap min_eig max_viol reduced_status max_viol")
    O0,O1,O2 = haar_scores()
    cases = [(0,[0,.25,.5]),(.05,[0,.4]),(.31,[.113,.49]),
             (.6930674101372815,[0,.1,.25,.49,.5]),(.75,[.25,.5]),
             (.93,[.01,.2,.495]),(.99,[0,.05,.49,.5]),(1,[0,.19,.5])]
    tested = []
    for v,errors in cases:
        omega = (1-v)**2*O0 + 2*v*(1-v)*O1 + v**2*O2
        B = ordered_root(v)
        previous = .76
        for e in [None]+errors:
            f,stat,*stats = full(omega,e)
            g,st,r = reduced(v,.5 if e is None else e)
            print(f"{v:.8f} {str(e):>5} {B:.11f} {f:.11f} {g:.11f} {f-B:+.3e} {abs(f-g):.2e}",
                  stat,*[f"{i:.2e}" for i in stats],st,f"{r:.2e}",flush=True)
            assert abs(f-g)<5e-8
            if e is None or e==.5 or v in (0,1):
                assert abs(f-B)<5e-8 and abs(g-B)<5e-8
            else:
                assert B-5e-8 <= f <= previous+5e-8
                previous = f
            tested.append(abs(f-g))
    print("Comparisons:",len(tested),"max absolute score error",max(tested))
    print("No numerical assertion of strictness near unresolved gaps.")


if __name__=="__main__":
    main()
