"""Numerical cross-check of two-call inversion for d >= 3.

Run from the study directory with .venv/bin/python -B src/check_qudit_sdp.py.
The SDP keeps all nine pairs of S_3 multiplicity sectors. It neither imposes
slot-swap symmetry on the solution nor eliminates blocks via optimality.
All scores printed below are d^2 times the entanglement fidelity.
"""
import math
import cvxpy as cp
import numpy as np


# Multiplicity labels record the parity of the two slot wires within a
# triple. In the mixed sector h the basis is antisymmetric, then symmetric.
LABELS = {"+": (+1,), "-": (-1,), "h": (-1, +1)}


def first_pair(sector, slot, parity):
    """Project onto parity of (distinguished wire, slot) in an S_3 irrep."""
    if sector != "h":
        return np.array([[float(LABELS[sector][0] == parity)]])
    sign = 1 if slot == 1 else -1
    vec = np.array([1.0, sign * math.sqrt(3)]) / 2
    anti = np.outer(vec, vec)
    return anti if parity == -1 else np.eye(2) - anti


def problem(d, kind):
    """Return the full twirled primal and the four score components."""
    if d < 3 or kind not in ("A", "B", "C"):
        raise ValueError((d, kind))
    dim = {"+": d*(d+1)*(d+2)//6, "-": d*(d-1)*(d-2)//6,
           "h": d*(d*d-1)//3}
    rank = {e: d*(d+e)//2 for e in (-1, +1)}
    assert sum(dim[i]*len(labels) for i, labels in LABELS.items()) == d**3
    # X[i,k] = dim[k] W[i,k]. All data are real, so taking the real
    # part of a feasible Hermitian tuple preserves feasibility and score.
    blocks, constraints = {}, []
    two, neither, singles = 0, 0, {1: 0, 2: 0}
    for i, left in LABELS.items():
        for k, right in LABELS.items():
            n = len(left)*len(right)
            X = cp.Variable((n, n), symmetric=True)
            blocks[i, k] = X
            constraints.append(X >> 0)
            neither += (dim[i]/d**3)*cp.trace(X)
            if i == k:
                # The three-copy Haar integral pairs equal multiplicities.
                vec = np.eye(len(left)).ravel()
                two += cp.sum(cp.multiply(np.outer(vec, vec), X))
            for slot in (1, 2):
                # Two-copy integral on the ideal slot and the inverse.
                # The other slot contributes its white Choi factor I/d.
                moment = sum(np.kron(first_pair(i, slot, e),
                                     first_pair(k, slot, e))/rank[e]
                             for e in (-1, +1))
                singles[slot] += (dim[i]/d)*cp.sum(cp.multiply(moment, X))

    # Each ordered branch specifies probabilities of the symmetric input
    # pair conditioned on each first-pair parity, scaled by the branch weight.
    weights = {1: 1.0}
    if kind == "C":
        w = cp.Variable()
        weights = {1: w, 2: 1-w}
    probs = {slot: cp.Variable(2) for slot in weights}
    for slot, weight in weights.items():
        constraints += [probs[slot] >= 0, probs[slot] <= weight]
    if kind == "A":
        # A parallel marginal has no dependence on the first output.
        constraints.append(probs[1][0] == probs[1][1])
    for i, left in LABELS.items():
        plus = sum(probs[slot][j]*first_pair(i, slot, e)
                   for slot in weights for j, e in enumerate((+1, -1)))
        for parity in (-1, +1):
            # Tr_F projects onto the chosen input-pair parity. Each term
            # in the physical marginal has the common factor 1/rank[parity].
            marginal = 0
            for k, right in LABELS.items():
                if parity in right:
                    b = right.index(parity)
                    marginal += blocks[i, k][b::len(right), b::len(right)]
            target = plus if parity == 1 else np.eye(len(left)) - plus
            constraints.append(marginal == target)
    parts = cp.hstack([two, singles[1], singles[2], neither])
    fixed = None
    if kind == "C":
        # Evaluate an explicit fixed x=1,y=0 strategy on the same raw
        # moments. This assignment imposes no constraints on the SDP solve.
        w.value = 0.5
        for pair in probs.values():
            pair.value = np.array([0.5, 0.0])
        for X in blocks.values():
            X.value = np.zeros(X.shape)
        c = d/(d+2)
        blocks["+", "+"].value = blocks["-", "-"].value = np.ones((1, 1))
        blocks["h", "-"].value = np.diag([0, 0.75*(1-c*c)])
        even = np.array([0.5, 0, 0, 0.5])
        odd = math.sqrt(0.75)*np.array([0, 1, c, 0])
        blocks["h", "h"].value = np.outer(even, even) + np.outer(odd, odd)
        assert max(float(np.max(con.violation())) for con in constraints) < 1e-12
        fixed = parts.value.copy()
    flags = cp.Parameter(4, nonneg=True)
    return cp.Problem(cp.Maximize(flags @ parts), constraints), flags, parts, fixed


def prediction(d, alpha, beta):
    """Closed-form A and C scores, used only for comparison with the SDPs."""
    eps = 1/(d*(d+2))
    weight = alpha + beta/2
    eta = 2*beta*eps/weight if weight else 0
    r = (eta - 2 + math.sqrt((2-eta)**2 + 12))/2
    H = 1 - (r-1)**2/(r*r+3)
    p = (r*r+2)/(r*r+3)
    R = (eta + math.sqrt(eta**2 + 4))/2
    s = R*R/(1+R*R)
    base = 1 + 2*alpha + 1.5*beta
    A = base + weight*(2*math.sqrt(s*(1-s))-1) + 2*beta*eps*s
    C = base + weight*(H-1) + 2*beta*eps*p
    return A, C


def main():
    cases = [("ideal", 1., 0.), ("one-hidden", 0., .5),
             ("v=0.5", .25, .25), ("mixed", .4, .15)]
    print(" d case         alpha   beta       d^2 F_A       d^2 F_B       d^2 F_C"
          "   d^2 F_fixed   d^2(C-B)  formula err  max violation")
    for d in (3, 4, 8):
        models = [problem(d, k) for k in ("A", "B", "C")]
        eps = 1/(d*(d+2))
        for name, a, b in cases:
            values = []
            worst = 0.
            distribution = np.array([a, b, b, 1-a-2*b])
            fixed = distribution @ models[2][3]
            assert abs(fixed - (1+2*a+1.5*b+1.5*b*eps)) < 1e-12
            for model, flags, parts, _ in models:
                flags.value = distribution
                value = model.solve(solver="CLARABEL", tol_gap_abs=1e-10,
                                    tol_gap_rel=1e-10, tol_feas=1e-10,
                                    max_iter=500, warm_start=False)
                assert model.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
                worst = max(worst, *(float(np.max(c.violation()))
                                     for c in model.constraints))
                assert abs(parts.value[3]-1) < 1e-7
                values.append(value)
            A, B, C = values
            pred_A, pred_C = prediction(d, a, b)
            err = max(abs(A-pred_A), abs(C-pred_C))
            print(f"{d:2d} {name:11s} {a:6.2f} {b:6.2f} {A:13.9f} {B:13.9f}"
                  f" {C:13.9f} {fixed:13.9f} {C-B:10.3g} {err:12.2g} {worst:14.2g}")
            assert worst < 1e-7 and err < 1e-7
            if b == 0:
                assert max(abs(value-fixed) for value in values) < 1e-7
            else:
                assert min(B-A, C-B, fixed-B) > 1e-7
                # The inequalities are in the same d^2 scaling as the SDPs.
                tol = 1e-7
                assert B-A <= 3*b*eps**2 + tol
                assert fixed-B >= b*eps*(1-6*eps)/2 - tol
                assert C-B <= b*eps*(1+eps)/2 + tol
                assert -tol <= C-fixed <= b*eps**2/2 + tol


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    main()
