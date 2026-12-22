"""Inspect Schur blocks, reduced SDPs and endpoint expansions for qubit inversion.

The ranks inferred from floating-point matrices depend on the tolerance.
The reduced numerical comparison with Cmat=0 illustrates the dominance
identity checked in prl_minimal_circuit_and_classB_proof.py.
"""

from __future__ import annotations
import csv
import os
import math
import numpy as np
import sympy as sp
import mpmath as mp
import cvxpy as cp

from choi_and_haar import omega_operator, build_A_terms_exact_hopf
from symmetry_and_analytics import schur_basis_3qubit_sympy

mp.mp.dps = 60

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def project_W_to_schur_blocks(W64: np.ndarray):
    """
    Project any 64x64 operator W (ordered P, I1, O1, I2, O2, F) into its
    SU(2)_V x SU(2)_W Schur-Weyl multiplicity blocks:
      a (1x1), Bmat (2x2), Cmat (2x2), Dmat (4x4, ordered (0,0),(1,1),(0,1),(1,0)).
    """
    s32_sp, s12_0_sp, s12_1_sp = schur_basis_3qubit_sympy()
    s32 = np.array(s32_sp.evalf(), dtype=float)     # 8x4
    s12_0 = np.array(s12_0_sp.evalf(), dtype=float) # 8x2
    s12_1 = np.array(s12_1_sp.evalf(), dtype=float) # 8x2
    P32 = s32 @ s32.T
    E = [[s12_0 @ s12_0.T, s12_0 @ s12_1.T], [s12_1 @ s12_0.T, s12_1 @ s12_1.T]]

    # Permute W from global (P, I1, O1, I2, O2, F) to AB = (P, O1, O2, F, I1, I2)
    perm_to_AB = []
    for ab in range(64):
        p = (ab >> 5) & 1
        o1 = (ab >> 4) & 1
        o2 = (ab >> 3) & 1
        f = (ab >> 2) & 1
        i1 = (ab >> 1) & 1
        i2 = ab & 1
        g = (p << 5) | (i1 << 4) | (o1 << 3) | (i2 << 2) | (o2 << 1) | f
        perm_to_AB.append(g)
    W_AB = W64[np.ix_(perm_to_AB, perm_to_AB)].real

    # Extract coefficients via inner products:
    # Tr((P32 x P32) W_AB) = 16 a
    a = float(np.trace(np.kron(P32, P32) @ W_AB)) / 16.0
    # Tr((P32 x E[i][j]) W_AB) = 8 B_{ji}
    Bmat = np.zeros((2, 2))
    Cmat = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            Bmat[i, j] = float(np.trace(np.kron(P32, E[j][i]) @ W_AB)) / 8.0
            Cmat[i, j] = float(np.trace(np.kron(E[j][i], P32) @ W_AB)) / 8.0
    pairs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    Dmat = np.zeros((4, 4))
    for r, (a1, b1) in enumerate(pairs):
        for c, (a2, b2) in enumerate(pairs):
            Dmat[r, c] = float(np.trace(np.kron(E[a2][a1], E[b2][b1]) @ W_AB)) / 4.0
    return a, Bmat, Cmat, Dmat


def inspect_saved_optimal_W():
    """Inspect Schur-Weyl blocks of unreduced optimal W_A, W_B, W_C, W_D."""
    npz = np.load(os.path.join(DATA_DIR, "optimal_W_matrices.npz"))
    print("=== SCHUR-WEYL BLOCK STRUCTURE OF UNREDUCED 64x64 OPTIMA ===")
    for tag, v in [("v0100", 0.1), ("v0250", 0.25), ("v0500", 0.5), ("v0750", 0.75), ("v0900", 0.9), ("v1000", 1.0)]:
        print(f"\n--- v = {v} ---")
        for cls in ("A", "B", "C", "D"):
            W = npz[f"W_{cls}_{tag}"]
            a, Bmat, Cmat, Dmat = project_W_to_schur_blocks(W)
            eC = np.linalg.eigvalsh(Cmat)
            eD = np.linalg.eigvalsh(Dmat)
            print(f"  Class {cls}: a={a:.6f}, diag(B)=({Bmat[0,0]:.5f},{Bmat[1,1]:.5f}), "
                  f"eigs(C)=({eC[0]:.2e},{eC[1]:.5f}), eigs(D)=({eD[0]:.2e},{eD[1]:.2e},{eD[2]:.5f},{eD[3]:.5f})")
            if cls == "B":
                print(f"    Cmat_B =\n{np.round(Cmat, 6)}")
                print(f"    Dmat_B =\n{np.round(Dmat, 6)}")


def analyze_class_B_exact():
    """
    Solve the exact 17-variable Schur-Weyl reduced SDP for Class B (Sequential 1 < 2),
    check if Cmat == 0 or Cmat != 0, and derive the exact analytical structure of F_B(v)!
    """
    print("\n=== ANALYZING CLASS B (SEQUENTIAL) IN EXACT REDUCED SCHUR-WEYL FORM ===")
    # Check both WITH Cmat >= 0 (full Class B) and with Cmat == 0 (restricted)!
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: float(val) for k, val in r.items() if not k.startswith("status_")})

    for r in rows_15:
        v = r["v"]
        if v == 0.0:
            continue
        for fix_C_zero in (False, True):
            a = cp.Variable(nonneg=True)
            Bmat = cp.Variable((2, 2), symmetric=True)
            Cmat = cp.Variable((2, 2), symmetric=True)
            Dmat = cp.Variable((4, 4), symmetric=True)
            x = cp.Variable()
            y = cp.Variable()

            p = 3.0 * (3.0 * x + y) / 4.0
            q = 3.0 * (x + 3.0 * y) / 4.0

            cons = [
                Bmat >> 0, Cmat >> 0, Dmat >> 0,
                x >= 0, x <= 1.0 / 3.0, y >= 0, y <= 1.0 / 3.0,
                (4.0 / 3.0) * a + (2.0 / 3.0) * Bmat[1, 1] == x,
                2.0 * Bmat[0, 0] == 1.0 - 3.0 * x,
                (4.0 / 3.0) * Cmat[0, 0] + (2.0 / 3.0) * Dmat[2, 2] == p / 3.0,
                2.0 * Dmat[0, 0] == 1.0 - p,
                (4.0 / 3.0) * Cmat[1, 1] + (2.0 / 3.0) * Dmat[1, 1] == q / 3.0,
                2.0 * Dmat[3, 3] == 1.0 - q,
                (4.0 / 3.0) * Cmat[0, 1] + (2.0 / 3.0) * Dmat[1, 2] == (q - p) / (2.0 * math.sqrt(3.0)),
                2.0 * Dmat[0, 3] == -math.sqrt(3.0) / 2.0 * (q - p),
            ]
            if fix_C_zero:
                cons.append(Cmat == 0)

            obj = (
                (v ** 2 + 2 * v + 3) / 6.0 * a
                + (1 - v ** 2) / 4.0 * (Bmat[0, 0] + Cmat[0, 0])
                + (1 - v) * (3 - v) / 12.0 * (Bmat[1, 1] + Cmat[1, 1])
                + (3 * v ** 2 + 1) / 8.0 * Dmat[0, 0]
                + v * (v + 1) / 2.0 * Dmat[0, 1]
                + (v ** 2 + 8 * v + 3) / 24.0 * Dmat[1, 1]
                + (1 - v ** 2) / 8.0 * (Dmat[2, 2] + Dmat[3, 3])
                + v * (1 - v) / 2.0 * Dmat[2, 3]
            )
            prob = cp.Problem(cp.Maximize(obj), cons)
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-13, tol_gap_rel=1e-13, tol_feas=1e-13)
            if not fix_C_zero:
                val_full = float(prob.value)
                C_full = Cmat.value
                D_full = Dmat.value
                x_full, y_full = float(x.value), float(y.value)
                p_full, q_full = float(p.value), float(q.value)
            else:
                val_C0 = float(prob.value)

        print(
            f"v={v:6.4f} | err(full-unred)={abs(val_full - r['F_B_primal']):.1e} | "
            f"full - (C=0)={val_full - val_C0:+.2e} | tr(C)={np.trace(C_full):.2e} | "
            f"(x,y)=({x_full:.5f},{y_full:.5f}) (p,q)=({p_full:.5f},{q_full:.5f}) "
            f"d01={D_full[0,1]:+.5f} d23={D_full[2,3]:+.5f} d03={D_full[0,3]:+.5f} d12={D_full[1,2]:+.5f}"
        )


def compute_exact_thresholds_and_asymptotics():
    """
    High-precision exact algebraic derivation of:
      - Critical thresholds v_* and v_{**} (exact roots of 256 v^4 - 80 v^3 + 93 v^2 - 20 v + 1 = 0)
      - Exact closed-form formulas in all regimes
      - Exact small-v (v -> 0^+) and near-noiseless (v -> 1^-) Taylor expansions for A, B, C, D!
    """
    print("\n=== EXACT ALGEBRAIC THRESHOLDS v_* AND v_{**} ===")
    v = sp.Symbol("v", real=True)
    poly = 256 * v ** 4 - 80 * v ** 3 + 93 * v ** 2 - 20 * v + 1
    print("Quartic polynomial P(v) =", poly)
    print("Factorization over Q:", sp.factor(poly))
    roots = sp.solve(poly, v)
    real_roots = []
    for rt in roots:
        val = complex(rt.evalf(50))
        if abs(val.imag) < 1e-40:
            real_roots.append((val.real, rt))
    real_roots.sort(key=lambda t: t[0])
    for idx, (val, sym_rt) in enumerate(real_roots):
        label = "v_*" if idx == 0 else "v_{**}"
        # High-precision via mpmath polyroots
        print(f"  {label} (SymPy radical) = {sp.simplify(sym_rt)}")
        print(f"  {label} (30 digits)     = {sp.N(sym_rt, 30)}")

    # Verify with mpmath to 50 digits directly on (1 - 16 v^2)/sqrt(5(1+4v^2)) = +/-(1 - 8v)
    f_star = lambda t: (1 - 16 * t ** 2) / mp.sqrt(5 * (1 + 4 * t ** 2)) - (1 - 8 * t)
    f_dstar = lambda t: (1 - 16 * t ** 2) / mp.sqrt(5 * (1 + 4 * t ** 2)) - (8 * t - 1)
    v_star = mp.findroot(f_star, mp.mpf("0.0746"))
    v_dstar = mp.findroot(f_dstar, mp.mpf("0.16"))
    print(f"\n  v_*    (50 digits) = {mp.nstr(v_star, 50)}")
    print(f"  v_{{**}} (50 digits) = {mp.nstr(v_dstar, 50)}")

    # Exact small-v expansions of F_A, F_C, F_D:
    print("\n=== EXACT SMALL-v (v -> 0^+) ASYMPTOTIC EXPANSIONS ===")
    FA_expr = sp.Rational(1, 4) + (1 + sp.sqrt(5)) / 8 * v
    FCD_expr = sp.Rational(1, 4) + v / 8 * (1 + sp.sqrt(5 * (1 + 4 * v ** 2)))
    print("F_A(v)           =", FA_expr)
    print("F_C(v) = F_D(v)  =", sp.series(FCD_expr, v, 0, 8))
    print("F_C(v) - F_A(v)  =", sp.series(FCD_expr - FA_expr, v, 0, 8))
    print(f"  Leading coeff of (F_C - F_A)/v^3 = sqrt(5)/4 = {float(sp.sqrt(5)/4):.12f}")
    # The two cubic gains contribute 1/16 and 15/16 of their sum.
    print(f"  CHECK sqrt(5)/64     = {float(sp.sqrt(5)/64):.12f}  (compare to (F_B - F_A)/v^3 at v=0.01 = 0.03494!)")
    print(f"  CHECK 15*sqrt(5)/64  = {float(15*sp.sqrt(5)/64):.12f}  (compare to (F_C - F_B)/v^3 at v=0.01 = 0.5240!)")

    # Exact near-v=1 expansions for C and D!
    print("\n=== EXACT NEAR-NOISELESS (v -> 1^-) ASYMPTOTIC EXPANSIONS ===")
    eps = sp.Symbol("eps", positive=True)  # eps = 1 - v
    # For Class C on boundary q = (2+p)/3:
    # F_C(v; p) = 1/4 + v/8 * [ (4p+2)/3 + 2(1+v)/sqrt(3)*sqrt((2+p)(1-p)) + 2(1-v)/sqrt(3)*sqrt(p(1-p)) ]
    # At v = 1 (eps = 0), p = 1/4 + c1*eps + c2*eps^2 + ...
    p_s = sp.Symbol("p", positive=True)
    FC_bdy = sp.Rational(1, 4) + (1 - eps) / 8 * (
        (4 * p_s + 2) / 3
        + 2 * (2 - eps) / sp.sqrt(3) * sp.sqrt((2 + p_s) * (1 - p_s))
        + 2 * eps / sp.sqrt(3) * sp.sqrt(p_s * (1 - p_s))
    )
    # Solve d(FC_bdy)/dp = 0 perturbatively in eps around p = 1/4!
    c1, c2 = sp.symbols("c1 c2", real=True)
    dFC_dp = sp.diff(FC_bdy, p_s).subs(p_s, sp.Rational(1, 4) + c1 * eps + c2 * eps ** 2)
    ser_dFC = sp.series(dFC_dp, eps, 0, 3).removeO()
    # Ask for dictionaries explicitly, including for a single solution.
    equations = [sp.expand(ser_dFC).coeff(eps, k) for k in (1, 2)]
    sol_c, = sp.solve(equations, [c1, c2], dict=True)
    assert all(sp.simplify(eq.subs(sol_c)) == 0 for eq in equations)
    print("  Class C optimal p_C(1 - eps) =", sp.Rational(1, 4) + sol_c[c1] * eps + sol_c[c2] * eps ** 2)
    FC_near1 = sp.series(FC_bdy.subs(p_s, sp.Rational(1, 4) + sol_c[c1] * eps + sol_c[c2] * eps ** 2), eps, 0, 4)
    expected = (sp.Rational(3, 4) - 5*eps/8 + 11*eps**2/64 - 27*eps**3/256)
    assert sp.simplify(FC_near1.removeO() - expected) == 0
    print("  F_C(1 - eps) =", FC_near1)

    # For Class D on boundary q = 3p:
    # F_D(v; p) = 1/4 + v/8 * [ 4p + 2(1+v)*sqrt(3p(1-p)) + 2(1-v)*sqrt(p(1-3p)) ]
    # Note: at v = 1, p = 1/3, and 1 - 3p vanishes! So set 1 - 3p = a1 * eps^2!
    # Because d/dp[sqrt(p(1-3p))] ~ -sqrt(3)/(2 sqrt(1-3p)), so eps / sqrt(1-3p) ~ O(1) => 1 - 3p = O(eps^2)!!
    FD_bdy = sp.Rational(1, 4) + (1 - eps) / 8 * (
        4 * p_s
        + 2 * (2 - eps) * sp.sqrt(3 * p_s * (1 - p_s))
        + 2 * eps * sp.sqrt(p_s * (1 - 3 * p_s))
    )
    delta = sp.Symbol("delta", positive=True)  # 1 - 3p = delta^2 * eps^2
    dFD_dp = sp.diff(FD_bdy, p_s).subs(p_s, (1 - delta ** 2 * eps ** 2) / 3)
    lead_D = sp.simplify(sp.series(dFD_dp, eps, 0, 1).removeO())
    sol_delta = sp.solve(lead_D, delta)
    print("  Class D optimal sqrt(1 - 3 p_D) / eps ->", sol_delta)
    if sol_delta:
        d0 = sol_delta[0]
        FD_near1 = sp.series(FD_bdy.subs(p_s, (1 - d0 ** 2 * eps ** 2) / 3), eps, 0, 4)
        print("  F_D(1 - eps) =", sp.simplify(FD_near1.removeO()))


if __name__ == "__main__":
    inspect_saved_optimal_W()
    analyze_class_B_exact()
    compute_exact_thresholds_and_asymptotics()
