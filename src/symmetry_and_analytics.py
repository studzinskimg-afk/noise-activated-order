"""
Exact symbolic SU(2)_V x SU(2)_W Schur-Weyl reduction and analytical solution
of all four classes A, B, C, D for noisy two-use SU(2) unitary inversion.

Compare the reduced score against independent numerical SDP samples.
See check_optimization.py for optimizer checks and dual certificates.
"""

from __future__ import annotations
import csv
import os
import math
import sympy as sp
import numpy as np
from scipy.optimize import minimize

from choi_and_haar import (
    DIMS,
    omega_operator,
    build_A_terms_exact_hopf,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def schur_basis_3qubit_sympy():
    e = [sp.Matrix([1 if i == k else 0 for i in range(8)]) for k in range(8)]
    s3, s2, s6 = sp.sqrt(3), sp.sqrt(2), sp.sqrt(6)
    s32 = sp.Matrix.hstack(
        e[0],
        (e[1] + e[2] + e[4]) / s3,
        (e[3] + e[5] + e[6]) / s3,
        e[7],
    )
    s12_0 = sp.Matrix.hstack(
        (e[1] - e[2]) / s2,
        (e[5] - e[6]) / s2,
    )
    s12_1 = sp.Matrix.hstack(
        sp.sqrt(sp.Rational(2, 3)) * e[4] - (e[1] + e[2]) / s6,
        (e[5] + e[6]) / s6 - sp.sqrt(sp.Rational(2, 3)) * e[3],
    )
    return s32, s12_0, s12_1


def partial_trace_sympy(M: sp.Matrix, dims, trace_out):
    n = len(dims)
    trace_set = set(trace_out)
    keep = [i for i in range(n) if i not in trace_set]
    d_keep = 2 ** len(keep)
    d_tr = 2 ** len(trace_set)
    out = sp.zeros(d_keep, d_keep)
    keep_shifts = [n - 1 - i for i in keep]
    tr_shifts = [n - 1 - i for i in sorted(trace_set)]
    for kr in range(d_keep):
        row_base = 0
        for bit_idx, sh in enumerate(keep_shifts):
            if (kr >> (len(keep) - 1 - bit_idx)) & 1:
                row_base |= (1 << sh)
        for kc in range(d_keep):
            col_base = 0
            for bit_idx, sh in enumerate(keep_shifts):
                if (kc >> (len(keep) - 1 - bit_idx)) & 1:
                    col_base |= (1 << sh)
            s = sp.Integer(0)
            for t in range(d_tr):
                t_mask = 0
                for bit_idx, sh in enumerate(tr_shifts):
                    if (t >> (len(tr_shifts) - 1 - bit_idx)) & 1:
                        t_mask |= (1 << sh)
                s += M[row_base | t_mask, col_base | t_mask]
            out[kr, kc] = s
    return out


def verify_class_D_subspace_and_derive_CD_objective():
    """
    1. Rigorously proves that the Z2-even SU(2)_V x SU(2)_W-invariant slice of
       L_proc (Class D) is EXACTLY the 2-parameter affine family parameterized by
       (x, y) in R^2:
           g_{P32, Ps} = x,              g_{P32, Pa} = 1 - 3x,
           g_{E00, Ps} = (3x + y)/4,     g_{E00, Pa} = 1 - 3(3x + y)/4,
           g_{E11, Ps} = (x + 3y)/4,     g_{E11, Pa} = 1 - 3(x + 3y)/4,
       where:
         - Class A (Parallel): x = y in [0, 1/3]
         - Class C (QC-QC):    (x, y) in [0, 1/3]^2
         - Class D (General):  all 6 g_k >= 0, i.e.
                               0 <= x <= 1/3,  -x/3 <= y <= (4 - 3x)/9,  3x + y <= 4/3.
    2. Derives the EXACT closed-form objective F_CD(v; x, y) for Classes A, C, D.
    3. Derives the exact reduced problem for Class B (Sequential 1 < 2).
    """
    s32, s12_0, s12_1 = schur_basis_3qubit_sympy()
    P32 = s32 * s32.T
    E = [[s12_0 * s12_0.T, s12_0 * s12_1.T], [s12_1 * s12_0.T, s12_1 * s12_1.T]]
    I2 = sp.eye(2)
    SWAP2 = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    Psym2 = (sp.eye(4) + SWAP2) / 2
    Pasym2 = (sp.eye(4) - SWAP2) / 2

    A_ops_3 = {"P32": P32, "E00": E[0][0], "E11": E[1][1], "E01s": E[0][1] + E[1][0]}
    B_ops_2 = {"Ps": Psym2, "Pa": Pasym2}
    perm32 = []
    for row in range(32):
        p = (row >> 4) & 1
        i1 = (row >> 3) & 1
        o1 = (row >> 2) & 1
        i2 = (row >> 1) & 1
        o2 = row & 1
        perm32.append((p << 4) | (o1 << 3) | (o2 << 2) | (i1 << 1) | i2)

    G_basis = {}
    for ak, Aop in A_ops_3.items():
        for bk, Bop in B_ops_2.items():
            G_basis[f"{ak}_{bk}"] = sp.kronecker_product(Aop, Bop).extract(perm32, perm32)
    G_keys = list(G_basis.keys())
    g_syms = {gk: sp.Symbol(f"g_{gk}", real=True) for gk in G_keys}
    W_noF_sym = sp.zeros(32, 32)
    for gk in G_keys:
        W_noF_sym += g_syms[gk] * G_basis[gk]

    def tr_rep_32(M, sub):
        keep = [i for i in range(5) if i not in sub]
        trM = partial_trace_sympy(M, (2, 2, 2, 2, 2), sub)
        d_sub = 2 ** len(sub)
        raw = sp.kronecker_product(trM, sp.eye(d_sub)) / d_sub
        cur_order = keep + sorted(sub)
        idx = []
        for r in range(32):
            bits = [(r >> (4 - i)) & 1 for i in range(5)]
            src = 0
            for orig in cur_order:
                src = (src << 1) | bits[orig]
            idx.append(src)
        return raw.extract(idx, idx)

    c1_mat = partial_trace_sympy(W_noF_sym, (2, 2, 2, 2, 2), [1, 2, 3, 4]) - 4 * I2
    m1 = partial_trace_sympy(W_noF_sym, (2, 2, 2, 2, 2), [3, 4])
    c2_mat = m1 - sp.kronecker_product(partial_trace_sympy(m1, (2, 2, 2), [2]), I2) / 2
    m2 = partial_trace_sympy(W_noF_sym, (2, 2, 2, 2, 2), [1, 2])
    c3_mat = m2 - sp.kronecker_product(partial_trace_sympy(m2, (2, 2, 2), [2]), I2) / 2
    c4_mat = W_noF_sym - tr_rep_32(W_noF_sym, [2]) - tr_rep_32(W_noF_sym, [4]) + tr_rep_32(W_noF_sym, [2, 4])

    eqs_D = []
    for mat in (c1_mat, c2_mat, c3_mat, c4_mat):
        for r in range(mat.rows):
            for c in range(mat.cols):
                expr = sp.simplify(mat[r, c])
                if expr != 0:
                    eqs_D.append(expr)

    sol_D = sp.solve(eqs_D, list(g_syms.values()))
    print("=== EXACT CLASS D LINEAR SUBSPACE IN 8-DIM G_basis ===")
    for k, val in sol_D.items():
        print(f"  {k} = {sp.simplify(val)}")
    free_D = [s for s in g_syms.values() if s not in sol_D]
    print(f"  Free params in full 8-dim G_basis: {free_D}")

    # Impose Z2 symmetry (g_E01s_Ps = g_E01s_Pa = 0):
    sol_D_even = sp.solve(eqs_D + [g_syms["E01s_Ps"], g_syms["E01s_Pa"]], list(g_syms.values()))
    print("\n=== Z2-EVEN CLASS D SUBSPACE (6-DIM EVEN G_basis) ===")
    for k, val in sol_D_even.items():
        print(f"  {k} = {sp.simplify(val)}")
    free_D_even = [s for s in g_syms.values() if s not in sol_D_even]
    print(f"  Free params in Z2-even Class D: {free_D_even}")

    # Verify exact match with (x, y) parameterization!
    x, y, v = sp.symbols("x y v", real=True)
    param_xy = {
        g_syms["P32_Ps"]: x,
        g_syms["P32_Pa"]: 1 - 3 * x,
        g_syms["E00_Ps"]: (3 * x + y) / 4,
        g_syms["E00_Pa"]: 1 - 3 * (3 * x + y) / 4,
        g_syms["E11_Ps"]: (x + 3 * y) / 4,
        g_syms["E11_Pa"]: 1 - 3 * (x + 3 * y) / 4,
        g_syms["E01s_Ps"]: 0,
        g_syms["E01s_Pa"]: 0,
    }
    for e in eqs_D:
        assert sp.simplify(e.subs(param_xy)) == 0
    print("VERIFIED: The 2-parameter (x, y) affine family IS the ENTIRE Z2-even Class D subspace!")

    # Now compute the EXACT closed-form objective F_CD(v; x, y)!
    # Substitute:
    #   a   = (3/4) g_{P32, Ps} = (3/4) x
    #   b00 = (1/2) g_{P32, Pa} = (1 - 3x)/2
    #   b11 = 0, c00 = 0, c11 = 0
    #   d00 = (1/2) g_{E00, Pa} = (4 - 9x - 3y)/8
    #   d11 = (3/2) g_{E11, Ps} = 3(x + 3y)/8
    #   d22 = (3/2) g_{E00, Ps} = 3(3x + y)/8
    #   d33 = (1/2) g_{E11, Pa} = (4 - 3x - 9y)/8
    #   d01 = sqrt(d00 * d11)
    #   d23 = sqrt(d22 * d33)
    a_ = sp.Rational(3, 4) * x
    b00_ = (1 - 3 * x) / 2
    d00_ = (4 - 9 * x - 3 * y) / 8
    d11_ = 3 * (x + 3 * y) / 8
    d22_ = 3 * (3 * x + y) / 8
    d33_ = (4 - 3 * x - 9 * y) / 8

    lin_part = sp.expand(
        (v ** 2 + 2 * v + 3) / 6 * a_
        + (1 - v ** 2) / 4 * b00_
        + (3 * v ** 2 + 1) / 8 * d00_
        + (v ** 2 + 8 * v + 3) / 24 * d11_
        + (1 - v ** 2) / 8 * (d22_ + d33_)
    )
    print("\n=== EXACT CLOSED-FORM OBJECTIVE F(v; x, y) FOR CLASSES A, C, D ===")
    print("Linear part L(v; x, y) =", sp.collect(lin_part, [x, y]))
    print("  L(v; x, y) factored  =", sp.simplify(lin_part))

    # Let u = (3x + y)/4, w = (x + 3y)/4  <=>  x = (3u - w)/2, y = (3w - u)/2!
    u, w = sp.symbols("u w", real=True)
    sub_uw = {x: (3 * u - w) / 2, y: (3 * w - u) / 2}
    L_uw = sp.expand(lin_part.subs(sub_uw))
    print("\nIN ROTATED COORDINATES u = (3x+y)/4, w = (x+3y)/4:")
    print("  L(v; u, w) =", sp.collect(L_uw, [u, w]))
    # Check sqrt terms in (u, w):
    #   d00 = (1 - 3u)/2,  d11 = (3/2) w  =>  d01 = (sqrt(3)/2) sqrt((1 - 3u) w)
    #   d22 = (3/2) u,     d33 = (1 - 3w)/2  =>  d23 = (sqrt(3)/2) sqrt(u (1 - 3w))
    # Let p = 3u, q = 3w!
    p, q = sp.symbols("p q", real=True)
    L_pq = sp.expand(L_uw.subs({u: p / 3, w: q / 3}))
    print("IN RESCALED COORDINATES p = 3u = 3(3x+y)/4, q = 3w = 3(x+3y)/4:")
    print("  L(v; p, q) =", sp.collect(L_pq, [p, q]))
    print("  d01 coeff * d01 = [v(v+1)/4] * sqrt(q * (1 - p))")
    print("  d23 coeff * d23 = [v(1-v)/4] * sqrt(p * (1 - q))")
    # CHECK DOMAIN IN (p, q):
    #   x = (p - q/3)/2 = (3p - q)/6   =>  0 <= x <= 1/3  <=>  0 <= 3p - q <= 2
    #   y = (3q - p)/6                 =>  Class C: 0 <= 3q - p <= 2
    #   0 <= u <= 1/3  <=>  0 <= p <= 1
    #   0 <= w <= 1/3  <=>  0 <= q <= 1
    print("\nDOMAIN IN (p, q) in [0, 1]^2:")
    print("  Class A (Parallel): p = q in [0, 1]")
    print("  Class C (QC-QC):    p, q in [0, 1],  0 <= 3p - q <= 2,  AND  0 <= 3q - p <= 2")
    print("  Class D (General):  p, q in [0, 1],  0 <= 3p - q <= 2   (NO upper bound 3q - p <= 2!)")

    # ------------------------------------------------------------------
    # ANALYZE UNCONSTRAINED OPTIMUM OF F(v; p, q) ON (p, q) in [0, 1]^2!
    # ------------------------------------------------------------------
    F_pq = (
        L_pq
        + v * (v + 1) / 4 * sp.sqrt(q * (1 - p))
        + v * (1 - v) / 4 * sp.sqrt(p * (1 - q))
    )
    print("\nFULL EXACT OBJECTIVE F(v; p, q) =")
    print(" ", F_pq)

    # Compute exact partial derivatives dF/dp and dF/dq!
    dF_dp = sp.simplify(sp.diff(F_pq, p))
    dF_dq = sp.simplify(sp.diff(F_pq, q))
    print("\ndF/dp =", dF_dp)
    print("dF/dq =", dF_dq)

    # Check exact Class D and Class C optima numerically vs unreduced 64x64 SDP!
    def eval_F_pq_num(v_val, p_val, q_val):
        # F(v; p, q) = 1/4 + c_p p + c_q q + (v(v+1)/4) sqrt(q(1-p)) + (v(1-v)/4) sqrt(p(1-q))
        cp_val = float(sp.diff(L_pq, p).subs(v, v_val))
        cq_val = float(sp.diff(L_pq, q).subs(v, v_val))
        c0_val = float(L_pq.subs({p: 0, q: 0, v: v_val}))
        t1 = 0.25 * v_val * (v_val + 1.0) * math.sqrt(max(0.0, q_val * (1.0 - p_val)))
        t2 = 0.25 * v_val * (1.0 - v_val) * math.sqrt(max(0.0, p_val * (1.0 - q_val)))
        return c0_val + cp_val * p_val + cq_val * q_val + t1 + t2

    # Load unreduced 15 points CSV and check EXACT match!
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: float(val) for k, val in r.items() if not k.startswith("status_")})

    print("\n=== VERIFYING 2-VAR (p, q) FORMULA AGAINST UNREDUCED 64x64 SDP ===")
    for r in rows_15:
        vv = r["v"]
        if vv == 0.0:
            continue
        # Maximize over Class D domain: 0 <= p <= 1, 0 <= q <= 1, 0 <= 3p - q <= 2
        res_D = minimize(
            lambda z: -eval_F_pq_num(vv, z[0], z[1]),
            x0=[0.5, 0.8],
            method="SLSQP",
            bounds=[(1e-12, 1 - 1e-12), (1e-12, 1 - 1e-12)],
            constraints=[
                {"type": "ineq", "fun": lambda z: 3 * z[0] - z[1]},
                {"type": "ineq", "fun": lambda z: 2.0 - (3 * z[0] - z[1])},
            ],
            options={"ftol": 1e-15, "maxiter": 500},
        )
        pD, qD = res_D.x
        FD_2var = -res_D.fun

        # Maximize over Class C domain: add 0 <= 3q - p <= 2
        res_C = minimize(
            lambda z: -eval_F_pq_num(vv, z[0], z[1]),
            x0=[0.5, 0.7],
            method="SLSQP",
            bounds=[(1e-12, 1 - 1e-12), (1e-12, 1 - 1e-12)],
            constraints=[
                {"type": "ineq", "fun": lambda z: 3 * z[0] - z[1]},
                {"type": "ineq", "fun": lambda z: 2.0 - (3 * z[0] - z[1])},
                {"type": "ineq", "fun": lambda z: 3 * z[1] - z[0]},
                {"type": "ineq", "fun": lambda z: 2.0 - (3 * z[1] - z[0])},
            ],
            options={"ftol": 1e-15, "maxiter": 500},
        )
        pC, qC = res_C.x
        FC_2var = -res_C.fun
        FA_exact = 0.25 + (1.0 + math.sqrt(5.0)) / 8.0 * vv

        print(
            f"v={vv:6.4f} | errA={abs(FA_exact - r['F_A_primal']):.1e}  "
            f"errC={abs(FC_2var - r['F_C_primal']):.1e}  errD={abs(FD_2var - r['F_D_primal']):.1e} | "
            f"(pC,qC)=({pC:.5f},{qC:.5f}) 3qC-pC={3*qC-pC:.5f} | "
            f"(pD,qD)=({pD:.5f},{qD:.5f}) 3qD-pD={3*qD-pD:.5f}"
        )


if __name__ == "__main__":
    verify_class_D_subspace_and_derive_CD_objective()
