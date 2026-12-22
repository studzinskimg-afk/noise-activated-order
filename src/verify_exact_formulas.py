"""Numerical comparison of the reduced B objective with the 15 saved primals
and independent SymPy checks of the series under the optimiser scalings
derived in the supplement. For full dual checks see check_optimization.py.
"""
from __future__ import annotations
import csv
import os
import math
import numpy as np
import sympy as sp
import mpmath as mp
from dense_analytical_and_metrics import solve_B_exact, solve_C_exact

mp.mp.dps = 50

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def eval_FB_xy(v: float, x: float, y: float) -> float:
    p = 0.75 * (3.0 * x + y)
    q = 0.75 * (x + 3.0 * y)
    t1 = ((1.0 + v) ** 2) * q * (1.0 - p)
    t2 = ((1.0 - v) ** 2) * p * (1.0 - q)
    t3 = 6.0 * (1.0 - v * v) * math.sqrt(max(0.0, x * (1.0 - 3.0 * x) * y * (1.0 - 3.0 * y)))
    t4 = -(27.0 / 8.0) * (1.0 - v * v) * ((y - x) ** 2)
    rad = max(0.0, t1 + t2 + t3 + t4)
    return 0.25 + 0.375 * v * (x + y) + 0.25 * v * math.sqrt(rad)


def verify_FB_formula_against_unreduced():
    print("=== 1. VERIFYING EXACT CLOSED-FORM F_B(v; x, y) AGAINST UNREDUCED 64x64 SDP ===")
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: float(val) for k, val in r.items() if not k.startswith("status_")})

    max_err = 0.0
    for r in rows_15:
        v = r["v"]
        score, _, _, xB, yB = solve_B_exact(v)
        best_val = eval_FB_xy(v, xB, yB)
        assert abs(score - best_val) < 1e-14
        err = abs(best_val - r["F_B_primal"])
        max_err = max(max_err, err)
        # Check if yB hits 1/3
        dist_bdy = 1.0 / 3.0 - yB
        print(
            f"  v={v:6.4f} | F_B(2var)={best_val:.12f}  unred={r['F_B_primal']:.12f}  "
            f"err={err:.2e} | xB={xB:.6f}  1/3 - yB = {dist_bdy:.3e}"
        )
    print(f"Max error of exact closed-form F_B(v;x,y) vs unreduced 64x64 SDP: {max_err:.2e}")
    assert max_err < 1e-9


def derive_exact_asymptotics_all_four():
    print("\n=== 2. EXACT SMALL-v (v -> 0^+) ASYMPTOTIC PROOF FOR CLASS B ===")
    v, s, d = sp.symbols("v s d", real=True)
    # Parameterize x = s - d, y = s + d!
    # At v -> 0^+, s = s0 + s2 v^2 + ..., d = d1 v + d3 v^3 + ...,
    # where s0 = (5 + sqrt(5))/30 is the Class A optimum!
    # Compute F_B(v; s - d, s + d) expanded in d up to O(d^2) and v!
    s0 = (5 + sp.sqrt(5)) / 30
    x_ = s - d
    y_ = s + d
    p_ = sp.Rational(3, 4) * (3 * x_ + y_)  # = 3s - 3d/2
    q_ = sp.Rational(3, 4) * (x_ + 3 * y_)  # = 3s + 3d/2
    rad = (
        (1 + v) ** 2 * q_ * (1 - p_)
        + (1 - v) ** 2 * p_ * (1 - q_)
        + 6 * (1 - v ** 2) * sp.sqrt(x_ * (1 - 3 * x_) * y_ * (1 - 3 * y_))
        - sp.Rational(27, 2) * (1 - v ** 2) * d ** 2
    )
    # Wait: (y - x)^2 = (2d)^2 = 4 d^2, so (27/8)*(y-x)^2 = (27/2) d^2! Exact!
    FB_sd = sp.Rational(1, 4) + sp.Rational(3, 4) * v * s + v / 4 * sp.sqrt(rad)

    # Expand FB_sd(v; s0 + a2*v^2, b1*v) to O(v^4)!
    a2, b1 = sp.symbols("a2 b1", real=True)
    # Substitute d = b1 * v and s = s0 + a2 * v^2
    FB_sub = FB_sd.subs({s: s0 + a2 * v ** 2, d: b1 * v})
    ser_B = sp.series(FB_sub, v, 0, 4).removeO()
    # Simplify radicals cleanly: set u = sqrt(5) via algebraic substitution or powdenest
    def simp_rad(expr):
        return sp.simplify(sp.radsimp(sp.powdenest(sp.simplify(expr), force=True)))

    c1 = simp_rad(ser_B.coeff(v, 1))
    c2 = simp_rad(ser_B.coeff(v, 2))
    c3 = simp_rad(ser_B.coeff(v, 3))
    print("  F_B coeff of v^1:", c1, " (should be (1+sqrt(5))/8)")
    print("  F_B coeff of v^2:", c2)
    print("  F_B coeff of v^3:", c3)
    # Maximize c3 over (a2, b1)!
    dc3_db1 = simp_rad(sp.diff(c3, b1))
    dc3_da2 = simp_rad(sp.diff(c3, a2))
    print("  d(c3)/d(a2) =", dc3_da2)
    print("  d(c3)/d(b1) =", dc3_db1)
    sol_b1 = simp_rad(sp.solve(dc3_db1, b1)[0])
    c3_opt = simp_rad(c3.subs({b1: sol_b1, a2: 0}))
    assert simp_rad(c3_opt - sp.sqrt(5)/64) == 0
    print(f"  Optimal b1 = {sol_b1} = {float(c3_opt.evalf()*0 + sol_b1.evalf()):.10f}")
    print(f"  EXACT leading coeff of (F_B - F_A)/v^3 = {c3_opt} = {float(c3_opt.evalf()):.12f}")
    print(f"  Check ratio (F_C - F_A)/(F_B - F_A) as v -> 0^+ = {simp_rad((sp.sqrt(5)/4) / c3_opt)}")
    print(f"  EXACT leading coeff of (F_C - F_B)/v^3 = {simp_rad(sp.sqrt(5)/4 - c3_opt)}")

    # Check v^5 term of F_B too!
    b3 = sp.Symbol("b3", real=True)
    FB_sub5 = FB_sd.subs({s: s0 + a2 * v ** 2, d: sol_b1 * v + b3 * v ** 3})
    ser_B5 = sp.series(FB_sub5, v, 0, 6).removeO()
    c5 = simp_rad(ser_B5.coeff(v, 5))
    sol_a2 = simp_rad(sp.solve(sp.diff(c5, a2), a2)[0])
    c5_opt = simp_rad(c5.subs({a2: sol_a2, b3: 0}))
    assert simp_rad(c5_opt - 71*sp.sqrt(5)/4096) == 0
    print(f"  Optimal a2 = {sol_a2} = {float(sol_a2.evalf()):.10f}")
    print(f"  EXACT v^5 coeff of F_B(v) = {c5_opt} = {float(c5_opt.evalf()):.12f}")

    print("\n=== 3. EXACT NEAR-NOISELESS (v -> 1^-) ASYMPTOTIC PROOF FOR B, C, D ===")
    eps = sp.Symbol("eps", positive=True)
    # --- Class C near v = 1 ---
    p_s = sp.Symbol("p", positive=True)
    FC_bdy = sp.Rational(1, 4) + (1 - eps) / 8 * (
        (4 * p_s + 2) / 3
        + 2 * (2 - eps) / sp.sqrt(3) * sp.sqrt((2 + p_s) * (1 - p_s))
        + 2 * eps / sp.sqrt(3) * sp.sqrt(p_s * (1 - p_s))
    )
    k1, k2 = sp.symbols("k1 k2", real=True)
    dFC = sp.series(sp.diff(FC_bdy, p_s).subs(p_s, sp.Rational(1, 4) + k1 * eps + k2 * eps ** 2), eps, 0, 3).removeO()
    sol_k = sp.solve([dFC.coeff(eps, 1), dFC.coeff(eps, 2)], [k1, k2], dict=True)[0]
    pC_ser = sp.Rational(1, 4) + sol_k[k1] * eps + sol_k[k2] * eps ** 2
    FC_near1 = sp.series(FC_bdy.subs(p_s, pC_ser), eps, 0, 4)
    print(f"  Class C: p_C(1 - eps) = {pC_ser}")
    print(f"  Class C: F_C(1 - eps) = {FC_near1}")

    # --- Class B near v = 1 ---
    r1 = sp.Symbol("r1", positive=True)
    print("\n  Checking Class B scaling near v = 1 (eps = 1 - v) numerically:")
    for eps_val in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4]:
        vv = 1.0 - eps_val
        FBv, _, _, xB, yB = solve_B_exact(vv)
        FCv = solve_C_exact(vv)[0]
        print(
            f"    eps={eps_val:7.1e}: x/eps={xB/eps_val:.6f}, (1/3-y)/eps^3={(1/3-yB)/eps_val**3:.6f}, "
            f"(3/4 - F_B)/eps={(0.75-FBv)/eps_val:.8f}, (F_C - F_B)/eps={(FCv-FBv)/eps_val:.8f}"
        )

    # Exact Class B expansion near v = 1:
    # Since 1 - 3y = O(eps^3) and x = O(eps), sqrt(x(1-3x) y(1-3y)) = O(eps^2), so
    # (1-v^2) sqrt(...) = O(eps^3)!
    # Let x = r1 * eps, y = 1/3 - u3 * eps^3!
    u3 = sp.Symbol("u3", positive=True)
    x_B = r1 * eps
    y_B = sp.Rational(1, 3) - u3 * eps ** 3
    p_B = sp.Rational(3, 4) * (3 * x_B + y_B)
    q_B = sp.Rational(3, 4) * (x_B + 3 * y_B)
    v_B = 1 - eps
    rad_B = (
        (1 + v_B) ** 2 * q_B * (1 - p_B)
        + (1 - v_B) ** 2 * p_B * (1 - q_B)
        + 6 * (1 - v_B ** 2) * sp.sqrt(x_B * (1 - 3 * x_B) * y_B * (1 - 3 * y_B))
        - sp.Rational(27, 8) * (1 - v_B ** 2) * (y_B - x_B) ** 2
    )
    FB_near1_expr = sp.Rational(1, 4) + sp.Rational(3, 8) * v_B * (x_B + y_B) + v_B / 4 * sp.sqrt(rad_B)
    ser_FB1 = sp.series(FB_near1_expr, eps, 0, 3).removeO()
    print("\n  Class B near v=1: F_B(1 - eps) =", ser_FB1)
    # Optimize coeff of eps^2 over r1!
    c2_B = sp.simplify(ser_FB1.coeff(eps, 2))
    sol_r1 = sp.solve(sp.diff(c2_B, r1), r1)[0]
    FB_near1_opt = sp.simplify(ser_FB1.subs(r1, sol_r1))
    print(f"  Optimal r1 (x_B / eps) = {sol_r1} = {float(sol_r1):.8f}")
    print(f"  EXACT F_B(1 - eps)     = {FB_near1_opt} + O(eps^3)")
    FC_1_rem = FC_near1.removeO()
    assert sp.expand(FB_near1_opt - (sp.Rational(3,4)*(1-eps) + eps**2/3)) == 0
    assert sp.simplify(FC_1_rem.coeff(eps,1) - FB_near1_opt.coeff(eps,1)) == sp.Rational(1,8)
    print(f"  EXACT F_C(1 - eps) - F_B(1 - eps) = {sp.simplify(FC_1_rem.coeff(eps,1) - FB_near1_opt.coeff(eps,1))}*eps + {sp.simplify(FC_1_rem.coeff(eps,2) - FB_near1_opt.coeff(eps,2))}*eps^2 + O(eps^3)")

    # --- Class D near v = 1 ---
    # 1 - 3p = delta^2 * eps^2
    delta = sp.Symbol("delta", positive=True)
    FD_bdy = sp.Rational(1, 4) + (1 - eps) / 8 * (
        4 * p_s
        + 2 * (2 - eps) * sp.sqrt(3 * p_s * (1 - p_s))
        + 2 * eps * sp.sqrt(p_s * (1 - 3 * p_s))
    )
    FD_sub = FD_bdy.subs(p_s, (1 - delta ** 2 * eps ** 2) / 3)
    ser_FD1 = sp.series(FD_sub, eps, 0, 3).removeO()
    c2_D = sp.simplify(ser_FD1.coeff(eps, 2))
    sol_delta = sp.solve(sp.diff(c2_D, delta), delta)[0]
    FD_near1_opt = sp.simplify(ser_FD1.subs(delta, sol_delta))
    print(f"\n  Class D: optimal sqrt(1 - 3 p_D)/eps = {sp.simplify(sol_delta)} = {float(sol_delta):.8f}")
    print(f"  Class D: (1 - 3 p_D)/eps^2           = {sp.simplify(sol_delta**2)} = {float(sol_delta**2):.8f}")
    print(f"  EXACT F_D(1 - eps)                   = {sp.expand(FD_near1_opt)} + O(eps^3)")
    print(f"    v=1 value: (5 + 2 sqrt(6))/12      = {float((5 + 2*sp.sqrt(6))/12):.12f}")
    print(f"    eps^1 coeff:                       = {sp.simplify(FD_near1_opt.coeff(eps, 1))} = {float(FD_near1_opt.coeff(eps, 1)):.10f}")
    print(f"    eps^2 coeff:                       = {sp.simplify(FD_near1_opt.coeff(eps, 2))} = {float(FD_near1_opt.coeff(eps, 2)):.10f}")

    # Check exact algebraic KKT polynomials for Class C (v > v_*) and Class D (v > v_{**})!
    print("\n=== 4. EXACT ALGEBRAIC EQUATIONS FOR BOUNDARY REGIMES OF C AND D ===")
    # Class C on q = (2+p)/3:
    # d/dp [ (4p+2)/3 + 2(1+v)/sqrt(3) sqrt((2+p)(1-p)) + 2(1-v)/sqrt(3) sqrt(p(1-p)) ] = 0
    # Multiply by sqrt(3):
    #   4/sqrt(3) + (1+v) (-1 - 2p) / sqrt((2+p)(1-p)) + (1-v) (1 - 2p) / sqrt(p(1-p)) = 0
    print("  Class C (v in [v_*, 1]): p_C(v) is the unique root in [1/4, p_C(v_*)] of:")
    print("    4/sqrt(3) - (1+v)(2p+1)/sqrt((2+p)(1-p)) + (1-v)(1-2p)/sqrt(p(1-p)) = 0")
    print("  Class D (v in [v_{**}, 1)): p_D(v) is the unique root in [p_D(v_{**}), 1/3) of:")
    print("    4 + (1+v) sqrt(3)(1-2p)/sqrt(p(1-p)) + (1-v)(1-6p)/sqrt(p(1-3p)) = 0")


if __name__ == "__main__":
    if not __debug__: raise RuntimeError("Run with assertions enabled.")
    verify_FB_formula_against_unreduced()
    derive_exact_asymptotics_all_four()
