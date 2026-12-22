"""
Computes dense exact analytical curves (adaptive grid on [0, 1]) for Classes A, B, C, D,
1-use optimal F_{k=1}(v) = (1+v)/4, optimal strategy parameters (x, y, p, q),
and key exact metrics:
  - v_*  (Class C vs D separation threshold)
  - v_{**} (Class D boundary x=0 threshold)
  - v_{sign} (visibility where d23 in Class B changes sign from + to -)
  - v_{peak}^{C-B} and max (F_C - F_B)
  - Threshold for the extended general process and its exclusion loss
"""

from __future__ import annotations
import csv
import json
import math
import os
import numpy as np
import scipy.optimize as opt
from mpmath import mp

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

V_STAR = 0.07463919182295397
V_DSTAR = 0.15723322233835112


def F_A_exact(v: float) -> float:
    return 0.25 + (1.0 + math.sqrt(5.0)) / 8.0 * v


def F_CD_obj(v: float, p: float, q: float) -> float:
    return (
        0.25
        + 0.125 * v * (p + q)
        + 0.25 * v * (1.0 + v) * math.sqrt(max(0.0, q * (1.0 - p)))
        + 0.25 * v * (1.0 - v) * math.sqrt(max(0.0, p * (1.0 - q)))
    )


def solve_C_exact(v: float):
    if v == 0.0:
        p0 = (5.0 + math.sqrt(5.0)) / 10.0
        return 0.25, p0, p0
    if v <= V_STAR:
        p = 0.5 - 2.0 * v + (1.0 - 16.0 * v * v) / (2.0 * math.sqrt(5.0 * (1.0 + 4.0 * v * v)))
        q = p + 4.0 * v
        return 0.25 + (v / 8.0) * (1.0 + math.sqrt(5.0 * (1.0 + 4.0 * v * v))), p, q
    if v == 1.0:
        return 0.75, 0.25, 0.75
    f_kkt = lambda p: (
        4.0 / math.sqrt(3.0)
        - (1.0 + v) * (2.0 * p + 1.0) / math.sqrt((2.0 + p) * (1.0 - p))
        + (1.0 - v) * (1.0 - 2.0 * p) / math.sqrt(p * (1.0 - p))
    )
    p = 0.25 if f_kkt(0.25)<=0 else opt.brentq(f_kkt, 0.25, 0.56, xtol=1e-15, rtol=1e-15)
    q = (2.0 + p) / 3.0
    return F_CD_obj(v, p, q), p, q


def D_boundary(v: float):
    """Return p and sqrt(1-3p), retaining the small parameter near v=1."""
    def derivative(u):
        p=(1-u*u)/3
        return (4*u*math.sqrt(p)+(1+v)*math.sqrt(3)*(1-2*p)*u/math.sqrt(1-p)
                +(1-v)*(1-6*p))
    u=opt.brentq(derivative,0,math.sqrt(.1),xtol=1e-30,rtol=1e-15)
    return (1-u*u)/3,u


def solve_D_exact(v: float):
    if v == 0.0:
        p0 = (5.0 + math.sqrt(5.0)) / 10.0
        return 0.25, p0, p0
    if v <= V_DSTAR:
        p = 0.5 - 2.0 * v + (1.0 - 16.0 * v * v) / (2.0 * math.sqrt(5.0 * (1.0 + 4.0 * v * v)))
        q = p + 4.0 * v
        return 0.25 + (v / 8.0) * (1.0 + math.sqrt(5.0 * (1.0 + 4.0 * v * v))), p, q
    if v == 1.0:
        return (5.0 + 2.0 * math.sqrt(6.0)) / 12.0, 1.0 / 3.0, 1.0
    p,_ = D_boundary(v)
    q = 3.0 * p
    return F_CD_obj(v, p, q), p, q


def eval_FB_xy(v: float, x: float, y: float) -> float:
    p = 0.75 * (3.0 * x + y)
    q = 0.75 * (x + 3.0 * y)
    t1 = ((1.0 + v) ** 2) * q * (1.0 - p)
    t2 = ((1.0 - v) ** 2) * p * (1.0 - q)
    t3 = 6.0 * (1.0 - v * v) * math.sqrt(max(0.0, x * (1.0 - 3.0 * x) * y * (1.0 - 3.0 * y)))
    t4 = -(27.0 / 8.0) * (1.0 - v * v) * ((y - x) ** 2)
    return 0.25 + 0.375 * v * (x + y) + 0.25 * v * math.sqrt(max(0.0, t1 + t2 + t3 + t4))


def solve_B_exact(v: float):
    if v == 0.0:
        s0 = (5.0 + math.sqrt(5.0)) / 30.0
        return 0.25, 3.0 * s0, 3.0 * s0, s0, s0
    if v == 1.0:
        return 0.75, 0.25, 0.75, 0.0, 1.0 / 3.0
    # Unique physical root of the sequential quintic. Increased precision
    # avoids cancellation near k=1 and at the noiseless boundary.
    with mp.workdps(65):
        t = mp.mpf(float(v))
        lo, hi = mp.mpf(0), mp.mpf(1)
        coeffs = [16*t**6-8*t**4-3*t**2, 16*t**3-6*t, 30*t**2-40*t**4,
                  -16*t**3-4*t, 21*t**2-16, 10*t]
        if t<mp.mpf("1e-25"):
            lo=hi=5*t/8+185*t**3/256
        for _ in range(195):
            k = (lo+hi)/2
            if mp.polyval(coeffs,k)>0:
                lo=k
            else:
                hi=k
        z=(4*(1-t*t)+2*t*(k-1/k))/(1+(3-4*t*t)*k*k)
        u=1+mp.sqrt((1-z)*(1-k*k*z))
        xB,yB=float((u-k*z)/6),float((u+k*z)/6)
    best_val=eval_FB_xy(v,xB,yB)
    pB = 0.75 * (3.0 * xB + yB)
    qB = 0.75 * (xB + 3.0 * yB)
    return best_val, pB, qB, xB, yB


def compute_d23_B(v: float, x: float, y: float) -> float:
    """Compute exact optimal d23 in Class B from polar decomposition of M = Q^{1/2} C P^{1/2}."""
    p = 0.75 * (3.0 * x + y)
    q = 0.75 * (x + 3.0 * y)
    d00, d11, d22, d33 = 0.5 * (1 - p), 0.5 * q, 0.5 * p, 0.5 * (1 - q)
    if d00 * d33 <= 1e-15 or d11 * d22 <= 1e-15:
        return 0.0
    rho03 = math.sqrt(3.0) * (q - p) / (2.0 * math.sqrt((1 - p) * (1 - q)))
    rho12 = math.sqrt(3.0) * (q - p) / (2.0 * math.sqrt(p * q))
    P = np.array([[1.0, -rho03], [-rho03, 1.0]])
    Q = np.array([[1.0, rho12], [rho12, 1.0]])
    wP, vP = np.linalg.eigh(P)
    P_half = vP @ np.diag(np.sqrt(np.maximum(0.0, wP))) @ vP.T
    wQ, vQ = np.linalg.eigh(Q)
    Q_half = vQ @ np.diag(np.sqrt(np.maximum(0.0, wQ))) @ vQ.T
    alpha = 0.25 * v * (1 + v) * math.sqrt(q * (1 - p))
    beta = 0.25 * v * (1 - v) * math.sqrt(p * (1 - q))
    C = np.diag([alpha, beta])
    M = Q_half @ C @ P_half
    U, s, Vt = np.linalg.svd(M)
    K_opt = Vt.T @ U.T  # maximizes Tr(M K) = Tr(C P^{1/2} K Q^{1/2})
    X_opt = P_half @ K_opt @ Q_half
    r23 = X_opt[1, 1]
    return float(r23 * math.sqrt(d22 * d33))


def main():
    # Dense grid including exact transition points and dense sampling near v=0, v_*, v_{**}, v=1
    vs = sorted(set(
        list(np.linspace(0.0, 1.0, 401))
        + list(np.linspace(0.0, 0.20, 101))
        + [V_STAR, V_DSTAR, 1.0 / 3.0, 0.01, 0.025, 0.075, 0.99]
    ))

    rows = []
    for v in vs:
        FA = F_A_exact(v)
        FB, pB, qB, xB, yB = solve_B_exact(v)
        FC, pC, qC = solve_C_exact(v)
        FD, pD, qD = solve_D_exact(v)
        xC, yC = (3 * pC - qC) / 6.0, (3 * qC - pC) / 6.0
        xD, yD = (3 * pD - qD) / 6.0, (3 * qD - pD) / 6.0
        d23B = compute_d23_B(v, xB, yB) if 0.0 < v < 1.0 else (1/(2*math.sqrt(5)) if v == 0.0 else -0.125)
        rows.append({
            "v": v,
            "F_1use": 0.25 * (1.0 + v),
            "F_A": FA, "F_B": FB, "F_C": FC, "F_D": FD,
            "diff_B_A": FB - FA, "diff_C_B": FC - FB, "diff_D_C": FD - FC,
            "pB": pB, "qB": qB, "xB": xB, "yB": yB, "d23_B": d23B,
            "pC": pC, "qC": qC, "xC": xC, "yC": yC,
            "d23_C": math.sqrt(pC*(1-qC))/2,
            "r_cn": max(0.,4*(3*yD-1)),
            "exclusion_loss": 2-5*(yD-xD)/2,
            "pD": pD, "qD": qD, "xD": xD, "yD": yD,
        })

    csv_dense = os.path.join(DATA_DIR, "analytical_curves_dense.csv")
    with open(csv_dense, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {csv_dense} ({len(rows)} points).")

    # Stationary point from the envelope theorem. The separate rational
    # interval test in check_peak.py certifies the global enclosure.
    def slope(v):
        _,pb,qb,x,y=solve_B_exact(v)
        _,pc,qc=solve_C_exact(v)
        a,b=qb*(1-pb),pb*(1-qb)
        h=3*math.sqrt(x*y*(1-3*x)*(1-3*y))-27*(y-x)**2/16
        s=math.sqrt((1+v)**2*a+(1-v)**2*b+2*(1-v*v)*h)
        ds=((1+v)*a-(1-v)*b-2*v*h)/s
        return (pc+qc-pb-qb)/8 + ((1+2*v)*math.sqrt(qc*(1-pc))
                 +(1-2*v)*math.sqrt(pc*(1-qc))-s-v*ds)/4
    v_peak_CB = opt.brentq(slope,0.6,0.8,xtol=1e-15)
    # Round the gain only after the subtraction at high precision.
    from check_optimization import optimizers
    z,_=optimizers(str(v_peak_CB))
    max_CB=float(z['C'][0]-z['B'][0])
    v_d23_zero=opt.brentq(lambda t:4*t**7-47*t**5-172*t**4-92*t**3+464*t**2+144*t-256,
                           .65,.78,xtol=1e-15)

    # Compute exact values at v_* and v_{**}
    FA_s, (FB_s, *_), (FC_s, pC_s, qC_s), (FD_s, pD_s, qD_s) = (
        F_A_exact(V_STAR), solve_B_exact(V_STAR), solve_C_exact(V_STAR), solve_D_exact(V_STAR)
    )
    FA_ds, (FB_ds, *_), (FC_ds, pC_ds, qC_ds), (FD_ds, pD_ds, qD_ds) = (
        F_A_exact(V_DSTAR), solve_B_exact(V_DSTAR), solve_C_exact(V_DSTAR), solve_D_exact(V_DSTAR)
    )

    metrics = {
        "v_star": V_STAR,
        "v_exclusion_threshold": 3/20,
        "v_dstar": V_DSTAR,
        "F_at_v_star": {"A": FA_s, "B": FB_s, "C": FC_s, "D": FD_s, "p_unc": pC_s, "q_unc": qC_s},
        "F_at_v_dstar": {"A": FA_ds, "B": FB_ds, "C": FC_ds, "D": FD_ds, "pD": pD_ds, "qD": qD_ds},
        "peak_C_minus_B": {"v_peak": v_peak_CB, "max_diff": max_CB, "F_B": float(z["B"][0]), "F_C": float(z["C"][0])},
        "v_d23_B_zero_crossing": float(v_d23_zero),
        "v_eq_1_exact": {
            "F_A": (3 + math.sqrt(5)) / 8,
            "F_B": 0.75,
            "F_C": 0.75,
            "F_D": (5 + 2 * math.sqrt(6)) / 12,
        },
    }
    with open(os.path.join(DATA_DIR, "exact_key_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
