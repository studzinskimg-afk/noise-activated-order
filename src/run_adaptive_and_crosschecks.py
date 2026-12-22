"""
Runs:
  1) Independent cross-checks of the unreduced 64x64 SDPs:
     - Complex Hermitian H_+^64 vs Real Symmetric S_+^64 (CLARABEL)
     - Second independent SDP solver: SCS (eps=1e-9)
     - QC-CC vs Class B
  2) Full adaptive unreduced 64x64 scan over [0, 1], with extra resolution near
     v = 0, v = 1, and any critical transition (such as v ~ 0.075 where D separates from C).
"""

from __future__ import annotations
import csv
import json
import os
import time
from typing import Dict, Any
import numpy as np
import cvxpy as cp

from choi_and_haar import omega_operator, build_A_terms_exact_hopf
from unreduced_sdps import (
    solve_class_A,
    solve_class_B,
    solve_class_C,
    solve_class_D,
    solve_QCCC,
)
from run_numerical_scan import CompiledUnreducedSDPs, DATA_DIR, REQUIRED_V


def solve_with_scs(fn, Om):
    return fn(Om, solver_name="SCS", solve_dual=True, real_sym=True)


def run_crosschecks_and_adaptive():
    A_terms = build_A_terms_exact_hopf()

    # Load already computed 15-point data
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: (float(v) if k not in ("status_P_A","status_D_A","status_P_B","status_D_B","status_P_C","status_D_C","status_P_D","status_D_D") else v) for k, v in r.items()})

    print("=== 1. INDEPENDENT CROSS-CHECKS ===")
    cross_checks = []
    for v in [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]:
        Om = omega_operator(v, A_terms)
        row_ref = next(r for r in rows_15 if abs(r["v"] - v) < 1e-12)
        entry: Dict[str, Any] = {"v": v}

        # QC-CC check
        rCC = solve_QCCC(Om, solver_name="CLARABEL", real_sym=True)
        entry["QCCC_primal"] = rCC["primal_obj"]
        entry["QCCC_minus_B"] = rCC["primal_obj"] - row_ref["F_B_primal"]

        # Independent second solver: SCS (first-order ADMM conic solver, totally different algorithm from interior-point CLARABEL!)
        for cls, fn in [("A", solve_class_A), ("B", solve_class_B), ("C", solve_class_C), ("D", solve_class_D)]:
            rs = solve_with_scs(fn, Om)
            entry[f"SCS_{cls}_primal"] = rs["primal_obj"]
            entry[f"SCS_{cls}_dual"] = rs["dual_obj"]
            entry[f"SCS_{cls}_gap"] = rs["gap"]
            entry[f"SCS_minus_CLARABEL_{cls}"] = rs["primal_obj"] - row_ref[f"F_{cls}_primal"]

        # Complex Hermitian H_+^64 cross-check at v = 0.05, 0.5, 1.0
        if v in (0.05, 0.5, 1.0):
            for cls, fn in [("A", solve_class_A), ("B", solve_class_B), ("C", solve_class_C), ("D", solve_class_D)]:
                rh = fn(Om, solver_name="CLARABEL", solve_dual=False, real_sym=False)
                entry[f"Hermitian_{cls}_primal"] = rh["primal_obj"]
                entry[f"Hermitian_minus_RealSym_{cls}"] = rh["primal_obj"] - row_ref[f"F_{cls}_primal"]

        cross_checks.append(entry)
        msg = (
            f"v={v:4.2f} | |QCCC-B|={abs(entry['QCCC_minus_B']):.2e} | "
            f"max|SCS-CLARABEL|={max(abs(entry[f'SCS_minus_CLARABEL_{c}']) for c in 'ABCD'):.2e}"
        )
        if v in (0.05, 0.5, 1.0):
            msg += f" | max|Herm-Real|={max(abs(entry[f'Hermitian_minus_RealSym_{c}']) for c in 'ABCD'):.2e}"
        print(" ", msg)

    with open(os.path.join(DATA_DIR, "unreduced_crosschecks.json"), "w") as f:
        json.dump(cross_checks, f, indent=2)
    print("Saved unreduced_crosschecks.json.")

    print("\n=== 2. ADAPTIVE UNREDUCED 64x64 SCAN OVER [0, 1] ===")
    compiled = CompiledUnreducedSDPs("CLARABEL")
    cache: Dict[float, Dict[str, Any]] = {}

    for r in rows_15:
        key = round(float(r["v"]), 12)
        cache[key] = {
            k: r[k] for k in r if not k.startswith("time_") and not k.startswith("status_")
        }

    def eval_v(v_val: float) -> Dict[str, Any]:
        key = round(float(v_val), 12)
        if key in cache:
            return cache[key]
        Om = omega_operator(v_val, A_terms)
        res = compiled.solve_all(Om, with_dual=True)
        entry = {"v": float(v_val)}
        for cls in ("A", "B", "C", "D"):
            r = res[cls]
            entry[f"F_{cls}_primal"] = r["primal"]
            entry[f"F_{cls}_dual"] = r["dual"]
            entry[f"gap_{cls}"] = r["gap"]
            entry[f"min_eig_P_{cls}"] = r["primal_min_eig"]
            entry[f"min_eig_D_{cls}"] = r["dual_min_eig"]
            entry[f"res_P_{cls}"] = r["primal_res"]
            entry[f"res_D_{cls}"] = r["dual_res"]
        entry["diff_B_A"] = entry["F_B_primal"] - entry["F_A_primal"]
        entry["diff_C_B"] = entry["F_C_primal"] - entry["F_B_primal"]
        entry["diff_D_C"] = entry["F_D_primal"] - entry["F_C_primal"]
        cache[key] = entry
        return entry

    # Initial grid: uniform 0.05 + fine grid around v ~ 0.075 + near 0 and 1
    initial_pts = (
        list(np.linspace(0.0, 1.0, 21))
        + [0.005, 0.06, 0.065, 0.07, 0.072, 0.073, 0.074, 0.0745, 0.0755, 0.076, 0.078, 0.08, 0.085, 0.09, 0.125, 0.4, 0.6, 0.65, 0.7, 0.8, 0.85, 0.95, 0.975]
    )
    to_eval = sorted(set(round(float(x), 12) for x in initial_pts if round(float(x), 12) not in cache))
    print(f"Evaluating {len(to_eval)} grid & transition-region points...")
    for v in to_eval:
        e = eval_v(v)
        if 0.06 <= v <= 0.095 or v in (0.6, 0.7, 0.8, 0.95):
            print(
                f"  v={v:7.4f} | B-A={e['diff_B_A']:+.3e}  C-B={e['diff_C_B']:+.3e}  "
                f"D-C={e['diff_D_C']:+.3e} | max|gap|={max(abs(e[f'gap_{c}']) for c in 'ABCD'):.1e}"
            )

    # Adaptive curvature/kink refinement (2 rounds)
    for rnd in range(2):
        pts = sorted(cache.keys())
        new_pts = []
        for i in range(1, len(pts) - 1):
            vL, vM, vR = pts[i - 1], pts[i], pts[i + 1]
            max_dev = 0.0
            for key in ("F_B_primal", "F_C_primal", "F_D_primal", "diff_C_B", "diff_D_C"):
                s1 = (cache[vM][key] - cache[vL][key]) / (vM - vL)
                s2 = (cache[vR][key] - cache[vM][key]) / (vR - vM)
                dev = abs(s2 - s1) * min(vM - vL, vR - vM)
                if dev > max_dev:
                    max_dev = dev
            if max_dev > 8e-5:
                if vM - vL > 5e-3:
                    new_pts.append(0.5 * (vL + vM))
                if vR - vM > 5e-3:
                    new_pts.append(0.5 * (vM + vR))
        new_pts = sorted(set(round(x, 12) for x in new_pts if round(x, 12) not in cache))
        if not new_pts:
            print(f"Adaptive round {rnd+1}: converged.")
            break
        if len(new_pts) > 16:
            new_pts = new_pts[:16]
        print(f"Adaptive round {rnd+1}: adding {len(new_pts)} points...")
        for v in new_pts:
            eval_v(v)

    scan_rows = [cache[k] for k in sorted(cache.keys())]
    csv_scan = os.path.join(DATA_DIR, "unreduced_adaptive_scan.csv")
    with open(csv_scan, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scan_rows[0].keys()))
        w.writeheader()
        w.writerows(scan_rows)
    print(f"Saved {csv_scan} with {len(scan_rows)} total unreduced SDP points.")


if __name__ == "__main__":
    run_crosschecks_and_adaptive()
