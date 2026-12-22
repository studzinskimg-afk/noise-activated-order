"""
Sampled non-depolarising channels
Evaluates the unreduced 64x64 primal + standalone dual SDPs for Classes A, B, C, D
under two canonical non-depolarising single-qubit noise models acting independently on
each oracle call (using exact 24-element Clifford 3-design Haar integration):

  1. Independent Dephasing (Pauli-Z) noise:
       N_{U, p}^{deph}(rho) = (1 - p) U rho U^dag + p Z U rho U^dag Z,   p in [0, 0.5]
     (or dephasing visibility lam = 1 - 2p in [0, 1]).
  2. Independent Amplitude-Damping (NON-UNITAL!) noise:
       N_{U, gamma}^{AD}(rho) = A_gamma(U rho U^dag),   gamma in [0, 1]
     with K_0 = diag(1, sqrt(1 - gamma)), K_1 = [[0, sqrt(gamma)], [0, 0]].
  3. Also checks PRE-gate amplitude damping N(rho) = U A_gamma(rho) U^dag at gamma=0.5,
     and verifies Hermitian (H_+^64) == Real Symmetric (S_+^64) at representative points.

Saves full results to ../data/prl_nondepol_noise.csv and ../data/prl_nondepol_noise.json.
"""

from __future__ import annotations
import csv
import json
import math
import os
import time
import numpy as np

from choi_and_haar import (
    I2, SZ,
    choi_unitary,
    embed_three_pairs,
    single_qubit_clifford_su2,
)
from run_numerical_scan import CompiledUnreducedSDPs
from unreduced_sdps import solve_class_A, solve_class_B, solve_class_C, solve_class_D

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def choi_from_kraus(ks):
    J = np.zeros((4, 4), dtype=np.complex128)
    for K in ks:
        ket = K.T.reshape(4, 1)
        J += ket @ ket.conj().T
    return J


def build_omega_general_noise(kraus_fn) -> np.ndarray:
    """
    Exact Haar average:
      Omega = (1/4) int dU [ J_{U^dag}_{(P,F)} \otimes J_{N_U}^T_{(I1,O1)} \otimes J_{N_U}^T_{(I2,O2)} ]
    Since J_{N_U} is degree (1,1) in (U, U^*) for ANY fixed CPTP noise channel applied
    before/after U, the integrand has degree at most (3,3) in (U, U^*), so averaging over
    the 24-element single-qubit Clifford 3-design is EXACT to machine precision!
    """
    cliff = single_qubit_clifford_su2()
    Om = np.zeros((64, 64), dtype=np.complex128)
    for U in cliff:
        J_Udag = choi_unitary(U.conj().T)
        J_N = choi_from_kraus(kraus_fn(U))
        J_N_T = J_N.T
        Om += embed_three_pairs(J_Udag, J_N_T, J_N_T)
    Om /= (24.0 * 4.0)
    return 0.5 * (Om + Om.conj().T)


def kraus_dephasing_post(U: np.ndarray, p: float):
    ks = [math.sqrt(max(0.0, 1.0 - p)) * U]
    if p > 0.0:
        ks.append(math.sqrt(p) * (SZ @ U))
    return ks


def kraus_ad_post(U: np.ndarray, gamma: float):
    K0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]], dtype=np.complex128)
    K1 = np.array([[0.0, math.sqrt(max(0.0, gamma))], [0.0, 0.0]], dtype=np.complex128)
    return [K0 @ U, K1 @ U]


def kraus_ad_pre(U: np.ndarray, gamma: float):
    K0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]], dtype=np.complex128)
    K1 = np.array([[0.0, math.sqrt(max(0.0, gamma))], [0.0, 0.0]], dtype=np.complex128)
    return [U @ K0, U @ K1]


def verify_3design_exactness():
    """Sanity check: compare 24-element Clifford average against a shifted Clifford design on non-unital AD."""
    Om_cliff = build_omega_general_noise(lambda U: kraus_ad_post(U, 0.4))
    max_imag = float(np.max(np.abs(Om_cliff.imag)))
    print(f"  AD (gamma=0.4) Omega max|Im| = {max_imag:.2e}, Tr = {np.real(np.trace(Om_cliff)):.8f}")
    assert max_imag < 1e-14
    # Exact check: single-qubit Clifford group is a 3-design, so verify exact invariance
    # under random SU(2) right-shift U -> U * R_rand:
    rng = np.random.default_rng(77)
    q = rng.standard_normal(4); q /= np.linalg.norm(q)
    R = np.array([[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]])
    # Shift the target and both oracles together.
    cliff = single_qubit_clifford_su2()
    Om_sh = np.zeros((64, 64), dtype=np.complex128)
    for U in cliff:
        UR = U @ R
        J_Udag = choi_unitary(UR.conj().T)
        J_N_T = choi_from_kraus(kraus_ad_post(UR, 0.4)).T
        Om_sh += embed_three_pairs(J_Udag, J_N_T, J_N_T)
    Om_sh /= (24.0 * 4.0)
    shift_err = float(np.max(np.abs(Om_cliff - Om_sh)))
    print(f"  3-design right-Haar-shift invariance check on AD(0.4): max|diff| = {shift_err:.2e}")
    assert shift_err < 1e-14


def main():
    t0 = time.perf_counter()
    print("=" * 80)
    print("NON-DEPOLARISING NOISE SAMPLES (DEPHASING & AMPLITUDE DAMPING)")
    print("=" * 80)
    verify_3design_exactness()

    sdps = CompiledUnreducedSDPs(solver_name="SCS")
    rows = []
    diagnostics = []
    grids = [
        ("dephasing_post", "p", kraus_dephasing_post,
         [0., .05, .1, .2, .3, .375, .4, .405, .4075, .409, .41, .411, .4125, .415, .42, .425, .45, .5]),
        ("amplitude_damping_post", "gamma", kraus_ad_post,
         [0., .1, .25, .5, .55, .6, .625, .65, .7, .8, .85, .9, .95, .98, 1.]),
        ("amplitude_damping_pre", "gamma", kraus_ad_pre, [.5, .9]),
    ]
    for model, name, noise_fn, params in grids:
        for param in params:
            Om = build_omega_general_noise(lambda U: noise_fn(U, param))
            assert np.max(np.abs(Om.imag)) < 1e-13
            r = sdps.solve_all(Om, with_dual=True)
            record = {"model": model, "param_name": name, "param": param}
            diagnostic = {c: {k: v for k, v in sol.items() if isinstance(v, (str, float, int))}
                          for c, sol in r.items()}
            diagnostics.append(dict(record, classes=diagnostic))
            record["visibility_proxy"] = 1.0 - (2 if name=="p" else 1)*param
            record.update({"F_"+c: r[c]["primal"] for c in "ABCD"})
            for hi, lo in ("BA","CB","DC"):
                record[hi+"_minus_"+lo] = r[hi]["primal"] - r[lo]["primal"]
            record["max_gap"] = max(abs(r[c]["gap"]) for c in "ABCD")
            rows.append(record)
            print(model, param, record["C_minus_B"], record["max_gap"], flush=True)
            with open(os.path.join(DATA_DIR, "prl_nondepol_diagnostics.json"), "w") as f:
                json.dump(diagnostics, f, indent=2, allow_nan=False)

    # 4. Complex-Hermitian cross-check on AD(gamma=0.5)
    print("\n--- Complex-Hermitian H_+^64 Cross-check on AD(gamma=0.5) ---")
    Om_ad5 = build_omega_general_noise(lambda U: kraus_ad_post(U, 0.5))
    r_real = sdps.solve_all(Om_ad5, with_dual=False)
    herm_diffs = {}
    for cls, fn in [("A", solve_class_A), ("B", solve_class_B), ("C", solve_class_C), ("D", solve_class_D)]:
        rh = fn(Om_ad5, solver_name="SCS", solve_dual=False, real_sym=False)
        diff = abs(rh["primal_obj"] - r_real[cls]["primal"])
        herm_diffs[cls] = diff
        print(f"  Class {cls}: real_sym={r_real[cls]['primal']:.10f}, hermitian={rh['primal_obj']:.10f}, |diff|={diff:.2e}")
        assert diff < 1e-7

    csv_path = os.path.join(DATA_DIR, "prl_nondepol_noise.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path = os.path.join(DATA_DIR, "prl_nondepol_noise.json")
    with open(json_path, "w") as f:
        json.dump({"solver": "SCS", "rows": rows, "hermitian_crosscheck_AD05": herm_diffs, "elapsed_seconds": time.perf_counter() - t0}, f, indent=2)
    print(f"\nSaved non-depolarising results to {csv_path} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
