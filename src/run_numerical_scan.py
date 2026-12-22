"""Solve the 15 unreduced benchmarks for classes A to D with Clarabel.

Write data/unreduced_15points.csv and data/optimal_W_matrices.npz.
For SCS, complex Hermitian and adaptive tests use run_adaptive_and_crosschecks.py.
"""
from __future__ import annotations
import csv
import json
import os
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import scipy.sparse as sp
import cvxpy as cp

from choi_and_haar import (
    DIMS,
    partial_trace_np,
    trace_and_replace_np,
    permute_subsystems_matrix,
    omega_operator,
    build_A_terms_exact_hopf,
)
from unreduced_sdps import (
    cp_partial_trace,
    cp_tensor_eye_at,
    upper_tri_eq,
    min_eig_herm,
    get_class_D_pauli_constraints,
    solve_class_A,
    solve_class_B,
    solve_class_C,
    solve_class_D,
    solve_QCCC,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

REQUIRED_V = [
    0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15,
    0.2, 0.25, 1.0 / 3.0, 0.5, 0.75, 0.9, 0.99, 1.0,
]


class CompiledUnreducedSDPs:
    """
    DPP-compiled unreduced 64x64 primal and standalone dual SDPs for A, B, C, D
    using cp.Parameter for Omega(v) so CVXPY canonicalizes each problem once.
    ZERO symmetry reduction; exact same unreduced 64x64 variables & constraints.
    """

    def __init__(self, solver_name: str = "CLARABEL"):
        self.solver_name = solver_name
        dims_noF = (2, 2, 2, 2, 2)

        # --- Class A ---
        self.Om_pA = cp.Parameter((64, 64), symmetric=True)
        self.W_A = cp.Variable((64, 64), symmetric=True)
        self.W0_A = cp.Variable((8, 8), symmetric=True)
        self.prob_pA = cp.Problem(
            cp.Maximize(cp.trace(self.Om_pA @ self.W_A)),
            [
                self.W_A >> 0,
                self.W0_A >> 0,
                upper_tri_eq(
                    cp_partial_trace(self.W_A, DIMS, [5]),
                    cp_tensor_eye_at(self.W0_A, (2, 2, 2), [0, 1, 3], dims_noF),
                    True,
                ),
                upper_tri_eq(cp_partial_trace(self.W0_A, (2, 2, 2), [1, 2]), np.eye(2), True),
            ],
        )
        self.Om_dA = cp.Parameter((64, 64), symmetric=True)
        self.Y_dA = cp.Variable((32, 32), symmetric=True)
        self.LP_dA = cp.Variable((2, 2), symmetric=True)
        self.prob_dA = cp.Problem(
            cp.Minimize(cp.trace(self.LP_dA)),
            [
                cp.kron(self.Y_dA, np.eye(2)) >> self.Om_dA,
                upper_tri_eq(cp_partial_trace(self.Y_dA, dims_noF, [2, 4]), cp.kron(self.LP_dA, np.eye(4)), True),
            ],
        )

        # --- Class B ---
        self.Om_pB = cp.Parameter((64, 64), symmetric=True)
        self.W_B = cp.Variable((64, 64), symmetric=True)
        self.W2_B = cp.Variable((16, 16), symmetric=True)
        self.W1_B = cp.Variable((4, 4), symmetric=True)
        self.prob_pB = cp.Problem(
            cp.Maximize(cp.trace(self.Om_pB @ self.W_B)),
            [
                self.W_B >> 0,
                self.W2_B >> 0,
                self.W1_B >> 0,
                upper_tri_eq(cp_partial_trace(self.W_B, DIMS, [5]), cp.kron(self.W2_B, np.eye(2)), True),
                upper_tri_eq(cp_partial_trace(self.W2_B, (2, 2, 2, 2), [3]), cp.kron(self.W1_B, np.eye(2)), True),
                upper_tri_eq(cp_partial_trace(self.W1_B, (2, 2), [1]), np.eye(2), True),
            ],
        )
        self.Om_dB = cp.Parameter((64, 64), symmetric=True)
        self.Y2_dB = cp.Variable((32, 32), symmetric=True)
        self.Y1_dB = cp.Variable((8, 8), symmetric=True)
        self.LP_dB = cp.Variable((2, 2), symmetric=True)
        self.prob_dB = cp.Problem(
            cp.Minimize(cp.trace(self.LP_dB)),
            [
                cp.kron(self.Y2_dB, np.eye(2)) >> self.Om_dB,
                upper_tri_eq(cp_partial_trace(self.Y2_dB, dims_noF, [4]), cp.kron(self.Y1_dB, np.eye(2)), True),
                upper_tri_eq(cp_partial_trace(self.Y1_dB, (2, 2, 2), [2]), cp.kron(self.LP_dB, np.eye(2)), True),
            ],
        )

        # --- Class C (QC-QC, Wechs et al. 2021 Prop. 7 + 2023 Erratum) ---
        self.Om_pC = cp.Parameter((64, 64), symmetric=True)
        self.W_C = cp.Variable((64, 64), symmetric=True)
        self.W12_C = cp.Variable((16, 16), symmetric=True)
        self.W21_C = cp.Variable((16, 16), symmetric=True)
        self.We1_C = cp.Variable((4, 4), symmetric=True)
        self.We2_C = cp.Variable((4, 4), symmetric=True)
        emb_21 = cp_tensor_eye_at(self.W21_C, (2, 2, 2, 2), [0, 1, 3, 4], dims_noF)
        self.prob_pC = cp.Problem(
            cp.Maximize(cp.trace(self.Om_pC @ self.W_C)),
            [
                self.W_C >> 0,
                self.W12_C >> 0,
                self.W21_C >> 0,
                self.We1_C >> 0,
                self.We2_C >> 0,
                upper_tri_eq(cp_partial_trace(self.W_C, DIMS, [5]), cp.kron(self.W12_C, np.eye(2)) + emb_21, True),
                upper_tri_eq(cp_partial_trace(self.W12_C, (2, 2, 2, 2), [3]), cp.kron(self.We1_C, np.eye(2)), True),
                upper_tri_eq(cp_partial_trace(self.W21_C, (2, 2, 2, 2), [1]), cp.kron(self.We2_C, np.eye(2)), True),
                upper_tri_eq(
                    cp_partial_trace(self.We1_C, (2, 2), [1]) + cp_partial_trace(self.We2_C, (2, 2), [1]),
                    np.eye(2),
                    True,
                ),
            ],
        )
        self.Om_dC = cp.Parameter((64, 64), symmetric=True)
        self.Y_dC = cp.Variable((32, 32), symmetric=True)
        self.Z1_dC = cp.Variable((8, 8), symmetric=True)
        self.Z2_dC = cp.Variable((8, 8), symmetric=True)
        self.LP_dC = cp.Variable((2, 2), symmetric=True)
        Z2_emb = cp_tensor_eye_at(self.Z2_dC, (2, 2, 2), [0, 2, 3], (2, 2, 2, 2))
        self.prob_dC = cp.Problem(
            cp.Minimize(cp.trace(self.LP_dC)),
            [
                cp.kron(self.Y_dC, np.eye(2)) >> self.Om_dC,
                cp.kron(self.Z1_dC, np.eye(2)) >> cp_partial_trace(self.Y_dC, dims_noF, [4]),
                Z2_emb >> cp_partial_trace(self.Y_dC, dims_noF, [2]),
                cp.kron(self.LP_dC, np.eye(2)) >> cp_partial_trace(self.Z1_dC, (2, 2, 2), [2]),
                cp.kron(self.LP_dC, np.eye(2)) >> cp_partial_trace(self.Z2_dC, (2, 2, 2), [2]),
            ],
        )

        # --- Class D (General process matrices, exact orthogonal Pauli constraints) ---
        A_mat, b_vec, forbidden_ops = get_class_D_pauli_constraints(True)
        self.Om_pD = cp.Parameter((64, 64), symmetric=True)
        self.W_D = cp.Variable((64, 64), symmetric=True)
        W_D_noF = cp_partial_trace(self.W_D, DIMS, [5])
        self.prob_pD = cp.Problem(
            cp.Maximize(cp.trace(self.Om_pD @ self.W_D)),
            [self.W_D >> 0, A_mat @ cp.vec(W_D_noF, order="F") == b_vec],
        )
        self.Om_dD = cp.Parameter((64, 64), symmetric=True)
        self.lam_dD = cp.Variable()
        self.y_dD = cp.Variable(len(forbidden_ops))
        M_forb = sp.csc_matrix(np.column_stack([P.reshape(-1, order="F") for P in forbidden_ops]))
        I32_vec = np.eye(32).reshape(-1, order="F")
        self.Y_dD = cp.reshape((self.lam_dD / 8.0) * I32_vec + M_forb @ self.y_dD, (32, 32), order="F")
        self.prob_dD = cp.Problem(
            cp.Minimize(self.lam_dD),
            [cp.kron(self.Y_dD, np.eye(2)) >> self.Om_dD],
        )

    def _skw(self) -> Dict[str, Any]:
        if self.solver_name == "CLARABEL":
            return dict(
                solver=cp.CLARABEL,
                tol_gap_abs=1e-11,
                tol_gap_rel=1e-11,
                tol_feas=1e-11,
                max_iter=600,
            )
        elif self.solver_name == "CVXOPT":
            return dict(
                solver=cp.CVXOPT,
                abstol=1e-10,
                reltol=1e-10,
                feastol=1e-10,
                max_iters=300,
            )
        elif self.solver_name == "SCS":
            return dict(solver=cp.SCS, eps=1e-9, max_iters=50000)
        raise ValueError(self.solver_name)

    def solve_all(self, Omega: np.ndarray, with_dual: bool = True) -> Dict[str, Dict[str, Any]]:
        Om = Omega.real.copy()
        dims_noF = (2, 2, 2, 2, 2)
        skw = self._skw()
        res: Dict[str, Dict[str, Any]] = {}

        # --- A ---
        t0 = time.perf_counter()
        self.Om_pA.value = Om
        self.prob_pA.solve(**skw)
        tp = time.perf_counter() - t0
        Wv, W0v = self.W_A.value.copy(), self.W0_A.value.copy()
        pval = float(np.trace(Wv @ Om))
        W0_emb = permute_subsystems_matrix(np.kron(W0v, np.eye(4)), dims_noF, (0, 1, 3, 2, 4))
        pres = max(
            float(np.max(np.abs(partial_trace_np(Wv, DIMS, [5]) - W0_emb))),
            float(np.max(np.abs(partial_trace_np(W0v, (2, 2, 2), [1, 2]) - np.eye(2)))),
        )
        rA = {
            "status": self.prob_pA.status,
            "primal": pval,
            "primal_min_eig": min(min_eig_herm(Wv), min_eig_herm(W0v)),
            "primal_res": pres,
            "primal_time": tp,
            "W": Wv,
        }
        if with_dual:
            td0 = time.perf_counter()
            self.Om_dA.value = Om
            self.prob_dA.solve(**skw)
            td = time.perf_counter() - td0
            Yv, LPv = self.Y_dA.value.copy(), self.LP_dA.value.copy()
            dval = float(np.trace(LPv))
            rA.update({
                "dual_status": self.prob_dA.status,
                "dual": dval,
                "gap": dval - pval,
                "dual_min_eig": min_eig_herm(np.kron(Yv, np.eye(2)) - Om),
                "dual_res": float(np.max(np.abs(partial_trace_np(Yv, dims_noF, [2, 4]) - np.kron(LPv, np.eye(4))))),
                "dual_time": td,
            })
        res["A"] = rA

        # --- B ---
        t0 = time.perf_counter()
        self.Om_pB.value = Om
        self.prob_pB.solve(**skw)
        tp = time.perf_counter() - t0
        Wv, W2v, W1v = self.W_B.value.copy(), self.W2_B.value.copy(), self.W1_B.value.copy()
        pval = float(np.trace(Wv @ Om))
        pres = max(
            float(np.max(np.abs(partial_trace_np(Wv, DIMS, [5]) - np.kron(W2v, np.eye(2))))),
            float(np.max(np.abs(partial_trace_np(W2v, (2, 2, 2, 2), [3]) - np.kron(W1v, np.eye(2))))),
            float(np.max(np.abs(partial_trace_np(W1v, (2, 2), [1]) - np.eye(2)))),
        )
        rB = {
            "status": self.prob_pB.status,
            "primal": pval,
            "primal_min_eig": min(min_eig_herm(Wv), min_eig_herm(W2v), min_eig_herm(W1v)),
            "primal_res": pres,
            "primal_time": tp,
            "W": Wv,
            "W2": W2v,
            "W1": W1v,
        }
        if with_dual:
            td0 = time.perf_counter()
            self.Om_dB.value = Om
            self.prob_dB.solve(**skw)
            td = time.perf_counter() - td0
            Y2v, Y1v, LPv = self.Y2_dB.value.copy(), self.Y1_dB.value.copy(), self.LP_dB.value.copy()
            dval = float(np.trace(LPv))
            rB.update({
                "dual_status": self.prob_dB.status,
                "dual": dval,
                "gap": dval - pval,
                "dual_min_eig": min_eig_herm(np.kron(Y2v, np.eye(2)) - Om),
                "dual_res": max(
                    float(np.max(np.abs(partial_trace_np(Y2v, dims_noF, [4]) - np.kron(Y1v, np.eye(2))))),
                    float(np.max(np.abs(partial_trace_np(Y1v, (2, 2, 2), [2]) - np.kron(LPv, np.eye(2))))),
                ),
                "dual_time": td,
            })
        res["B"] = rB

        # --- C ---
        t0 = time.perf_counter()
        self.Om_pC.value = Om
        self.prob_pC.solve(**skw)
        tp = time.perf_counter() - t0
        Wv = self.W_C.value.copy()
        W12v, W21v = self.W12_C.value.copy(), self.W21_C.value.copy()
        We1v, We2v = self.We1_C.value.copy(), self.We2_C.value.copy()
        pval = float(np.trace(Wv @ Om))
        emb_21_np = permute_subsystems_matrix(np.kron(W21v, np.eye(2)), dims_noF, (0, 1, 4, 2, 3))
        pres = max(
            float(np.max(np.abs(partial_trace_np(Wv, DIMS, [5]) - (np.kron(W12v, np.eye(2)) + emb_21_np)))),
            float(np.max(np.abs(partial_trace_np(W12v, (2, 2, 2, 2), [3]) - np.kron(We1v, np.eye(2))))),
            float(np.max(np.abs(partial_trace_np(W21v, (2, 2, 2, 2), [1]) - np.kron(We2v, np.eye(2))))),
            float(np.max(np.abs(partial_trace_np(We1v, (2, 2), [1]) + partial_trace_np(We2v, (2, 2), [1]) - np.eye(2)))),
        )
        rC = {
            "status": self.prob_pC.status,
            "primal": pval,
            "primal_min_eig": min(
                min_eig_herm(Wv), min_eig_herm(W12v), min_eig_herm(W21v),
                min_eig_herm(We1v), min_eig_herm(We2v),
            ),
            "primal_res": pres,
            "primal_time": tp,
            "W": Wv,
            "W12": W12v,
            "W21": W21v,
            "We1": We1v,
            "We2": We2v,
        }
        if with_dual:
            td0 = time.perf_counter()
            self.Om_dC.value = Om
            self.prob_dC.solve(**skw)
            td = time.perf_counter() - td0
            Yv, Z1v, Z2v, LPv = self.Y_dC.value.copy(), self.Z1_dC.value.copy(), self.Z2_dC.value.copy(), self.LP_dC.value.copy()
            dval = float(np.trace(LPv))
            Z2_emb_np = permute_subsystems_matrix(np.kron(Z2v, np.eye(2)), (2, 2, 2, 2), (0, 3, 1, 2))
            rC.update({
                "dual_status": self.prob_dC.status,
                "dual": dval,
                "gap": dval - pval,
                "dual_min_eig": min(
                    min_eig_herm(np.kron(Yv, np.eye(2)) - Om),
                    min_eig_herm(np.kron(Z1v, np.eye(2)) - partial_trace_np(Yv, dims_noF, [4])),
                    min_eig_herm(Z2_emb_np - partial_trace_np(Yv, dims_noF, [2])),
                    min_eig_herm(np.kron(LPv, np.eye(2)) - partial_trace_np(Z1v, (2, 2, 2), [2])),
                    min_eig_herm(np.kron(LPv, np.eye(2)) - partial_trace_np(Z2v, (2, 2, 2), [2])),
                ),
                "dual_res": 0.0,
                "dual_time": td,
            })
        res["C"] = rC

        # --- D ---
        t0 = time.perf_counter()
        self.Om_pD.value = Om
        self.prob_pD.solve(**skw)
        tp = time.perf_counter() - t0
        Wv = self.W_D.value.copy()
        pval = float(np.trace(Wv @ Om))
        Wn = partial_trace_np(Wv, DIMS, [5])
        Wm1 = partial_trace_np(Wn, dims_noF, [3, 4])
        Wm2 = partial_trace_np(Wn, dims_noF, [1, 2])
        pres = max(
            float(np.max(np.abs(partial_trace_np(Wn, dims_noF, [1, 2, 3, 4]) - 4.0 * np.eye(2)))),
            float(np.max(np.abs(Wm1 - trace_and_replace_np(Wm1, (2, 2, 2), [2])))),
            float(np.max(np.abs(Wm2 - trace_and_replace_np(Wm2, (2, 2, 2), [2])))),
            float(np.max(np.abs(
                Wn - (
                    trace_and_replace_np(Wn, dims_noF, [2])
                    + trace_and_replace_np(Wn, dims_noF, [4])
                    - trace_and_replace_np(Wn, dims_noF, [2, 4])
                )
            ))),
        )
        rD = {
            "status": self.prob_pD.status,
            "primal": pval,
            "primal_min_eig": min_eig_herm(Wv),
            "primal_res": pres,
            "primal_time": tp,
            "W": Wv,
        }
        if with_dual:
            td0 = time.perf_counter()
            self.Om_dD.value = Om
            self.prob_dD.solve(**skw)
            td = time.perf_counter() - td0
            lam_v = float(self.lam_dD.value)
            Yv = self.Y_dD.value.copy()
            trO2_Y = partial_trace_np(Yv, dims_noF, [4])
            trO1_Y = partial_trace_np(Yv, dims_noF, [2])
            trI2O2_Y = partial_trace_np(Yv, dims_noF, [3, 4]) / 2.0
            trO1_Z1 = partial_trace_np(trI2O2_Y, (2, 2, 2), [2])
            dres = max(
                float(np.max(np.abs(trO2_Y - trace_and_replace_np(trO2_Y, (2, 2, 2, 2), [3])))),
                float(np.max(np.abs(trO1_Y - trace_and_replace_np(trO1_Y, (2, 2, 2, 2), [1])))),
                float(np.max(np.abs(trO1_Z1 - trace_and_replace_np(trO1_Z1, (2, 2), [1])))),
            )
            rD.update({
                "dual_status": self.prob_dD.status,
                "dual": lam_v,
                "gap": lam_v - pval,
                "dual_min_eig": min_eig_herm(np.kron(Yv, np.eye(2)) - Om),
                "dual_res": dres,
                "dual_time": td,
            })
        res["D"] = rD
        return res


def run_15_points() -> None:
    print("Building exact 64x64 Hopf-integrated Haar terms...")
    A_terms = build_A_terms_exact_hopf()
    print("Compiling unreduced 64x64 CLARABEL SDPs (DPP)...")
    t_comp = time.perf_counter()
    compiled = CompiledUnreducedSDPs("CLARABEL")
    print(f"Compilation setup done in {time.perf_counter() - t_comp:.2f}s.")

    rows_15 = []
    saved_W = {}

    for v in REQUIRED_V:
        Om = omega_operator(v, A_terms)
        res = compiled.solve_all(Om, with_dual=True)

        row = {"v": v}
        for cls in ("A", "B", "C", "D"):
            r = res[cls]
            row[f"F_{cls}_primal"] = r["primal"]
            row[f"F_{cls}_dual"] = r["dual"]
            row[f"gap_{cls}"] = r["gap"]
            row[f"min_eig_P_{cls}"] = r["primal_min_eig"]
            row[f"min_eig_D_{cls}"] = r["dual_min_eig"]
            row[f"res_P_{cls}"] = r["primal_res"]
            row[f"res_D_{cls}"] = r["dual_res"]
            row[f"time_P_{cls}"] = r["primal_time"]
            row[f"time_D_{cls}"] = r["dual_time"]
            row[f"status_P_{cls}"] = r["status"]
            row[f"status_D_{cls}"] = r["dual_status"]

        row["diff_B_A"] = row["F_B_primal"] - row["F_A_primal"]
        row["diff_C_B"] = row["F_C_primal"] - row["F_B_primal"]
        row["diff_D_C"] = row["F_D_primal"] - row["F_C_primal"]
        rows_15.append(row)

        if v in (0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
            tag = f"v{int(round(v*1000)):04d}"
            for cls in ("A", "B", "C", "D"):
                saved_W[f"W_{cls}_{tag}"] = res[cls]["W"]
            saved_W[f"W12_C_{tag}"] = res["C"]["W12"]
            saved_W[f"W21_C_{tag}"] = res["C"]["W21"]
            saved_W[f"We1_C_{tag}"] = res["C"]["We1"]
            saved_W[f"We2_C_{tag}"] = res["C"]["We2"]

        print(
            f"v={v:7.4f} | A={row['F_A_primal']:.10f}  B={row['F_B_primal']:.10f}  "
            f"C={row['F_C_primal']:.10f}  D={row['F_D_primal']:.10f} | "
            f"B-A={row['diff_B_A']:+.3e}  C-B={row['diff_C_B']:+.3e}  D-C={row['diff_D_C']:+.3e} | "
            f"max|gap|={max(abs(row[f'gap_{c}']) for c in 'ABCD'):.1e}"
        )

    # Save 15-point CSV
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    fieldnames = list(rows_15[0].keys())
    with open(csv_15, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_15)
    np.savez_compressed(os.path.join(DATA_DIR, "optimal_W_matrices.npz"), **saved_W)
    print(f"Saved {csv_15} and optimal_W_matrices.npz.")


if __name__ == "__main__":
    run_15_points()
