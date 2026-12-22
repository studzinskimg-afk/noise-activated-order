"""
Numerical circuit reconstruction and switch benchmarks (see Sec. S13):
  1. Numerically optimizes the fidelity F_QS(v) of a STANDARD (BARE) QUANTUM SWITCH
     with arbitrary pre/post-processing and unrestricted side-channel quantum memory
     across all 15 visibility points (primal + dual), plus checks memory-free
     intermediate gates QS(Y,Y), QS(H,H), QS(I,Y) at representative points.
  2. Explicitly reconstructs physical quantum circuits (isometries + CPTP maps) for:
       - Class A (Parallel): v-independent V_A: P -> I1 I2 E and Q_A: O1 O2 E -> F
       - Class B (Sequential 1 < 2): explicit V0, V1, VF
       - Class C (Full QC-QC): Wechs et al. Prop. 7 constructive circuit extraction
         giving explicit V0 = (V0_1, V0_2), V12, V21, VF = (VF_12, VF_21)
     and DIRECTLY SIMULATES each circuit via Kraus operators after process-based synthesis
     on the exact 24-element Clifford 3-design.
"""

from __future__ import annotations
import csv
import json
import math
import os
from typing import Dict, Any, List
import numpy as np
import cvxpy as cp

from choi_and_haar import (
    DIMS,
    I2, SX, SY, SZ,
    choi_unitary,
    partial_trace_np,
    permute_subsystems_matrix,
    single_qubit_clifford_su2,
)
from unreduced_sdps import cp_partial_trace, upper_tri_eq

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def kraus_depol_unitary(U: np.ndarray, v: float) -> List[np.ndarray]:
    p0 = 0.25 * (1.0 + 3.0 * v)
    pj = 0.25 * (1.0 - v)
    ks = [math.sqrt(max(0.0, p0)) * U]
    if pj > 0.0:
        s = math.sqrt(pj)
        for P in (SX, SY, SZ):
            ks.append(s * (P @ U))
    return ks


def choi_quantum_switch_channel(
    U: np.ndarray, v: float, G1: np.ndarray = I2, G2: np.ndarray = I2
) -> np.ndarray:
    ks = kraus_depol_unitary(U, v)
    J = np.zeros((16, 16), dtype=np.complex128)
    proj0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    proj1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    for K_mu in ks:
        for K_nu in ks:
            M = np.kron(K_nu @ G1 @ K_mu, proj0) + np.kron(K_mu @ G2 @ K_nu, proj1)
            ket = M.T.reshape(16, 1)
            J += ket @ ket.conj().T
    return J


def build_omega_qs(v: float, G1: np.ndarray = I2, G2: np.ndarray = I2) -> np.ndarray:
    cliff = single_qubit_clifford_su2()
    Om = np.zeros((64, 64), dtype=np.complex128)
    for U in cliff:
        J_Udag = choi_unitary(U.conj().T)
        J_K_T = choi_quantum_switch_channel(U, v, G1, G2).T
        T = np.kron(J_Udag, J_K_T).reshape(2, 2, 4, 4, 2, 2, 4, 4)
        Om += T.transpose(0, 2, 3, 1, 4, 6, 7, 5).reshape(64, 64)
    Om /= (24.0 * 4.0)
    return 0.5 * (Om + Om.conj().T)


class CompiledQSWrapper:
    """DPP-compiled 64x64 1-slot superchannel SDP wrapping the 2-qubit switch channel."""

    def __init__(self):
        dims4 = (2, 4, 4, 2)
        self.Om_p = cp.Parameter((64, 64), symmetric=True)
        self.W = cp.Variable((64, 64), symmetric=True)
        self.W0 = cp.Variable((8, 8), symmetric=True)
        self.prob_p = cp.Problem(
            cp.Maximize(cp.trace(self.Om_p @ self.W)),
            [
                self.W >> 0,
                self.W0 >> 0,
                upper_tri_eq(cp_partial_trace(self.W, dims4, [3]), cp.kron(self.W0, np.eye(4)), True),
                upper_tri_eq(cp_partial_trace(self.W0, (2, 4), [1]), np.eye(2), True),
            ],
        )
        self.Om_d = cp.Parameter((64, 64), symmetric=True)
        self.Y = cp.Variable((32, 32), symmetric=True)
        self.LP = cp.Variable((2, 2), symmetric=True)
        self.prob_d = cp.Problem(
            cp.Minimize(cp.trace(self.LP)),
            [
                cp.kron(self.Y, np.eye(2)) >> self.Om_d,
                upper_tri_eq(cp_partial_trace(self.Y, (2, 4, 4), [2]), cp.kron(self.LP, np.eye(4)), True),
            ],
        )

    def solve(self, Om: np.ndarray) -> Dict[str, float]:
        assert np.max(np.abs(Om.imag)) < 1e-12
        Om_r = Om.real.copy()
        self.Om_p.value = Om_r
        self.prob_p.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        pval = float(np.trace(self.W.value @ Om_r))
        self.Om_d.value = Om_r
        self.prob_d.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
        dval = float(np.trace(self.LP.value))
        return {"primal": pval, "dual": dval, "gap": dval - pval}


# ---------------------------------------------------------------------------
# Constructive Circuit Extraction (Classes A, B, C) & Direct Kraus Simulation
# ---------------------------------------------------------------------------

def psd_sqrt_factors(M: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    H = 0.5 * (M + M.conj().T)
    vals, vecs = np.linalg.eigh(H)
    keep = vals > tol
    if not np.any(keep):
        return np.zeros((M.shape[0], 1), dtype=np.complex128)
    return vecs[:, keep] * np.sqrt(vals[keep])[None, :]


def extract_isometry_from_purifications(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    H = 0.5 * (A @ A.conj().T + B @ B.conj().T)
    vals, U = np.linalg.eigh(H)
    tol = 1e-9 * max(1.0, float(np.max(vals)))
    keep = vals > tol
    s = np.sqrt(vals[keep])
    Uk = U[:, keep]
    W1 = (A.conj().T @ Uk) / s[None, :]
    W2 = (B.conj().T @ Uk) / s[None, :]
    d_A, r = W1.shape
    d_B = W2.shape[0]
    if d_A == r:
        return W2.conj() @ W1.T
    u1, _, _ = np.linalg.svd(W1.conj(), full_matrices=True)
    W1_perp = u1[:, r:]
    W2_ext = np.vstack([W2.conj(), np.zeros((max(0, d_A - d_B), r), dtype=np.complex128)])
    u2, _, _ = np.linalg.svd(W2_ext, full_matrices=True)
    W2_perp = u2[:, r : r + (d_A - r)]
    return W2_ext @ W1.T + W2_perp @ W1_perp.conj().T


def reconstruct_and_simulate_parallel(W: np.ndarray, v: float) -> Dict[str, Any]:
    """Reconstruct explicit parallel circuit V_pre: P -> I1 I2 E, V_post: O1 O2 E -> F E_F."""
    W0 = partial_trace_np(W, DIMS, [2, 4, 5]) / 4.0  # (P, I1, I2), 8x8
    L0 = psd_sqrt_factors(W0, tol=1e-9)  # (8, d_E)
    d_E = L0.shape[1]
    V_pre = L0.reshape(2, 4, d_E).transpose(1, 2, 0).reshape(4 * d_E, 2)  # P -> (I1, I2, E)
    iso_pre_err = float(np.max(np.abs(V_pre.conj().T @ V_pre - I2)))

    # Canonical purification of Tr_F(W) = W0_(P,I1,I2) \otimes I_(O1,O2) on S=(P,I1,O1,I2,O2) x (O1',O2',E)
    A_F = np.zeros((32, 4 * d_E), dtype=np.complex128)
    for p in range(2):
        for i1 in range(2):
            for o1 in range(2):
                for i2 in range(2):
                    for o2 in range(2):
                        s_idx = (p << 4) | (i1 << 3) | (o1 << 2) | (i2 << 1) | o2
                        for e in range(d_E):
                            A_F[s_idx, ((o1 << 1) | o2) * d_E + e] = L0[(p << 2) | (i1 << 1) | i2, e]
    L_W = psd_sqrt_factors(W, tol=1e-9)
    d_EF = max(L_W.shape[1], 2 * d_E)
    if d_EF > L_W.shape[1]:
        L_W = np.hstack([L_W, np.zeros((64, d_EF - L_W.shape[1]), dtype=np.complex128)])
    B_F = L_W.reshape(32, 2 * d_EF)
    V_post = extract_isometry_from_purifications(A_F, B_F)  # (O1, O2, E) -> (F, E_F)
    iso_post_err = float(np.max(np.abs(V_post.conj().T @ V_post - np.eye(4 * d_E))))

    # Direct Kraus simulation on exact 24-element Clifford 3-design!
    cliff = single_qubit_clifford_su2()
    I_E = np.eye(d_E, dtype=np.complex128)
    fid_sum = 0.0
    max_tp_err = 0.0
    for U in cliff:
        ks = kraus_depol_unitary(U, v)
        J_EU = np.zeros((4, 4), dtype=np.complex128)
        tp_sum = np.zeros((2, 2), dtype=np.complex128)
        for K1 in ks:
            for K2 in ks:
                M_tot = V_post @ (np.kron(np.kron(K1, K2), I_E) @ V_pre)
                tp_sum += M_tot.conj().T @ M_tot
                M_3 = M_tot.reshape(2, d_EF, 2)
                for e_idx in range(d_EF):
                    ket = M_3[:, e_idx, :].T.reshape(4, 1)
                    J_EU += ket @ ket.conj().T
        max_tp_err = max(max_tp_err, float(np.max(np.abs(tp_sum - I2))))
        fid_sum += float(np.real(np.trace(J_EU @ choi_unitary(U.conj().T)))) / 4.0
    return {
        "class": "A", "v": v, "d_E": d_E, "d_EF": d_EF,
        "max_iso_err": max(iso_pre_err, iso_post_err), "max_tp_err": max_tp_err,
        "fid_direct": fid_sum / 24.0,
    }


def reconstruct_and_simulate_sequential(W: np.ndarray, v: float) -> Dict[str, Any]:
    """Reconstruct explicit sequential 1<2 circuit V0: P->I1 a1, V1: O1 a1->I2 a2, VF: O2 a2->F E_F."""
    W2 = partial_trace_np(W, DIMS, [4, 5]) / 2.0        # (P, I1, O1, I2)
    W1 = partial_trace_np(W2, (2, 2, 2, 2), [2, 3]) / 2.0  # (P, I1)
    L1 = psd_sqrt_factors(W1, tol=1e-9)
    d_a1 = L1.shape[1]
    V0 = L1.reshape(2, 2, d_a1).transpose(1, 2, 0).reshape(2 * d_a1, 2)
    iso0_err = float(np.max(np.abs(V0.conj().T @ V0 - I2)))

    L2 = psd_sqrt_factors(W2, tol=1e-9)
    d_a2 = max(L2.shape[1], d_a1)
    if d_a2 > L2.shape[1]:
        L2 = np.hstack([L2, np.zeros((16, d_a2 - L2.shape[1]), dtype=np.complex128)])
    A1 = np.zeros((8, 2 * d_a1), dtype=np.complex128)
    for p in range(2):
        for i1 in range(2):
            for o1 in range(2):
                for a1 in range(d_a1):
                    A1[(p << 2) | (i1 << 1) | o1, o1 * d_a1 + a1] = L1[(p << 1) | i1, a1]
    B1 = L2.reshape(8, 2 * d_a2)
    V1 = extract_isometry_from_purifications(A1, B1)
    iso1_err = float(np.max(np.abs(V1.conj().T @ V1 - np.eye(2 * d_a1))))

    # Recompute u12 from V1 * V0 for exact phase matching
    u12 = np.einsum("iacb,jbp->pjcia", V1.reshape(2, d_a2, 2, d_a1), V0.reshape(2, d_a1, 2))
    A_F = np.zeros((32, 2 * d_a2), dtype=np.complex128)
    for p in range(2):
        for i1 in range(2):
            for o1 in range(2):
                for i2 in range(2):
                    for o2 in range(2):
                        s_idx = (p << 4) | (i1 << 3) | (o1 << 2) | (i2 << 1) | o2
                        for a2 in range(d_a2):
                            A_F[s_idx, o2 * d_a2 + a2] = u12[p, i1, o1, i2, a2]
    L_W = psd_sqrt_factors(W, tol=1e-9)
    d_EF = max(L_W.shape[1], d_a2)
    if d_EF > L_W.shape[1]:
        L_W = np.hstack([L_W, np.zeros((64, d_EF - L_W.shape[1]), dtype=np.complex128)])
    B_F = L_W.reshape(32, 2 * d_EF)
    VF = extract_isometry_from_purifications(A_F, B_F)
    isoF_err = float(np.max(np.abs(VF.conj().T @ VF - np.eye(2 * d_a2))))

    # Direct Kraus simulation on exact 24-element Clifford 3-design!
    cliff = single_qubit_clifford_su2()
    I_a1 = np.eye(d_a1, dtype=np.complex128)
    I_a2 = np.eye(d_a2, dtype=np.complex128)
    fid_sum = 0.0
    max_tp_err = 0.0
    for U in cliff:
        ks = kraus_depol_unitary(U, v)
        J_EU = np.zeros((4, 4), dtype=np.complex128)
        tp_sum = np.zeros((2, 2), dtype=np.complex128)
        for K1 in ks:
            mid = V1 @ (np.kron(K1, I_a1) @ V0)
            for K2 in ks:
                M_tot = VF @ (np.kron(K2, I_a2) @ mid)
                tp_sum += M_tot.conj().T @ M_tot
                M_3 = M_tot.reshape(2, d_EF, 2)
                for e_idx in range(d_EF):
                    ket = M_3[:, e_idx, :].T.reshape(4, 1)
                    J_EU += ket @ ket.conj().T
        max_tp_err = max(max_tp_err, float(np.max(np.abs(tp_sum - I2))))
        fid_sum += float(np.real(np.trace(J_EU @ choi_unitary(U.conj().T)))) / 4.0
    return {
        "class": "B", "v": v, "d_a1": d_a1, "d_a2": d_a2, "d_EF": d_EF,
        "max_iso_err": max(iso0_err, iso1_err, isoF_err), "max_tp_err": max_tp_err,
        "fid_direct": fid_sum / 24.0,
    }


def reconstruct_and_simulate_QCQC(
    W: np.ndarray, W12: np.ndarray, W21: np.ndarray, We1: np.ndarray, We2: np.ndarray, v: float
) -> Dict[str, Any]:
    L_e1 = psd_sqrt_factors(We1, tol=1e-9)
    L_e2 = psd_sqrt_factors(We2, tol=1e-9)
    d_a1 = max(L_e1.shape[1], L_e2.shape[1])
    if L_e1.shape[1] < d_a1:
        L_e1 = np.hstack([L_e1, np.zeros((4, d_a1 - L_e1.shape[1]), dtype=np.complex128)])
    if L_e2.shape[1] < d_a1:
        L_e2 = np.hstack([L_e2, np.zeros((4, d_a1 - L_e2.shape[1]), dtype=np.complex128)])

    V0_1 = L_e1.reshape(2, 2, d_a1).transpose(1, 2, 0).reshape(2 * d_a1, 2)
    V0_2 = L_e2.reshape(2, 2, d_a1).transpose(1, 2, 0).reshape(2 * d_a1, 2)
    iso0_err = float(np.max(np.abs(V0_1.conj().T @ V0_1 + V0_2.conj().T @ V0_2 - I2)))

    L_12 = psd_sqrt_factors(W12, tol=1e-9)
    W21_reord = permute_subsystems_matrix(W21, (2, 2, 2, 2), (0, 2, 3, 1))
    L_21 = psd_sqrt_factors(W21_reord, tol=1e-9)
    d_a2 = max(L_12.shape[1], L_21.shape[1], d_a1)

    L_12_pad = np.hstack([L_12, np.zeros((16, d_a2 - L_12.shape[1]), dtype=np.complex128)]) if d_a2 > L_12.shape[1] else L_12
    L_21_pad = np.hstack([L_21, np.zeros((16, d_a2 - L_21.shape[1]), dtype=np.complex128)]) if d_a2 > L_21.shape[1] else L_21

    A1 = np.zeros((8, 2 * d_a1), dtype=np.complex128)
    A2 = np.zeros((8, 2 * d_a1), dtype=np.complex128)
    for p in range(2):
        for i in range(2):
            for o in range(2):
                for a1 in range(d_a1):
                    A1[(p << 2) | (i << 1) | o, o * d_a1 + a1] = L_e1[(p << 1) | i, a1]
                    A2[(p << 2) | (i << 1) | o, o * d_a1 + a1] = L_e2[(p << 1) | i, a1]
    V12 = extract_isometry_from_purifications(A1, L_12_pad.reshape(8, 2 * d_a2))
    V21 = extract_isometry_from_purifications(A2, L_21_pad.reshape(8, 2 * d_a2))
    iso12_err = float(np.max(np.abs(V12.conj().T @ V12 - np.eye(2 * d_a1))))
    iso21_err = float(np.max(np.abs(V21.conj().T @ V21 - np.eye(2 * d_a1))))

    u12 = np.einsum("iacb,jbp->pjcia", V12.reshape(2, d_a2, 2, d_a1), V0_1.reshape(2, d_a1, 2))
    u21 = np.einsum("iacb,jbp->pijca", V21.reshape(2, d_a2, 2, d_a1), V0_2.reshape(2, d_a1, 2))

    A_F = np.zeros((32, 4 * d_a2), dtype=np.complex128)
    for p in range(2):
        for i1 in range(2):
            for o1 in range(2):
                for i2 in range(2):
                    for o2 in range(2):
                        s_idx = (p << 4) | (i1 << 3) | (o1 << 2) | (i2 << 1) | o2
                        for a2 in range(d_a2):
                            A_F[s_idx, o2 * d_a2 + a2] = u12[p, i1, o1, i2, a2]
                            A_F[s_idx, 2 * d_a2 + o1 * d_a2 + a2] = u21[p, i1, i2, o2, a2]

    L_W = psd_sqrt_factors(W, tol=1e-9)
    d_EF = max(L_W.shape[1], 2 * d_a2)
    if d_EF > L_W.shape[1]:
        L_W = np.hstack([L_W, np.zeros((64, d_EF - L_W.shape[1]), dtype=np.complex128)])
    V_F = extract_isometry_from_purifications(A_F, L_W.reshape(32, 2 * d_EF))
    isoF_err = float(np.max(np.abs(V_F.conj().T @ V_F - np.eye(4 * d_a2))))
    VF_12 = V_F[:, : 2 * d_a2]
    VF_21 = V_F[:, 2 * d_a2 :]

    # Direct Kraus simulation on exact 24-element Clifford 3-design
    cliff = single_qubit_clifford_su2()
    I_a1 = np.eye(d_a1, dtype=np.complex128)
    I_a2 = np.eye(d_a2, dtype=np.complex128)
    fid_sum = 0.0
    max_tp_err = 0.0
    for U in cliff:
        ks = kraus_depol_unitary(U, v)
        J_EU = np.zeros((4, 4), dtype=np.complex128)
        tp_sum = np.zeros((2, 2), dtype=np.complex128)
        for K1 in ks:
            K1_a1, K1_a2 = np.kron(K1, I_a1), np.kron(K1, I_a2)
            mid12 = V12 @ (K1_a1 @ V0_1)
            for K2 in ks:
                M_tot = VF_12 @ (np.kron(K2, I_a2) @ mid12) + VF_21 @ (K1_a2 @ (V21 @ (np.kron(K2, I_a1) @ V0_2)))
                tp_sum += M_tot.conj().T @ M_tot
                M_3 = M_tot.reshape(2, d_EF, 2)
                for e_idx in range(d_EF):
                    ket = M_3[:, e_idx, :].T.reshape(4, 1)
                    J_EU += ket @ ket.conj().T
        max_tp_err = max(max_tp_err, float(np.max(np.abs(tp_sum - I2))))
        fid_sum += float(np.real(np.trace(J_EU @ choi_unitary(U.conj().T)))) / 4.0

    # Operator-Schmidt spectrum of intermediate isometry V12: (O1, a1) -> (I2, a2)
    V12_op = V12.reshape(2, d_a2, 2, d_a1).transpose(0, 2, 1, 3).reshape(4, d_a2 * d_a1)
    s_V12 = np.linalg.svd(V12_op, compute_uv=False)
    s_V12 = s_V12 / np.linalg.norm(s_V12)

    return {
        "class": "C", "v": v, "d_a1": d_a1, "d_a2": d_a2, "d_EF": d_EF,
        "max_iso_err": max(iso0_err, iso12_err, iso21_err, isoF_err),
        "max_tp_err": max_tp_err,
        "fid_direct": fid_sum / 24.0,
        "V12_op_schmidt": [float(x) for x in s_V12],
    }


def main():
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: float(val) for k, val in r.items() if not k.startswith("status_")})

    print("=== 1. BARE QUANTUM SWITCH + ARBITRARY PRE/POST + SIDE MEMORY (ALL 15 v) ===")
    qs_solver = CompiledQSWrapper()
    RY_pi = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
    qs_rows = []
    for r in rows_15:
        v = r["v"]
        rb = qs_solver.solve(build_omega_qs(v, I2, I2))
        entry = {
            "v": v,
            "F_A": r["F_A_primal"],
            "F_B": r["F_B_primal"],
            "F_C": r["F_C_primal"],
            "F_D": r["F_D_primal"],
            "F_QS_bare": rb["primal"],
            "F_QS_bare_dual": rb["dual"],
            "F_QS_bare_gap": rb["gap"],
            "A_minus_QS_bare": r["F_A_primal"] - rb["primal"],
            "C_minus_QS_bare": r["F_C_primal"] - rb["primal"],
        }
        if v in (0.05, 0.25, 0.5, 0.75, 1.0):
            rYY = qs_solver.solve(build_omega_qs(v, RY_pi, RY_pi))
            rIY = qs_solver.solve(build_omega_qs(v, I2, RY_pi))
            entry["F_QS_YY"] = rYY["primal"]
            entry["F_QS_IY"] = rIY["primal"]
            extra = f" | QS(Y,Y)={rYY['primal']:.8f} QS(I,Y)={rIY['primal']:.8f}"
        else:
            entry["F_QS_YY"] = ""
            entry["F_QS_IY"] = ""
            extra = ""
        qs_rows.append(entry)
        print(
            f"  v={v:6.4f} | BareQS={rb['primal']:.10f} (gap={rb['gap']:+.1e}) | "
            f"A={r['F_A_primal']:.10f}  B={r['F_B_primal']:.10f}  C={r['F_C_primal']:.10f} | "
            f"A-QS={entry['A_minus_QS_bare']:+.4f}  C-QS={entry['C_minus_QS_bare']:+.4f}{extra}"
        )

    csv_qs = os.path.join(DATA_DIR, "quantum_switch_comparison.csv")
    with open(csv_qs, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qs_rows[0].keys()))
        w.writeheader()
        w.writerows(qs_rows)
    print(f"Saved {csv_qs}.")

    print("\n=== 2. CONSTRUCTIVE CIRCUIT EXTRACTION & DIRECT KRAUS SIMULATION (A, B, C) ===")
    npz = np.load(os.path.join(DATA_DIR, "optimal_W_matrices.npz"))
    circ_results = []
    for tag, v in [("v0100", 0.1), ("v0250", 0.25), ("v0500", 0.5), ("v0750", 0.75), ("v0900", 0.9), ("v1000", 1.0)]:
        row_ref = next(r for r in rows_15 if abs(r["v"] - v) < 1e-12)
        resA = reconstruct_and_simulate_parallel(npz[f"W_A_{tag}"], v)
        resB = reconstruct_and_simulate_sequential(npz[f"W_B_{tag}"], v)
        resC = reconstruct_and_simulate_QCQC(
            npz[f"W_C_{tag}"], npz[f"W12_C_{tag}"], npz[f"W21_C_{tag}"],
            npz[f"We1_C_{tag}"], npz[f"We2_C_{tag}"], v,
        )
        resA["err_vs_SDP"] = resA["fid_direct"] - row_ref["F_A_primal"]
        resB["err_vs_SDP"] = resB["fid_direct"] - row_ref["F_B_primal"]
        resC["err_vs_SDP"] = resC["fid_direct"] - row_ref["F_C_primal"]
        resC["direct_C_minus_B"] = resC["fid_direct"] - resB["fid_direct"]
        circ_results.append({"v": v, "A": resA, "B": resB, "C": resC})
        print(
            f"  v={v:4.2f} | "
            f"A: direct={resA['fid_direct']:.10f} (err={resA['err_vs_SDP']:+.1e}, dE={resA['d_E']}, iso={resA['max_iso_err']:.1e}) | "
            f"B: direct={resB['fid_direct']:.10f} (err={resB['err_vs_SDP']:+.1e}, da=({resB['d_a1']},{resB['d_a2']}), iso={resB['max_iso_err']:.1e}) | "
            f"C: direct={resC['fid_direct']:.10f} (err={resC['err_vs_SDP']:+.1e}, da=({resC['d_a1']},{resC['d_a2']}), iso={resC['max_iso_err']:.1e}, C-B={resC['direct_C_minus_B']:+.3e})"
        )
        print(f"         V12 operator-Schmidt spectrum (for this dilation): {np.round(resC['V12_op_schmidt'], 4)}")

    with open(os.path.join(DATA_DIR, "circuit_reconstruction_summary.json"), "w") as f:
        json.dump(circ_results, f, indent=2)
    print("Saved circuit_reconstruction_summary.json.")


if __name__ == "__main__":
    main()
