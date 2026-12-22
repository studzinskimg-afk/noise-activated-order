"""
Unreduced 64x64 Semidefinite Programmes (Primal AND Explicit Standalone Dual)
for all four higher-order operation classes:
  A: Parallel quantum strategies (W_par)
  B: Sequential strategies with definite causal order (W_seq, 1 < 2, plus QC-CC check)
  C: Quantum circuits with quantum control of causal order (W_QC-QC),
     Wechs et al. (PRX Quantum 2, 030335, 2021) Prop. 7
     + Erratum (PRX Quantum 4, 030901, 2023) explicitly enforcing W >= 0.
  D: General deterministic higher-order operations (process matrices with open P, F).

NO symmetry reduction (no SU(2), no permutation reduction) is used anywhere in this file.
Linear equalities are written in full-row-rank form (upper-triangular entries for
symmetric/Hermitian matrix equalities, and exact orthogonal Pauli-basis characterization
for Class D) to ensure well-conditioned interior-point KKT systems; every trace-and-replace
residual is independently verified directly in full 64x64 numpy arithmetic.

Because Omega(v) and all linear constraint maps are real-valued, for any complex
Hermitian feasible W, Re(W) = (W + W^*)/2 is also feasible with identical objective;
thus real-symmetric W in S_+^{64} and complex-Hermitian W in H_+^{64} have strictly
identical optimal values. Both modes are supported and cross-verified.
"""

from __future__ import annotations
import time
from typing import Dict, Any, Sequence, Tuple, List
import numpy as np
import scipy.sparse as sp
import cvxpy as cp

from choi_and_haar import (
    DIMS,
    I2, SX, SY, SZ,
    partial_trace_np,
    trace_and_replace_np,
    permute_subsystems_matrix,
    omega_operator,
    build_A_terms_exact_hopf,
)

PAULIS = (I2, SX, SY, SZ)


# ---------------------------------------------------------------------------
# Linear operator helpers (full row rank, zero redundancy)
# ---------------------------------------------------------------------------

def perm_matrix(dims: Sequence[int], perm: Sequence[int]) -> np.ndarray:
    d_tot = int(np.prod(dims))
    new_dims = [dims[p] for p in perm]
    P = np.zeros((d_tot, d_tot), dtype=np.float64)
    for idx in range(d_tot):
        multi = np.unravel_index(idx, dims)
        new_multi = tuple(multi[p] for p in perm)
        new_idx = int(np.ravel_multi_index(new_multi, new_dims))
        P[new_idx, idx] = 1.0
    return P


def cp_partial_trace(X: cp.Expression, dims: Sequence[int], trace_out: Sequence[int]) -> cp.Expression:
    cur_dims = list(dims)
    expr = X
    for idx in sorted(trace_out, reverse=True):
        expr = cp.partial_trace(expr, cur_dims, axis=idx)
        cur_dims.pop(idx)
    return expr


def cp_tensor_eye_at(
    X: cp.Expression,
    x_dims: Sequence[int],
    x_positions: Sequence[int],
    full_dims: Sequence[int],
) -> cp.Expression:
    n = len(full_dims)
    x_pos = list(x_positions)
    rem_pos = [i for i in range(n) if i not in x_pos]
    d_rem = int(np.prod([full_dims[i] for i in rem_pos])) if rem_pos else 1
    if d_rem == 1:
        kron_expr = X
        cur_order = x_pos
    else:
        kron_expr = cp.kron(X, np.eye(d_rem))
        cur_order = x_pos + rem_pos
    cur_dims = [full_dims[i] for i in cur_order]
    inv_perm = [cur_order.index(i) for i in range(n)]
    if inv_perm == list(range(n)):
        return kron_expr
    P = sp.csr_matrix(perm_matrix(cur_dims, inv_perm))
    return P @ kron_expr @ P.T


def upper_tri_eq(A: cp.Expression, B: cp.Expression, real_sym: bool) -> cp.Constraint:
    """
    Full-row-rank equality constraint between two n x n symmetric/Hermitian matrices
    by equating only the upper triangle (including diagonal).
    """
    n = A.shape[0]
    iu = np.triu_indices(n)
    if real_sym:
        return A[iu] == B[iu]
    # For complex Hermitian: diag real, strictly upper complex
    return A[iu] == B[iu]


def min_eig_herm(M: np.ndarray) -> float:
    H = 0.5 * (M + M.conj().T)
    return float(np.linalg.eigvalsh(H)[0])


def solver_kwargs(solver_name: str) -> Dict[str, Any]:
    if solver_name == "CLARABEL":
        return dict(
            solver=cp.CLARABEL,
            tol_gap_abs=1e-11,
            tol_gap_rel=1e-11,
            tol_feas=1e-11,
            max_iter=500,
        )
    elif solver_name == "CVXOPT":
        return dict(
            solver=cp.CVXOPT,
            abstol=1e-10,
            reltol=1e-10,
            feastol=1e-10,
            max_iters=300,
        )
    elif solver_name == "SCS":
        return dict(
            solver=cp.SCS,
            eps=1e-9,
            max_iters=25000,
        )
    raise ValueError(f"Unsupported solver: {solver_name}")


def make_psd_var(n: int, real_sym: bool) -> cp.Variable:
    if real_sym:
        return cp.Variable((n, n), symmetric=True)
    return cp.Variable((n, n), hermitian=True)


def make_herm_var(n: int, real_sym: bool) -> cp.Variable:
    if real_sym:
        return cp.Variable((n, n), symmetric=True)
    return cp.Variable((n, n), hermitian=True)


# ---------------------------------------------------------------------------
# Exact orthogonal Pauli basis for Class D forbidden subspace on (P, I1, O1, I2, O2)
# ---------------------------------------------------------------------------

_CLASS_D_CACHE: Dict[bool, Tuple[sp.csr_matrix, np.ndarray, List[np.ndarray]]] = {}


def get_class_D_pauli_constraints(real_sym: bool) -> Tuple[sp.csr_matrix, np.ndarray, List[np.ndarray]]:
    """
    Construct exact, linearly independent, pairwise-orthogonal Pauli-string
    constraints for W_noF = Tr_F(W) on (P:0, I1:1, O1:2, I2:3, O2:4):
      Forbidden strings (a_P, a_I1, a_O1, a_I2, a_O2) in {0,1,2,3}^5:
        1) a_O1 != 0 and a_O2 != 0                           (576 complex / 292 real)
        2) a_O1 != 0 and a_I2 == 0 and a_O2 == 0             ( 48 complex /  26 real)
        3) a_O2 != 0 and a_I1 == 0 and a_O1 == 0             ( 48 complex /  26 real)
        4) a_P  != 0 and a_I1 == a_O1 == a_I2 == a_O2 == 0   (  3 complex /   2 real)
      Plus normalization:
        0) (0, 0, 0, 0, 0): Tr(W_noF) == 8.

    Returns:
      - A_mat: sparse matrix mapping vec(W_noF) (Fortran/column-major order matching cp.vec)
               to [Tr(P_k W_noF)] for all forbidden+norm Pauli strings (real rows if real_sym).
      - b_vec: RHS vector ([8.0, 0, 0, ...]).
      - forbidden_ops: list of 32x32 Pauli matrices for the forbidden strings (for Dual D).
    """
    if real_sym in _CLASS_D_CACHE:
        return _CLASS_D_CACHE[real_sym]

    rows = []
    rhs = []
    forbidden_ops = []

    # Normalization: I_32 -> Tr(I_32 W_noF) = 8
    I32 = np.eye(32, dtype=np.float64 if real_sym else np.complex128)
    rows.append(I32.reshape(-1, order="F"))
    rhs.append(8.0)

    for aP in range(4):
        for aI1 in range(4):
            for aO1 in range(4):
                for aI2 in range(4):
                    for aO2 in range(4):
                        is_forb = (
                            (aO1 != 0 and aO2 != 0)
                            or (aO1 != 0 and aI2 == 0 and aO2 == 0)
                            or (aO2 != 0 and aI1 == 0 and aO1 == 0)
                            or (aP != 0 and aI1 == 0 and aO1 == 0 and aI2 == 0 and aO2 == 0)
                        )
                        if not is_forb:
                            continue
                        nY = (aP == 2) + (aI1 == 2) + (aO1 == 2) + (aI2 == 2) + (aO2 == 2)
                        if real_sym and (nY % 2 == 1):
                            # Purely imaginary antisymmetric Pauli string has Tr(P W) == 0 identically for real symmetric W
                            continue
                        P = PAULIS[aP]
                        for idx in (aI1, aO1, aI2, aO2):
                            P = np.kron(P, PAULIS[idx])
                        if real_sym:
                            assert np.max(np.abs(P.imag)) < 1e-14
                            P_use = P.real.copy()
                        else:
                            P_use = P.copy()
                        forbidden_ops.append(P_use)
                        # Tr(P W) = sum_{ij} P_{ji} W_{ij} = vec(P^T) . vec(W) = vec(P^*) . vec(W)
                        rows.append(P_use.conj().reshape(-1, order="F"))
                        rhs.append(0.0)

    A_mat = sp.csr_matrix(np.vstack(rows))
    b_vec = np.array(rhs, dtype=np.float64)
    _CLASS_D_CACHE[real_sym] = (A_mat, b_vec, forbidden_ops)
    return A_mat, b_vec, forbidden_ops


# ---------------------------------------------------------------------------
# Class A: Parallel Strategies
# ---------------------------------------------------------------------------

def solve_class_A(
    Omega: np.ndarray,
    solver_name: str = "CLARABEL",
    solve_dual: bool = True,
    real_sym: bool = True,
) -> Dict[str, Any]:
    Om = Omega.real.copy() if real_sym else Omega.copy()
    t0 = time.perf_counter()
    dims_noF = (2, 2, 2, 2, 2)
    W = make_psd_var(64, real_sym)
    W0 = make_psd_var(8, real_sym)

    c_trF = upper_tri_eq(
        cp_partial_trace(W, DIMS, [5]),
        cp_tensor_eye_at(W0, (2, 2, 2), [0, 1, 3], dims_noF),
        real_sym,
    )
    c_trP = upper_tri_eq(cp_partial_trace(W0, (2, 2, 2), [1, 2]), np.eye(2), real_sym)
    obj = cp.trace(W @ Om) if real_sym else cp.real(cp.trace(W @ Om))
    prob = cp.Problem(cp.Maximize(obj), [W >> 0, W0 >> 0, c_trF, c_trP])
    prob.solve(**solver_kwargs(solver_name))
    t_primal = time.perf_counter() - t0

    Wv = W.value
    W0v = W0.value
    primal_val = float(np.real(np.trace(Wv @ Omega)))
    W_noF = partial_trace_np(Wv, DIMS, [5])
    W0_emb = permute_subsystems_matrix(
        np.kron(W0v, np.eye(4, dtype=Wv.dtype)), (2, 2, 2, 2, 2), (0, 1, 3, 2, 4)
    )
    res_trF = float(np.max(np.abs(W_noF - W0_emb)))
    res_trP = float(np.max(np.abs(partial_trace_np(W0v, (2, 2, 2), [1, 2]) - np.eye(2))))
    out: Dict[str, Any] = {
        "class": "A",
        "solver": solver_name,
        "real_sym": real_sym,
        "status": prob.status,
        "primal_obj": primal_val,
        "primal_min_eig": min(min_eig_herm(Wv), min_eig_herm(W0v)),
        "primal_max_res": max(res_trF, res_trP),
        "primal_res_detail": {"trF": res_trF, "trP": res_trP},
        "primal_time_s": t_primal,
        "W": Wv,
        "W0": W0v,
    }

    if solve_dual:
        td0 = time.perf_counter()
        Y = make_herm_var(32, real_sym)
        LP = make_herm_var(2, real_sym)
        d_c1 = cp.kron(Y, np.eye(2)) >> Om
        d_c2 = upper_tri_eq(cp_partial_trace(Y, dims_noF, [2, 4]), cp.kron(LP, np.eye(4)), real_sym)
        dobj = cp.trace(LP) if real_sym else cp.real(cp.trace(LP))
        dprob = cp.Problem(cp.Minimize(dobj), [d_c1, d_c2])
        dprob.solve(**solver_kwargs(solver_name))
        t_dual = time.perf_counter() - td0

        Yv, LPv = Y.value, LP.value
        dual_val = float(np.real(np.trace(LPv)))
        out.update({
            "dual_status": dprob.status,
            "dual_obj": dual_val,
            "gap": dual_val - primal_val,
            "dual_min_eig": min_eig_herm(np.kron(Yv, np.eye(2)) - Omega),
            "dual_max_res": float(np.max(np.abs(partial_trace_np(Yv, dims_noF, [2, 4]) - np.kron(LPv, np.eye(4))))),
            "dual_time_s": t_dual,
            "Y_dual": Yv,
            "LP_dual": LPv,
        })
    return out


# ---------------------------------------------------------------------------
# Class B: Sequential Strategies (1 < 2)
# ---------------------------------------------------------------------------

def solve_class_B(
    Omega: np.ndarray,
    solver_name: str = "CLARABEL",
    solve_dual: bool = True,
    real_sym: bool = True,
) -> Dict[str, Any]:
    Om = Omega.real.copy() if real_sym else Omega.copy()
    t0 = time.perf_counter()
    dims_noF = (2, 2, 2, 2, 2)
    W = make_psd_var(64, real_sym)
    W2 = make_psd_var(16, real_sym)
    W1 = make_psd_var(4, real_sym)

    c_trF = upper_tri_eq(cp_partial_trace(W, DIMS, [5]), cp.kron(W2, np.eye(2)), real_sym)
    c_trI2 = upper_tri_eq(cp_partial_trace(W2, (2, 2, 2, 2), [3]), cp.kron(W1, np.eye(2)), real_sym)
    c_trI1 = upper_tri_eq(cp_partial_trace(W1, (2, 2), [1]), np.eye(2), real_sym)
    obj = cp.trace(W @ Om) if real_sym else cp.real(cp.trace(W @ Om))
    prob = cp.Problem(cp.Maximize(obj), [W >> 0, W2 >> 0, W1 >> 0, c_trF, c_trI2, c_trI1])
    prob.solve(**solver_kwargs(solver_name))
    t_primal = time.perf_counter() - t0

    Wv, W2v, W1v = W.value, W2.value, W1.value
    primal_val = float(np.real(np.trace(Wv @ Omega)))
    res_trF = float(np.max(np.abs(partial_trace_np(Wv, DIMS, [5]) - np.kron(W2v, np.eye(2)))))
    res_trI2 = float(np.max(np.abs(partial_trace_np(W2v, (2, 2, 2, 2), [3]) - np.kron(W1v, np.eye(2)))))
    res_trI1 = float(np.max(np.abs(partial_trace_np(W1v, (2, 2), [1]) - np.eye(2))))
    out: Dict[str, Any] = {
        "class": "B",
        "solver": solver_name,
        "real_sym": real_sym,
        "status": prob.status,
        "primal_obj": primal_val,
        "primal_min_eig": min(min_eig_herm(Wv), min_eig_herm(W2v), min_eig_herm(W1v)),
        "primal_max_res": max(res_trF, res_trI2, res_trI1),
        "primal_res_detail": {"trF": res_trF, "trI2": res_trI2, "trI1": res_trI1},
        "primal_time_s": t_primal,
        "W": Wv,
        "W2": W2v,
        "W1": W1v,
    }

    if solve_dual:
        td0 = time.perf_counter()
        Y2 = make_herm_var(32, real_sym)
        Y1 = make_herm_var(8, real_sym)
        LP = make_herm_var(2, real_sym)
        d_c1 = cp.kron(Y2, np.eye(2)) >> Om
        d_c2 = upper_tri_eq(cp_partial_trace(Y2, dims_noF, [4]), cp.kron(Y1, np.eye(2)), real_sym)
        d_c3 = upper_tri_eq(cp_partial_trace(Y1, (2, 2, 2), [2]), cp.kron(LP, np.eye(2)), real_sym)
        dobj = cp.trace(LP) if real_sym else cp.real(cp.trace(LP))
        dprob = cp.Problem(cp.Minimize(dobj), [d_c1, d_c2, d_c3])
        dprob.solve(**solver_kwargs(solver_name))
        t_dual = time.perf_counter() - td0

        Y2v, Y1v, LPv = Y2.value, Y1.value, LP.value
        dual_val = float(np.real(np.trace(LPv)))
        r1 = float(np.max(np.abs(partial_trace_np(Y2v, dims_noF, [4]) - np.kron(Y1v, np.eye(2)))))
        r2 = float(np.max(np.abs(partial_trace_np(Y1v, (2, 2, 2), [2]) - np.kron(LPv, np.eye(2)))))
        out.update({
            "dual_status": dprob.status,
            "dual_obj": dual_val,
            "gap": dual_val - primal_val,
            "dual_min_eig": min_eig_herm(np.kron(Y2v, np.eye(2)) - Omega),
            "dual_max_res": max(r1, r2),
            "dual_time_s": t_dual,
            "Y2_dual": Y2v,
            "Y1_dual": Y1v,
            "LP_dual": LPv,
        })
    return out


# ---------------------------------------------------------------------------
# Class C: QC-QC (Wechs et al. 2021 Prop. 7 + 2023 Erratum)
# ---------------------------------------------------------------------------

def solve_class_C(
    Omega: np.ndarray,
    solver_name: str = "CLARABEL",
    solve_dual: bool = True,
    real_sym: bool = True,
) -> Dict[str, Any]:
    Om = Omega.real.copy() if real_sym else Omega.copy()
    t0 = time.perf_counter()
    dims_noF = (2, 2, 2, 2, 2)
    W = make_psd_var(64, real_sym)
    W_12 = make_psd_var(16, real_sym)  # (P, I1, O1, I2)
    W_21 = make_psd_var(16, real_sym)  # (P, I1, I2, O2)
    W_e1 = make_psd_var(4, real_sym)   # (P, I1)
    W_e2 = make_psd_var(4, real_sym)   # (P, I2)

    emb_12 = cp.kron(W_12, np.eye(2))
    emb_21 = cp_tensor_eye_at(W_21, (2, 2, 2, 2), [0, 1, 3, 4], dims_noF)

    c_trF = upper_tri_eq(cp_partial_trace(W, DIMS, [5]), emb_12 + emb_21, real_sym)
    c_12 = upper_tri_eq(cp_partial_trace(W_12, (2, 2, 2, 2), [3]), cp.kron(W_e1, np.eye(2)), real_sym)
    c_21 = upper_tri_eq(cp_partial_trace(W_21, (2, 2, 2, 2), [1]), cp.kron(W_e2, np.eye(2)), real_sym)
    c_init = upper_tri_eq(
        cp_partial_trace(W_e1, (2, 2), [1]) + cp_partial_trace(W_e2, (2, 2), [1]),
        np.eye(2),
        real_sym,
    )

    obj = cp.trace(W @ Om) if real_sym else cp.real(cp.trace(W @ Om))
    prob = cp.Problem(
        cp.Maximize(obj),
        [W >> 0, W_12 >> 0, W_21 >> 0, W_e1 >> 0, W_e2 >> 0, c_trF, c_12, c_21, c_init],
    )
    prob.solve(**solver_kwargs(solver_name))
    t_primal = time.perf_counter() - t0

    Wv, W12v, W21v, We1v, We2v = W.value, W_12.value, W_21.value, W_e1.value, W_e2.value
    primal_val = float(np.real(np.trace(Wv @ Omega)))
    emb_21_np = permute_subsystems_matrix(
        np.kron(W21v, np.eye(2, dtype=Wv.dtype)), (2, 2, 2, 2, 2), (0, 1, 4, 2, 3)
    )
    res_trF = float(np.max(np.abs(partial_trace_np(Wv, DIMS, [5]) - (np.kron(W12v, np.eye(2)) + emb_21_np))))
    res_12 = float(np.max(np.abs(partial_trace_np(W12v, (2, 2, 2, 2), [3]) - np.kron(We1v, np.eye(2)))))
    res_21 = float(np.max(np.abs(partial_trace_np(W21v, (2, 2, 2, 2), [1]) - np.kron(We2v, np.eye(2)))))
    res_init = float(np.max(np.abs(partial_trace_np(We1v, (2, 2), [1]) + partial_trace_np(We2v, (2, 2), [1]) - np.eye(2))))
    out: Dict[str, Any] = {
        "class": "C",
        "solver": solver_name,
        "real_sym": real_sym,
        "status": prob.status,
        "primal_obj": primal_val,
        "primal_min_eig": min(
            min_eig_herm(Wv), min_eig_herm(W12v), min_eig_herm(W21v),
            min_eig_herm(We1v), min_eig_herm(We2v),
        ),
        "primal_max_res": max(res_trF, res_12, res_21, res_init),
        "primal_res_detail": {"trF": res_trF, "c12": res_12, "c21": res_21, "init": res_init},
        "primal_time_s": t_primal,
        "W": Wv,
        "W_12": W12v,
        "W_21": W21v,
        "W_e1": We1v,
        "W_e2": We2v,
    }

    if solve_dual:
        td0 = time.perf_counter()
        Y = make_herm_var(32, real_sym)
        Z1 = make_herm_var(8, real_sym)
        Z2 = make_herm_var(8, real_sym)
        LP = make_herm_var(2, real_sym)

        d_c1 = cp.kron(Y, np.eye(2)) >> Om
        d_c2 = cp.kron(Z1, np.eye(2)) >> cp_partial_trace(Y, dims_noF, [4])
        Z2_emb = cp_tensor_eye_at(Z2, (2, 2, 2), [0, 2, 3], (2, 2, 2, 2))
        d_c3 = Z2_emb >> cp_partial_trace(Y, dims_noF, [2])
        d_c4 = cp.kron(LP, np.eye(2)) >> cp_partial_trace(Z1, (2, 2, 2), [2])
        d_c5 = cp.kron(LP, np.eye(2)) >> cp_partial_trace(Z2, (2, 2, 2), [2])

        dobj = cp.trace(LP) if real_sym else cp.real(cp.trace(LP))
        dprob = cp.Problem(cp.Minimize(dobj), [d_c1, d_c2, d_c3, d_c4, d_c5])
        dprob.solve(**solver_kwargs(solver_name))
        t_dual = time.perf_counter() - td0

        Yv, Z1v, Z2v, LPv = Y.value, Z1.value, Z2.value, LP.value
        dual_val = float(np.real(np.trace(LPv)))
        Z2_emb_np = permute_subsystems_matrix(
            np.kron(Z2v, np.eye(2, dtype=Yv.dtype)), (2, 2, 2, 2), (0, 3, 1, 2)
        )
        dual_min_eig = min(
            min_eig_herm(np.kron(Yv, np.eye(2)) - Omega),
            min_eig_herm(np.kron(Z1v, np.eye(2)) - partial_trace_np(Yv, dims_noF, [4])),
            min_eig_herm(Z2_emb_np - partial_trace_np(Yv, dims_noF, [2])),
            min_eig_herm(np.kron(LPv, np.eye(2)) - partial_trace_np(Z1v, (2, 2, 2), [2])),
            min_eig_herm(np.kron(LPv, np.eye(2)) - partial_trace_np(Z2v, (2, 2, 2), [2])),
        )
        out.update({
            "dual_status": dprob.status,
            "dual_obj": dual_val,
            "gap": dual_val - primal_val,
            "dual_min_eig": dual_min_eig,
            "dual_max_res": 0.0,
            "dual_time_s": t_dual,
            "Y_dual": Yv,
            "Z1_dual": Z1v,
            "Z2_dual": Z2v,
            "LP_dual": LPv,
        })
    return out


# ---------------------------------------------------------------------------
# Class D: General Deterministic Process Matrices (full-rank Pauli basis)
# ---------------------------------------------------------------------------

def solve_class_D(
    Omega: np.ndarray,
    solver_name: str = "CLARABEL",
    solve_dual: bool = True,
    real_sym: bool = True,
) -> Dict[str, Any]:
    Om = Omega.real.copy() if real_sym else Omega.copy()
    t0 = time.perf_counter()
    dims_noF = (2, 2, 2, 2, 2)
    A_mat, b_vec, forbidden_ops = get_class_D_pauli_constraints(real_sym)

    W = make_psd_var(64, real_sym)
    W_noF = cp_partial_trace(W, DIMS, [5])
    c_proc = A_mat @ cp.vec(W_noF, order="F") == b_vec
    obj = cp.trace(W @ Om) if real_sym else cp.real(cp.trace(W @ Om))
    prob = cp.Problem(cp.Maximize(obj), [W >> 0, c_proc])
    prob.solve(**solver_kwargs(solver_name))
    t_primal = time.perf_counter() - t0

    Wv = W.value
    primal_val = float(np.real(np.trace(Wv @ Omega)))
    # Independently verify all four trace-and-replace process-matrix conditions!
    Wn = partial_trace_np(Wv, DIMS, [5])
    r_norm = float(np.max(np.abs(partial_trace_np(Wn, dims_noF, [1, 2, 3, 4]) - 4.0 * np.eye(2))))
    Wm1 = partial_trace_np(Wn, dims_noF, [3, 4])
    r_l1 = float(np.max(np.abs(Wm1 - trace_and_replace_np(Wm1, (2, 2, 2), [2]))))
    Wm2 = partial_trace_np(Wn, dims_noF, [1, 2])
    r_l2 = float(np.max(np.abs(Wm2 - trace_and_replace_np(Wm2, (2, 2, 2), [2]))))
    r_l12 = float(np.max(np.abs(
        Wn - (
            trace_and_replace_np(Wn, dims_noF, [2])
            + trace_and_replace_np(Wn, dims_noF, [4])
            - trace_and_replace_np(Wn, dims_noF, [2, 4])
        )
    )))
    out: Dict[str, Any] = {
        "class": "D",
        "solver": solver_name,
        "real_sym": real_sym,
        "status": prob.status,
        "primal_obj": primal_val,
        "primal_min_eig": min_eig_herm(Wv),
        "primal_max_res": max(r_norm, r_l1, r_l2, r_l12),
        "primal_res_detail": {"norm": r_norm, "loop1": r_l1, "loop2": r_l2, "loop12": r_l12},
        "primal_time_s": t_primal,
        "W": Wv,
    }

    if solve_dual:
        td0 = time.perf_counter()
        # Dual D: Y = (lam/8) I_32 + sum_{k in F} y_k P_k,  Y \otimes I_F >= Omega, min lam
        lam = cp.Variable()
        n_forb = len(forbidden_ops)
        y = cp.Variable(n_forb)
        # Build sparse matrix M_forb such that vec(Y) = (lam/8) vec(I_32) + M_forb @ y
        M_forb = sp.csc_matrix(np.column_stack([P.reshape(-1, order="F") for P in forbidden_ops]))
        I32_vec = np.eye(32).reshape(-1, order="F")
        Y_vec = (lam / 8.0) * I32_vec + M_forb @ y
        Y = cp.reshape(Y_vec, (32, 32), order="F")
        dprob = cp.Problem(cp.Minimize(lam), [cp.kron(Y, np.eye(2)) >> Om])
        dprob.solve(**solver_kwargs(solver_name))
        t_dual = time.perf_counter() - td0

        lam_v = float(lam.value)
        Yv = Y.value
        # Independently verify Y satisfies Dual D equality constraints:
        # Tr_{O2}(Y) = Z1 \otimes I_{I2}, Tr_{O1}(Z1) = LP \otimes I_{I1}, etc.
        trO2_Y = partial_trace_np(Yv, dims_noF, [4])
        trO1_Y = partial_trace_np(Yv, dims_noF, [2])
        res_d1 = float(np.max(np.abs(trO2_Y - trace_and_replace_np(trO2_Y, (2, 2, 2, 2), [3]))))
        res_d2 = float(np.max(np.abs(trO1_Y - trace_and_replace_np(trO1_Y, (2, 2, 2, 2), [1]))))
        trI2O2_Y = partial_trace_np(Yv, dims_noF, [3, 4]) / 2.0  # Z1
        trO1_Z1 = partial_trace_np(trI2O2_Y, (2, 2, 2), [2])
        res_d3 = float(np.max(np.abs(trO1_Z1 - trace_and_replace_np(trO1_Z1, (2, 2), [1]))))
        out.update({
            "dual_status": dprob.status,
            "dual_obj": lam_v,
            "gap": lam_v - primal_val,
            "dual_min_eig": min_eig_herm(np.kron(Yv, np.eye(2)) - Omega),
            "dual_max_res": max(res_d1, res_d2, res_d3),
            "dual_time_s": t_dual,
            "Y_dual": Yv,
        })
    return out


# ---------------------------------------------------------------------------
# Extra check: QC-CC (classical control of causal order)
# ---------------------------------------------------------------------------

def solve_QCCC(Omega: np.ndarray, solver_name: str = "CLARABEL", real_sym: bool = True) -> Dict[str, Any]:
    Om = Omega.real.copy() if real_sym else Omega.copy()
    dims_noF = (2, 2, 2, 2, 2)
    W1 = make_psd_var(64, real_sym)
    W2 = make_psd_var(64, real_sym)
    W_12 = make_psd_var(16, real_sym)
    W_21 = make_psd_var(16, real_sym)
    W_e1 = make_psd_var(4, real_sym)
    W_e2 = make_psd_var(4, real_sym)

    c1 = upper_tri_eq(cp_partial_trace(W1, DIMS, [5]), cp.kron(W_12, np.eye(2)), real_sym)
    c2 = upper_tri_eq(
        cp_partial_trace(W2, DIMS, [5]),
        cp_tensor_eye_at(W_21, (2, 2, 2, 2), [0, 1, 3, 4], dims_noF),
        real_sym,
    )
    c3 = upper_tri_eq(cp_partial_trace(W_12, (2, 2, 2, 2), [3]), cp.kron(W_e1, np.eye(2)), real_sym)
    c4 = upper_tri_eq(cp_partial_trace(W_21, (2, 2, 2, 2), [1]), cp.kron(W_e2, np.eye(2)), real_sym)
    c5 = upper_tri_eq(
        cp_partial_trace(W_e1, (2, 2), [1]) + cp_partial_trace(W_e2, (2, 2), [1]),
        np.eye(2),
        real_sym,
    )
    obj = cp.trace((W1 + W2) @ Om) if real_sym else cp.real(cp.trace((W1 + W2) @ Om))
    prob = cp.Problem(
        cp.Maximize(obj),
        [W1 >> 0, W2 >> 0, W_12 >> 0, W_21 >> 0, W_e1 >> 0, W_e2 >> 0, c1, c2, c3, c4, c5],
    )
    prob.solve(**solver_kwargs(solver_name))
    return {"status": prob.status, "primal_obj": float(np.real(np.trace((W1.value + W2.value) @ Omega)))}


if __name__ == "__main__":
    A_terms = build_A_terms_exact_hopf()
    for v in [0.0, 0.25, 0.5, 1.0]:
        Om = omega_operator(v, A_terms)
        rA = solve_class_A(Om)
        rB = solve_class_B(Om)
        rC = solve_class_C(Om)
        rD = solve_class_D(Om)
        rCC = solve_QCCC(Om)
        print(f"=== v = {v:.4f} (real_sym=True, CLARABEL) ===")
        for r in [rA, rB, rC, rD]:
            print(
                f"  Class {r['class']}: primal={r['primal_obj']:.12f}  dual={r['dual_obj']:.12f}  "
                f"gap={r['gap']:+.2e}  minEig(P/D)=({r['primal_min_eig']:+.1e}/{r['dual_min_eig']:+.1e})  "
                f"res(P/D)=({r['primal_max_res']:.1e}/{r['dual_max_res']:.1e})  t=({r['primal_time_s']:.2f}s/{r['dual_time_s']:.2f}s)"
            )
        print(f"  QC-CC check: {rCC['primal_obj']:.12f}  (|QC-CC - B| = {abs(rCC['primal_obj'] - rB['primal_obj']):.2e})")
