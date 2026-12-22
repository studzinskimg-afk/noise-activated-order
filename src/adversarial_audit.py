"""Numerical checks of normalisation, transposes, local channel validity,
full positivity at v=0.5, the A/C/D dual slacks, and the open-past witness.
The final two tests sample common replacement flags and two alternative
targets at v=0.5. See check_optimization.py for all four dual checks and
the supplement for proofs on the continuous parameter domain.
"""

from __future__ import annotations
import csv
import json
import math
import os
import numpy as np
import scipy.optimize as opt
import cvxpy as cp

from choi_and_haar import (
    DIMS,
    I2, SX, SY, SZ,
    choi_unitary,
    choi_depol_unitary,
    embed_three_pairs,
    partial_trace_np,
    trace_and_replace_np,
    permute_subsystems_matrix,
    single_qubit_clifford_su2,
    omega_operator,
    build_A_terms_exact_hopf,
)
from unreduced_sdps import (
    cp_partial_trace,
    cp_tensor_eye_at,
    upper_tri_eq,
    min_eig_herm,
    solve_class_A,
    solve_class_B,
    solve_class_C,
    solve_class_D,
)
from symmetry_and_analytics import schur_basis_3qubit_sympy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def random_su2(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    return np.array(
        [[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]],
        dtype=np.complex128,
    )


def random_cptp_kraus(rng: np.random.Generator, d_in: int = 2, d_out: int = 2, n_kraus: int = 3):
    """Generate a generic random NON-UNITAL CPTP channel via random Stinespring isometry."""
    M = rng.standard_normal((d_out * n_kraus, d_in)) + 1j * rng.standard_normal((d_out * n_kraus, d_in))
    Q, _ = np.linalg.qr(M, mode="reduced")  # isometric: Q^dag Q = I_{d_in}
    Q3 = Q.reshape(d_out, n_kraus, d_in)
    return [Q3[:, k, :] for k in range(n_kraus)]


def choi_from_kraus(ks):
    d_out, d_in = ks[0].shape
    J = np.zeros((d_in * d_out, d_in * d_out), dtype=np.complex128)
    for K in ks:
        ket = K.T.reshape(d_in * d_out, 1)
        J += ket @ ket.conj().T
    return J


def check_1_choi_normalisation(rng):
    print("\n--- Check 1: Choi Normalisation vs State-Level Entanglement Fidelity ---")
    Phi_plus = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2.0)
    rho_Phi = np.outer(Phi_plus, Phi_plus.conj())
    max_err = 0.0
    for _ in range(30):
        U = random_su2(rng)
        ks = random_cptp_kraus(rng, 2, 2, 4)
        J_E = choi_from_kraus(ks)
        J_Udag = choi_unitary(U.conj().T)
        F_choi = float(np.real(np.trace(J_E @ J_Udag))) / 4.0

        # Direct state-level: <Phi+| (I \otimes (U o E))(|Phi+><Phi+|) |Phi+>
        out_state = np.zeros((4, 4), dtype=np.complex128)
        for K in ks:
            op = np.kron(I2, U @ K)
            out_state += op @ rho_Phi @ op.conj().T
        F_state = float(np.real(Phi_plus.conj() @ out_state @ Phi_plus))
        max_err = max(max_err, abs(F_choi - F_state))
    print(f"  Max |F_choi - F_state_entanglement| over 30 random non-unital channels: {max_err:.2e}")
    assert max_err < 1e-14
    return {"max_err": max_err, "passed": True}


def check_2_link_product_transposes(rng):
    print("\n--- Check 2: Link-Product Transpositions on Non-Unital Channels & Combs ---")
    # Build random non-unital sequential comb: P -> I1 (E1=2), O1 E1 -> I2 (E2=2), O2 E2 -> F
    # Actually simplest explicit non-unital comb with NO memory: P -> I1, O1 -> I2, O2 -> F
    P_ks = random_cptp_kraus(rng, 2, 2, 2)
    M_ks = random_cptp_kraus(rng, 2, 2, 2)
    Q_ks = random_cptp_kraus(rng, 2, 2, 2)
    # Non-unital amplitude damping + random unitaries in slots 1 and 2
    gamma1, gamma2 = 0.37, 0.61
    U1, U2 = random_su2(rng), random_su2(rng)
    N1_ks = [
        U1 @ np.array([[1, 0], [0, math.sqrt(1 - gamma1)]], dtype=np.complex128),
        U1 @ np.array([[0, math.sqrt(gamma1)], [0, 0]], dtype=np.complex128),
    ]
    N2_ks = [
        U2 @ np.array([[1, 0], [0, math.sqrt(1 - gamma2)]], dtype=np.complex128),
        U2 @ np.array([[0, math.sqrt(gamma2)], [0, 0]], dtype=np.complex128),
    ]
    # Direct Kraus composition E = Q o N2 o M o N1 o P
    E_ks = []
    for kP in P_ks:
        for k1 in N1_ks:
            for kM in M_ks:
                for k2 in N2_ks:
                    for kQ in Q_ks:
                        E_ks.append(kQ @ k2 @ kM @ k1 @ kP)
    J_E_direct = choi_from_kraus(E_ks)

    # Link product W = J_P (P,I1) \otimes J_M (O1,I2) \otimes J_Q (O2,F)
    W = np.kron(np.kron(choi_from_kraus(P_ks), choi_from_kraus(M_ks)), choi_from_kraus(Q_ks))
    J_N1 = choi_from_kraus(N1_ks)
    J_N2 = choi_from_kraus(N2_ks)

    # WITH correct transpose on J_N1, J_N2:
    # J_E = Tr_{I1 O1 I2 O2}[ W (I_P \otimes J_N1^T \otimes J_N2^T \otimes I_F) ]
    op_correct = np.kron(np.kron(I2, np.kron(J_N1.T, J_N2.T)), I2)
    J_E_link = partial_trace_np(W @ op_correct, DIMS, [1, 2, 3, 4])
    err_correct = float(np.max(np.abs(J_E_direct - J_E_link)))

    # WITHOUT transpose (deliberate bug test):
    op_wrong = np.kron(np.kron(I2, np.kron(J_N1, J_N2)), I2)
    J_E_wrong = partial_trace_np(W @ op_wrong, DIMS, [1, 2, 3, 4])
    err_wrong = float(np.max(np.abs(J_E_direct - J_E_wrong)))

    print(f"  Correct link product (with J_N^T) error vs direct Kraus: {err_correct:.2e}")
    print(f"  Deliberately dropping transpose error (confirms test sensitivity): {err_wrong:.2e}")
    assert err_correct < 1e-14
    assert err_wrong > 1e-1
    return {"err_correct": err_correct, "err_dropped_transpose": err_wrong, "passed": True}


def check_3_supermap_cptp_validity(rng):
    print("\n--- Check 3: CPTP Validity of Optimal W_A, W_B, W_C, W_D on Random Non-Unital Channels ---")
    npz = np.load(os.path.join(DATA_DIR, "optimal_W_matrices.npz"))
    res = {}
    for cls in ("A", "B", "C", "D"):
        W = npz[f"W_{cls}_v0500"]
        min_eig_all = 1e9
        max_tp_err = 0.0
        for _ in range(50):
            J1 = choi_from_kraus(random_cptp_kraus(rng, 2, 2, 3))
            J2 = choi_from_kraus(random_cptp_kraus(rng, 2, 2, 3))
            op = np.kron(np.kron(I2, np.kron(J1.T, J2.T)), I2)
            J_out = partial_trace_np(W @ op, DIMS, [1, 2, 3, 4])
            min_eig_all = min(min_eig_all, min_eig_herm(J_out))
            tp_err = float(np.max(np.abs(partial_trace_np(J_out, (2, 2), [1]) - I2)))
            max_tp_err = max(max_tp_err, tp_err)
        print(f"  Class {cls} (v=0.5, 50 random non-unital pairs): min_eig(J_out)={min_eig_all:+.2e}, max_TP_err={max_tp_err:.2e}")
        assert min_eig_all > -1e-10 and max_tp_err < 1e-10
        res[cls] = {"min_eig_J_out": min_eig_all, "max_tp_err": max_tp_err}
    return res


def check_4_wechs_erratum_test():
    print("\n--- Check 4: Wechs et al. (2021) WITHOUT vs WITH 2023 Erratum (W >= 0) ---")
    A_terms = build_A_terms_exact_hopf()
    Om = omega_operator(0.5, A_terms).real
    dims_noF = (2, 2, 2, 2, 2)
    W = cp.Variable((64, 64), symmetric=True)
    W_12 = cp.Variable((16, 16), symmetric=True)
    W_21 = cp.Variable((16, 16), symmetric=True)
    W_e1 = cp.Variable((4, 4), symmetric=True)
    W_e2 = cp.Variable((4, 4), symmetric=True)
    emb_21 = cp_tensor_eye_at(W_21, (2, 2, 2, 2), [0, 1, 3, 4], dims_noF)
    cons_no_W_psd = [
        # DELIBERATELY OMIT W >> 0 (original 2021 Proposition 7 statement!)
        W_12 >> 0, W_21 >> 0, W_e1 >> 0, W_e2 >> 0,
        upper_tri_eq(cp_partial_trace(W, DIMS, [5]), cp.kron(W_12, np.eye(2)) + emb_21, True),
        upper_tri_eq(cp_partial_trace(W_12, (2, 2, 2, 2), [3]), cp.kron(W_e1, np.eye(2)), True),
        upper_tri_eq(cp_partial_trace(W_21, (2, 2, 2, 2), [1]), cp.kron(W_e2, np.eye(2)), True),
        upper_tri_eq(cp_partial_trace(W_e1, (2, 2), [1]) + cp_partial_trace(W_e2, (2, 2), [1]), np.eye(2), True),
    ]
    prob = cp.Problem(cp.Maximize(cp.trace(W @ Om)), cons_no_W_psd)
    prob.solve(solver=cp.CLARABEL)
    print(f"  Class C WITHOUT W >= 0 (2021 unpatched Prop. 7) at v=0.5: status = '{prob.status}', value = {prob.value}")
    assert "unbounded" in str(prob.status).lower()
    return {"status_without_erratum": str(prob.status), "confirmed_unbounded": True}


def check_5_and_6_analytical_dual_certificates_and_causal_witness():
    print("\n--- Check 5 & 6: Exact Analytical 64x64 Dual Certificates (A, C, D) & Causal Witness ---")
    # Build the 6 even orthogonal G_basis matrices in 32x32 numpy
    s32_sp, s12_0_sp, s12_1_sp = schur_basis_3qubit_sympy()
    s32 = np.array(s32_sp.evalf(), dtype=float)
    s12_0 = np.array(s12_0_sp.evalf(), dtype=float)
    s12_1 = np.array(s12_1_sp.evalf(), dtype=float)
    P32 = s32 @ s32.T
    E00 = s12_0 @ s12_0.T
    E11 = s12_1 @ s12_1.T
    SWAP2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    Ps = 0.5 * (np.eye(4) + SWAP2)
    Pa = 0.5 * (np.eye(4) - SWAP2)

    perm32 = []
    for row in range(32):
        p = (row >> 4) & 1
        i1 = (row >> 3) & 1
        o1 = (row >> 2) & 1
        i2 = (row >> 1) & 1
        o2 = row & 1
        perm32.append((p << 4) | (o1 << 3) | (o2 << 2) | (i1 << 1) | i2)

    G = {
        "3s": np.kron(P32, Ps)[np.ix_(perm32, perm32)],
        "3a": np.kron(P32, Pa)[np.ix_(perm32, perm32)],
        "0s": np.kron(E00, Ps)[np.ix_(perm32, perm32)],
        "0a": np.kron(E00, Pa)[np.ix_(perm32, perm32)],
        "1s": np.kron(E11, Ps)[np.ix_(perm32, perm32)],
        "1a": np.kron(E11, Pa)[np.ix_(perm32, perm32)],
    }
    G_norms = {k: float(np.sum(M * M)) for k, M in G.items()}

    def build_Y(mu: dict) -> np.ndarray:
        Y = np.zeros((32, 32), dtype=float)
        for k, val in mu.items():
            Y += (val / G_norms[k]) * G[k]
        return Y

    A_terms = build_A_terms_exact_hopf()
    csv_15 = os.path.join(DATA_DIR, "unreduced_15points.csv")
    rows_15 = []
    with open(csv_15, "r") as f:
        for r in csv.DictReader(f):
            rows_15.append({k: float(val) for k, val in r.items() if not k.startswith("status_")})

    v_star = 0.07463919182295397
    v_dstar = 0.15723322233835112
    dims_noF = (2, 2, 2, 2, 2)

    cert_summary = []
    for r in rows_15:
        v = r["v"]
        if v == 0.0:
            continue
        Om = omega_operator(v, A_terms).real

        # --- Exact Analytical Dual A ---
        # Class A optimum: p = q = (5 + sqrt(5))/10  =>  tau1 = tau2 = sqrt(p/(1-p)) = (1 + sqrt(5))/2 (golden ratio!)
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        mu_A = {
            "3s": (v ** 2 + 2 * v + 3) / 8.0,
            "3a": (1.0 - v ** 2) / 8.0,
            "0a": (3 * v ** 2 + 1) / 16.0 + v * (v + 1) / 8.0 * phi,
            "1s": (v ** 2 + 8 * v + 3) / 16.0 + 3 * v * (v + 1) / (8.0 * phi),
            "0s": 3 * (1 - v ** 2) / 16.0 + 3 * v * (1 - v) / (8.0 * phi),
            "1a": (1 - v ** 2) / 16.0 + v * (1 - v) / 8.0 * phi,
        }
        Y_A = build_Y(mu_A)
        eig_A = min_eig_herm(np.kron(Y_A, np.eye(2)) - Om)
        # Check Tr_{O1 O2}(Y_A) == LP \otimes I_{I1 I2}:
        trO1O2_YA = partial_trace_np(Y_A, dims_noF, [2, 4])
        FA_anal = 0.25 + (1.0 + math.sqrt(5.0)) / 8.0 * v
        res_A = float(np.max(np.abs(trO1O2_YA - (FA_anal / 2.0) * np.eye(8))))

        # --- Exact Analytical Dual D ---
        if v <= v_dstar:
            # Unconstrained interior optimum
            pD = 0.5 - 2 * v + (1 - 16 * v ** 2) / (2.0 * math.sqrt(5 * (1 + 4 * v ** 2)))
            qD = pD + 4 * v
            tau1 = math.sqrt(qD / (1.0 - pD))
            tau2 = math.sqrt(pD / (1.0 - qD))
            mu_D = {
                "3s": (v ** 2 + 2 * v + 3) / 8.0,
                "3a": (1.0 - v ** 2) / 8.0,
                "0a": (3 * v ** 2 + 1) / 16.0 + v * (v + 1) / 8.0 * tau1,
                "1s": (v ** 2 + 8 * v + 3) / 16.0 + 3 * v * (v + 1) / (8.0 * tau1),
                "0s": 3 * (1 - v ** 2) / 16.0 + 3 * v * (1 - v) / (8.0 * tau2),
                "1a": (1 - v ** 2) / 16.0 + v * (1 - v) / 8.0 * tau2,
            }
            FD_anal = 0.25 + (v / 8.0) * (1.0 + math.sqrt(5 * (1 + 4 * v ** 2)))
        else:
            # Boundary q = 3p (x = 0)
            if v == 1.0:
                pD = 1.0 / 3.0
                qD = 1.0
                tau1 = math.sqrt(1.0 / (2.0 / 3.0))  # sqrt(3/2)
                # At v=1, qD = 1 => g_{E11, Pa} = 0, so mu_1a is free (>= 0) to set cy == 0!
                mu_0a_1 = 4.0 / 16.0 + 2.0 / 8.0 * tau1
                mu_1s_1 = 12.0 / 16.0 + 6.0 / (8.0 * tau1)
                mu_1a_1 = (mu_1s_1 - mu_0a_1) / 3.0  # (4 + sqrt(6))/24 > 0, makes cy == 0!
                mu_D_base = {
                    "3s": 6.0 / 8.0,
                    "3a": 0.0,
                    "0a": mu_0a_1,
                    "1s": mu_1s_1,
                    "0s": 0.0,
                    "1a": mu_1a_1,
                }
            else:
                from dense_analytical_and_metrics import D_boundary
                pD,uD = D_boundary(v)
                qD = 3.0 * pD
                tau1 = math.sqrt(qD / (1.0 - pD))
                tau2 = math.sqrt(pD) / uD
                mu_D_base = {
                    "3s": (v ** 2 + 2 * v + 3) / 8.0,
                    "3a": (1.0 - v ** 2) / 8.0,
                    "0a": (3 * v ** 2 + 1) / 16.0 + v * (v + 1) / 8.0 * tau1,
                    "1s": (v ** 2 + 8 * v + 3) / 16.0 + 3 * v * (v + 1) / (8.0 * tau1),
                    "0s": 3 * (1 - v ** 2) / 16.0 + 3 * v * (1 - v) / (8.0 * tau2),
                    "1a": (1 - v ** 2) / 16.0 + v * (1 - v) / 8.0 * tau2,
                }
            # Compute affine coeff of x in sum mu_k g_k(x, y):
            # g(x, y) linear coeffs of x: (1, -3, 3/4, -9/4, 1/4, -3/4) for (3s, 3a, 0s, 0a, 1s, 1a)
            cx = (
                mu_D_base["3s"] - 3 * mu_D_base["3a"]
                + 0.75 * mu_D_base["0s"] - 2.25 * mu_D_base["0a"]
                + 0.25 * mu_D_base["1s"] - 0.75 * mu_D_base["1a"]
            )
            # Notice at x = 0 optimal face, cx <= 0! Increasing mu_3s by -cx >= 0 makes coeff of x == 0
            # while keeping mu_3s >= (v^2+2v+3)/8 (so Y \otimes I_F >= Omega STILL HOLDS!).
            assert cx <= 1e-12, f"Expected cx <= 0 at x=0 face, got {cx}"
            mu_D = dict(mu_D_base)
            mu_D["3s"] = mu_D_base["3s"] - cx
            FD_anal = (
                mu_D["3a"] + mu_D["0a"] + mu_D["1a"]
            )  # value at x=0, y=0 (constant over L_proc!)

        Y_D = build_Y(mu_D)
        eig_D = min_eig_herm(np.kron(Y_D, np.eye(2)) - Om)
        # Check Dual D orthogonality to L_V^0 (i.e. Tr_{O2}(Y_D) = Z1 x I_I2, Tr_{O1}(Z1) = LP x I_I1)
        trO2_YD = partial_trace_np(Y_D, dims_noF, [4])
        Z1_D = partial_trace_np(Y_D, dims_noF, [3, 4]) / 2.0
        trO1_Z1D = partial_trace_np(Z1_D, (2, 2, 2), [2])
        res_D = max(
            float(np.max(np.abs(trO2_YD - trace_and_replace_np(trO2_YD, (2, 2, 2, 2), [3])))),
            float(np.max(np.abs(trO1_Z1D - (FD_anal / 2.0) * np.eye(4)))),
        )

        # --- Exact Analytical Dual C (QC-QC) ---
        if v <= v_star:
            # Exact same Y_C = Y_D certifies F_C(v) == F_D(v)!
            Y_C = Y_D
            FC_anal = FD_anal
            eig_C = eig_D
            gamma_C = 0.0
            witness_val = 0.0
        else:
            if v == 1.0:
                pC = 0.25
                qC = 0.75
                tau1 = math.sqrt(qC / (1.0 - pC))  # 1.0
                mu_C = {
                    "3s": 6.0 / 8.0,
                    "3a": 0.0,
                    "0a": 4.0 / 16.0 + 2.0 / 8.0 * tau1,
                    "1s": 12.0 / 16.0 + 6.0 / (8.0 * tau1),
                    "0s": 0.0,
                    "1a": 0.0,
                }
            else:
                f_kkt_C = lambda p: 4.0 / math.sqrt(3) - (1 + v) * (2 * p + 1) / math.sqrt((2 + p) * (1 - p)) + (1 - v) * (1 - 2 * p) / math.sqrt(p * (1 - p))
                pC = opt.brentq(f_kkt_C, 0.25, 0.56, xtol=1e-15)
                qC = (2.0 + pC) / 3.0
                tau1 = math.sqrt(qC / (1.0 - pC))
                tau2 = math.sqrt(pC / (1.0 - qC))
                mu_C = {
                    "3s": (v ** 2 + 2 * v + 3) / 8.0,
                    "3a": (1.0 - v ** 2) / 8.0,
                    "0a": (3 * v ** 2 + 1) / 16.0 + v * (v + 1) / 8.0 * tau1,
                    "1s": (v ** 2 + 8 * v + 3) / 16.0 + 3 * v * (v + 1) / (8.0 * tau1),
                    "0s": 3 * (1 - v ** 2) / 16.0 + 3 * v * (1 - v) / (8.0 * tau2),
                    "1a": (1 - v ** 2) / 16.0 + v * (1 - v) / 8.0 * tau2,
                }
            Y_C = build_Y(mu_C)
            eig_C = min_eig_herm(np.kron(Y_C, np.eye(2)) - Om)
            # Affine formula sum mu_k g_k(x, y) = c0 + cx*x + cy*y!
            # At boundary 3q - p = 2 (y = 1/3), cx == 0 (stationary along x!) and cy > 0!
            # c0 + cy/3 = FC_anal, so sum mu_k g_k = FC_anal - (cy/3)*(1 - 3y) = FC_anal - gamma_C * x_aa!
            cy = 0.25 * mu_C["0s"] - 0.75 * mu_C["0a"] + 0.75 * mu_C["1s"] - 2.25 * mu_C["1a"]
            c0 = mu_C["3a"] + mu_C["0a"] + mu_C["1a"]
            FC_anal = c0 + cy / 3.0
            gamma_C = cy / 3.0
            assert gamma_C > 0.0
            # Explicit Dual C variable Z1 = Z2 (sym):
            # Tr_{O2}(Y_C) on (P, O1) x (I1, I2) has diagonal coeffs in {PsPs, PsPa, PaPs, PaPa}:
            # Actually compute Z1 directly from (LP = (FC_anal/2) I_P) and slack gamma_C * Pa(P,O1) x Pa(I1,I2)!
            # Check: Tr[W12 (Z1 x I_I2 - Tr_{O2}(Y_C))] = gamma_C * Tr(W12 * (Pa x Pa)) >= 0.
            # Let's check Dual C LMI feasibility directly in 16x16 numpy:
            trO2_YC = partial_trace_np(Y_C, dims_noF, [4])  # (P, I1, O1, I2)
            # Construct Pa(P, O1) x Pa(I1, I2) in order (P, I1, O1, I2):
            PaPa_16 = permute_subsystems_matrix(np.kron(Pa, Pa), (2, 2, 2, 2), (0, 2, 1, 3))
            # Each branch contributes gamma_C*(1-3y)/2 to the slack.
            lhs_Z1 = trO2_YC + 1.0 * gamma_C * PaPa_16
            Z1_C = partial_trace_np(lhs_Z1, (2, 2, 2, 2), [3]) / 2.0
            res_C_Z1 = float(np.max(np.abs(lhs_Z1 - np.kron(Z1_C, I2))))
            trO1_Z1C = partial_trace_np(Z1_C, (2, 2, 2), [2])
            res_C_LP = float(np.max(np.abs(trO1_Z1C - (FC_anal / 2.0) * np.eye(4))))
            assert res_C_Z1 < 1e-11 and res_C_LP < 1e-11, f"Dual C mismatch: {res_C_Z1}, {res_C_LP}"

            # (FC_anal/8) I - Y_C is the open-past fidelity witness.
            yD = (3*qD-pD)/6.0
            witness_val = gamma_C * (1.0 - 3.0 * yD)
            assert witness_val < 0.0

        gapA = abs(FA_anal - r["F_A_primal"])
        gapC = abs(FC_anal - r["F_C_primal"])
        gapD = abs(FD_anal - r["F_D_primal"])
        cert_summary.append({
            "v": v, "eig_A": eig_A, "res_A": res_A, "gapA": gapA,
            "eig_C": eig_C, "gapC": gapC,
            "eig_D": eig_D, "res_D": res_D, "gapD": gapD,
            "witness_Tr_SWD": witness_val,
        })
        print(
            f"  v={v:6.4f} | minEig(A,C,D)=({eig_A:+.1e},{eig_C:+.1e},{eig_D:+.1e}) | "
            f"res(A,D)=({res_A:.1e},{res_D:.1e}) | |anal-SDP|(A,C,D)=({gapA:.1e},{gapC:.1e},{gapD:.1e}) | "
            f"Witness={witness_val:+.3e}"
        )
        assert min(eig_A, eig_C, eig_D) > -1e-12
        assert max(res_A, res_D) < 1e-11
        assert max(gapA, gapC, gapD) < 1e-9

    # Also evaluate explicit witness directly on the saved unreduced 64x64 W_D at v = 0.5 and v = 1.0!
    npz = np.load(os.path.join(DATA_DIR, "optimal_W_matrices.npz"))
    for tag, v in [("v0100", 0.1), ("v0500", 0.5), ("v1000", 1.0)]:
        # Recompute Y_C for this v
        if v == 1.0:
            pC, qC = 0.25, 0.75
            mu_C = {"3s": 0.75, "3a": 0.0, "0a": 0.5, "1s": 1.5, "0s": 0.0, "1a": 0.0}
        else:
            f_kkt_C = lambda p: 4.0 / math.sqrt(3) - (1 + v) * (2 * p + 1) / math.sqrt((2 + p) * (1 - p)) + (1 - v) * (1 - 2 * p) / math.sqrt(p * (1 - p))
            pC = opt.brentq(f_kkt_C, 0.25, 0.56, xtol=1e-15)
            qC = (2.0 + pC) / 3.0
            tau1, tau2 = math.sqrt(qC / (1 - pC)), math.sqrt(pC / (1 - qC))
            mu_C = {
                "3s": (v ** 2 + 2 * v + 3) / 8.0, "3a": (1 - v ** 2) / 8.0,
                "0a": (3 * v ** 2 + 1) / 16.0 + v * (v + 1) / 8.0 * tau1,
                "1s": (v ** 2 + 8 * v + 3) / 16.0 + 3 * v * (v + 1) / (8.0 * tau1),
                "0s": 3 * (1 - v ** 2) / 16.0 + 3 * v * (1 - v) / (8.0 * tau2),
                "1a": (1 - v ** 2) / 16.0 + v * (1 - v) / 8.0 * tau2,
            }
        cy = 0.25 * mu_C["0s"] - 0.75 * mu_C["0a"] + 0.75 * mu_C["1s"] - 2.25 * mu_C["1a"]
        FC_anal = (mu_C["3a"] + mu_C["0a"] + mu_C["1a"]) + cy / 3.0
        Y_C = build_Y(mu_C)
        S_wit = (FC_anal / 8.0) * np.eye(32) - Y_C
        W_D_noF = partial_trace_np(npz[f"W_D_{tag}"], DIMS, [5])
        W_C_noF = partial_trace_np(npz[f"W_C_{tag}"], DIMS, [5])
        val_D = float(np.real(np.trace(S_wit @ W_D_noF)))
        val_C = float(np.real(np.trace(S_wit @ W_C_noF)))
        print(f"  Direct 32x32 Causal Witness at v={v}: Tr[S_wit Tr_F(W_C^*)]={val_C:+.2e} (>=0),  Tr[S_wit Tr_F(W_D^*)]={val_D:+.6f} (<0!)")
        assert val_C >= -1e-10 and val_D < -1e-5
    return cert_summary


def check_7_correlated_noise_contrast():
    print("\n--- Check 7: Independent Noise vs Correlated Noise Contrast (v = 0.5) ---")
    A0, A1_1, A1_2, A2 = build_A_terms_exact_hopf()
    v = 0.5
    # Correlated noise channel: v * (U \otimes U) + (1-v) * (I/2 \otimes I/2)
    # => Omega_corr(v) = (1/4)[ v * A2 + ((1-v)/4) * A0 ]  (NO v(1-v) single-error term!)
    Om_corr = 0.25 * (v * A2 + 0.25 * (1.0 - v) * A0)
    rA = solve_class_A(Om_corr, solve_dual=False)
    rB = solve_class_B(Om_corr, solve_dual=False)
    rC = solve_class_C(Om_corr, solve_dual=False)
    rD = solve_class_D(Om_corr, solve_dual=False)
    print(f"  Correlated noise (v=0.5): A={rA['primal_obj']:.10f}, B={rB['primal_obj']:.10f}, C={rC['primal_obj']:.10f}, D={rD['primal_obj']:.10f}")
    print(f"  Exact predictions:        A={0.25+0.5*(3+math.sqrt(5)-2)/8:.10f}, B=C={0.25+0.5*0.5:.10f}, D={0.25+0.5*((5+2*math.sqrt(6))/12 - 0.25):.10f}")
    print(f"  |C_corr - B_corr| = {abs(rC['primal_obj'] - rB['primal_obj']):.2e}  (no advantage for perfectly correlated flags)")
    assert abs(rC["primal_obj"] - rB["primal_obj"]) < 1e-9
    return {
        "A": rA["primal_obj"], "B": rB["primal_obj"], "C": rC["primal_obj"], "D": rD["primal_obj"],
        "C_minus_B": rC["primal_obj"] - rB["primal_obj"],
    }


def check_8_purification_nogo_benchmark():
    print("\n--- Check 8: Literature Benchmark — Unitary Purification U -> U (Zhao et al., arXiv:2604.01048) ---")
    # Replace target J_{U^dag} by J_U (universal purification of noisy U -> U) at v = 0.5!
    # Also test conjugation U -> U^* (which equals U via Y U Y)!
    cliff = single_qubit_clifford_su2()
    v = 0.5
    Om_purif = np.zeros((64, 64), dtype=np.complex128)
    Om_conj = np.zeros((64, 64), dtype=np.complex128)
    for U in cliff:
        JN_T = choi_depol_unitary(U, v).T
        Om_purif += embed_three_pairs(choi_unitary(U), JN_T, JN_T)
        Om_conj += embed_three_pairs(choi_unitary(U.conj()), JN_T, JN_T)
    Om_purif /= (24.0 * 4.0)
    Om_conj /= (24.0 * 4.0)

    expected = 0.25 * (1.0 + 3.0 * v)  # = 0.625 (single-use pass-through; 2-slot ICO no-go!)
    out = {}
    for label, Om in [("purification_U", Om_purif), ("conjugation_Ustar", Om_conj)]:
        rA = solve_class_A(Om, solve_dual=False)
        rB = solve_class_B(Om, solve_dual=False)
        rC = solve_class_C(Om, solve_dual=False)
        rD = solve_class_D(Om, solve_dual=False)
        print(
            f"  {label:18s} (v=0.5): A={rA['primal_obj']:.10f}  B={rB['primal_obj']:.10f}  "
            f"C={rC['primal_obj']:.10f}  D={rD['primal_obj']:.10f}  (expected 2-slot no-go = {expected:.10f})"
        )
        assert max(abs(r["primal_obj"] - expected) for r in (rA, rB, rC, rD)) < 1e-7
        out[label] = {c: r["primal_obj"] for c, r in zip("ABCD", (rA, rB, rC, rD))}
    return out


def main():
    rng = np.random.default_rng(20261220)
    summary = {
        "check1_normalisation": check_1_choi_normalisation(rng),
        "check2_transposes": check_2_link_product_transposes(rng),
        "check3_cptp_validity": check_3_supermap_cptp_validity(rng),
        "check4_wechs_erratum": check_4_wechs_erratum_test(),
        "check5_6_analytical_duals": check_5_and_6_analytical_dual_certificates_and_causal_witness(),
        "check7_correlated_noise": check_7_correlated_noise_contrast(),
        "check8_purification_nogo": check_8_purification_nogo_benchmark(),
    }
    with open(os.path.join(DATA_DIR, "adversarial_audit_results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nALL 8 ADVERSARIAL VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
