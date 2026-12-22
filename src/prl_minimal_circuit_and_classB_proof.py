"""Verify the sequential dominance identity and simulate a four-memory-qubit QC-QC dilation.
The decoder is synthesized from the Schur process by matrix factorization.
Once fixed, the simulated amplitudes only use the circuit and oracle Kraus operators.
No minimum over all possible circuits is claimed. Historical file and API names are retained.
"""
from __future__ import annotations
import math
import json
import os
import numpy as np
import sympy as sp

from choi_and_haar import (
    DIMS, I2, SX, SY, SZ,
    choi_unitary,
    partial_trace_np,
    single_qubit_clifford_su2,
    omega_operator,
    build_A_terms_exact_hopf,
)
from dense_analytical_and_metrics import solve_C_exact, solve_B_exact, V_STAR
from physical_circuits import kraus_depol_unitary, psd_sqrt_factors, extract_isometry_from_purifications
from symmetry_and_analytics import schur_basis_3qubit_sympy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


def verify_primal_dominance_Cmat_zero_sympy():
    """
    Exact 3-line symbolic proof that C_mat^* == 0 in Class B for ALL v in [0, 1]:
      Given any feasible (C_mat, D_mat) >= 0, replace:
        C_mat' = 0,
        D_mat' = D_mat + 2 * embed_{2,1}(C_mat) >= 0,
      i.e., d22' = d22 + 2 c00, d11' = d11 + 2 c11, d12' = d12 + 2 c01.
      1) Positivity: D_mat' is the sum of two PSD matrices => D_mat' >= 0.
      2) Linear Tr_F constraints preserved identically:
           (4/3) c00' + (2/3) d22' = (2/3)(d22 + 2 c00) = (4/3) c00 + (2/3) d22,
           (4/3) c11' + (2/3) d11' = (2/3)(d11 + 2 c11) = (4/3) c11 + (2/3) d11,
           (4/3) c01' + (2/3) d12' = (2/3)(d12 + 2 c01) = (4/3) c01 + (2/3) d12.
      3) Objective change:
           Delta F = 2 c00 * (1-v^2)/8 - c00 * (1-v^2)/4
                   + 2 c11 * (v^2 + 8v + 3)/24 - c11 * (1-v)(3-v)/12
                   = v * c11 >= 0  for all v >= 0!
    """
    v, c00, c11, c01, d22, d11, d12 = sp.symbols("v c00 c11 c01 d22 d11 d12", real=True)
    # Linear constraints
    eq1 = sp.simplify(sp.Rational(2, 3) * (d22 + 2 * c00) - (sp.Rational(4, 3) * c00 + sp.Rational(2, 3) * d22))
    eq2 = sp.simplify(sp.Rational(2, 3) * (d11 + 2 * c11) - (sp.Rational(4, 3) * c11 + sp.Rational(2, 3) * d11))
    eq3 = sp.simplify(sp.Rational(2, 3) * (d12 + 2 * c01) - (sp.Rational(4, 3) * c01 + sp.Rational(2, 3) * d12))
    assert eq1 == 0 and eq2 == 0 and eq3 == 0

    # Objective change
    dF = sp.simplify(
        2 * c00 * (1 - v ** 2) / 8 - c00 * (1 - v ** 2) / 4
        + 2 * c11 * (v ** 2 + 8 * v + 3) / 24 - c11 * (1 - v) * (3 - v) / 12
    )
    print("=== 1. SYMBOLIC PROOF OF C_mat^* == 0 IN CLASS B ===")
    print(f"  All 3 Tr_F constraints preserved identically: ({eq1}, {eq2}, {eq3})")
    print(f"  Exact objective gain Delta F = {dF}  (>= 0 for all v >= 0, c11 >= 0!)")
    assert sp.simplify(dF - v * c11) == 0

    # Dual verification: S_C - 2 * S_D^{(2,1)} = diag(0, v) >= 0!
    m0s, m1s, modds = sp.symbols("m0s m1s modds", real=True)
    S_C = sp.Matrix([
        [sp.Rational(4, 3) * m0s - (1 - v ** 2) / 4, sp.Rational(2, 3) * modds],
        [sp.Rational(2, 3) * modds, sp.Rational(4, 3) * m1s - (1 - v) * (3 - v) / 12],
    ])
    S_D21 = sp.Matrix([
        [sp.Rational(2, 3) * m0s - (1 - v ** 2) / 8, sp.Rational(1, 3) * modds],
        [sp.Rational(1, 3) * modds, sp.Rational(2, 3) * m1s - (v ** 2 + 8 * v + 3) / 24],
    ])
    diff_dual = sp.simplify(S_C - 2 * S_D21)
    print(f"  Exact dual matrix identity S_C - 2 S_D^(2,1) = {diff_dual.tolist()}  (PSD for all v >= 0!)")
    assert diff_dual == sp.Matrix([[0, 0], [0, v]])
    print("  Linear constraints and objective gain verified symbolically.")


def build_exact_schur_W_C(v: float) -> tuple[np.ndarray, float, float]:
    """
    Construct the EXACT analytic 64x64 optimal W_C^*(v) purely from (p_C(v), q_C(v))
    with ZERO SDP calls!
    """
    _, pC, qC = solve_C_exact(v)
    x = (3.0 * pC - qC) / 6.0
    y = 1.0/3.0 if v>=V_STAR else (3.0 * qC - pC) / 6.0

    s32_sp, s12_0_sp, s12_1_sp = schur_basis_3qubit_sympy()
    s32 = np.array(s32_sp.evalf(), dtype=float)
    s12_0 = np.array(s12_0_sp.evalf(), dtype=float)
    s12_1 = np.array(s12_1_sp.evalf(), dtype=float)
    P32 = s32 @ s32.T
    E = [[s12_0 @ s12_0.T, s12_0 @ s12_1.T], [s12_1 @ s12_0.T, s12_1 @ s12_1.T]]

    # Exact Schur-Weyl optimal parameters:
    a = 0.75 * x
    b00 = 0.5 * (1.0 - 3.0 * x)
    d00 = 0.5 * (1.0 - pC)
    d11 = 0.5 * qC
    d01 = math.sqrt(max(0.0, d00 * d11))
    d22 = 0.5 * pC
    d33 = 0.5 * (1.0 - qC)
    d23 = math.sqrt(max(0.0, d22 * d33))

    # Build W in AB ordering: A = (P, O1, O2), B = (F, I1, I2)
    W_AB = (
        a * np.kron(P32, P32)
        + b00 * np.kron(P32, E[0][0])
        + d00 * np.kron(E[0][0], E[0][0])
        + d11 * np.kron(E[1][1], E[1][1])
        + d01 * (np.kron(E[0][1], E[0][1]) + np.kron(E[1][0], E[1][0]))
        + d22 * np.kron(E[0][0], E[1][1])
        + d33 * np.kron(E[1][1], E[0][0])
        + d23 * (np.kron(E[0][1], E[1][0]) + np.kron(E[1][0], E[0][1]))
    )
    # Permute from AB=(P,O1,O2,F,I1,I2) to global=(P,I1,O1,I2,O2,F)
    perm_idx = []
    for row in range(64):
        p = (row >> 5) & 1
        i1 = (row >> 4) & 1
        o1 = (row >> 3) & 1
        i2 = (row >> 2) & 1
        o2 = (row >> 1) & 1
        f = row & 1
        perm_idx.append((p << 5) | (o1 << 4) | (o2 << 3) | (f << 2) | (i1 << 1) | i2)
    W64 = W_AB[np.ix_(perm_idx, perm_idx)].astype(np.complex128)
    return W64, x, y


def build_and_simulate_minimal_analytic_QCQC(v: float) -> dict:
    """
    EXPLICIT, ANALYTIC, FOUR-MEMORY-QUBIT QC-QC CIRCUIT FOR NOISY SU(2) INVERSION:

    Registers:
      - Control qubit C (dim 2): prepared in |+> = (|0> + |1>)/sqrt(2)
      - Step 1 memory alpha_1 = (E_0, R_1) (2 qubits, dim 4):
          * E_0 stores the unknown input qubit P UNTOUCHED!
          * (T, R_1) is prepared in the Bell singlet |psi^-> = (|01> - |10>)/sqrt(2)!
          * T is routed to slot 1 (branch C=|0>) or slot 2 (branch C=|1>).
      - Step 2 intermediate isometry V_mid: (O_{k_1}, E_0, R_1) -> (I_{k_2}, E_0, O_{k_1}, E_P):
          where E_P is a 2-qubit (dim 4) Pauli purification register (so alpha_2 = (E_0, O_{k_1}, E_P)
          has 4 qubits, dim 16; the rank-six endpoint is encoded in three qubits).
          Explicit elementary action of V_mid:
            V_mid = Pi_sym^{(E_0, O)} \otimes U_Pauli(x)_{R_1 -> I_2 E_P}
                  + Pi_asym^{(E_0, O)} \otimes U_Pauli(y)_{R_1 -> I_2 E_P},
          where U_Pauli(z): C^2 -> C^2 \otimes C^4 is the elementary coherent Pauli-depolarising isometry:
            U_Pauli(z) |phi> = sqrt(1 - 3z) (I|phi>)|00> + sqrt(z)[(X|phi>)|01> + (iY|phi>)|10> + (Z|phi>)|11>]!
          Notice V_mid is IDENTICAL on BOTH branches 1<2 and 2<1 (completely symmetric circuit!)!
      - Step 3 final Schur-Weyl decoder V_F:
          Maps (C, O_{k_2}, E_0, O_{k_1}, E_P) -> (F, E_F) to purify the EXACT analytic low-rank W_C^*(v)!
    """
    W64, x, y = build_exact_schur_W_C(v)
    FC_exact, _, _ = solve_C_exact(v)
    # Check rank of analytic W_C^*(v)!
    eigs_W = np.linalg.eigvalsh(W64.real)
    rank_W = int(np.sum(eigs_W > 1e-10))

    # --- Step 1: Analytic initial isometries V0_1 = V0_2: P(2) -> I(2) x alpha_1(4 = E0 x R1) ---
    # |psi^->_{I, R1} = (|01> - |10>)/sqrt(2), scaled by 1/sqrt(2) for the |+> control state!
    # Index of alpha_1 = (e0 << 1) | r1
    V0 = np.zeros((2 * 4, 2), dtype=np.complex128)  # (i, a1; p)
    for p in range(2):
        # e0 = p, (i=0, r1=1) -> +1/2, (i=1, r1=0) -> -1/2
        V0[(0 * 4) + ((p << 1) | 1), p] = +0.5
        V0[(1 * 4) + ((p << 1) | 0), p] = -0.5
    iso0_err = float(np.max(np.abs(2.0 * (V0.conj().T @ V0) - I2)))

    # --- Step 2: Analytic intermediate isometry V_mid: (O:2, E0:2, R1:2) -> (I_next:2, E0:2, O:2, EP:4) ---
    # Memory alpha_2 = (E0:2, O:2, EP:4) -> dim = 16 (4 qubits!)
    # Check if x == 0 and y == 1/3 (at v=1): EP still fits in 2 qubits!
    SWAP2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    Psym = 0.5 * (np.eye(4) + SWAP2)   # on (E0, O)
    Pasym = 0.5 * (np.eye(4) - SWAP2)  # on (E0, O)
    # Pauli basis {I, X, iY, Z} (all unitary, real except SY -> use real RY = [[0,1],[-1,0]] = iY!)
    RY = np.array([[0, 1], [-1, 0]], dtype=np.complex128)
    paulis_real = [I2, SX, RY, SZ]

    def U_pauli_iso(z: float) -> np.ndarray:
        """Isometry R1(2) -> I_next(2) x EP(4) with amps [sqrt(1-3z), sqrt(z), sqrt(z), sqrt(z)]."""
        amps = [math.sqrt(max(0.0, 1.0 - 3.0 * z)), math.sqrt(max(0.0, z)), math.sqrt(max(0.0, z)), math.sqrt(max(0.0, z))]
        U = np.zeros((2 * 4, 2), dtype=np.complex128)  # (i_next, ep; r1)
        for ep, (amp, Pmat) in enumerate(zip(amps, paulis_real)):
            for i_next in range(2):
                for r1 in range(2):
                    U[i_next * 4 + ep, r1] = amp * Pmat[i_next, r1]
        return U

    Ux = U_pauli_iso(x)  # (8, 2) on (I_next, EP) <- R1
    Uy = U_pauli_iso(y)  # (8, 2)

    # Assemble V_mid: input (o, e0, r1) [index o*4 + e0*2 + r1],
    # output (i_next, e0', o', ep) [index i_next*16 + e0'*8 + o'*4 + ep]
    # Note: alpha_2 = (e0', o', ep) has dim 16 (4 qubits)!
    d_a1 = 4
    d_a2 = 16
    V_mid = np.zeros((2 * d_a2, 2 * d_a1), dtype=np.complex128)
    for o in range(2):
        for e0 in range(2):
            eo_in = (e0 << 1) | o
            for r1 in range(2):
                col = o * 4 + e0 * 2 + r1
                for e0p in range(2):
                    for op in range(2):
                        eo_out = (e0p << 1) | op
                        ps = Psym[eo_out, eo_in]
                        pa = Pasym[eo_out, eo_in]
                        if abs(ps) < 1e-15 and abs(pa) < 1e-15:
                            continue
                        for i_next in range(2):
                            for ep in range(4):
                                row = i_next * 16 + e0p * 8 + op * 4 + ep
                                V_mid[row, col] = ps * Ux[i_next * 4 + ep, r1] + pa * Uy[i_next * 4 + ep, r1]
    # At the noiseless endpoint the image lies in triplet x 00
    # plus singlet x {01,10,11}. Encode these six vectors in three
    # working qubits, leaving two unused computational states.
    if v == 1.0:
        e = np.eye(4)
        triplet = (e[0], (e[1]+e[2])/np.sqrt(2), e[3])
        singlet = (e[1]-e[2])/np.sqrt(2)
        basis = [np.kron(a,e[0]) for a in triplet]
        basis += [np.kron(singlet,a) for a in e[1:]]
        encode = np.zeros((8,16))
        encode[:6,:] = np.asarray(basis)
        V_mid = np.kron(I2,encode) @ V_mid
        d_a2 = 8
    iso_mid_err = float(np.max(np.abs(V_mid.conj().T @ V_mid - np.eye(8))))
    assert iso_mid_err < 1e-14, f"V_mid not isometric! err={iso_mid_err}"

    # Verify analytically that V_mid * V0 produces the EXACT analytic W12 and W21!
    u12 = np.einsum("iacb,jbp->pjcia", V_mid.reshape(2, d_a2, 2, d_a1), V0.reshape(2, d_a1, 2))
    u21 = np.einsum("iacb,jbp->pijca", V_mid.reshape(2, d_a2, 2, d_a1), V0.reshape(2, d_a1, 2))
    # Build canonical purification A_F of Tr_F(W_C^*) on S=(P,I1,O1,I2,O2) [32] x (branch:2, O_last:2, a2) [4*d_a2]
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

    W_noF_exact = partial_trace_np(W64, DIMS, [5])
    purif_err = float(np.max(np.abs(A_F @ A_F.conj().T - W_noF_exact)))
    assert purif_err < 1e-13, f"Analytic V_mid*V0 mismatch with Tr_F(W_C^*): {purif_err}"

    # Purify W with rank_W columns. Pad the environment so that the
    # decoding partial isometry extends to all 64 incoming dimensions.
    L_W = psd_sqrt_factors(W64, tol=1e-10)
    d_EF = max(L_W.shape[1], 2 * d_a2)
    if d_EF > L_W.shape[1]:
        L_W_pad = np.hstack([L_W, np.zeros((64, d_EF - L_W.shape[1]), dtype=np.complex128)])
    else:
        L_W_pad = L_W
    V_F = extract_isometry_from_purifications(A_F, L_W_pad.reshape(32, 2 * d_EF))
    isoF_err = float(np.max(np.abs(V_F.conj().T @ V_F - np.eye(4 * d_a2))))
    VF_12 = V_F[:, : 2 * d_a2]
    VF_21 = V_F[:, 2 * d_a2 :]

    # Propagate the Kraus operators through the synthesized isometries.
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
            mid12 = V_mid @ (K1_a1 @ V0)
            for K2 in ks:
                M_tot = VF_12 @ (np.kron(K2, I_a2) @ mid12) + VF_21 @ (K1_a2 @ (V_mid @ (np.kron(K2, I_a1) @ V0)))
                tp_sum += M_tot.conj().T @ M_tot
                M_3 = M_tot.reshape(2, d_EF, 2)
                for e_idx in range(d_EF):
                    ket = M_3[:, e_idx, :].T.reshape(4, 1)
                    J_EU += ket @ ket.conj().T
        max_tp_err = max(max_tp_err, float(np.max(np.abs(tp_sum - I2))))
        fid_sum += float(np.real(np.trace(J_EU @ choi_unitary(U.conj().T)))) / 4.0

    fid_sim = fid_sum / 24.0
    branch_rank = int(np.linalg.matrix_rank(u12.reshape(16,d_a2),tol=1e-10))
    assert max(iso0_err, iso_mid_err, isoF_err, max_tp_err, abs(fid_sim-FC_exact)) < 1e-11

    return {
        "v": v, "x": x, "y": y,
        "rank_W_C": rank_W, "rank_branch": branch_rank,
        "qubits_a1": 2, "qubits_a2": int(math.log2(d_a2)), "qubits_control": 1,
        "iso0_err": iso0_err, "iso_mid_err": iso_mid_err, "isoF_err": isoF_err,
        "purif_err": purif_err, "max_tp_err": max_tp_err,
        "fid_sim": fid_sim, "F_C_exact": FC_exact,
        "abs_err": abs(fid_sim - FC_exact),
        "gain_over_B": fid_sim - solve_B_exact(v)[0],
    }


def main():
    verify_primal_dominance_Cmat_zero_sympy()
    print("\n=== 2. DIRECT KRAUS SIMULATION OF EXPLICIT ANALYTIC FOUR-MEMORY-QUBIT QC-QC CIRCUIT ===")
    results = []
    for v in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        r = build_and_simulate_minimal_analytic_QCQC(v)
        results.append(r)
        print(
            f"  v={v:4.2f} | (x,y)=({r['x']:.5f},{r['y']:.5f}) | rank(W_C^*)={r['rank_W_C']:2d} | "
            f"purifErr={r['purif_err']:.1e} isoErr={max(r['iso0_err'],r['iso_mid_err'],r['isoF_err']):.1e} TPerr={r['max_tp_err']:.1e} | "
            f"Sim={r['fid_sim']:.12f}  Exact={r['F_C_exact']:.12f}  |err|={r['abs_err']:.1e} | C-B={r['gain_over_B']:+.4e}"
        )
    with open(os.path.join(DATA_DIR, "minimal_analytic_qcqc_circuit.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Saved minimal_analytic_qcqc_circuit.json.")


if __name__ == "__main__":
    main()
