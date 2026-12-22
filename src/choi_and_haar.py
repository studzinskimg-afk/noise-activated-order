"""
Exact Choi-Jamiolkowski conventions, subsystem manipulation, and independent
constructions of the Haar-averaged performance operator Omega(v) on
H_tot = H_P x H_I1 x H_O1 x H_I2 x H_O2 x H_F (dim = 2^6 = 64).

Conventions:
  - Unnormalised Choi matrix of E: L(H_X) -> L(H_Y):
        J_E = sum_{i,j} |i><j|_X \otimes E(|i><j|)_Y.
  - Link product of process matrix W on (P, I1, O1, I2, O2, F) with
    slot channels N1: I1->O1, N2: I2->O2:
        J_{E_U}^{PF} = Tr_{I1 O1 I2 O2}[ W (I_P \otimes J_{N1}^T \otimes J_{N2}^T \otimes I_F) ].
  - Objective (Haar-averaged entanglement fidelity with U^\dagger):
        F(v) = (1/4) \int_{SU(2)} dU Tr[ J_{E_U}^{PF} J_{U^\dagger}^{PF} ]
             = Tr[ W Omega(v) ],
    where
        Omega(v) = (1/4) \int_{SU(2)} dU J_{U^\dagger}^{(P,F)}
                   \otimes (J_{N_{U,v}}^{(I1,O1)})^T
                   \otimes (J_{N_{U,v}}^{(I2,O2)})^T.

Subsystem ordering throughout (indices 0..5, each dim 2):
  0: P   (global past / input of target channel)
  1: I1  (input of oracle slot 1)
  2: O1  (output of oracle slot 1)
  3: I2  (input of oracle slot 2)
  4: O2  (output of oracle slot 2)
  5: F   (global future / output of target channel)
"""

from __future__ import annotations
import math
from typing import Sequence, Tuple, List
import numpy as np

SUBSYSTEMS = ("P", "I1", "O1", "I2", "O2", "F")
DIMS = (2, 2, 2, 2, 2, 2)
DIM_TOT = 64

# Pauli matrices
I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def choi_unitary(U: np.ndarray) -> np.ndarray:
    """Unnormalised Choi matrix J_U = |U>><<U| on H_in x H_out."""
    d = U.shape[0]
    # |U>> = sum_i |i> \otimes (U |i>), index (i, o) = U[o, i]
    ket = U.T.reshape(d * d, 1)
    return ket @ ket.conj().T


def choi_depol_unitary(U: np.ndarray, v: float) -> np.ndarray:
    """Unnormalised Choi matrix of N_{U,v}(rho) = v U rho U^dag + (1-v) Tr(rho) I/2."""
    return v * choi_unitary(U) + 0.5 * (1.0 - v) * np.eye(4, dtype=np.complex128)


def embed_three_pairs(M_PF: np.ndarray, M_1: np.ndarray, M_2: np.ndarray) -> np.ndarray:
    """
    Place a 4x4 operator M_PF on (P, F), M_1 on (I1, O1), M_2 on (I2, O2)
    into the global ordering (P, I1, O1, I2, O2, F) of dimension 64x64.
    """
    # Tensor in order (P, F, I1, O1, I2, O2)
    T = np.kron(np.kron(M_PF, M_1), M_2).reshape(2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
    # Current ket axes: (0:P, 1:F, 2:I1, 3:O1, 4:I2, 5:O2)
    # Target  ket axes: (0:P, 2:I1, 3:O1, 4:I2, 5:O2, 1:F)
    perm_ket = (0, 2, 3, 4, 5, 1)
    perm_bra = tuple(6 + p for p in perm_ket)
    return T.transpose(perm_ket + perm_bra).reshape(64, 64)


def permute_subsystems_matrix(
    M: np.ndarray, dims: Sequence[int], perm: Sequence[int]
) -> np.ndarray:
    """Permute subsystems of an operator M according to `perm`."""
    n = len(dims)
    new_dims = [dims[p] for p in perm]
    d_tot = int(np.prod(dims))
    T = M.reshape(tuple(dims) + tuple(dims))
    axes = tuple(perm) + tuple(n + p for p in perm)
    return T.transpose(axes).reshape(d_tot, d_tot)


def partial_trace_np(
    M: np.ndarray, dims: Sequence[int], trace_out: Sequence[int]
) -> np.ndarray:
    """Partial trace of numpy matrix M over subsystems in `trace_out`."""
    n = len(dims)
    trace_set = set(trace_out)
    keep = [i for i in range(n) if i not in trace_set]
    T = M.reshape(tuple(dims) + tuple(dims))
    # Trace out from largest index down so axes stay aligned
    for idx in sorted(trace_set, reverse=True):
        cur_n = T.ndim // 2
        T = np.trace(T, axis1=idx, axis2=idx + cur_n)
    d_keep = int(np.prod([dims[i] for i in keep])) if keep else 1
    return T.reshape(d_keep, d_keep)


def trace_and_replace_np(
    M: np.ndarray, dims: Sequence[int], subsystems: Sequence[int]
) -> np.ndarray:
    """Orthogonal projector _{S} M = Tr_S(M) \otimes (I_S / d_S), keeping subsystem order."""
    n = len(dims)
    sub_set = sorted(set(subsystems))
    keep = [i for i in range(n) if i not in sub_set]
    d_sub = int(np.prod([dims[i] for i in sub_set]))
    trM = partial_trace_np(M, dims, sub_set)
    # Tensor trM (on `keep`) with I_{sub_set} / d_sub (on `sub_set`)
    out = np.kron(trM, np.eye(d_sub, dtype=M.dtype) / d_sub)
    cur_order = keep + sub_set
    cur_dims = [dims[i] for i in cur_order]
    inv_perm = [cur_order.index(i) for i in range(n)]
    return permute_subsystems_matrix(out, cur_dims, inv_perm)


# ---------------------------------------------------------------------------
# Method 1: Exact unitary 3-design (24 single-qubit Clifford group in SU(2))
# ---------------------------------------------------------------------------

def single_qubit_clifford_su2() -> List[np.ndarray]:
    """
    Generate the 24 single-qubit Clifford gates modulo global phase
    (exact unitary 3-design on C^2; Webb 2016, Zhu 2017).
    Normalized to det(U) = 1 (elements of SU(2)).
    """
    H = (1.0 / math.sqrt(2.0)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
    S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    # Normalize to SU(2)
    gens = [H / np.sqrt(np.linalg.det(H)), S / np.sqrt(np.linalg.det(S))]

    def canonical_key(U: np.ndarray) -> Tuple[int, ...]:
        # Remove global phase +/- 1 (or any phase) by fixing first nonzero entry real > 0
        flat = U.flatten()
        for val in flat:
            if abs(val) > 1e-8:
                U_norm = U * (val.conj() / abs(val))
                break
        return tuple(np.round(np.concatenate([U_norm.real.flatten(), U_norm.imag.flatten()]) * 1e6).astype(int))

    group = {}
    queue = [I2.copy()]
    group[canonical_key(I2)] = I2.copy()
    while queue:
        cur = queue.pop()
        for g in gens:
            nxt = g @ cur
            nxt = nxt / np.sqrt(np.linalg.det(nxt))
            key = canonical_key(nxt)
            if key not in group:
                group[key] = nxt
                queue.append(nxt)
    assert len(group) == 24, f"Expected 24 Clifford elements, got {len(group)}"
    return list(group.values())


def build_A_terms_clifford() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build A0, A1_1, A1_2, A2 exactly using the 24-element single-qubit
    Clifford unitary 3-design (exact for all degree <= (3,3) polynomials in U, U*).
    """
    cliff = single_qubit_clifford_su2()
    I4 = np.eye(4, dtype=np.complex128)
    A0 = np.zeros((64, 64), dtype=np.complex128)
    A1_1 = np.zeros((64, 64), dtype=np.complex128)
    A1_2 = np.zeros((64, 64), dtype=np.complex128)
    A2 = np.zeros((64, 64), dtype=np.complex128)

    for U in cliff:
        J_Udag = choi_unitary(U.conj().T)
        J_U_T = choi_unitary(U).T  # = J_{U*}
        A0 += embed_three_pairs(J_Udag, I4, I4)
        A1_1 += embed_three_pairs(J_Udag, J_U_T, I4)
        A1_2 += embed_three_pairs(J_Udag, I4, J_U_T)
        A2 += embed_three_pairs(J_Udag, J_U_T, J_U_T)

    A0 /= 24.0
    A1_1 /= 24.0
    A1_2 /= 24.0
    A2 /= 24.0
    return A0, A1_1, A1_2, A2


# ---------------------------------------------------------------------------
# Method 2: Exact analytical Hopf-coordinate Haar integration on SU(2)
# ---------------------------------------------------------------------------

def su2_haar_monomial_integral(
    idx_u: Sequence[Tuple[int, int]], idx_ustar: Sequence[Tuple[int, int]]
) -> float:
    """
    Exact integral \int_{SU(2)} dU \prod_{(a,b) in idx_u} U_{ab} \prod_{(c,d) in idx_ustar} U^*_{cd}
    via Hopf coordinates:
        U_{00} =  cos(t) e^{ i p1},   U_{01} = -sin(t) e^{-i p2},
        U_{10} =  sin(t) e^{ i p2},   U_{11} =  cos(t) e^{-i p1},
    with Haar measure dU = (1/(4 pi^2)) sin(2t) dt dp1 dp2 on t in [0, pi/2], p1,p2 in [0, 2pi].
    Integral of cos^{2a}(t) sin^{2b}(t) sin(2t) dt = a! b! / (a + b + 1)!.
    """
    pow_cos = 0
    pow_sin = 0
    phase1 = 0
    phase2 = 0
    sign = 1

    for (r, c) in idx_u:
        if (r, c) == (0, 0):
            pow_cos += 1
            phase1 += 1
        elif (r, c) == (1, 1):
            pow_cos += 1
            phase1 -= 1
        elif (r, c) == (1, 0):
            pow_sin += 1
            phase2 += 1
        elif (r, c) == (0, 1):
            pow_sin += 1
            phase2 -= 1
            sign *= -1
        else:
            raise ValueError("Invalid qubit index")

    for (r, c) in idx_ustar:
        if (r, c) == (0, 0):
            pow_cos += 1
            phase1 -= 1
        elif (r, c) == (1, 1):
            pow_cos += 1
            phase1 += 1
        elif (r, c) == (1, 0):
            pow_sin += 1
            phase2 -= 1
        elif (r, c) == (0, 1):
            pow_sin += 1
            phase2 += 1
            sign *= -1
        else:
            raise ValueError("Invalid qubit index")

    if phase1 != 0 or phase2 != 0:
        return 0.0
    if (pow_cos % 2) != 0 or (pow_sin % 2) != 0:
        return 0.0
    a = pow_cos // 2
    b = pow_sin // 2
    return sign * math.factorial(a) * math.factorial(b) / math.factorial(a + b + 1)


def build_A_terms_exact_hopf() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Independent exact analytical computation of A0, A1_1, A1_2, A2 by exact
    Hopf-coordinate integration entry by entry in the 64x64 computational basis.

    Matrix elements of the integrand:
      <p, f | J_{U^dag} | p', f'> = (U^dag)_{f, p} ((U^dag)_{f', p'})^* = U^*_{p, f} U_{p', f'}
      <i, o | J_U^T     | i', o'> = <i', o' | J_U | i, o> = U_{o', i'} U^*_{o, i}
    """
    A0 = np.zeros((64, 64), dtype=np.complex128)
    A1_1 = np.zeros((64, 64), dtype=np.complex128)
    A1_2 = np.zeros((64, 64), dtype=np.complex128)
    A2 = np.zeros((64, 64), dtype=np.complex128)

    for row in range(64):
        p = (row >> 5) & 1
        i1 = (row >> 4) & 1
        o1 = (row >> 3) & 1
        i2 = (row >> 2) & 1
        o2 = (row >> 1) & 1
        f = row & 1
        for col in range(64):
            pp = (col >> 5) & 1
            i1p = (col >> 4) & 1
            o1p = (col >> 3) & 1
            i2p = (col >> 2) & 1
            o2p = (col >> 1) & 1
            fp = col & 1

            # A0: J_{U^dag}^{(P,F)} \otimes I_{1} \otimes I_{2}
            if i1 == i1p and o1 == o1p and i2 == i2p and o2 == o2p:
                A0[row, col] = su2_haar_monomial_integral([(pp, fp)], [(p, f)])

            # A1_1: J_{U^dag}^{(P,F)} \otimes J_U^T^{(I1,O1)} \otimes I_{2}
            if i2 == i2p and o2 == o2p:
                A1_1[row, col] = su2_haar_monomial_integral(
                    [(pp, fp), (o1p, i1p)], [(p, f), (o1, i1)]
                )

            # A1_2: J_{U^dag}^{(P,F)} \otimes I_{1} \otimes J_U^T^{(I2,O2)}
            if i1 == i1p and o1 == o1p:
                A1_2[row, col] = su2_haar_monomial_integral(
                    [(pp, fp), (o2p, i2p)], [(p, f), (o2, i2)]
                )

            # A2: J_{U^dag}^{(P,F)} \otimes J_U^T^{(I1,O1)} \otimes J_U^T^{(I2,O2)}
            A2[row, col] = su2_haar_monomial_integral(
                [(pp, fp), (o1p, i1p), (o2p, i2p)],
                [(p, f), (o1, i1), (o2, i2)],
            )

    return A0, A1_1, A1_2, A2


# ---------------------------------------------------------------------------
# Method 3: Exact Schur-Weyl / Clebsch-Gordan closed form
# ---------------------------------------------------------------------------

def build_A2_schur_weyl() -> np.ndarray:
    """
    Independent exact computation of A2 via the Schur-Weyl decomposition of
    (C^2)^{otimes 3} = H_{3/2} \oplus (H_{1/2} \otimes C^2), acting on
    A = (P, O1, O2) and B = (F, I1, I2).
    """
    # Real orthonormal Schur basis on 3 qubits (q0, q1, q2), coupling (q1, q2) first
    # j = 3/2 (4 states, m = +3/2, +1/2, -1/2, -3/2)
    e = np.eye(8, dtype=np.float64)
    # Computational basis: |000>=0, |001>=1, |010>=2, |011>=3, |100>=4, |101>=5, |110>=6, |111>=7
    s32 = np.column_stack([
        e[:, 0],                                        # |000>
        (e[:, 1] + e[:, 2] + e[:, 4]) / math.sqrt(3.0), # (|001>+|010>+|100>)/sqrt(3)
        (e[:, 3] + e[:, 5] + e[:, 6]) / math.sqrt(3.0), # (|011>+|101>+|110>)/sqrt(3)
        e[:, 7],                                        # |111>
    ])
    # j = 1/2, alpha = 0 (q1, q2 in singlet (|01>-|10>)/sqrt(2)):
    s12_0 = np.column_stack([
        (e[:, 1] - e[:, 2]) / math.sqrt(2.0),           # |0> \otimes (|01>-|10>)/sqrt(2)
        (e[:, 5] - e[:, 6]) / math.sqrt(2.0),           # |1> \otimes (|01>-|10>)/sqrt(2)
    ])
    # j = 1/2, alpha = 1 (q1, q2 in triplet coupled with q0 to j=1/2):
    # m=+1/2: sqrt(2/3)|1>|00> - sqrt(1/3)|0>(|01>+|10>)/sqrt(2)
    # m=-1/2: sqrt(1/3)|1>(|01>+|10>)/sqrt(2) - sqrt(2/3)|0>|11>
    s12_1 = np.column_stack([
        math.sqrt(2.0 / 3.0) * e[:, 4] - (e[:, 1] + e[:, 2]) / math.sqrt(6.0),
        (e[:, 5] + e[:, 6]) / math.sqrt(6.0) - math.sqrt(2.0 / 3.0) * e[:, 3],
    ])

    # Verify orthonormality
    U_schur = np.hstack([s32, s12_0, s12_1])
    assert np.allclose(U_schur.T @ U_schur, np.eye(8), atol=1e-14)

    # Intertwiners on 3 qubits:
    P32 = s32 @ s32.T  # rank 4
    E12 = [
        [s12_0 @ s12_0.T, s12_0 @ s12_1.T],
        [s12_1 @ s12_0.T, s12_1 @ s12_1.T],
    ]

    # A2 in ordering (A = (P, O1, O2), B = (F, I1, I2)):
    A2_AB = (1.0 / 4.0) * np.kron(P32, P32)
    for a in range(2):
        for b in range(2):
            A2_AB += (1.0 / 2.0) * np.kron(E12[a][b], E12[a][b])

    # Current axes: (0:P, 1:O1, 2:O2, 3:F, 4:I1, 5:I2)
    # Target  axes: (0:P, 4:I1, 1:O1, 5:I2, 2:O2, 3:F)
    return permute_subsystems_matrix(A2_AB.astype(np.complex128), DIMS, (0, 4, 1, 5, 2, 3))


def omega_operator(v: float, A_terms=None) -> np.ndarray:
    """
    Construct the 64x64 Haar-averaged performance operator Omega(v):
      Omega(v) = (1/4) [ ((1-v)/2)^2 A0 + (v(1-v)/2)(A1_1 + A1_2) + v^2 A2 ].
    """
    if A_terms is None:
        A_terms = build_A_terms_exact_hopf()
    A0, A1_1, A1_2, A2 = A_terms
    Om = 0.25 * (
        ((1.0 - v) / 2.0) ** 2 * A0
        + 0.5 * v * (1.0 - v) * (A1_1 + A1_2)
        + (v ** 2) * A2
    )
    # Enforce exact Hermiticity
    return 0.5 * (Om + Om.conj().T)


def verify_all_omega_constructions() -> None:
    """Cross-verify all three independent constructions + explicit circuit sanity checks."""
    A0_c, A1_1_c, A1_2_c, A2_c = build_A_terms_clifford()
    A0_h, A1_1_h, A1_2_h, A2_h = build_A_terms_exact_hopf()
    A2_sw = build_A2_schur_weyl()

    e0 = np.max(np.abs(A0_c - A0_h))
    e11 = np.max(np.abs(A1_1_c - A1_1_h))
    e12 = np.max(np.abs(A1_2_c - A1_2_h))
    e2_ch = np.max(np.abs(A2_c - A2_h))
    e2_sw = np.max(np.abs(A2_h - A2_sw))
    print(f"Max abs diffs: A0={e0:.2e}, A1_1={e11:.2e}, A1_2={e12:.2e}, A2(Clif-Hopf)={e2_ch:.2e}, A2(Hopf-SW)={e2_sw:.2e}")
    assert max(e0, e11, e12, e2_ch, e2_sw) < 1e-13

    # Check A0 == 0.5 * I_64
    assert np.max(np.abs(A0_h - 0.5 * np.eye(64))) < 1e-14

    # Check exact sanity tests on explicit physical combs!
    # 1) Trivial identity channel P -> F, discarding slots (prepare |0> into I1, I2, discard O1, O2):
    #    W_id = |I>><<I|_{PF} \otimes |0><0|_{I1} \otimes I_{O1} \otimes |0><0|_{I2} \otimes I_{O2}
    Phi_plus = choi_unitary(I2)  # |I>><<I|
    proj0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    W_id = embed_three_pairs(Phi_plus, np.kron(proj0, I2), np.kron(proj0, I2))
    assert abs(np.trace(W_id) - 8.0) < 1e-14

    # 2) Pass-through slot 1 once: P -> I1 (wire), O1 -> F (wire), slot 2 unused (|0> into I2, discard O2)
    #    W_pass1 = |I>><<I|_{P,I1} \otimes |I>><<I|_{O1,F} \otimes |0><0|_{I2} \otimes I_{O2}
    #    In order (P, I1, O1, F, I2, O2) -> permute to (P, I1, O1, I2, O2, F)
    W_p1_raw = np.kron(np.kron(Phi_plus, Phi_plus), np.kron(proj0, I2))
    W_p1 = permute_subsystems_matrix(W_p1_raw, DIMS, (0, 1, 2, 4, 5, 3))
    assert abs(np.trace(W_p1) - 8.0) < 1e-14

    # 3) Pass-through both slots sequentially: P -> I1, O1 -> I2, O2 -> F
    #    W_p12 = |I>><<I|_{P,I1} \otimes |I>><<I|_{O1,I2} \otimes |I>><<I|_{O2,F}
    W_p12 = np.kron(np.kron(Phi_plus, Phi_plus), Phi_plus)
    assert abs(np.trace(W_p12) - 8.0) < 1e-14

    for v in [0.0, 0.25, 0.5, 0.9, 1.0]:
        Om = omega_operator(v, (A0_h, A1_1_h, A1_2_h, A2_h))
        f_id = float(np.real(np.trace(W_id @ Om)))
        f_p1 = float(np.real(np.trace(W_p1 @ Om)))
        f_p12 = float(np.real(np.trace(W_p12 @ Om)))
        assert abs(f_id - 0.25) < 1e-14, f"f_id={f_id}"
        assert abs(f_p1 - 0.25 * (1.0 + v)) < 1e-14, f"f_p1={f_p1} vs {0.25*(1+v)}"
        assert abs(f_p12 - 0.25 * (1.0 + v * v)) < 1e-14, f"f_p12={f_p12} vs {0.25*(1+v*v)}"

    print("All Omega(v) cross-verifications and physical test circuits PASSED (error < 1e-13)!")


if __name__ == "__main__":
    verify_all_omega_constructions()
