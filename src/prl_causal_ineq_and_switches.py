"""Numerical switch scans, random robustness and bipartite causal games.

The rotation reduction is exact. The finite scans only give candidate angles
and fixed-angle SDP scores. The uniform switch bound has a separate checker.
Raw alternating SDP scores are heuristic, even when individual SDPs converge.
The exact game records are reproduced by verify_causal_games.py.
"""

from __future__ import annotations
import json
import math
import os
import time
import numpy as np
import scipy.optimize as opt
import cvxpy as cp

from choi_and_haar import (
    DIMS,
    I2, SX, SY, SZ,
    partial_trace_np,
    permute_subsystems_matrix,
)
from unreduced_sdps import cp_partial_trace, cp_tensor_eye_at, upper_tri_eq, min_eig_herm
from physical_circuits import build_omega_qs, CompiledQSWrapper
from verify_causal_games import game_records

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")


SWITCH_SCAN_NOTE = (
    "F_QS_max and theta_opt_over_pi denote the best candidate found in a finite "
    "angle scan with local refinement. The gap applies to that fixed angle only. "
    "Local convergence does not certify the global optimum."
)


def rot_y(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def random_su2(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    return np.array(
        [[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]],
        dtype=np.complex128,
    )


def solve_qs_wrapper_hermitian(Om: np.ndarray) -> float:
    """Complex-Hermitian version of the 64x64 1-slot superchannel SDP for arbitrary complex (G1, G2)."""
    dims4 = (2, 4, 4, 2)
    W = cp.Variable((64, 64), hermitian=True)
    W0 = cp.Variable((8, 8), hermitian=True)
    prob = cp.Problem(
        cp.Maximize(cp.real(cp.trace(Om @ W))),
        [
            W >> 0,
            W0 >> 0,
            upper_tri_eq(cp_partial_trace(W, dims4, [3]), cp.kron(W0, np.eye(4)), False),
            upper_tri_eq(cp_partial_trace(W0, (2, 4), [1]), np.eye(2), False),
        ],
    )
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    return float(np.real(np.trace(W.value @ Om)))


def solve_qs_primal_only(qs_sdp: CompiledQSWrapper, Om: np.ndarray) -> float:
    assert np.max(np.abs(Om.imag)) < 1e-12
    Om_r = Om.real.copy()
    qs_sdp.Om_p.value = Om_r
    qs_sdp.prob_p.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    return float(np.trace(qs_sdp.W.value @ Om_r))


def run_memory_free_switch_classification():
    print("=" * 78)
    print("PART 1: NUMERICAL ANGLE SCAN FOR UNITARY INTERMEDIATE GATES")
    print("=" * 78)
    qs_sdp = CompiledQSWrapper()

    # 1. Verify exact Haar-invariance reduction: F_QS(G1, G2) == F_QS(I, R_Y(theta))
    rng = np.random.default_rng(20260420)
    print("\n1a. Verifying Haar-invariance reduction (G1, G2) -> (I, R_Y(theta)) on 2 random SU(2)^2 pairs (v=0.75):", flush=True)
    reduction_checks = []
    for k in range(2):
        G1 = random_su2(rng)
        G2 = random_su2(rng)
        tr_val = abs(np.trace(G1.conj().T @ G2)) / 2.0
        tr_val = min(1.0, max(0.0, float(tr_val)))
        theta = 2.0 * math.acos(tr_val)
        Om_gen = build_omega_qs(0.75, G1, G2)
        F_gen = solve_qs_wrapper_hermitian(Om_gen)
        Om_red = build_omega_qs(0.75, I2, rot_y(theta))
        F_red = solve_qs_primal_only(qs_sdp, Om_red)
        diff = abs(F_gen - F_red)
        print(f"  Pair {k+1}: theta = {theta:.6f} rad, F(G1,G2) = {F_gen:.10f}, F(I,Ry) = {F_red:.10f}, |diff| = {diff:.2e}", flush=True)
        assert diff < 1e-7
        reduction_checks.append({"pair": k + 1, "theta": theta, "F_gen": F_gen, "F_red": F_red, "diff": diff})

    # 2. Scan theta in [0, pi] at representative v values
    print("\n1b. Scanning theta in [0, pi] (9 angles) at v in {0.1, 0.25, 0.5, 0.75, 0.9, 1.0}:", flush=True)
    thetas = np.linspace(0.0, math.pi, 9)
    v_scan_angles = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    angle_curves = {}
    for v in v_scan_angles:
        vals = []
        for th in thetas:
            Om = build_omega_qs(v, I2, rot_y(float(th)))
            vals.append(solve_qs_primal_only(qs_sdp, Om))
        angle_curves[str(v)] = [float(x) for x in vals]
        imax = int(np.argmax(vals))
        FA = 0.25 + (1.0 + math.sqrt(5.0)) / 8.0 * v
        print(
            f"  v={v:4.2f}: F(th=0)={vals[0]:.6f}, F(th=pi/2)={vals[4]:.6f}, "
            f"F(th=pi)={vals[-1]:.6f}, max={vals[imax]:.6f} at th={thetas[imax]/math.pi:.4f}*pi "
            f"(F_A={FA:.6f}, gap F_A-max={FA-vals[imax]:+.6f})",
            flush=True,
        )

    # 3. Coarse scan and bounded local refinement at 15 visibility values.
    print("\n1c. Candidate switch scores at 15 visibility points:", flush=True)
    v_15 = [0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 1.0 / 3.0, 0.5, 0.75, 0.9, 0.99, 1.0]
    opt_switch_rows = []
    for v in v_15:
        FA = 0.25 + (1.0 + math.sqrt(5.0)) / 8.0 * v
        F_bare = solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, I2))
        F_pi = solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, rot_y(math.pi)))
        search = {"success": None, "message": "All angles tie at v=0", "nfev": 0}
        fixed_status = None
        if v == 0.0:
            th_opt, F_max, dgap = 0.0, 0.25, 0.0
        else:
            coarse_th = [0.0, 0.25 * math.pi, 0.5 * math.pi, 0.75 * math.pi, math.pi]
            coarse_f = [
                F_bare,
                solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, rot_y(coarse_th[1]))),
                solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, rot_y(coarse_th[2]))),
                solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, rot_y(coarse_th[3]))),
                F_pi,
            ]
            ibest = int(np.argmax(coarse_f))
            lo = coarse_th[max(0, ibest - 1)]
            hi = coarse_th[min(len(coarse_th) - 1, ibest + 1)]
            res_opt = opt.minimize_scalar(
                lambda t: -solve_qs_primal_only(qs_sdp, build_omega_qs(v, I2, rot_y(float(t)))),
                bounds=(float(lo), float(hi)),
                method="bounded",
                options={"xatol": 1e-4, "maxiter": 40},
            )
            search = {
                "success": bool(res_opt.success), "message": str(res_opt.message),
                "nfev": int(res_opt.nfev), "bounds": [lo, hi], "xatol": 1e-4, "maxiter": 40,
                "theta": float(res_opt.x), "score": float(-res_opt.fun),
            }
            if not res_opt.success:
                print(f"  Local refinement at v={v} did not converge: {res_opt.message}")
            # Keep the best coarse point if the refinement is worse.
            th_opt = float(coarse_th[ibest])
            if -res_opt.fun > coarse_f[ibest] + 1e-10:
                th_opt = float(res_opt.x)
            # Check primal and dual for the selected angle only.
            chk = qs_sdp.solve(build_omega_qs(v, I2, rot_y(th_opt)))
            F_max = chk["primal"]
            dgap = chk["gap"]
            fixed_status = {"primal": qs_sdp.prob_p.status, "dual": qs_sdp.prob_d.status}
        print(
            f"  v={v:6.4f}: F_bare={F_bare:.8f}, F(I,Y)={F_pi:.8f}, "
            f"candidate={F_max:.8f} (theta={th_opt/math.pi:.4f}pi, gap={dgap:.1e}), "
            f"F_A={FA:.8f}, F_A - candidate = {FA - F_max:+.8f}",
            flush=True,
        )
        opt_switch_rows.append({
            "v": v, "F_bare": F_bare, "F_IY": F_pi, "F_QS_max": F_max, "gap": dgap,
            "local_refinement": search, "fixed_angle_status": fixed_status,
            "theta_opt_over_pi": th_opt / math.pi, "F_A": FA, "F_A_minus_F_QS_max": FA - F_max,
        })

    return {
        "scan_interpretation": SWITCH_SCAN_NOTE,
        "haar_reduction_checks": reduction_checks,
        "thetas_over_pi": [float(t / math.pi) for t in thetas],
        "angle_curves": angle_curves,
        "opt_switch_15": opt_switch_rows,
    }


# ---------------------------------------------------------------------------
# PART 2: Exact Tr_F(W_D^*(v)), Robustness of Causal Nonseparability, and
#         Causal Inequality Tests (OCB, GYNI, LGYNI and symbol exclusion)
# ---------------------------------------------------------------------------

def build_analytic_W_D_noF(v: float) -> tuple[np.ndarray, float, float]:
    """
    Construct exact analytical 32x32 Tr_F(W_D^*(v)) on (P, I1, O1, I2, O2)
    from the Schur-Weyl parameters (x_D(v), y_D(v)).
    Recall:
      W_12(x, y) = 1/2 [ x PsPs + (1-3x) PsPa + y PaPs + (1-3y) PaPa ] on (P,O1)x(I1,I2)
      Tr_F(W_D^*) = W_12 \otimes I_O2 + perm(W_12 \otimes I_O2)  (for ALL x, y in D_D,
      even when 1 - 3y < 0, where W_12 is not PSD individually, yet Tr_F(W_D^*) >= 0!)
    """
    from dense_analytical_and_metrics import solve_D_exact
    _,pD,qD = solve_D_exact(v)
    xD = (3.0 * pD - qD) / 6.0
    yD = (3.0 * qD - pD) / 6.0

    SWAP2 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    Ps = 0.5 * (np.eye(4) + SWAP2)
    Pa = 0.5 * (np.eye(4) - SWAP2)
    # Build W12 on (P, O1, I1, I2), then permute to (P, I1, O1, I2)
    M_PO_II = 0.5 * (
        xD * np.kron(Ps, Ps)
        + (1.0 - 3.0 * xD) * np.kron(Ps, Pa)
        + yD * np.kron(Pa, Ps)
        + (1.0 - 3.0 * yD) * np.kron(Pa, Pa)
    )
    W12 = permute_subsystems_matrix(M_PO_II, (2, 2, 2, 2), (0, 2, 1, 3))
    T12 = np.kron(W12, np.eye(2))  # (P, I1, O1, I2, O2)
    # Swap slot 1 (I1=1, O1=2) <-> slot 2 (I2=3, O2=4)
    T21 = permute_subsystems_matrix(T12, (2, 2, 2, 2, 2), (0, 3, 4, 1, 2))
    W_noF = T12 + T21
    return W_noF, xD, yD


def robustness_open_past(W_noF: np.ndarray) -> float:
    """
    Random robustness of causal nonseparability for open-past process W_noF (Tr=8) on (P, I1, O1, I2, O2):
      min r >= 0  s.t.  W_noF + r * (I_32 / 4) = W12 x I_O2 + emb(W21 x I_O1)
      with W12, W21, We1, We2 >= 0,
      Tr_{I2}(W12) = We1 x I_O1, Tr_{I1}(W21) = We2 x I_O2,
      Tr_{I1}(We1) + Tr_{I2}(We2) = (1 + r) I_P.
    """
    dims_noF = (2, 2, 2, 2, 2)
    r = cp.Variable(nonneg=True)
    W12 = cp.Variable((16, 16), symmetric=True)
    W21 = cp.Variable((16, 16), symmetric=True)
    We1 = cp.Variable((4, 4), symmetric=True)
    We2 = cp.Variable((4, 4), symmetric=True)
    emb_21 = cp_tensor_eye_at(W21, (2, 2, 2, 2), [0, 1, 3, 4], dims_noF)
    prob = cp.Problem(
        cp.Minimize(r),
        [
            W12 >> 0, W21 >> 0, We1 >> 0, We2 >> 0,
            upper_tri_eq(W_noF + r * (np.eye(32) / 4.0), cp.kron(W12, np.eye(2)) + emb_21, True),
            upper_tri_eq(cp_partial_trace(W12, (2, 2, 2, 2), [3]), cp.kron(We1, np.eye(2)), True),
            upper_tri_eq(cp_partial_trace(W21, (2, 2, 2, 2), [1]), cp.kron(We2, np.eye(2)), True),
            upper_tri_eq(
                cp_partial_trace(We1, (2, 2), [1]) + cp_partial_trace(We2, (2, 2), [1]),
                (1.0 + r) * np.eye(2),
                True,
            ),
        ],
    )
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    return float(r.value)


def robustness_bipartite(W_bip: np.ndarray, d_AI: int = 2, d_AO: int = 2, d_BI: int = 2, d_BO: int = 2) -> float:
    """
    Random robustness of causal nonseparability for a standard bipartite process matrix W_bip
    on (A_I, A_O, B_I, B_O) with Tr(W_bip) = d_AO * d_BO:
      min r >= 0  s.t.  W_bip + r * (I / (d_AI * d_BI)) = W^{A<B} + W^{B<A}
      where W^{A<B} = M_AB x I_BO (>=0), Tr_{B_I}(M_AB) = rho_A x I_AO,
            W^{B<A} = emb(M_BA x I_AO) (>=0), Tr_{A_I}(M_BA) = rho_B x I_BO,
            Tr(rho_A) + Tr(rho_B) = 1 + r.
    """
    dims4 = (d_AI, d_AO, d_BI, d_BO)
    D = d_AI * d_AO * d_BI * d_BO
    r = cp.Variable(nonneg=True)
    M_AB = cp.Variable((d_AI * d_AO * d_BI, d_AI * d_AO * d_BI), symmetric=True)
    M_BA = cp.Variable((d_AI * d_BI * d_BO, d_AI * d_BI * d_BO), symmetric=True)
    rho_A = cp.Variable((d_AI, d_AI), symmetric=True)
    rho_B = cp.Variable((d_BI, d_BI), symmetric=True)
    emb_BA = cp_tensor_eye_at(M_BA, (d_AI, d_BI, d_BO), [0, 2, 3], dims4)
    prob = cp.Problem(
        cp.Minimize(r),
        [
            M_AB >> 0, M_BA >> 0, rho_A >> 0, rho_B >> 0,
            upper_tri_eq(
                W_bip + r * (np.eye(D) / float(d_AI * d_BI)),
                cp.kron(M_AB, np.eye(d_BO)) + emb_BA,
                True,
            ),
            upper_tri_eq(cp_partial_trace(M_AB, (d_AI, d_AO, d_BI), [2]), cp.kron(rho_A, np.eye(d_AO)), True),
            upper_tri_eq(cp_partial_trace(M_BA, (d_AI, d_BI, d_BO), [0]), cp.kron(rho_B, np.eye(d_BO)), True),
            cp.trace(rho_A) + cp.trace(rho_B) == 1.0 + r,
        ],
    )
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    return float(r.value)


def seesaw_bipartite_causal_game(
    W_bip: np.ndarray,
    d_AI: int,
    d_AO: int,
    d_BI: int,
    d_BO: int,
    game: str = "OCB",
    n_starts: int = 12,
    n_iters: int = 20,
    seed: int = 42,
) -> float:
    """
    Return the raw best alternating SDP score over local instruments.
    This diagnostic can miss even deterministic strategies. See the accompanying
    exact records for baselines and optima on the canonical test processes.
      Alice: for x in {0,1}, CPTP instrument {A_{a|x}}_{a in {0,1}} on (A_I, A_O),
             sum_a Tr_{A_O}(A_{a|x}) = I_{A_I}, A_{a|x} >= 0 (in Choi^T convention so p(a,b|x,y) = Tr[W (A_{a|x} x B_{b|y})]).
      Bob:   for y in {0,1} (or y=(b_in, b') in OCB), CPTP instrument {B_{b|y}}.
    Games:
      - OCB (Oreshkov-Costa-Brukner 2012): x in {0,1}, y=(y0, y1) in {0,1}^2 (4 settings for Bob),
        outputs a, b in {0,1}:
        p_succ = 1/2 [ P(b = x | y1 = 0) + P(a = y0 | y1 = 1) ]
               = (1/8) sum_{x, y0} [ P(b=x | x, y0, 0) + P(a=y0 | x, y0, 1) ].
        Causal bound = 3/4 = 0.75; OCB quantum violation = (2 + sqrt(2))/4 = 0.85355.
      - GYNI (Branciard et al. 2016): x, y in {0,1}, a, b in {0,1}:
        p_succ = (1/4) sum_{x, y} P(a = y, b = x | x, y).
        Causal bound = 1/2 = 0.50.
      - LGYNI (Branciard et al. 2016): x, y in {0,1}, a, b in {0,1}:
        p_succ = (1/4) sum_{x, y} P(x*(a XOR y) = 0, y*(b XOR x) = 0 | x, y).
        Each party guesses the other's input when its own input is 1.
        Causal bound = 3/4.
    """
    rng = np.random.default_rng(seed)
    dA = d_AI * d_AO
    dB = d_BI * d_BO
    W_r = 0.5 * (W_bip + W_bip.conj().T)
    W_4 = W_r.reshape(dA, dB, dA, dB)

    if game == "OCB":
        # Alice: x in {0,1}, a in {0,1}. Bob: y_idx = 2*y0 + y1 in {0,1,2,3}, b in {0,1}.
        nX, nY = 2, 4
        # Payoff tensor C[x, y_idx, a, b]
        C = np.zeros((nX, nY, 2, 2), dtype=float)
        for x in range(2):
            for y0 in range(2):
                for y1 in range(2):
                    y_idx = 2 * y0 + y1
                    for a in range(2):
                        for b in range(2):
                            if y1 == 0 and b == x:
                                C[x, y_idx, a, b] = 1.0 / 8.0
                            elif y1 == 1 and a == y0:
                                C[x, y_idx, a, b] = 1.0 / 8.0
    elif game == "GYNI":
        nX, nY = 2, 2
        C = np.zeros((nX, nY, 2, 2), dtype=float)
        for x in range(2):
            for y in range(2):
                C[x, y, y, x] = 0.25
    elif game == "LGYNI":
        nX, nY = 2, 2
        C = np.zeros((nX, nY, 2, 2), dtype=float)
        for x in range(2):
            for y in range(2):
                for a in range(2):
                    for b in range(2):
                        if (x * (a ^ y) == 0) and (y * (b ^ x) == 0):
                            C[x, y, a, b] = 0.25
    else:
        raise ValueError(game)

    def random_instrument(dI, dO, n_set):
        inst = []
        for _ in range(n_set):
            # Random POVM + random state re-preparation
            M = rng.standard_normal((dI, dI)) + 1j * rng.standard_normal((dI, dI))
            U, _, _ = np.linalg.svd(M)
            P0 = U[:, : dI // 2] @ U[:, : dI // 2].conj().T
            P1 = np.eye(dI) - P0
            s0 = rng.standard_normal(dO) + 1j * rng.standard_normal(dO)
            s0 /= np.linalg.norm(s0)
            s1 = rng.standard_normal(dO) + 1j * rng.standard_normal(dO)
            s1 /= np.linalg.norm(s1)
            A0 = np.kron(P0.T, np.outer(s0, s0.conj()))
            A1 = np.kron(P1.T, np.outer(s1, s1.conj()))
            inst.append([A0, A1])
        return inst

    def solve_alice(B_inst):
        # For each x, maximize sum_{a} Tr[M_{x,a} A_{a|x}] where
        # M_{x,a} = sum_{y, b} C[x,y,a,b] Tr_B[W (I_A x B_{b|y})]
        A_new = []
        tot = 0.0
        for x in range(nX):
            Ms = []
            for a in range(2):
                M = np.zeros((dA, dA), dtype=np.complex128)
                for y in range(nY):
                    for b in range(2):
                        c = C[x, y, a, b]
                        if c != 0.0:
                            # Tr_B[W (I_A x B)] = sum_{j,l} W[i,j,k,l] B[l,j]
                            M += c * np.einsum("ijkl,lj->ik", W_4, B_inst[y][b])
                Ms.append(0.5 * (M + M.conj().T))
            A0 = cp.Variable((dA, dA), hermitian=True)
            A1 = cp.Variable((dA, dA), hermitian=True)
            prob = cp.Problem(
                cp.Maximize(cp.real(cp.trace(Ms[0] @ A0) + cp.trace(Ms[1] @ A1))),
                [
                    A0 >> 0, A1 >> 0,
                    cp.partial_trace(A0 + A1, (d_AI, d_AO), axis=1) == np.eye(d_AI),
                ],
            )
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
            A_new.append([A0.value, A1.value])
            tot += float(prob.value)
        return A_new, tot

    def solve_bob(A_inst):
        B_new = []
        tot = 0.0
        for y in range(nY):
            Ms = []
            for b in range(2):
                M = np.zeros((dB, dB), dtype=np.complex128)
                for x in range(nX):
                    for a in range(2):
                        c = C[x, y, a, b]
                        if c != 0.0:
                            M += c * np.einsum("ijkl,ki->jl", W_4, A_inst[x][a])
                Ms.append(0.5 * (M + M.conj().T))
            B0 = cp.Variable((dB, dB), hermitian=True)
            B1 = cp.Variable((dB, dB), hermitian=True)
            prob = cp.Problem(
                cp.Maximize(cp.real(cp.trace(Ms[0] @ B0) + cp.trace(Ms[1] @ B1))),
                [
                    B0 >> 0, B1 >> 0,
                    cp.partial_trace(B0 + B1, (d_BI, d_BO), axis=1) == np.eye(d_BI),
                ],
            )
            prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
            B_new.append([B0.value, B1.value])
            tot += float(prob.value)
        return B_new, tot

    best_val = -1.0
    for s in range(n_starts):
        B_cur = random_instrument(d_BI, d_BO, nY)
        prev = -1.0
        for it in range(n_iters):
            A_cur, valA = solve_alice(B_cur)
            B_cur, valB = solve_bob(A_cur)
            if abs(valB - prev) < 1e-8:
                break
            prev = valB
        if valB > best_val:
            best_val = valB
    return float(best_val)


def run_causal_structure_and_inequalities():
    print("\n" + "=" * 78)
    print("PART 2: CAUSAL NONSEPARABILITY ROBUSTNESS & CAUSAL INEQUALITIES OF W_D^*(v)")
    print("=" * 78)

    # First verify our analytic Tr_F(W_D^*(v)) matches unreduced SDP W_D at v=0.5 and v=1.0
    npz = np.load(os.path.join(DATA_DIR, "optimal_W_matrices.npz"))
    for v_chk, key in [(0.5, "W_D_v0500"), (1.0, "W_D_v1000")]:
        W_anal, xD, yD = build_analytic_W_D_noF(v_chk)
        W_sdp = partial_trace_np(npz[key], DIMS, [5])
        err = float(np.max(np.abs(W_anal - W_sdp)))
        print(f"  Analytic Tr_F(W_D^*) vs unreduced SDP at v={v_chk}: max|diff|={err:.2e}, (xD={xD:.6f}, yD={yD:.6f})")

    # Inspect Pauli decomposition of W_bip(v=1) = <0|_P Tr_F(W_D^*(1)) |0>_P
    W_noF_1, _, _ = build_analytic_W_D_noF(1.0)
    W_bip_1 = W_noF_1[:16, :16].copy()  # p=0 block, since P is qubit 0 (MSB)!
    print(f"\n  W_bip(1) = <0|_P Tr_F(W_D^*(1)) |0>_P: Tr={np.trace(W_bip_1):.6f}, min_eig={min_eig_herm(W_bip_1):.2e}")
    # Expand W_bip(1) in Pauli basis on (I1, O1, I2, O2)
    PAULIS = [("I", I2), ("X", SX), ("Y", SY), ("Z", SZ)]
    pauli_terms = []
    for n1, P1 in PAULIS:
        for n2, P2 in PAULIS:
            for n3, P3 in PAULIS:
                for n4, P4 in PAULIS:
                    P = np.kron(np.kron(P1, P2), np.kron(P3, P4))
                    c = float(np.real(np.trace(P @ W_bip_1))) / 16.0
                    if abs(c) > 1e-10:
                        pauli_terms.append((f"{n1}{n2}{n3}{n4}", c))
    print("  Nonzero Pauli terms of W_bip(1) on (I1, O1, I2, O2):")
    for lbl, c in pauli_terms:
        print(f"    {lbl}: {c:+.8f}")

    # Compute random robustness across v values for:
    # (a) Open-past Tr_F(W_D^*(v)) on (P, I1, O1, I2, O2)
    # (b) Fixed-past W_bip(v) = <0|_P Tr_F(W_D^*(v)) |0>_P on (I1, O1, I2, O2)
    # (c) Feed half a Bell pair into P and give its reference to Alice.
    # This retains the P index, with a factor 1/2 from normalisation.
    # The class D constraints imply validity on (P I1, O1, I2, O2).
    W_ext_1 = 0.5 * W_noF_1
    assert np.isclose(np.trace(W_ext_1), 4.0)
    assert min_eig_herm(W_ext_1) >= -1e-12
    print("\n  Checking causal nonseparability robustness across v:")
    v_rob = [0.05, 0.074, 0.075, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 0.9, 1.0]
    rob_rows = []
    for v in v_rob:
        W_noF, xD, yD = build_analytic_W_D_noF(v)
        W_bip = W_noF[:16, :16].copy()
        W_ext = 0.5 * W_noF.copy()
        r_open = robustness_open_past(W_noF)
        r_bip = robustness_bipartite(W_bip, 2, 2, 2, 2)
        r_ext = robustness_bipartite(W_ext, 4, 2, 2, 2)
        print(
            f"  v={v:6.3f} (yD={yD:.5f}): r_cn(open-past)={r_open:.8f}, "
            f"r_cn(fixed-|0>_P bip)={r_bip:.8f}, r_cn(P-to-Alice ext)={r_ext:.8f}"
        )
        rob_rows.append({
            "v": v, "xD": xD, "yD": yD,
            "r_cn_open_past": r_open,
            "r_cn_fixed_past_bip": r_bip,
            "r_cn_P_to_Alice_ext": r_ext,
        })

    # Sanity-check our see-saw solver on the canonical OCB process matrix first!
    print("\n  Sanity-checking see-saw solver on canonical OCB process matrix W_OCB:")
    # In OCB (Nat. Comm. 2012, Eq. 12): W = (1/4)[I + 1/sqrt(2) (A_2^z B_1^z + A_1^z B_1^x B_2^z)]
    # where A_1 = A_I, A_2 = A_O, B_1 = B_I, B_2 = B_O!
    W_OCB = 0.25 * (
        np.eye(16)
        + (1.0 / math.sqrt(2.0)) * (
            np.kron(np.kron(I2, SZ), np.kron(SZ, I2))
            + np.kron(np.kron(SZ, I2), np.kron(SX, SZ))
        )
    )
    print(f"    W_OCB min_eig = {min_eig_herm(W_OCB):.2e}, r_cn(W_OCB) = {robustness_bipartite(W_OCB):.8f}")
    ocb_bench = seesaw_bipartite_causal_game(W_OCB, 2, 2, 2, 2, game="OCB", n_starts=6, n_iters=15, seed=1)
    print(f"    See-saw OCB score on W_OCB = {ocb_bench:.8f} (exact theoretical (2+sqrt(2))/4 = {(2+math.sqrt(2))/4:.8f})")

    # Now test W_bip(1) and W_ext(1) on OCB, GYNI, and LGYNI!
    print("\n  Testing bipartite causal inequalities on W_bip(1) (2x2x2x2) and W_ext(1) (4x2x2x2):")
    ineq_results = {"W_OCB_benchmark": ocb_bench}
    for name, Wmat, dims in [
        ("W_bip_v1", W_bip_1, (2, 2, 2, 2)),
        ("W_ext_v1", W_ext_1, (4, 2, 2, 2)),
    ]:
        ineq_results[name] = {}
        for game, bound in [("OCB", 0.75), ("GYNI", 0.50), ("LGYNI", 0.75)]:
            t0 = time.perf_counter()
            val = seesaw_bipartite_causal_game(Wmat, *dims, game=game, n_starts=12, n_iters=20, seed=101)
            dt = time.perf_counter() - t0
            print(f"    {name:8s} | {game:5s}: best see-saw = {val:.8f} (causal bound = {bound:.4f}, excess = {val-bound:+.6e}) [{dt:.1f}s]")
            ineq_results[name][game] = {"best_seesaw": val, "causal_bound": bound, "excess": val - bound}

    records = game_records(ineq_results)
    print("Exact scores from explicit instruments:")
    print(json.dumps(records["exact"], indent=2))
    return {
        "W_bip_v1_paulis": pauli_terms,
        "robustness_scan": rob_rows,
        "causal_inequalities": records,
    }


def main():
    t0 = time.perf_counter()
    res_sw = run_memory_free_switch_classification()
    res_ci = run_causal_structure_and_inequalities()
    out = {
        "memory_free_switches": res_sw,
        "causal_nonseparability_and_inequalities": res_ci,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = os.path.join(DATA_DIR, "prl_switch_and_causal_ineq.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved results to {out_path} (total time {out['elapsed_seconds']:.1f}s)")


if __name__ == "__main__":
    main()
