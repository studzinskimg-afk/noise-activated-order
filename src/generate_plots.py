"""
Generate publication-quality vector PDF and high-resolution PNG figures:
  1. fig1_fidelities_overview.pdf:
       Optimal fidelities F_A, F_B, F_C, F_D, Bare Quantum Switch, and 1-use bound
       over v in [0, 1], with exact analytical curves and independent unreduced 64x64 SDP markers.
  2. fig2_pairwise_differences.pdf:
       Two-panel figure showing F_B - F_A, F_C - F_B, F_D - F_C on linear scale (left)
       and log-log scale (right, illustrating exact v^3 scaling, 15:1 ratio, and sharp v_* onset).
  3. fig3_phase_diagram_and_coherence.pdf:
       Two-panel geometric mechanism figure:
         (a) Schur-Weyl (p, q) feasible domains and optimal trajectories for A, B, C, D
         (b) Single-error coherence d_{23}(v) in Class C (+sqrt(d22 d33)) vs Class B (crosses 0 at v~0.723).
  4. fig4_transition_zoom_and_diagnostics.pdf:
       Two-panel verification figure:
         (a) Zoom around v_* = 0.074639 showing F_D - F_C and causal witness -Tr[S_wit Tr_F(W_D^*)]
         (b) Primal-dual gaps and linear residuals across the unreduced 64x64 SDP scan.
"""

from __future__ import annotations
import csv
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

V_STAR = 0.07463919182295397
V_DSTAR = 0.15723322233835112
with open(os.path.join(DATA_DIR, "exact_key_metrics.json")) as f:
    _metrics = json.load(f)
V_PEAK = _metrics["peak_C_minus_B"]["v_peak"]
V_SIGN = _metrics["v_d23_B_zero_crossing"]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
})

COLORS = {
    "A": "#1f77b4",    # blue
    "B": "#2ca02c",    # green
    "C": "#d62728",    # red
    "D": "#7b2cbf",    # purple
    "QS": "#e67e22",   # orange
    "1use": "#6c757d", # gray
}


def load_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
            rows.append(out)
    return rows


def main():
    dense = load_csv(os.path.join(DATA_DIR, "analytical_curves_dense.csv"))
    pts15 = load_csv(os.path.join(DATA_DIR, "unreduced_15points.csv"))
    qs_rows = load_csv(os.path.join(DATA_DIR, "quantum_switch_comparison.csv"))
    adapt_path = os.path.join(DATA_DIR, "unreduced_adaptive_scan.csv")
    adapt = load_csv(adapt_path) if os.path.exists(adapt_path) else pts15
    with open(os.path.join(DATA_DIR, "adversarial_audit_results.json"), "r") as f:
        audit = json.load(f)

    vd = np.array([r["v"] for r in dense])
    FA_d = np.array([r["F_A"] for r in dense])
    FB_d = np.array([r["F_B"] for r in dense])
    FC_d = np.array([r["F_C"] for r in dense])
    FD_d = np.array([r["F_D"] for r in dense])
    F1_d = np.array([r["F_1use"] for r in dense])

    v15 = np.array([r["v"] for r in pts15])
    va = np.array([r["v"] for r in adapt])
    vqs = np.array([r["v"] for r in qs_rows])
    Fqs = np.array([r["F_QS_bare"] for r in qs_rows])

    # =========================================================================
    # FIGURE 1: Overview of Optimal Fidelities over v in [0, 1]
    # =========================================================================
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(vd, FD_d, color=COLORS["D"], label="Class D: General process matrices (exact)")
    ax.plot(vd, FC_d, color=COLORS["C"], label="Class C: Full QC-QC (exact)")
    ax.plot(vd, FB_d, color=COLORS["B"], label="Class B: Sequential definite order (exact)")
    ax.plot(vd, FA_d, color=COLORS["A"], label=r"Class A: Parallel, $\frac{1}{4}+\frac{1+\sqrt{5}}{8}v$")
    ax.plot(vqs, Fqs, color=COLORS["QS"], ls="--", lw=1.6, marker="s", ms=3.8, label="Bare quantum switch + pre/post + memory")
    ax.plot(vd, F1_d, color=COLORS["1use"], ls=":", lw=1.4, label=r"Single-use optimal, $\frac{1+v}{4}$")

    # Overlay independent unreduced 64x64 SDP markers (15 required points)
    for cls, mk in [("D", "o"), ("C", "^"), ("B", "D"), ("A", "v")]:
        ax.scatter(
            v15, [r[f"F_{cls}_primal"] for r in pts15],
            color=COLORS[cls], marker=mk, s=26, facecolor="white", linewidths=1.1, zorder=5,
            label=None,
        )
    # Single legend entry for unreduced SDP markers
    ax.scatter([], [], color="#333333", marker="o", s=26, facecolor="white", linewidths=1.1, label="Unreduced $64\\times 64$ SDP (15 points)")

    ax.axvline(V_STAR, color="#444444", ls=":", lw=1.0, alpha=0.8)
    ax.axvline(V_DSTAR, color="#777777", ls="-.", lw=0.9, alpha=0.7)
    ax.annotate(r"$v_* \approx 0.0746$", xy=(V_STAR, 0.44), xytext=(0.095, 0.505),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8), fontsize=8.3, color="#333333")
    ax.annotate(r"$v_{**} \approx 0.1572$", xy=(V_DSTAR, 0.41), xytext=(0.205, 0.455),
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8), fontsize=8.3, color="#555555")

    # Right endpoint exact annotations
    ax.annotate(r"$\frac{5+2\sqrt{6}}{12}$", xy=(1.0, (5+2*math.sqrt(6))/12), xytext=(1.015, 0.822), fontsize=8.5, color=COLORS["D"])
    ax.annotate(r"$\frac{3}{4}$", xy=(1.0, 0.75), xytext=(1.015, 0.745), fontsize=9.0, color=COLORS["C"])
    ax.annotate(r"$\frac{3+\sqrt{5}}{8}$", xy=(1.0, (3+math.sqrt(5))/8), xytext=(1.015, 0.648), fontsize=8.5, color=COLORS["A"])
    ax.annotate(r"$\frac{1}{2}$", xy=(1.0, 0.50), xytext=(1.015, 0.495), fontsize=9.0, color=COLORS["QS"])

    ax.set_xlim(-0.01, 1.09)
    ax.set_ylim(0.22, 0.86)
    ax.set_xlabel(r"Depolarising visibility $v$")
    ax.set_ylabel(r"Optimal entanglement fidelity $F(v)$")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)
    fig.savefig(os.path.join(FIG_DIR, "fig1_fidelities_overview.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig1_fidelities_overview.png"), dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: Pairwise Separations (Linear + Log-Log)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel (a): Linear scale
    ax1.plot(vd, FB_d - FA_d, color=COLORS["B"], label=r"$F_B(v) - F_A(v)$ (Seq $-$ Par)")
    ax1.plot(vd, FC_d - FB_d, color=COLORS["C"], label=r"$F_C(v) - F_B(v)$ (QC-QC $-$ Seq)")
    ax1.plot(vd, FD_d - FC_d, color=COLORS["D"], label=r"$F_D(v) - F_C(v)$ (Gen $-$ QC-QC)")
    ax1.scatter(va, [r["diff_B_A"] for r in adapt], color=COLORS["B"], s=14, alpha=0.75, zorder=4)
    ax1.scatter(va, [r["diff_C_B"] for r in adapt], color=COLORS["C"], s=14, alpha=0.75, zorder=4)
    ax1.scatter(va, [r["diff_D_C"] for r in adapt], color=COLORS["D"], s=14, alpha=0.75, zorder=4)
    ax1.axvline(V_STAR, color="#444444", ls=":", lw=1.0)
    ax1.axvline(V_PEAK, color=COLORS["C"], ls="--", lw=0.9, alpha=0.6)
    ax1.annotate(
        r"Peak $0.02012$" + "\n" + r"at $v \approx 0.693$",
        xy=(V_PEAK, 0.02012), xytext=(0.43, 0.042),
        arrowprops=dict(arrowstyle="->", color=COLORS["C"], lw=1.0),
        fontsize=8.5, color=COLORS["C"],
    )
    ax1.set_xlim(0.0, 1.01)
    ax1.set_ylim(-0.003, 0.102)
    ax1.set_xlabel(r"Depolarising visibility $v$")
    ax1.set_ylabel(r"Fidelity separation $\Delta F(v)$")
    ax1.set_title(r"(a) Pairwise separations across $v \in [0, 1]$")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Log-log scale showing v^3 asymptotics & sharp v_* phase transition
    m_pos = vd > 0
    ax2.loglog(vd[m_pos], np.maximum(1e-16, (FB_d - FA_d)[m_pos]), color=COLORS["B"], label=r"$F_B - F_A$")
    ax2.loglog(vd[m_pos], np.maximum(1e-16, (FC_d - FB_d)[m_pos]), color=COLORS["C"], label=r"$F_C - F_B$")
    m_dc = vd > V_STAR
    ax2.loglog(vd[m_dc], (FD_d - FC_d)[m_dc], color=COLORS["D"], label=r"$F_D - F_C$ ($v > v_*$)")

    # Asymptotic reference lines
    v_ref = np.logspace(-2, -0.8, 50)
    ax2.loglog(v_ref, (math.sqrt(5) / 64.0) * v_ref ** 3, color=COLORS["B"], ls="--", lw=1.1, alpha=0.75, label=r"$\frac{\sqrt{5}}{64} v^3$")
    ax2.loglog(v_ref, (15 * math.sqrt(5) / 64.0) * v_ref ** 3, color=COLORS["C"], ls="--", lw=1.1, alpha=0.75, label=r"$\frac{15\sqrt{5}}{64} v^3$")

    # Overlay unreduced SDP points (flooring D-C <= 0 at 1e-13 to visualize noise floor)
    va_p = np.array([r["v"] for r in adapt if r["v"] > 0])
    ax2.scatter(va_p, [max(1e-13, r["diff_B_A"]) for r in adapt if r["v"] > 0], color=COLORS["B"], s=16, facecolor="white", lw=1.0, zorder=5)
    ax2.scatter(va_p, [max(1e-13, r["diff_C_B"]) for r in adapt if r["v"] > 0], color=COLORS["C"], s=16, facecolor="white", lw=1.0, zorder=5)
    ax2.scatter(va_p, [max(1e-13, abs(r["diff_D_C"])) for r in adapt if r["v"] > 0], color=COLORS["D"], s=16, facecolor="white", lw=1.0, zorder=5)

    ax2.axvline(V_STAR, color="#444444", ls=":", lw=1.1)
    ax2.annotate(
        r"$v_* \approx 0.07464$" + "\n(sharp onset)",
        xy=(V_STAR, 2e-8), xytext=(0.011, 2e-9),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
        fontsize=8.0, color="#333333",
    )
    ax2.axhline(1e-11, color="#999999", ls=":", lw=0.8)
    ax2.text(0.0095, 2.0e-12, r"SDP floor ($\sim 10^{-12}$)" + "\n" + r"for $v < v_*$", fontsize=7.6, color="#666666")

    ax2.set_xlim(0.008, 1.05)
    ax2.set_ylim(5e-14, 0.25)
    ax2.set_xlabel(r"Depolarising visibility $v$")
    ax2.set_ylabel(r"Fidelity separation $\Delta F(v)$ (log scale)")
    ax2.set_title(r"(b) Cubic small-$v$ scaling and $v_*$ phase transition")
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_pairwise_differences.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig2_pairwise_differences.png"), dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Schur-Weyl (p, q) Phase Diagram & Single-Error Coherence d23
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): (p, q) feasible domains
    # Class D polygon: 0 <= p <= 1, 0 <= q <= 1, 0 <= 3p - q <= 2
    # Vertices of Class D: (0, 0), (2/3, 0), (1, 1), (1/3, 1)
    poly_D = Polygon([(0, 0), (2/3, 0), (1, 1), (1/3, 1)], closed=True, facecolor="#ede0ff", edgecolor=COLORS["D"], lw=1.2, alpha=0.7, label="Class D domain (nonseparable outer wings)")
    # Class C/B parallelogram: also 0 <= 3q - p <= 2 -> vertices (0,0), (3/4, 1/4), (1,1), (1/4, 3/4)
    poly_C = Polygon([(0, 0), (0.75, 0.25), (1, 1), (0.25, 0.75)], closed=True, facecolor="#ffe5e5", edgecolor=COLORS["C"], lw=1.2, alpha=0.8, label="Class B/C domain ($x, y \\in [0, 1/3]$)")
    ax1.add_patch(poly_D)
    ax1.add_patch(poly_C)
    ax1.plot([0, 1], [0, 1], color=COLORS["A"], ls="--", lw=1.2, label="Class A locus ($p = q$)")

    # Trajectories
    pB = np.array([r["pB"] for r in dense])
    qB = np.array([r["qB"] for r in dense])
    pC = np.array([r["pC"] for r in dense])
    qC = np.array([r["qC"] for r in dense])
    pD = np.array([r["pD"] for r in dense])
    qD = np.array([r["qD"] for r in dense])

    ax1.plot(pD, qD, color=COLORS["D"], lw=2.1, label=r"Optimal $(p_D(v), q_D(v))$")
    ax1.plot(pC, qC, color=COLORS["C"], lw=2.1, ls="-.", label=r"Optimal $(p_C(v), q_C(v))$")
    ax1.plot(pB, qB, color=COLORS["B"], lw=2.0, label=r"Optimal $(p_B(v), q_B(v))$")

    p0 = (5 + math.sqrt(5)) / 10
    ax1.scatter([p0], [p0], color=COLORS["A"], s=45, zorder=6)
    ax1.annotate(r"$v \to 0^+$ (all classes)", xy=(p0, p0), xytext=(0.56, 0.56), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=8.1)
    ax1.scatter([0.55216], [0.85072], color=COLORS["C"], s=40, zorder=6)
    ax1.annotate(r"$v_*$", xy=(0.55216, 0.85072), xytext=(0.56, 0.91), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=9.0)
    ax1.scatter([0.31447], [0.94340], color=COLORS["D"], s=40, zorder=6)
    ax1.annotate(r"$v_{**}$", xy=(0.31447, 0.94340), xytext=(0.18, 0.94), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=9.0)
    ax1.scatter([0.25, 1/3], [0.75, 1.0], color=[COLORS["C"], COLORS["D"]], s=40, zorder=6)
    ax1.text(0.11, 0.72, r"$v=1$ (B,C)", fontsize=8.2, color=COLORS["C"])
    ax1.text(0.36, 0.965, r"$v=1$ (D)", fontsize=8.2, color=COLORS["D"])

    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.04)
    ax1.set_xlabel(r"$p = \frac{3}{4}(3x + y)$")
    ax1.set_ylabel(r"$q = \frac{3}{4}(x + 3y)$")
    ax1.set_title(r"(a) Schur–Weyl $(p, q)$ phase space & optimal trajectories")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.93)

    # Panel (b): Single-error interference coherence d23(v)
    d23_C = 0.5 * np.sqrt(np.maximum(0.0, pC * (1.0 - qC)))
    d23_A = 0.5 * math.sqrt(p0 * (1.0 - p0)) * np.ones_like(vd)
    d23_B = np.array([r["d23_B"] for r in dense])
    # Mask v=0 endpoint for smooth limit
    m = vd > 0
    ax2.plot(vd[m], d23_C[m], color=COLORS["C"], label=r"Class C (QC-QC): $d_{23}^{(C)} = +\frac{1}{2}\sqrt{p_C(1-q_C)} > 0$")
    ax2.plot(vd[m], d23_B[m], color=COLORS["B"], label=r"Class B (Sequential): $d_{23}^{(B)}(v)$")
    ax2.plot(vd[m], d23_A[m], color=COLORS["A"], ls="--", lw=1.4, label=r"Class A (Parallel): $d_{23}^{(A)} = \frac{1}{2\sqrt{5}}$")
    ax2.axhline(0.0, color="#333333", lw=0.9, ls=":")
    ax2.axvline(V_SIGN, color=COLORS["B"], ls=":", lw=0.9, alpha=0.8)
    ax2.fill_between(vd[m], d23_B[m], 0.0, where=(d23_B[m] < 0), color=COLORS["B"], alpha=0.14, label="Destructive single-error interference ($d_{23}^{(B)} < 0$)")
    ax2.annotate(r"Sign flip at $v \approx 0.723$", xy=(V_SIGN, 0.0), xytext=(0.30, 0.048), arrowprops=dict(arrowstyle="->", lw=0.9), fontsize=8.4)
    ax2.annotate(r"$-\frac{1}{8}$", xy=(1.0, -0.125), xytext=(0.91, -0.148), fontsize=9.0, color=COLORS["B"])
    ax2.annotate(r"$+\frac{1}{8}$", xy=(1.0, 0.125), xytext=(0.91, 0.145), fontsize=9.0, color=COLORS["C"])

    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(-0.16, 0.27)
    ax2.set_xlabel(r"Depolarising visibility $v$")
    ax2.set_ylabel(r"Single-error coherence $d_{23}(v)$")
    ax2.set_title(r"(b) Mechanism of noise-activated QC-QC advantage")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.9, frameon=True, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_phase_diagram_and_coherence.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig3_phase_diagram_and_coherence.png"), dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIGURE 4: Transition Zoom around v_* & Numerical Diagnostics
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel (a): Transition zoom v in [0.055, 0.115]
    mz = (vd >= 0.055) & (vd <= 0.115)
    ax1.semilogy(vd[mz & (vd > V_STAR)], (FD_d - FC_d)[mz & (vd > V_STAR)], color=COLORS["D"], lw=2.0, label=r"Exact analytical $F_D(v) - F_C(v)$")
    # Unreduced SDP points in zoom window
    vz = [r["v"] for r in adapt if 0.055 <= r["v"] <= 0.115]
    dz = [max(1e-13, abs(r["diff_D_C"])) for r in adapt if 0.055 <= r["v"] <= 0.115]
    ax1.scatter(vz, dz, color=COLORS["D"], s=24, facecolor="white", lw=1.2, zorder=5, label=r"Unreduced $64\times 64$ SDP $|F_D - F_C|$")
    # Also show max primal-dual gap in zoom window
    gz = [max(abs(r["gap_C"]), abs(r["gap_D"])) for r in adapt if 0.055 <= r["v"] <= 0.115]
    ax1.scatter(vz, gz, color="#888888", marker="x", s=22, alpha=0.8, label=r"Max $|F^{\mathrm{dual}} - F^{\mathrm{primal}}|$ (C, D)")
    # Causal witness from audit at v=0.075, 0.10
    w_pts = [(c["v"], -c["witness_Tr_SWD"]) for c in audit["check5_6_analytical_duals"] if 0.055 <= c["v"] <= 0.115 and c["witness_Tr_SWD"] < 0]
    if w_pts:
        ax1.scatter([p[0] for p in w_pts], [p[1] for p in w_pts], color=COLORS["C"], marker="^", s=38, zorder=6, label=r"Causal witness $-\mathrm{Tr}[S_{\mathrm{wit}}\mathrm{Tr}_F W_D^*]$")
    ax1.axvline(V_STAR, color="#222222", ls=":", lw=1.2, label=r"Exact $v_* = 0.074639\dots$")

    ax1.set_xlim(0.055, 0.115)
    ax1.set_ylim(5e-14, 2e-4)
    ax1.set_xlabel(r"Depolarising visibility $v$")
    ax1.set_ylabel(r"Separation / witness / gap (log scale)")
    ax1.set_title(r"(a) Sharp phase transition at $v_* \approx 0.07464$")
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    # Panel (b): Numerical diagnostics across all 15 required points
    for cls, mk in [("A", "v"), ("B", "D"), ("C", "^"), ("D", "o")]:
        gaps = [max(1e-16, abs(r[f"gap_{cls}"])) for r in pts15]
        ax2.semilogy(v15, gaps, color=COLORS[cls], marker=mk, ms=4.5, lw=1.2, label=f"Class {cls} $|\\mathrm{{gap}}|$")
    max_res_all = [max(1e-16, max(r[f"res_P_{c}"] for c in "ABCD")) for r in pts15]
    ax2.semilogy(v15, max_res_all, color="#333333", ls="--", marker="x", ms=4.5, lw=1.1, label="Max primal equality residual (A–D)")

    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(1e-17, 1e-5)
    ax2.set_xlabel(r"Depolarising visibility $v$")
    ax2.set_ylabel(r"Primal–dual gap / constraint residual")
    ax2.set_title(r"(b) Unreduced $64\times 64$ CLARABEL accuracy (15 points)")
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93, ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_transition_zoom_and_diagnostics.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig4_transition_zoom_and_diagnostics.png"), dpi=300)
    plt.close(fig)
    print(f"Generated all 4 publication figures in {FIG_DIR} (using {len(adapt)} adaptive points)!")


if __name__ == "__main__":
    main()
