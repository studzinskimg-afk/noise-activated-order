# From the paper to the calculations

This guide follows *When Noise Activates Quantum Control of Order*. Section, figure and table numbers beginning with S refer to the Supplemental Material. Start with the two marked points in Fig. 1. They need only Python and the supplied CSV files.

## Read two points from Fig. 1

Run all commands from the repository root, the directory containing `src`, `analysis` and `data`.

```sh
python3 -B - <<'PY'
import csv
with open("analysis/prl_order/qubit_readout.csv") as f:
    bit = next(r for r in csv.DictReader(f) if float(r["v"]) == .75)
with open("analysis/prl_order/erasure.csv") as f:
    loss = next(r for r in csv.DictReader(f) if float(r["erased"]) == .5)
print(100 * (float(bit["S_C"]) - float(bit["S_B"])))
print(100 * float(loss["flagged_gain"]), 100 * float(loss["guessed_gain"]))
PY
```

At gate visibility $v=3/4$, optimal fixed order recovers the bit with probability $99/128$. With a perfect sign the probability rises to $2043/2560$. The first line gives the increase of $100(63/2560)=2.4609375$ percentage points in Fig. 1(b), up to rounding.

The second line gives **1.201171875 and 0** percentage points in Fig. 1(d). Both experiments lose half the signs. An explicit erasure flag lets the decoder choose a decision for that outcome. Substituting a fair guess hides the erasure and gives an effective sign error $e=1/4$. That exceeds the optimized threshold of about $0.1335$ for this task at this visibility.

## Set up the computations

For the remaining commands use the packages in [requirements.txt](../requirements.txt). The tested Python versions are listed there. On a Unix-like system, create and activate an environment once as follows.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B src/check_measurement.py --quick
python -B analysis/check_fixed_readout.py
python -B analysis/prl_order/check_interval.py
```

These three checks print their results and leave the supplied data intact. Keep Python assertions enabled. The `-B` option suppresses bytecode files. The `-O` option would disable many checks.

For a broader check, run `python -B src/check_archive.py`. It inspects the saved solver results, checks the 81 activation samples, regenerates three tables in a temporary directory, repeats seven circuit simulations and compares exact game scores with the archive. A successful run ends with `All archive checks passed.`

The checks use sample grids defined in the scripts or the supplied records. **Regeneration commands overwrite outputs**. Use a separate working copy if you want to compare a fresh run with the distributed files.

## What the numbers mean

- **Gates.** Each call applies the same unknown Haar-distributed $U$ with probability $v$ and otherwise replaces the input by the maximally mixed state. Independent calls have hidden weights $(\alpha,\beta,\beta,\delta)=(v^2,v(1-v),v(1-v),(1-v)^2)$ for two ideal calls, only the first ideal, only the second ideal and two replacements. With exchangeable correlated flags the total probability of exactly one ideal call is $2\beta$.
- **Strategies.** A uses parallel calls. B uses fixed order with arbitrary memory and intermediate processing. C controls the order coherently. D allows general deterministic processes and appears in additional qubit comparisons. In the main figure each gain subtracts the B score optimized at the same gate noise.
- **Scores.** Inversion uses mean entanglement fidelity $F$ with $U^\dagger$. Bit readout uses the probability $S$ of identifying $j$ from $U|j\rangle$, with a uniform bit supplied before the calls. Delaying the data until after both calls changes the task. Section S11 derives the parallel value $1/2+v/3$ for that case, giving $5/6$ at $v=1$.
- **Reports.** Each pair in `detector.bit(v, reports)` gives the probability of one reported outcome conditional on the true sign being $+$ and $-$, respectively. Each column sums to one. Symmetric flips use `[(1-e,e),(e,1-e)]`. Erasing a fraction `z` of signs with a flag uses `[(1-z,0),(0,1-z),(z,z)]`. All reports share one preparation and intermediate operation. Only the decoder may depend on the report. Every run contributes to the score.
- **Units.** The figure CSVs store probabilities or differences of probabilities. Multiply a gain by 100 for percentage points. Several higher-dimensional checks print $d^2 F$. Divide by $d^2$ before comparing with fidelity. When $\beta>0$, `ordered.py` also uses $J=(d^2F-1-2\alpha-3\beta/2)/(2\beta)$ and $t=1/4+\alpha/(2\beta)$. A difference in $J$ gives a fidelity difference after multiplication by $2\beta/d^2$.

## Which calculation answers which question?

The checks in this section print to the terminal. They can be run separately. A semidefinite program (SDP) maximizes a linear score subject to trace equations and positive semidefinite matrices. A full calculation keeps all wires or all symmetry sectors. The reduced problem exploits the known symmetries to optimize fewer variables. Agreement tests the reduction at the sampled parameters.

### Table S1 and the three optimized gains

```sh
python -B analysis/order_noise/examples.py
```

The first line gives the three B scores at $v=3/4$, approximately $0.58388783$ for qubit inversion, $0.26877138$ for qutrit inversion and $0.77343750$ for bit readout. Read the rows at `e` equal to 0, 0.01, 0.05, 0.10 and 0.25. The three gain columns **already use percentage points**. At 10% error the qutrit gain is about $0.000715$ percentage points. At 25% the bit gain is exactly zero by S11. Solver rounding can leave a small signed residual. For the zero-error bit entry use the exact fraction in the example above.

The second block samples the scaling law in S9. It prints $(J_e-J_B)t/\epsilon^2$ at $e=0.1$, with $\epsilon=1/[d(d+2)]$. The normalization removes the leading dependence predicted by the bounds. The table samples finite dimensions and noise strengths.

### Bit readout and the sign threshold, S1 and S11

```sh
python -B src/check_measurement.py
python -B analysis/check_control_threshold.py
python -B analysis/check_fixed_readout.py
python -B analysis/order_noise/detector.py
```

1. `check_measurement.py` checks the averaged decision operators and the optimal binary measurement. Without `--quick` it compares the full and reduced A, B and C problems at eight visibilities.
2. `check_control_threshold.py` verifies algebraic identities and compares the full ordered tester with the reduced optimization for a noisy report. Its `p` denotes the flip probability $e$. The optimized bit threshold at $v=3/4$ is $(1-\sqrt{1520/2829})/2$. The bit score improves strictly below it.
3. `check_fixed_readout.py` holds the preparation fixed and evaluates the two conditional trace norms directly. For the choice $z=363/400$ the first tie occurs at $21/484$, about 4.34%. At $e=0.044$ this choice loses to B while $z=3/4$ still wins. This explains why a single preparation gives a smaller threshold than the 13.35% in Fig. 1(c).
4. `detector.py` compares a finite set of report distributions with the analytical bit criterion. Its second block checks the separate question of a single higher-dimensional inverter for all interior visibilities.

### Qubit inversion, S2–S4 and S15–S16

```sh
python -B src/check_optimization.py
python -B src/check_peak.py
python -B analysis/order_noise/check_qubit.py
python -B analysis/order_noise/check_series.py
python -B analysis/prl_order/check_interval.py
```

- `check_optimization.py` compares the analytical optimizers and dual matrices with the stored 15-point and 74-point scans, saved process matrices and dense curves. `check_peak.py` uses rational upper and lower bounds to enclose the maximum of $F_C-F_B$ near $v=0.69306741$, about 2.012 percentage points. The sign change of the sequential coherence `d23_B` occurs later.
- `check_qubit.py` builds the Haar average by quadrature on the six original qubit wires. It compares a full SDP with the small problem that gives each report a separate decoder and enforces a common ordered marginal.
- `check_series.py` uses 90-digit arithmetic near $v=0$ and $v=1$. Its `joint` rows set $e=\gamma(1-v)$, including the crossover at $\gamma=1/6$. Compare the scaled gain with the predicted limiting coefficient. The asymptotic argument is in S4.
- `check_interval.py` gives rational bounds at $v=0.4,0.9$ with $e=0.01$. The concavity argument in S4 extends them to a gain greater than $1/200$ for one circuit on $0.4\le v\le0.9$ and $0\le e\le0.01$.

### Higher-dimensional inversion, S5–S10

```sh
python -B src/check_qudit_sdp.py
python -B analysis/prl_order/check_physical.py
python -B analysis/order_noise/check_qudit.py
python -B analysis/order_noise/ordered.py
python -B analysis/order_noise/detector.py
```

`check_qudit_sdp.py` compares A, B and C with ideal readout in dimensions 3, 4 and 8. `check_physical.py` reconstructs the $729\times729$ qutrit process, checks positivity and the marginal, then contracts the original six wires for sampled rotations. `check_qudit.py` compares the nine symmetry-sector pairs with the reduced loss for imperfect reports. `ordered.py` checks the matching ordered strategy and upper bound at 56 parameter pairs and compares 28 ordered scores with independent optimizations.

Three choices of what to optimize explain the different thresholds.

| Choice | How to read the result |
| --- | --- |
| Optimize for each $v,e$ | For independent calls and $0<v<1$, inversion beats B whenever $0\le e<1/2$. The proof covers arbitrarily small gains. |
| Prescribe the preparation $x=1,y=0$ | At $d=3,v=3/4$, `crossings` in `ordered.py` gives a first tie at 0.65843% sign error with fixed decoders and 0.65866% if only the decoders are optimized again. |
| Choose one circuit for a detector and all $0<v<1$ | `critical(d)` in `detector.py` returns the required probability of a conclusive odd report conditional on odd parity as its first value. For flagged erasures the tolerable erased fraction is its complement, about 5.82% at $d=3$ and tending to $1/14$. A symmetric flip with positive error up to one half has no conclusive odd outcome. |

In `ordered.py` the row `one-ideal` has $(\alpha,\beta)=(0,1/2)$. It gives the same $t=1/4$ used for the one-sided limit as $v$ decreases to zero. At $v=0$ itself independent calls have $\beta=0$ and give no strict gain.

## Rebuild the figures and formatted tables

With the supplied data, run these commands in order. The figures used in the paper go to [figures](../figures/). The last plotting command supplies the final inset for Fig. S1.

```sh
python -B analysis/order_noise/plot.py
python -B analysis/prl_order/figure.py
python -B src/generate_prl_figures.py
python -B analysis/prl_order/qubit_inset.py
python -B src/generate_prl_tables.py
```

| Figure | Output stem | Inputs and interpretation |
| --- | --- | --- |
| 1(a,b) | `order` | The circuit drawing shows the common preparation. `data/analytical_curves_dense.csv` supplies `diff_C_B`. `figure.py` checks the 81 bit samples in `data/activation_samples.csv` and writes [qubit_readout.csv](../analysis/prl_order/qubit_readout.csv). For $v\ge0.7$ it uses closed forms. Both residuals are `nan` in these rows because no solver ran. |
| 1(c) | `order` | `plot.py` writes [boundaries.csv](../analysis/order_noise/boundaries.csv) at 465 interior visibilities. `bit_threshold` gives the optimized bit boundary. Values drawn at the endpoints are limits. |
| 1(d) | `order` | `figure.py` writes [erasure.csv](../analysis/prl_order/erasure.csv). It checks the flagged formula at seven erasure rates. For guesses it solves below the bit threshold and uses the analytical tie above it. |
| S1 | `prl_fig1_fidelities_and_diffs` | Dense qubit curves, `data/exact_key_metrics.json` and selected open symbols from `data/unreduced_15points.csv`. The inset divides the unscaled fidelity differences by $v^3$ for positive $v$. |
| S2 | `fixed` | Panel (a) uses the `d3_fixed`, `d4_fixed` and `d8_fixed` columns of `boundaries.csv`. Panel (b) uses [uniform.csv](../analysis/prl_order/uniform.csv), written by `figure.py` for $d=3,\ldots,64$. |
| S3 | `prl_fig2_mechanism_and_circuit` | The dense curves supply the marginal coordinates and coherences. The circuit is drawn schematically. Table S3 tests its realization. |
| S4 | `prl_fig3_robustness_and_noise` | The dense curves supply `r_cn`, `exclusion_loss` and depolarizing gain. Selected samples come from `data/prl_nondepol_noise.csv`. The horizontal coordinate is $1-v$ for depolarization, $\gamma$ for damping and $2p$ for phase flips. |

`generate_prl_tables.py` formats three tables under [tables](../tables/). The table numbers follow their order of appearance in the supplement.

| Table | Input | What to compare |
| --- | --- | --- |
| S1 | `analysis/order_noise/examples.py` | The three optimized gains described above. |
| S2 | `data/prl_nondepol_noise.json` → `table_noise.tex` | 35 noise settings. Differences use the unrounded primal values. |
| S3 | `data/minimal_analytic_qcqc_circuit.json` → `table_circuit.tex` | Seven Kraus simulations. Compare `fid_sim` with the analytical optimum and inspect the purification and isometry residuals. The memory count excludes target and control and pertains to this realization. |
| S4 | `data/prl_switch_and_causal_ineq.json` → `table_switch.tex` | The 14 positive visibilities under `memory_free_switches.opt_switch_15`. The reported gap is for the selected angle. |
| S5 | `data/unreduced_15points.csv` | For each visibility take `F_*_primal`, `diff_C_B` and `diff_D_C`. Maximize the absolute `gap_*` and `res_P_*` separately over A–D. |

## Check small gaps, switching and causal tests

```sh
python -B src/check_noise_certificates.py
python -B src/switch_bound.py
python -B src/one_memory.py
python -B src/verify_causal_games.py
```

These commands verify the supplied records or perform exact contractions. Keep the default options to preserve the stored certificates.

- **Other channels, S12.** `data/nondepol_certificates.json` supplies integer data for four selected settings. A feasible C strategy gives a lower bound, and a feasible B dual gives an upper bound. Their difference certifies a positive gain. For a post-gate phase flip at $p=0.411$ the lower bound is $3.1\times10^{-11}$ despite the small negative estimate in Table S2. The nearby case $p=0.41098$ remains unresolved.
- **Switch, S13.** `src/switch_duals.json` gives 26 rational dual pairs for the bound covering every target-only unitary interleaving with isolated bypass memory. The angle search in Table S4 provides candidate values. `src/one_memory.json` gives a feasible example with one interacting memory qubit that exceeds A at $v=0.7$.
- **Causal tests, S14.** The exact exclusion-game contractions concern a chosen D process with a Bell reference. They do not establish a causal inequality violation for the C inverter. In `data/prl_switch_and_causal_ineq.json` follow `causal_nonseparability_and_inequalities.causal_inequalities.exact` for the exact results. The `heuristic` entries describe a numerical search.

## Optional regeneration of the underlying data

The following commands replace the corresponding records. Rebuild figures and tables afterwards. Full six-wire optimizations and switch searches can take substantially longer than reading the supplied files.

```sh
python -B src/dense_analytical_and_metrics.py
python -B src/generate_activation.py
python -B src/prl_minimal_circuit_and_classB_proof.py
python -B src/prl_nondepol_noise_check.py
python -B src/refine_dephasing.py
```

The first two commands regenerate `analytical_curves_dense.csv`, `exact_key_metrics.json` and `activation_samples.csv` under `data/`. In the last file the column `v_or_2beta` has **two meanings**. For `S_B,S_C` it gives the independent visibility $v$. For `F3_B,F3_fixed,F3_C` it gives $2\beta$ along a correlated family with $\alpha=\delta=(1-2\beta)/2$. The remaining commands simulate the circuit, write the `prl_nondepol_noise` CSV and JSON plus `prl_nondepol_diagnostics.json`, and refine the dip in `dephasing_refinement.json`.

The full inversion calculations use `src/choi_and_haar.py` for the averaged score and `src/unreduced_sdps.py` for the trace and positivity constraints. A Choi matrix is obtained by applying the channel to one half of an unnormalized maximally entangled state. Connecting a channel to a slot introduces the transpose of its Choi matrix in this convention.

```sh
python -B src/run_numerical_scan.py
python -B src/run_adaptive_and_crosschecks.py
python -B src/verify_scan.py
python -B src/adversarial_audit.py
python -B src/prl_causal_ineq_and_switches.py
```

The first scan uses Clarabel and writes `unreduced_15points.csv` and `optimal_W_matrices.npz`. The second uses the 15 scores to produce `unreduced_crosschecks.json` and `unreduced_adaptive_scan.csv`. With the supplied adaptive grid you can run `verify_scan.py` alone. It uses SCS to repeat 296 primal optimizations and checks five exchangeable flag distributions, writing `scs_full_crosscheck.json`. The verification expects 74 visibilities. If numerical refinement changes the grid size, use the distributed scan to repeat the published comparison.

For the convention checks in S12, `adversarial_audit.py` compares direct channel composition with Choi contractions, tests the saved strategies on random channel pairs and writes `data/adversarial_audit_results.json`. The last command uses the process matrices and regenerates the switch and game records.

**Interpreting solver output.** A residual measures a constraint violation. A primal–dual gap compares two estimates of the same optimum. The gain compares different strategies. Check all three quantities and the smallest eigenvalues before interpreting a small difference. Solver versions may change the last digits or report `optimal_inaccurate`. A floating-point gap alone gives no rigorous error bar. For strict inequalities and threshold equality use the analytical arguments in the paper or the exact certificates above.

## Additional ways to inspect the calculations

These scripts expose intermediate matrices and alternative representations. Use the archived inputs in a working copy. A rank inferred by thresholding eigenvalues can depend on numerical tolerance.

| Script in `src/` | Purpose |
| --- | --- |
| `symmetry_and_analytics.py` | Construct the three-qubit Schur basis and compare the reduced objectives for A, C and D with the full calculations. |
| `exact_analytical_solutions.py` | Inspect the symmetry blocks of the saved process matrices and the transitions between the optimal regimes. |
| `verify_exact_formulas.py` | Compare the B formula with 15 stored primals and check endpoint series with symbolic algebra. |
| `physical_circuits.py` | Reconstruct circuits numerically and regenerate `quantum_switch_comparison.csv` and `circuit_reconstruction_summary.json`. Use the separate analytical construction for Table S3. |
| `generate_plots.py` | Make four additional diagnostic plots from the archived data, including the comparison of small differences with solver precision. |

The [short example](../examples/first_calculation.py) and [test runner](../verify.py) can be used without editing any of the archived inputs. In a separate rerun, compare optimized scores and constraint residuals first. Different numerical optimizers can return different matrices for nearly identical scores.
