"""Run independent checks without changing the saved numerical results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
QUICK = [
    "examples/first_calculation.py",
    "analysis/check_fixed_readout.py",
    "src/check_noise_certificates.py",
    "src/one_memory.py",
    "src/switch_bound.py",
]
FULL = QUICK + [
    "src/check_archive.py",  # Includes verify_causal_games.py
    "src/check_peak.py",
    "src/check_optimization.py",
    "src/verify_exact_formulas.py",
    "src/exact_analytical_solutions.py",
    "src/symmetry_and_analytics.py",
    "src/check_measurement.py",
    "src/check_qudit_sdp.py",
    "analysis/prl_order/check_interval.py",
    "analysis/prl_order/check_physical.py",
    "analysis/check_control_threshold.py",
    "analysis/order_noise/ordered.py",
    "analysis/order_noise/check_qubit.py",
    "analysis/order_noise/check_qudit.py",
    "analysis/order_noise/check_series.py",
    "analysis/order_noise/detector.py",
    "analysis/order_noise/examples.py",
]


def run_script(name, root, logs):
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    env.update(MPLCONFIGDIR=str(logs / "matplotlib"), PYTHONUTF8="1")
    start = time.monotonic()
    out = subprocess.run([sys.executable, "-B", "-u", name], cwd=root,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log = logs / (Path(name).stem + ".log")
    log.write_bytes(out.stdout)
    label = "FAIL" if out.returncode else "PASS"
    print(f"{label}  {name}  ({time.monotonic()-start:.1f} s)", flush=True)
    if out.returncode:
        print(out.stdout.decode("utf8", errors="replace")[-1400:], flush=True)
    return out.returncode == 0


def figures(logs):
    """Regenerate the five paper figures in a scratch directory."""
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for directory in ("analysis", "src", "data"):
            shutil.copytree(ROOT / directory, scratch / directory)
        # Delete only the scratch copies. A missing output must fail the test.
        curves = [Path("analysis/order_noise/boundaries.csv")]
        curves.extend(Path("analysis/prl_order") / file for file in
                      ("erasure.csv", "uniform.csv", "qubit_readout.csv"))
        for path in curves:
            (scratch / path).unlink()
        for name in ("analysis/order_noise/plot.py", "src/generate_prl_figures.py",
                     "analysis/prl_order/figure.py", "analysis/prl_order/qubit_inset.py"):
            if not run_script(name, scratch, logs):
                return False
        for path in curves:
            def read(base):
                return np.loadtxt(base / path, delimiter=",", skiprows=1)
            ref, new = read(ROOT), read(scratch)
            np.testing.assert_allclose(new, ref, rtol=0, atol=2e-9, equal_nan=True)
            print(f"PASS  {path.name}  ({len(new)} rows)")
        for name in ("order", "fixed", "prl_fig1_fidelities_and_diffs",
                     "prl_fig2_mechanism_and_circuit", "prl_fig3_robustness_and_noise"):
            pdf = (scratch / "figures" / (name + ".pdf")).read_bytes()
            assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"), name
        print("PASS  All five PDF figures regenerated.")
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="include solver and archive checks")
    parser.add_argument("--figures", action="store_true", help="also rebuild figures in a temporary copy")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1,
                        help="number of independent scripts to run at once")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Use normal Python mode. Remove -O and unset PYTHONOPTIMIZE.")
    logs = ROOT / "build" / "checks"
    logs.mkdir(parents=True, exist_ok=True)
    print("Detailed logs in build/checks/", flush=True)
    scripts = FULL if args.full else QUICK
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda name: run_script(name, ROOT, logs), scripts))
    if args.figures:
        results.append(figures(logs))
    print(f"{sum(results)} of {len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
