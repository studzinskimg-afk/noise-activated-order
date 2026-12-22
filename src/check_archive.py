"""Read the stored scan, regenerate the three automatic tables and simulate the circuits."""
import csv
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
PAPER = BASE / "tables"


def data(name):
    return json.loads((BASE / "data" / (name + ".json")).read_text())


def run(name, *args):
    print("\n---", name, "---", flush=True)
    job = subprocess.run([sys.executable, "-B", "src/" + name + ".py", *args],
                         cwd=BASE, stdout=subprocess.PIPE, text=True)
    print(job.stdout, flush=True)
    job.check_returncode()
    return job.stdout


def check_tables():
    import generate_prl_tables as tables
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "tables").mkdir()
        old_base, old_data = tables.base, tables.data
        try:
            tables.base = root
            tables.data = lambda name: data(Path(name).stem)
            tables.generate()
            for name in ("circuit", "switch", "noise"):
                file = "table_" + name + ".tex"
                assert (root / "tables" / file).read_bytes() == (PAPER / file).read_bytes()
        finally:
            tables.base, tables.data = old_base, old_data
    print("All three automatic tables match.")


def activation_samples():
    from check_qudit_sdp import prediction
    import math
    with (BASE / "data" / "activation_samples.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 81
    for i, row in enumerate(rows):
        v, sb, sc, fb, fixed, fc = map(float, row.values())
        assert abs(v-i/80) < 1e-14
        assert .5 + v/3 - 1e-7 <= sb <= sc + 1e-7
        if 0 < v < 1:
            assert sc > sb
        if v >= .7:
            for q, val in [(1+2*v,sb), (2+v,sc)]:
                J = 10+6*q*q/5 if q <= 5/math.sqrt(3) else 4*math.sqrt(3)*q
                assert abs(val - .5 - v*J/48) < 1e-12
        if i == 60:
            assert abs(sc-sb-63/2560)<1e-12
        # The qutrit panel uses v as twice beta at fixed marginal 1/2.
        a, b = (1-v)/2, v/2
        fa, upper = prediction(3,a,b)
        assert abs(9*fc-upper)<1e-12 and fb>=fa/9-1e-8
        assert abs(9*fixed-(1+2*a+1.6*b)) < 1e-12
        assert fixed-fb >= b*(1-6/15)/(2*9*15)-1e-8
        assert -1e-10 <= fc-fixed <= b/(2*9*15**2)+1e-10
    print("All 81 activation samples match the analytical bounds and exact interval.")


def records():
    from verify_scan import scores
    scan = data("scs_full_crosscheck")
    for group, n, limit in [("adaptive", 74, 1.15e-9), ("exchangeable", 5, 6.7e-10)]:
        rows = scan[group]
        assert len(rows) == n
        for row in rows:
            assert set(row["classes"]) == set("ABCD")
            if group == "adaptive":
                for k, expected in scores(row["v"]).items():
                    assert abs(expected - row["classes"][k]["analytic"]) < 1e-14
        results = [r for t in rows for r in t["classes"].values()]
        assert all(r["status"] == "optimal" for r in results)
        error = max(abs(r["primal"] - r["analytic"]) for r in results)
        assert error < limit
        print(group, len(results), "stored SCS primals, max absolute error", error)
        print("Min eigenvalue", min(r["primal_min_eig"] for r in results),
              "max residual", max(abs(r["primal_res"]) for r in results))
    noise = data("prl_nondepol_diagnostics")
    with (BASE / "data/prl_nondepol_noise.csv").open() as fp:
        table = list(csv.DictReader(fp))
    assert len(noise) == len(table) == 35
    raw = data("prl_nondepol_noise")["rows"]
    assert len(raw) == len(noise)
    for case, row, stored in zip(noise, table, raw):
        assert case["model"] == row["model"] and case["param"] == float(row["param"])
        assert set(case["classes"]) == set("ABCD")
        for k, result in case["classes"].items():
            assert float(row["F_" + k]) == result["primal"] == stored["F_" + k]
        assert abs(float(row["F_C"]) - float(row["F_B"]) - float(row["C_minus_B"])) < 1e-14
    for key in ["status", "dual_status"]:
        print("Other noise", key, Counter(r[key] for t in noise for r in t["classes"].values()))
    for v in [0., 1.] + [1 - 10.**(-j) for j in range(1, 17)]:
        f = scores(v)
        assert all(.25 <= y <= 1 for y in f.values())
        assert all(f[a] <= f[b] + 1e-14 for a, b in zip("ABC", "BCD"))
    assert scores(1.)["C"] == scores(1.)["B"] == .75
    print("Endpoint and near-endpoint checks passed.")


def circuits():
    import prl_minimal_circuit_and_classB_proof as circuit
    circuit.verify_primal_dominance_Cmat_zero_sympy()
    errors = []
    for stored in data("minimal_analytic_qcqc_circuit"):
        r = circuit.build_and_simulate_minimal_analytic_QCQC(stored["v"])
        for key in ("rank_branch", "rank_W_C", "qubits_a2"):
            assert r[key] == stored[key]
        assert abs(r["fid_sim"] - stored["fid_sim"]) < 1e-12
        errors.append(r["abs_err"])
    assert len(errors) == 7 and max(errors) < 1e-11
    print("Seven new Kraus simulations, maximum fidelity error", max(errors))
    import adversarial_audit
    adversarial_audit.check_5_and_6_analytical_dual_certificates_and_causal_witness()


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    check_tables()
    activation_samples()
    records()
    circuits()
    exact = json.loads(run("verify_causal_games"))
    saved = data("prl_switch_and_causal_ineq")["causal_nonseparability_and_inequalities"]
    assert exact == saved["causal_inequalities"]["exact"]
    print("All archive checks passed.")


if __name__ == "__main__":
    main()
