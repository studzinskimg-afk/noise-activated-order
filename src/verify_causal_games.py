"""Reproduce the exact contractions in Sec. S14 of the Supplemental Material using SymPy.

Run .venv/bin/python -B src/verify_causal_games.py for a read-only check.
Use --update-json to update only the causal game records in the existing archive.
The general converse, including max-flow/min-cut, is proved in the supplement.
This script checks the operator identities and explicit attaining instruments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sympy import I, Matrix, Rational as R, diag, eye, kronecker_product as kron
from sympy import simplify, sqrt, symbols, zeros
from sympy.physics.matrices import msigma


DATA = Path(__file__).resolve().parents[1] / "data" / "prl_switch_and_causal_ineq.json"
E = eye(2)
X, Y, Z = (msigma(i) for i in [1, 2, 3])
BASIS = (diag(1, 0), diag(0, 1))
H, K = symbols("h k", real=True)
ENDPOINT = {H: -R(5, 9), K: R(2, 9)}


def choi(kraus):
    """Transposed, unnormalised, input-first Choi matrix of one Kraus map."""
    v = kraus.T.reshape(kraus.rows * kraus.cols, 1)
    return (v * v.H).T


BELL = tuple(choi(u) / 2 for u in (E, X, Y, Z))


def swap(i, j, n=5):
    m = zeros(2**n)
    for col in range(2**n):
        bits = list(f"{col:0{n}b}")
        bits[i], bits[j] = bits[j], bits[i]
        m[int("".join(bits), 2), col] = 1
    return m


def partial_trace(m, i):
    n = m.rows.bit_length() - 1
    assert m.rows == m.cols == 2**n and 0 <= i < n
    out = zeros(2**(n-1))
    for bit in (0, 1):
        ids = []
        for j in range(out.rows):
            s = f"{j:0{n-1}b}"
            ids.append(int(s[:i] + str(bit) + s[i:], 2))
        out += m.extract(ids, ids)
    return out


def marginals():
    """Compare the branch construction in (P,I1,O1,I2,O2) to its Pauli expansion."""
    unit = eye(32)
    q = (unit - swap(1, 3)) / 2
    t1, t2 = [(unit - swap(0, i)) / 2 for i in (2, 4)]
    x = (1 + H - 2*K) / 4
    y = x + 2*K

    def branch(t):
        return ((unit - t) * (x*(unit - q) + (1-3*x)*q)
                + t * (y*(unit - q) + (1-3*y)*q)) / 2

    w = branch(t1) + branch(t2)
    assert w == (unit + (H*unit - K*(2*unit - 4*t1 - 4*t2)) * (unit - 4*q)) / 4
    witness = 2*(t1+t2-unit/4)*q
    assert witness.trace() / 4 == 1
    assert simplify((witness*w).trace() - 4*(1-3*y)) == 0
    for i, t in [(4, t1), (2, t2)]:
        assert partial_trace(witness-2*t*q, i) == zeros(16)
    ext = w/2
    fixed = w[:16, :16]
    assert ext.trace() == fixed.trace() == 4
    assert all(v >= 0 for v in ext.subs(ENDPOINT).eigenvals())
    return ext, fixed


def verify_schmidt_bound():
    """Check the parity blocks and the nonnegative decomposition of the determinant."""
    d, r, h, k = symbols("d r h k", real=True)
    correlation = d * kron(Z, Z) + sqrt(d*d-r*r) * (kron(X, X) - kron(Y, Y))
    m = (1-2*k)*d*eye(4) + (h+k)*r*kron(Z, E) - k*correlation
    odd = m.extract([1, 2], [1, 2])
    even = m.extract([0, 3], [0, 3])
    assert m.extract([0, 3], [1, 2]) == zeros(2)
    assert (odd - diag((1-k)*d+(h+k)*r, (1-k)*d-(h+k)*r)).expand() == zeros(2)
    assert simplify(even.trace()-2*(1-3*k)*d) == 0
    # Both terms are nonnegative when |h+k| <= 1-3k, r <= d and 0 <= k <= 1/5.
    decomposition = ((1-3*k)**2-(h+k)**2)*r*r + (1-5*k)*(1-k)*(d*d-r*r)
    assert simplify(even.det()-decomposition) == 0
    assert R(4, 3)*R(3, 20) == R(1, 5)
    assert 4+4/sqrt(7)-8/sqrt(3) > 0


def instrument(*events):
    """Check PSD and the channel normalisation for the sum of all outcomes."""
    for event in events:
        assert event.is_hermitian and all(v >= 0 for v in event.eigenvals())
    dim = events[0].rows
    channel = sum(events, zeros(dim))
    assert partial_trace(channel, dim.bit_length()-2) == eye(dim//2)
    return events


def table(w, alice, bob):
    """Use symbolic h and k throughout, testing normalisation on all setting pairs."""
    p = {}
    for s, a_events in enumerate(alice):
        for t, b_events in enumerate(bob):
            norm = 0
            for a, A in enumerate(a_events):
                for b, B in enumerate(b_events):
                    v = (w * kron(A, B)).trace().expand()
                    assert v.subs(ENDPOINT) >= 0
                    p[s, t, a, b] = v
                    norm += v
            assert norm == 1
    return p


def send(bit):
    # Use I for the matching bit, Y otherwise. Permute (P,O1,I1) to (P,I1,O1).
    sw = swap(1, 2, 3)
    return sw * (2*kron(BELL[0], BASIS[bit])+2*kron(BELL[2], BASIS[1-bit])) * sw


def check_exclusion(w):
    # The star settings have indices 2 (Alice) and 4 (Bob).
    alice = [instrument(send(i)) for i in (0, 1)]
    alice.append(instrument(*(kron(p, E/2) for p in BELL)))
    bob = [instrument(2*p) for p in BELL]
    bob.append(instrument(*(kron(b, E/2) for b in BASIS)))
    p = table(w, alice, bob)
    terms = [p[2, j, j, 0] for j in range(4)] + [p[i, 4, 0, i] for i in (0, 1)]
    assert terms == [(1-3*K)/4]*4 + [(1-2*K)/2]*2
    assert sum(terms) == 2-5*K
    assert sum(terms).subs(K, R(1, 5)) == 1
    loss = sum(terms).subs(ENDPOINT)
    assert loss == R(8, 9)
    return {
        "settings_A_B": [3, 5],
        "outcomes_A_B": [4, 2],
        "causal_loss_lower_bound": "1",
        "causal_success_upper_bound": "5/6",
        "loss_terms_v1": [str(v.subs(ENDPOINT)) for v in terms],
        "loss_v1": str(loss),
        "success_v1": str(1 - loss/6),
        "loss_formula": "2 - 5*k",
        "violation_on_optimal_trajectory": "3/20 < v <= 1",
    }


def combined_alice(s):
    v = (E, I*Y)
    m = kron(v[s], E[:, 0].T)
    n = kron(v[1-s], E[:, 1].T)
    return instrument(*(choi(m + (-1)**(a+s)*n)/2 for a in (0, 1)))


def combined_qubit(t):
    # Measure Z, report the flipped bit, prepare the measured bit XOR t.
    return instrument(*(kron(BASIS[1-b], BASIS[(1-b)^t]) for b in (0, 1)))


def check_ocb(w, extended):
    alice_dual = [combined_alice(i) if extended else combined_qubit(i) for i in (0, 1)]
    bob_dual = [combined_qubit(i) for i in (0, 1)]
    read = instrument(*(kron(BASIS[1-b], E/2) for b in (0, 1)))
    if extended:
        alice_read = instrument(*(kron((eye(4)-(-1)**a*kron(Z, Z))/2, E/2)
                                  for a in (0, 1)))
        alice_send = [instrument(send(s)) for s in (0, 1)]
        bob_send = [instrument((eye(4)+(-1)**t*kron(Y, Y))/2) for t in (0, 1)]
    else:
        alice_read = read
        alice_send = [instrument((eye(4)+(-1)**s*kron(Z, Z))/2) for s in (0, 1)]
        bob_send = alice_send

    records = {}
    # Use settings 0,1 for receiving and 2,3 for sending on the informed side.
    for informed, alice, bob in [
        ("Bob", alice_dual, [read]*2 + bob_send),
        ("Alice", [alice_read]*2 + alice_send, bob_dual),
    ]:
        p = table(w, alice, bob)
        guess_a = guess_b = 0
        for (s, t, a, b), v in p.items():
            task_a = (t >= 2) if informed == "Bob" else (s < 2)
            if task_a and a == t % 2:
                guess_a += v/4
            if not task_a and b == s % 2:
                guess_b += v/4
        assert guess_a == (1+K)/2
        assert guess_b == (1+(2 if extended else 1)*K)/2
        records["OCB_task_bit_at_"+informed] = {
            "Alice_guesses_v1": str(guess_a.subs(ENDPOINT)),
            "Bob_guesses_v1": str(guess_b.subs(ENDPOINT)),
            "score_v1": str(((guess_a+guess_b)/2).subs(ENDPOINT)),
            "causal_bound": "3/4",
        }
    return records


def check_binary(w, extended):
    def deterministic(dim, output):
        channel = kron(eye(dim), E/2)
        return instrument(*(channel if i == output else zeros(2*dim) for i in (0, 1)))

    records = {}
    for game in ["GYNI", "LGYNI"]:
        outputs = (0, 1) if game == "GYNI" else (0, 0)
        p = table(w, [deterministic(4 if extended else 2, i) for i in outputs],
                  [deterministic(2, i) for i in outputs])
        value = 0
        for (s, t, a, b), v in p.items():
            win = ((a == t and b == s) if game == "GYNI"
                   else ((s == 0 or a == t) and (t == 0 or b == s)))
            if win:
                value += v/4
        assert value == (R(1, 2) if game == "GYNI" else R(3, 4))
        records[game] = {"score_v1": str(value), "causal_bound": str(value)}
    return records


def verify_gyni_ranks():
    """Verify the Ky Fan lower bounds and endpoint table in the GYNI proof."""
    k = symbols("k", real=True)
    alpha = [0, 1-3*k, 2-2*k, 3-k, 4]
    beta = [0, 2*k, 8*k, 2+8*k, 4+8*k]
    for j in range(1, 5):
        assert simplify(alpha[j] - (j - (4-j)*k)) == 0
        assert simplify(beta[j] - (alpha[j] + 2*k*j - min(j,4-j)*(1-3*k))) == 0
    printed = Matrix([[8,4,2,1,0], [4,2,1,2,1], [2,1,0,1,2],
                      [1,2,1,2,4], [0,1,2,4,8]]) / 4
    for value in (R(0), R(1,4)):
        a = Matrix(alpha).subs(k, value)
        b = Matrix(beta).subs(k, value)
        def lower(m, n):
            return min(a[m], a[n], (b[m]+b[n])/2 - 8*value)
        for m in range(5):
            for n in range(5):
                total = lower(m, n) + lower(4-m, 4-n)
                assert total >= 0
                if value:
                    assert total == printed[m, n]


def verify_games():
    verify_schmidt_bound()
    verify_gyni_ranks()
    ext, fixed = marginals()
    records = {
        "method": "Exact symbolic contractions of local instruments. Analytical bounds in Sec. S14 of the Supplemental Material.",
        "scope": "Twirled slot-symmetric class D marginal, k=(y-x)/2, no extra shared entanglement.",
        "witness_white_normalisation": "1",
        "witness_expectation_v1": "-4/3",
    }
    for name, process, extended in [("W_bip_v1", fixed, False), ("W_ext_v1", ext, True)]:
        records[name] = check_ocb(process, extended)
        records[name].update(check_binary(process, extended))
    records["W_ext_v1"]["exclusion"] = check_exclusion(ext)
    return records


def game_records(heuristic):
    return {
        "exact": verify_games(),
        "heuristic_description": (
            "Raw random-start alternating SDP scores. Only the Bob-task-bit orientation "
            "of OCB was searched. These approximate local optima are not upper bounds. "
            "The exact section supersedes suboptimal searches, including GYNI on W_ext_v1."
        ),
        "heuristic": heuristic,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-json", action="store_true")
    args = parser.parse_args()
    if args.update_json:
        obj = json.loads(DATA.read_text())
        results = obj["causal_nonseparability_and_inequalities"]
        old = results["causal_inequalities"]
        updated = game_records(old.get("heuristic", old))
        results["causal_inequalities"] = updated
        DATA.write_text(json.dumps(obj, indent=2) + "\n")
        exact = updated["exact"]
    else:
        exact = verify_games()
    print(json.dumps(exact, indent=2))


if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

if __name__ == "__main__":
    main()
