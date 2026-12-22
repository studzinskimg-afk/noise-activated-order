"""Reproduce Fig. 1(d) at 50% erasure using the Python standard library."""
import csv
from fractions import Fraction
from math import isclose, sqrt
from pathlib import Path


def flagged_gain(reveal):
    """Extra probability of success for bit readout at v=3/4. See Sec. S11."""
    if not 0 <= reveal <= 1:
        raise ValueError("The probability of revealing the sign must be in [0, 1].")
    return 3 * reveal * (20 + reveal) / 2560


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so Python checks the result.")
    # Every shot is scored, including shots whose sign was erased.
    ordered = Fraction(99, 128)
    reveal = Fraction(1, 2)
    gain = flagged_gain(reveal)
    assert gain == Fraction(123, 10240)
    print(f"Ordered success      {float(ordered):.8f}")
    print(f"Flagged success      {float(ordered + gain):.8f}")
    print(f"Gain                 {gain} = {100*float(gain):.6f} percentage points")

    # A fair guess on each erasure produces a binary symmetric error channel.
    error = (1 - reveal) / 2
    critical = (1 - sqrt(1520 / 2829)) / 2
    print(f"Error after guessing {float(error):.4%}")
    print(f"Critical error       {critical:.4%}")
    assert error >= critical  # The optimized guessed score ties fixed order here.
    print("Gain after guessing  0 percentage points")

    # Check every flagged point of the published curve against the formula.
    path = Path(__file__).resolve().parents[1] / "analysis/prl_order/erasure.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and {float(row["erased"]) for row in rows} >= {0, 0.5, 1}
    for row in rows:
        erased, flagged, guessed = map(float, (row["erased"], row["flagged_gain"],
                                               row["guessed_gain"]))
        assert isclose(flagged, flagged_gain(1-erased), abs_tol=1e-14, rel_tol=0)
        assert -1e-8 <= guessed <= flagged + 1e-8
        if erased/2 >= critical:
            assert abs(guessed) < 1e-12
    print(f"Checked {len(rows)} rows of {path.name}.")


if __name__ == "__main__":
    main()
