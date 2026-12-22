"""Check the fixed-preparation readout threshold using the Pauli contrast."""
from pathlib import Path
import sys
import numpy as np
from fractions import Fraction

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from check_measurement import pauli_difference, ordered, swap, kron, I

v = 3/4
delta = pauli_difference(v)
anti = np.outer([0,1,-1,0],[0,1,-1,0])/2
sym = np.eye(4) - anti
triplet = np.outer([0,1,1,0],[0,1,1,0])/2
outer = np.diag([1,0,0,1])/2
baseline = 99/128

def contrasts(z):
    """S11 ordered marginal with x=w=0, y=1 and free z."""
    M = ordered @ (kron(sym, z*anti + (1-z)*outer, I) +
                   kron(anti, triplet, I)) @ ordered.T
    vals,U = np.linalg.eigh(M)
    assert vals.min() > -1e-13
    root = (U*np.sqrt(np.where(vals>1e-13, vals, 0)))@U.T
    halves = []
    for sign in (1,-1):
        block = root @ ((np.eye(32)+sign*swap)/2)
        halves.append(block@delta@block.T)
    return halves

def trace_norm(H):
    return sum(abs(np.linalg.eigvalsh(H)))

def success(pair,p):
    A,B = pair
    return .5 + (trace_norm((1-p)*A+p*B)+trace_norm(p*A+(1-p)*B))/4

for z in [363/400, 3/4, .58, .98]:
    pair = contrasts(z)
    for p in [0.,float(Fraction(21,484)),.044,1/22,.15,.5,*np.linspace(0,.5,51)]:
        q = max((11/4)*(1-2*p),5/2)
        formula = .5 + (10-10*z+4*np.sqrt(3*z)*q)/64
        assert abs(success(pair,p)-formula)<1e-12
    print(f"z={z:.4f}, S(0)={success(pair,0):.10f}, S(.044)={success(pair,.044):.10f}, S(1/22)={success(pair,1/22):.10f}")
assert abs(success(contrasts(363/400),21/484)-baseline)<1e-12
assert success(contrasts(363/400),.044)<baseline<success(contrasts(3/4),.044)
assert abs(success(contrasts(3/4),.044)-baseline-.00075)<1e-12
print("Threshold comparisons passed.")
