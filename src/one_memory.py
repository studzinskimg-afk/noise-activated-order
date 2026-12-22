"""One interacting memory qubit, in addition to unrestricted wrapper bypass.
Exact rational primal witness, v=7/10, G=SWAP(I+i Y ⊗ Z)/sqrt(2).
Use --generate to refit, default only verifies stored integers.
"""
from pathlib import Path
import numpy as np
from fractions import Fraction
import sys,itertools,json
from switch_bound import pd
path=Path(__file__).with_name('one_memory.json')
swap=np.eye(4).reshape(2,2,2,2).transpose(1,0,2,3).reshape(4,4)
I=np.eye(2,dtype=complex)
X,Y,Z=[np.array(x,complex) for x in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]])]
G=swap@(np.eye(4)+1j*np.kron(Y,Z))
def ops():
    H=np.zeros((2,64,64),np.int64)
    for q in itertools.product([-1,0,1],repeat=4):
        n=sum(x*x for x in q)
        if n not in [1,2,4] or next(x for x in q if x)<0:continue
        U=q[0]*I+1j*(q[1]*X+q[2]*Y+q[3]*Z)
        ks=[(p,np.kron(P@U,I)) for p,P in zip([31,3,3,3],[I,X,Y,Z])]
        for (p,a),(r,b) in itertools.product(ks,repeat=2):
            x,y=b@G@a,a@G@b
            z=np.einsum('pf,sio->spiof',U.conj(),np.array([(x+y).T,(x-y).T]).conj()).reshape(2,64)
            H+=(z[:,:,None]*z[:,None,:].conj()).real.astype(np.int64)*(64//n**3)*p*r
    return H,24*4*64*2*4*40**2
def tr(M,d):
    return sum(M[i::d,i::d] for i in range(d))
def propose(H,n):
    import cvxpy as cp
    w=cp.Variable((8,8),symmetric=True)
    m=[cp.Variable((64,64),symmetric=True) for i in range(2)]
    cons=[w>>0,tr(w,4)==np.eye(2)]
    for x in m: cons += [x>>0,tr(x,2)==cp.kron(w,np.eye(4))]
    prob=cp.Problem(cp.Maximize(sum(cp.trace(x@(a/n)) for x,a in zip(m,H))),cons)
    prob.solve(solver="SCS",eps=1e-7,max_iters=30000)
    print(prob.status,prob.value)
    Q=10**9
    A,B,C=[np.rint(x.value*Q).astype(np.int64) for x in [w]+m]
    A=4*A+np.kron(Q*np.eye(2,dtype=np.int64)-tr(A,4),np.eye(4,dtype=np.int64))
    def fix(B):
        return 8*B+np.kron(np.kron(A,np.eye(4,dtype=np.int64))-4*tr(B,2),np.eye(2,dtype=np.int64))
    # Add 1/1000 of full-rank depolarising wrapper.
    return [8000*Q]+[(999*M+(8*Q//k)*np.eye(len(M),dtype=np.int64)).tolist()
                     for M,k in [(2*A,4),(fix(B),8),(fix(C),8)]]
def verify():
    H,n=ops()
    # Independent floating point check of the Clifford and Pauli weights.
    from choi_and_haar import single_qubit_clifford_su2
    from physical_circuits import kraus_depol_unitary
    expected=np.zeros_like(H,dtype=complex)
    for u in single_qubit_clifford_su2():
        kraus=[np.kron(k,I) for k in kraus_depol_unitary(u,.7)]
        for a,b in itertools.product(kraus,repeat=2):
            x,y=b@(G/np.sqrt(2))@a,a@(G/np.sqrt(2))@b
            z=np.einsum('pf,sio->spiof',u.conj(),np.array([(x+y).T,(x-y).T]).conj()).reshape(2,64)
            expected+=z[:,:,None]*z[:,None,:].conj()
    assert np.max(np.abs(expected/(24*16)-H/n))<1e-12
    if '--generate' in sys.argv:path.write_text(json.dumps(propose(H,n)))
    D,*vals=json.loads(path.read_text())
    w,B,C=[np.asarray(z,dtype=object) for z in vals]
    assert (tr(w,4)==D*np.eye(2,dtype=int)).all()
    pd(w)
    for M in [B,C]:
        assert (tr(M,2)==np.kron(w,np.eye(4,dtype=int))).all()
        pd(M)
    val=Fraction(sum((m*a).sum() for m,a in zip([B,C],H)),D*n)
    print('Exact feasible fidelity',val,float(val))
    assert val>Fraction(54,100)
    print('Bigger than 0.54 > parallel at v=0.7')
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

if __name__=='__main__':verify()
