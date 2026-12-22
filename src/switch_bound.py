"""Reproduce a rational, uniform unitary-intermediate switch bound.
From project root use .venv/bin/python -B src/switch_bound.py
Pass --generate to find new candidate dual matrices. Default only checks.
"""
from pathlib import Path
import math, json, itertools, sys
import numpy as np
from fractions import Fraction
from math import comb
BASE=Path(__file__).resolve().parent
CACHE=BASE/'switch_duals.json'
# Work on (past,target-in,control,target-out,future), where the input
# and output control labels must match. Compressed dual index omits future.
def numerators():
    # Quaternion with 1, 2 or 4 nonzero coordinates, first nonzero positive.
    # Components are Gaussian integers before normalization. Only +, -,
    # and products on small exact integers, kept below 2^53 everywhere.
    I=np.eye(2,dtype=complex)
    X,Y,Z=[np.array(x,complex) for x in ([[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]])]
    P=[I,X,Y,Z]
    count=0
    values=np.zeros((2,5,32,32),dtype=np.int64)
    for q in itertools.product([-1,0,1],repeat=4):
        n=sum(x*x for x in q)
        if n not in [1,2,4] or next(x for x in q if x)<0:continue
        count+=1
        U=q[0]*I+1j*(q[1]*X+q[2]*Y+q[3]*Z)
        for a,b in [(0,0)]+[(j,0) for j in range(1,4)]+[(0,j) for j in range(1,4)]:
            A=P[a]@U
            B=P[b]@U
            # t=tan(theta/4), G2=((1-t²)I-2itY)/(1+t²)
            z=[]
            for g,h in [(I,I),(0*I,-2j*Y),(I,-I)]:
                K=np.stack([(B@g@A).T,(A@h@B).T],axis=1)
                z.append(np.einsum('pf,ico->picof',U.conj(),K.conj()).reshape(32))
            for i,j in itertools.product(range(3),repeat=2):
                m=np.outer(z[i],z[j].conj())
                # take real part: ensemble closed under complex conjugation
                assert (m.real==np.rint(m.real)).all()
                r=m.real.astype(np.int64)*(64//n**3)
                if a==b==0: values[0,i+j]+=4*r
                values[1,i+j]+=r*(2 if a==b==0 else 1)
    assert count==24
    return values, 24*4*64*4

def controls(N):
    arrays,scale=numerators()
    for kind,arr in enumerate(arrays):
        # For t=(a+s)/N, convert numerator & denominator to degree 4
        # Bernstein coefficients on s in [0,1]. 12*N^4 clears denominators.
        for a in range(N):
            for j in range(5):
                if a>0 and j==0: continue
                w=[sum(comb(k,i)*a**(k-i)*N**(4-k)*comb(j,i)*(12//comb(4,i))
                       for i in range(min(k,j)+1)) for k in range(5)]
                den=scale*(w[0]+2*w[2]+w[4])
                assert den>0
                yield kind,a,j, sum(x*m for x,m in zip(w,arr)),den
def ptr(Y):
    # At full dimension trace over both output labels, killing
    # entries with different input controls.
    return (Y[::2,::2]+Y[1::2,1::2])*np.equal.outer(np.arange(8)%2,np.arange(8)%2)
def proposal(num,den,bound):
    import cvxpy as cp
    Y=cp.Variable((16,16),symmetric=True)
    s=cp.Variable()
    Z=cp.multiply(Y[::2,::2]+Y[1::2,1::2],np.equal.outer(np.arange(8)%2,np.arange(8)%2).astype(float))
    p=cp.Problem(cp.Maximize(s),[cp.kron(Y,np.eye(2))-num/den >> s*np.eye(32),
                                   (float(bound)/2-s)*np.eye(8) >> Z])
    p.solve(solver='CLARABEL')
    if s.value<0: raise ValueError(f'negative margin {s.value}')
    return np.rint(Y.value*10**6).astype(int).tolist()
def pd(M):
    # Fraction-free symmetric Gaussian elimination, exact Python integers.
    M=np.asarray(M,dtype=object)
    assert (M==M.T).all()
    prev=1
    while len(M):
        pivot=M[0,0]
        assert type(pivot)==int and pivot>0
        K=pivot*M[1:,1:]-np.outer(M[1:,0],M[0,1:])
        assert np.all(K%prev==0)
        M=K//prev
        prev=pivot
def run():
    generate='--generate' in sys.argv
    N=3
    cache={} if generate else json.loads(CACHE.read_text())
    margins=[]
    for kind,a,j,num,den in controls(N):
        key=f'{kind}-{a}-{j}'
        bound=[Fraction(13,20),Fraction(9,10)][kind]
        if generate:cache[key]=proposal(num,den,bound)
        Y=np.array(cache[key],dtype=object)
        assert Y.shape==(16,16) and all(type(y) is int for y in Y.flat)
        Q=10**6
        K=np.kron(Y,np.eye(2,dtype=int))*den-num.astype(object)*Q
        R=np.eye(8,dtype=int).astype(object)*(bound.numerator*Q)-2*bound.denominator*ptr(Y)
        pd(K)
        pd(R)
        margins.append(min(np.linalg.eigvalsh(K.astype(float))[0]/(Q*den),
                           np.linalg.eigvalsh(R.astype(float))[0]/(Q*2*bound.denominator)))
    if generate: CACHE.write_text(json.dumps(cache,indent=1))
    print(len(margins),'exact positive definite pairs verified. Minimum numerical margin',min(margins))
    print('F_11 < 13/20 and F_10 + F_01 < 9/10. Thus F_QS <= 1/4 + (2/5)v < F_A for v>0.')
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

if __name__=='__main__':run()
