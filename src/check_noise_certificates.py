"""Exact lower bounds on C minus B for selected non-depolarizing channels.
Run with no flags to verify the integer certificates. --generate refits them.
All matrices use input-first Choi order. Never run with Python assertions disabled.
"""
from pathlib import Path
from fractions import Fraction as F
import sys, json, itertools, math
import numpy as np
from switch_bound import pd
from choi_and_haar import choi_unitary, embed_three_pairs, partial_trace_np, permute_subsystems_matrix

CACHE=Path(__file__).resolve().parents[1]/'data'/'nondepol_certificates.json'
cases=[('dephasing_post','0.5'),('dephasing_post','0.411'),
       ('amplitude_damping_post','0.6'),('amplitude_damping_pre','0.5')]
I=lambda n:np.eye(n,dtype=int).astype(object)
def trace(A,i=-1):
    n=len(A).bit_length()-1
    return partial_trace_np(A,[2]*n,[i%n])
def insert(A,i=-1):
    n=len(A).bit_length()
    order=list(range(n-1))
    order.insert(i%n,n-1)
    return permute_subsystems_matrix(np.kron(A,I(2)),[2]*n,order)

def omega(model,value):
    """Integer Clifford sum for a linear channel with rational coefficients.
    For AD only, bound the effect of rounding sqrt(1-gamma) down.
    """
    g=F(value)
    M=10**18
    assert M%g.denominator==0
    deph=model=='dephasing_post'
    r=int((1-2*g)*M) if deph else math.isqrt(int((1-g)*M*M))
    coeff=[M,r,0 if deph else int(g*M)]
    P=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    H=np.zeros((64,64),dtype=object)
    count=0
    for q in itertools.product([-1,0,1],repeat=4):
        n=sum(a*a for a in q)
        if n not in [1,2,4] or next(a for a in q if a)<0:continue
        count+=1
        U=q[0]*P[0]+1j*sum(a*p for a,p in zip(q[1:],P[1:]))
        J=choi_unitary(U)
        if model.endswith('_pre'):
            # J of U composed after AD. Group blocks by the two input indices.
            a,b=np.zeros_like(J),np.zeros_like(J)
            a[:2,:2],a[2:,2:]=J[:2,:2],J[2:,2:]
            b[2:,2:]=J[:2,:2]-J[2:,2:]
        else:
            a,b=np.zeros_like(J),np.zeros_like(J)
            a[::2,::2],a[1::2,1::2]=J[::2,::2],J[1::2,1::2]
            b[::2,::2],b[1::2,1::2]=J[1::2,1::2],-J[1::2,1::2]
        channels=[a,J-a,b]
        for c,X in zip(coeff,channels):
            for d,Y in zip(coeff,channels):
                if not c*d:continue
                # Products of small Gaussian integers are represented exactly.
                # Complex conjugation pairs cancel imaginary parts in the sum.
                Z=embed_three_pairs(choi_unitary(U.conj().T),X.T,Y.T).real
                assert (Z==Z.round()).all() and np.max(np.abs(Z))<1024
                H+=Z.astype(int).astype(object)*(c*d*(64//n**3))
    assert count==24 and (H==H.T).all()
    # Target and normalized oracle entries have magnitude <=1. Changing each
    # oracle entry by <1/M changes Omega by <=1/(2M) entrywise.
    return H,24*4*64*M*M,F(0) if deph else F(32,M)

def generate(model,value):
    from prl_nondepol_noise_check import (CompiledUnreducedSDPs,build_omega_general_noise,
                                          kraus_ad_post,kraus_ad_pre,kraus_dephasing_post)
    fn=dict(dephasing_post=kraus_dephasing_post,amplitude_damping_post=kraus_ad_post,
            amplitude_damping_pre=kraus_ad_pre)[model]
    O=build_omega_general_noise(lambda U:fn(U,float(value)))
    H,D,_=omega(model,value)
    assert np.max(abs(H.astype(float)/float(D)-O))<1e-14
    c=CompiledUnreducedSDPs('SCS')
    for s in ['pC','dB']:
        getattr(c,'Om_'+s).value=O.real
        prob=getattr(c,'prob_'+s)
        prob.solve(solver='SCS',eps=1e-13,max_iters=60000)
        print(s,prob.value,prob.status)
    Q=16*10**15
    def rounded(key):
        return 16*np.rint(getattr(c,key).value*10**15).astype(np.int64).astype(object)
    e,f,A,B,W,L,Y,Z=map(rounded,['We1_C','We2_C','W12_C','W21_C','W_C','LP_dB','Y1_dB','Y2_dB'])
    # Restore the trace recursions exactly, starting with the first marginal.
    fix=insert(Q*I(2)-trace(e)-trace(f))//4
    e+=fix
    f+=fix
    A+=insert(insert(e)-trace(A))//2
    B+=insert(insert(f)-trace(B,1),1)//2
    W+=insert(insert(A)+insert(B,2)-trace(W))//2
    Y+=insert(insert(L)-trace(Y))//2
    Z+=insert(insert(Y)-trace(Z))//2
    return [Q]+[a.tolist() for a in [e,f,A,B,W,L,Y,Z]]

def verify(model,value,data):
    H,D,err=omega(model,value)
    Q=data[0]
    assert type(Q)==int and Q>0
    e,f,A,B,W,L,Y,Z=[np.asarray(z,dtype=object) for z in data[1:]]
    for a in [e,f,A,B,W,L,Y,Z]:
        assert (a==a.T).all() and all(type(i)==int for i in a.flat)
    assert (trace(e)+trace(f)==Q*I(2)).all()
    assert (trace(A)==insert(e)).all() and (trace(B,1)==insert(f)).all()
    assert (trace(W)==insert(A)+insert(B,2)).all()
    assert (trace(Y)==insert(L)).all() and (trace(Z)==insert(Y)).all()
    # Add a white comb to the primal (and renormalize), shift the dual slack
    # by an identity. The tr(W)=8 bound covers any AD approximation error.
    m=10**11 if value=='0.411' else 10**7
    for a,k in [(e,4),(f,4),(A,8),(B,8),(W,8)]:
        pd(m*k*a+Q*I(len(a)))
    pd((m*insert(Z)+Q*I(64))*D-m*Q*H)
    lo=F(((8*m*W+Q*I(64))*H).sum(),8*(m+1)*Q*D)-8*err
    hi=F(np.trace(L),Q)+F(8,m)+8*err
    print(model,value,'C >=',float(lo),'B <=',float(hi),'gap >=',float(lo-hi),flush=True)
    assert lo>hi
    return lo-hi

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    refit='--generate' in sys.argv
    data={} if refit else json.loads(CACHE.read_text())
    for name,p in cases:
        key=name+'_'+p
        if refit:data[key]=generate(name,p)
        verify(name,p,data[key])
        if refit:CACHE.write_text(json.dumps(data))
