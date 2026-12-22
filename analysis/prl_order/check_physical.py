"""Verify the high-dimensional construction on the original qutrit wires.
The fidelities are contracted on six physical wires, without a Haar quadrature.
The symbolic identities check the general algebra used in the proof.
"""
from itertools import permutations
from math import sqrt
import numpy as np
import sympy as sp


def algebra():
    d,p,q,r = sp.symbols("d p q r", positive=True)
    x,y = (3*p-q)/2, (3*q-p)/2
    wp,wm = 2*(d-1)/(3*d), 2*(d+1)/(3*d)
    lm,lp = (d+2)/(4*d),(d-2)/(4*d)
    eps=1/(d*(d+2))
    def zero(z):
        assert sp.factor(z)==0,sp.factor(z)
    base=(d+2)*(3+x)/(12*d)+(d-2)*(4-y)/(12*d)
    base+=((9*wp+wm)*(1-p)+(wp+9*wm)*q+3*(wp+wm)*(p+1-q))/16
    zero(base-sp.Rational(5,4)-(p+q-1)/(2*d))
    zero((9*wp+wm)/16-wm/4-lp)
    zero((wp+9*wm)/16-wp/4-lm)
    zero(3*wm/4-3*(wp+wm)/16-lm)
    zero(3*wp/4-3*(wp+wm)/16-lp)
    zero(base+lm*(1-q)+p/(16*lm) - sp.Rational(3,2)-(p-q)/4-eps*p)
    zero(1/(16*lm)-lp-eps)
    ps=(r*r+2)/(r*r+3)
    loss=(r-1)**2/(r*r+3)
    zero(sp.diff(loss,r)/sp.diff(ps,r)-(r+2-3/r))
    zero((r+2-3/r)*ps-loss-(r+1-2/r))
    zero((1-ps)*(1-(3*ps-2))-3*(1-ps)**2)
    zero((r-1/r)-(r+1/r-2)-2*(1-1/r))
    print("Symbolic qudit score, sector weights, stationary condition and ordered variation passed.")


def swap(d,n,i,j):
    return np.eye(d**n).reshape([d]*(2*n)).swapaxes(i,j).reshape(d**n,d**n)


def units(d):
    # The first wire is the distinguished one. The last two are slot wires.
    a,b=np.zeros((d**3,d**3)),np.zeros((d**3,d**3))
    for perm in permutations(range(3)):
        u=np.eye(d**3).reshape([d]*6).transpose((*perm,3,4,5)).reshape(a.shape)
        parity=sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        a+=u/6
        b+=(-1)**parity*u/6
    half=(np.eye(d**3)-swap(d,3,1,2))/2
    E0,E1=half-b,np.eye(d**3)-half-a
    link=4/sqrt(3)*E0@((np.eye(d**3)-swap(d,3,0,1))/2)@E1
    assert np.allclose(link@link.T,E0)
    return a,b,E0,E1,link


def construct(d,alpha,beta):
    eps=1/(d*(d+2))
    eta=2*beta*eps/(alpha+beta/2)
    r=(eta-2+sqrt((2-eta)**2+12))/2
    p=(r*r+2)/(r*r+3)
    q=3*p-2
    x,y=1.,4*p-3
    w=(d/(d+2))**2*p
    assert 0<=y<1 and 0<w<1-q
    a,b,e,f,h=units(d)
    k=np.kron
    da,db,dh=map(np.trace,(a,b,e))
    # Rows and columns are ordered as (P,O1,O2,F,I1,I2).
    W=k(a,a)/da+(1-y)*k(b,b)/db+y*k(b,f)/dh+(1-q-w)*k(f,b)/db
    W+=((1-p)*k(e,e)+q*k(f,f)+p*k(e,f)+w*k(f,e))/dh
    Z=(sqrt((1-p)*q)*k(h,h)+sqrt(p*w)*k(h,h.T))/dh
    W+=Z+Z.T
    assert abs(np.trace(W)-d**3)<1e-10
    mineig=np.linalg.eigvalsh(W)[0]
    assert mineig > -1e-11
    marginal=W.reshape(d**3,d,d*d,d**3,d,d*d).trace(axis1=1,axis2=4).reshape(d**5,d**5)
    sym=(np.eye(d*d)+swap(d,2,0,1))/2
    anti=np.eye(d*d)-sym
    S,T=sym/np.trace(sym),anti/np.trace(anti)
    def branch(j):
        A=(np.eye(d**3)+swap(d,3,0,j))/2
        return k(A,x*S+(1-x)*T)+k(np.eye(d**3)-A,y*S+(1-y)*T)
    err=np.max(abs(marginal-(branch(1)+branch(2))/2))
    assert err<1e-12
    loss=(sqrt(q)-sqrt(1-p))**2
    return W,[1,7/4-loss/4+eps*p,3-loss],mineig,err


def choi(U):
    z=U.T.ravel()
    return np.outer(z,z.conj())


def check():
    d=3
    rng=np.random.default_rng(20261221)
    k=np.kron
    noise=np.eye(d*d)/d
    for alpha,beta in [(0,.5),(.25,.25),(.4,.15),(1.,0.)]:
        W,expected,ev,er=construct(d,alpha,beta)
        worst=0.
        for _ in range(3):
            U,R=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))
            diag=np.diag(R)
            U *= diag/abs(diag)
            U[:,0] *= np.linalg.det(U).conjugate()
            assert np.max(abs(U.conj().T@U-np.eye(d)))<1.e-13
            assert abs(np.linalg.det(U)-1)<1.e-13
            ideal=choi(U).T
            target=choi(U.conj().T)
            for i,j in [(0,0),(0,1),(1,0),(1,1)]:
                raw=k(target,k(ideal if i else noise,ideal if j else noise))
                perm=[0,3,5,1,2,4] # (P,F,I1,O1,I2,O2) to grouped order
                raw=raw.reshape([d]*12).transpose(perm+[6+a for a in perm]).reshape(W.shape)
                score=np.einsum("ij,ji->",W,raw)
                worst=max(worst,abs(score-expected[i+j]))
        assert worst<1e-10
        print(f"qutrit flags {alpha:g}, {beta:g}: 729x729 min eigenvalue {ev:.3g}, "
              f"marginal error {er:.3g}, d^2 score error {worst:.3g}")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    algebra()
    check()
