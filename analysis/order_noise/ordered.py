"""Algebraic ordered optimum, d>=3, and two thresholds, in the notation of the note.
No SDP is used for the predictions. Run directly to check the Gram and dual
certificates and compare to an independently formulated nine-block SDP.
"""
from math import sqrt
import numpy as np
from scipy.optimize import root, brentq

def ordered(d,t,verify=False):
    """Return J_B and an attaining pair (p,q). t=1/4+alpha/(2 beta)."""
    assert d>=3 and t>=.25
    g,eps,s = .5/d,1/(d*(d+2)),.25/t
    ell=.25+g
    def terms(I,K):
        A=1+4*s*eps*I
        H=1-4*s*g
        G=A+H
        D=4*s*eps*K*K/(3*G)
        b=ell+eps*D
        Q=A*ell-H*eps*D
        return A,H,G,D,b,Q
    def equations(pair):
        I,K=pair
        A,H,G,D,b,Q=terms(I,K)
        f=1-I+H*D/(16*ell*Q)-K*(1+1/(4*Q))
        j=1-I*(1+b/Q)+D*(H/(16*ell*Q)-1)+eps*K*K/(3*Q)
        return np.array([f,j])
    I,K=root(equations,[.5,.28],tol=1e-12).x
    assert np.max(abs(equations((I,K))))<1e-12
    assert .48<I<.57 and .19<K<.38
    A,H,G,D,b,Q=terms(I,K)
    h,j,k,m = b/Q,eps*K/(3*Q),A/(4*Q),4*s*eps*K/(3*G)
    i=s*j
    W=np.array([[h,sqrt(3)*i],[sqrt(3)*j,k]])
    n=np.array([sqrt(3)*m,1.])
    def matrices(x):
        p,q,rho=x
        z=sqrt(3)*(q-p)/2
        return np.array([[1-p,-z],[-z,1-q]]),np.array([[q,z],[z,p]])
    def f(x):
        M,N=matrices(x)
        return (M-W@N@W.T-x[2]*np.outer(n,n))[np.triu_indices(2)]
    const=f(np.zeros(3))
    sol=np.linalg.solve(np.column_stack([f(e)-const for e in np.eye(3)]),-const)
    p,q,rho=sol
    J=eps*(I+D)
    if verify:
        M,N=matrices(sol)
        R=np.array([[t+eps*I,-eps*K/sqrt(3)],[-eps*K/sqrt(3),b]])
        L=np.diag([t,.25])
        U=R-np.diag([g-t,ell])
        V=L@W-np.diag([-g-t,.25-g])
        assert np.linalg.eigvalsh(N).min()>0 and rho>=-1e-12
        assert np.linalg.eigvalsh(U).min()>-1e-12
        assert np.linalg.eigvalsh(V).min()>-1e-12
        assert np.max(abs(U@n))<1e-12
        np.testing.assert_allclose(R@W,L,atol=1e-14,rtol=3e-15)
        assert np.max(abs(f(sol)))<1e-13
        assert 0 < (3*p-q)/2 < 1 and 0 < (3*q-p)/2 < 1
        H0=np.linalg.cholesky(N)
        a,gvec=W@H0
        hvec,bvec=H0
        c=d/(d+2)
        loss=t*np.linalg.norm(a-hvec)**2+(2*t-g)*rho*n[0]**2+ell*np.linalg.norm(gvec-c*bvec)**2
        assert abs(eps*p-loss-J)<1e-12
        assert eps/2<J<.75*eps
    return J,p,q

def decoder_loss(d,t,w):
    """Minimum weighted loss of a single decoder for x=1,y=0."""
    g,c,eps=.5/d,d/(d+2),1/(d*(d+2))
    U=w*(t-g)-3*(1-w)*(.25+g)
    V=w*(t+g)-3*(1-w)*(.25-g)
    K=abs(2*w*t-1.5*(1-w))
    s=1 if 2*U+K>=0 else K/(-2*U)
    return (4*w*t+3*eps*(1-w)-max(0.,V+U*s*s+K*s))/4

def slope(d,t):
    g,c=.5/d,d/(d+2)
    return ((t+3*(.25+g))*(1+c)**2+(2*t-g)*(1-c*c))/4

def crossings(d,t):
    """Error thresholds against calibrated B, fixed decoders then retuned decoders."""
    J=ordered(d,t)[0]
    gap=.75/(d*(d+2))-J
    fixed=gap/slope(d,t)
    tuned=brentq(lambda p:gap-decoder_loss(d,t,p)-decoder_loss(d,t,1-p),0.,.5,xtol=1.e-15)
    assert 0<fixed<=tuned+1e-13<.5
    return fixed,tuned

def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    from check_qudit import full_model,solve
    model=full_model()
    count=0
    for d in [3,4,5,8,16,30,100,1000]:
        for t in [.25,.5,1.75,10,100,1000,10000]:
            ordered(d,t,True)
            count+=1
    print("Primal/dual checks",count)
    print("d v J_B p q fixed_error_pct tuned_error_pct |B-SDP| (scaled by d²) status residual")
    for d in [3,4,8,16]:
        for v in [0,.1,.25,.5,.75,.9,.99]:
            alpha,beta = (v*v,v*(1-v)) if v else (0.,.5)
            t=.25+alpha/(2*beta)
            J,p,q=ordered(d,t,True)
            a,b=crossings(d,t)
            value,resid,status,_=solve(model(d,alpha,beta,.5))
            error=abs(value-(1+2*alpha+1.5*beta+2*beta*J))
            assert error<1e-7
            print(f"{d} {v if v else 'one-ideal'} {J:.12g} {p:.9f} {q:.9f} {100*a:.9g} {100*b:.9g} {error:.2g} {status} {resid:.2g}")
    print("All checks passed.")
if __name__=="__main__":
    main()