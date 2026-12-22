"""Independent optimizations for a finite classical detector of the order sign."""
import math
from pathlib import Path
import sys
import cvxpy as cp
import numpy as np
from scipy.optimize import minimize_scalar

from ordered import ordered
from check_qudit import solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_control_threshold import blocks, poly, threshold


def bit(v, reports):
    # Every pair is (probability given even, probability given odd).
    assert min(min(row) for row in reports) >= 0
    np.testing.assert_allclose(np.sum(reports,axis=0), [1,1], atol=1e-14)
    x,y,z,w = [cp.Variable(nonneg=True) for i in range(4)]
    M,N = blocks("B",x,y,z,w)
    cons = [x+z<=1,y+w<=1]
    R = 16-10*(x+z)-6*(y+w)
    for r,s in reports:
        L = np.diag([(1+v)*r,(1-v)*s])
        Z = cp.Variable((2,2))
        cons += [cp.bmat([[M,Z],[Z.T,N]]) >> 0]
        R += 2*math.sqrt(3)*cp.trace(L@Z)
    problem=cp.Problem(cp.Maximize(.5+R*v/48), cons)
    val=problem.solve(solver="SCS",eps=1.e-10,max_iters=200000)
    residual=max(float(np.max(c.violation())) for c in problem.constraints)
    assert problem.status==cp.OPTIMAL and residual<1.e-7
    return val,residual,"SCS_"+problem.status,None


def predicts_win(v, reports):
    if all(r==s for r,s in reports):
        return False
    if poly(v)>=0:
        return True
    D,F=2+4*v,4*v-2
    R=min(1.,math.sqrt(3)*D/10)
    A,C=D/R-R*F,D*R-F/R
    terms = [((1+v)*r,(1-v)*s) for r,s in reports if r+s]
    if min(3*a-b for a,b in terms)<=1e-14:
        return True
    return sum(16*a*b/(3*a-b) for a,b in terms)>A*C/(A/R+R*C)


def fixed(d, reveal):
    # E=0 on the first extension. The other is used only for conclusive odd.
    # On the first extension use identical a,h and remove u0 and v1.
    # Optimize both sets of rows and the common marginal.
    eps,ell,c=1/(d*(d+2)),.25+.5/d,d/(d+2)
    x,y=cp.Variable(),cp.Variable()
    p,q=(3*x+y)/4,(x+3*y)/4
    z=math.sqrt(3)*(q-p)/2
    M=cp.bmat([[1-p,-z],[-z,1-q]])
    N=cp.bmat([[q,z],[z,p]])
    cons=[x>=0,x<=1,y>=0,y<=1]
    objective=eps*p
    for j,s in enumerate([1-reveal,reveal]):
        if j==0:
            rows=cp.Variable((3,3),symmetric=True)
            A=np.eye(3)[[0,1,0,2]]
            G=A@rows@A.T
            u,v=cp.Variable(nonneg=True),cp.Variable(nonneg=True)
            U,V=cp.diag(cp.hstack([0,u])),cp.diag(cp.hstack([0,v]))
            cons.append(rows >> 0)
        else:
            G=cp.Variable((4,4),symmetric=True)
            U=cp.Variable((2,2),symmetric=True)
            V=cp.Variable((2,2),symmetric=True)
            cons += [G >> 0,U >> 0,V >> 0]
        cons += [G[:2,:2]+U==M,G[2:,2:]+V==N]
        objective -= s*(eps*V[1,1]+ell*(G[1,1]-2*c*G[1,3]+c*c*G[3,3]))
    return solve(cp.Problem(cp.Maximize(objective),cons))


def critical(d):
    eps,ell,c=1/(d*(d+2)),.25+.5/d,d/(d+2)
    B=ordered(d,.25,True)[0]
    D=B/eps-.5
    k=3*ell*(1+c)**2
    r=1-eps*(.5-D)**2/(2*k*D)
    def predict(w):
        f=lambda x: eps*(.5+x)-(1-w)*k*x*x/(.5-x)
        x=minimize_scalar(lambda t:-f(t),bounds=(0,.25),method="bounded",
                          options={"xatol":1.e-14}).x
        return max(f(x),f(0),f(.25))
    assert 0<r<1 and 0<D/(.5+D)<.25
    assert abs(predict(r)-B)<1.e-14
    return r,B,predict


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    print("v detector gap predicted_strict status residual")
    count=0
    for v in [.6,.75,.9,.98]:
        base=bit(v,[(1.,1.)])[0]
        b=(1-v)/(3*(1+v))
        for name,reports in [
                ("no-info",[(.7,.7),(.3,.3)]),
                ("erasure",[(.5,.5),(.5,0),(0,.5)]),
                ("zero",[(b,1.),(1-b,0.)]),
                ("asymmetric",[(.15,.88),(.85,.12)]),
                ("three",[(.2,.7),(.4,.1),(.4,.2)]),
                ("flip",[(.9,.1),(.1,.9)])]:
            score,res,status,_=bit(v,reports)
            win=predicts_win(v,reports)
            if name=="erasure" and v==.75:
                assert abs(score-base-123/10240)<1.e-8
            if name=="flip":
                assert win==(.1<threshold(v))
            print(v,name,f"{score-base:.9g}",win,status,f"{res:.2g}")
            if win:
                assert score-base>1.e-8
            else:
                assert abs(score-base)<1.e-8
            count+=1
    print(count,"finite-detector comparisons")
    print("d critical tested |prediction-SDP| SDP-B(t=1/4) status residual")
    errors=[]
    for d in [3,4,8,16]:
        r,B,predict=critical(d)
        for w in [0,.5,r-.02,r,r+.02,1]:
            val,res,status,_=fixed(d,w)
            err=abs(val-predict(w))
            errors.append(err)
            print(d,f"{r:.12g} {w:.12g} {err:.3g} {val-B:+.6g}",status,f"{res:.2g}")
            assert err<1.e-8
            if w==r:
                assert abs(val-B)<1.e-8
            else:
                assert (val>B)==(w>r)
    print(len(errors),"fixed-circuit comparisons, max discrepancy",max(errors))
    for d in (30,100,1000,10000):
        print(d,"large-d threshold",critical(d)[0],"limit",13/14)
    print("All checks passed.")
if __name__=="__main__":
    main()
