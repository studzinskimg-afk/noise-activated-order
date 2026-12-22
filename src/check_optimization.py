"""Check the optimizer, dual slacks, series and tabulated fidelities in the Supplemental Material.
The only import from src is for comparison with the archived Haar construction.
"""
import csv
import json
from collections import Counter
import sys
from pathlib import Path
import numpy as np
from mpmath import mp
import sympy as sp

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import choi_and_haar as ch

mp.dps = 50
sqrt = mp.sqrt
def P(k,v):
    return ((16*v**6-8*v**4-3*v**2)*k**5+(16*v**3-6*v)*k**4
            +(30*v**2-40*v**4)*k**3-(16*v**3+4*v)*k**2+(21*v**2-16)*k+10*v)

def Z(k,v):
    return (4*(1-v*v)+2*v*(k-1/k))/(1+(3-4*v*v)*k*k)

def R(v):
    return 4*v**7-47*v**5-172*v**4-92*v**3+464*v**2+144*v-256

def algebra():
    k,v,t=sp.symbols('k v t')
    z=Z(k,v)
    h=1+(3-4*v**2)*k**2
    a=2+v*k-3*k**2*z/2
    b=2*v**2+v/k-3*z/2
    q=z*(1+v*k+v*v*k*k-3*k*k*z/4)
    assert sp.cancel((1-z)*a-(1-k*k*z)*b)==0
    assert sp.cancel((a*b-q)*k*h**2-(1+2*v*k)*P(k,v))==0
    n=4*k**3*v**2-3*k**3-2*k**2*v**2-k+2
    assert sp.cancel(h*(2-2*v*k**2-(1-v)*k-3*k**2*z/2)-(1+2*v*k)*n)==0
    assert sp.expand(sp.resultant(P(k,v),n,k)+864*(v-1)**4*(v+1)**5*(4*v**2-3)*R(v))==0
    assert sp.gcd(P(k,sp.sqrt(3)/2),n.subs(v,sp.sqrt(3)/2),extension=sp.sqrt(3))==1
    assert sp.Poly(R(v),v).count_roots(0,1)==1
    coefficients=sp.Poly(sp.cancel((1+t)**5*P(t/(1+t),v)),t).all_coeffs()
    print("B quintic transformed coefficient roots on [0,1], highest degree first")
    for a in coefficients:
        print(sp.factor(a),sp.intervals(a,eps=sp.Rational(1,100),inf=0,sup=1))
    quartic=sp.Poly(256*v**4-80*v**3+93*v**2-20*v+1,v)
    assert quartic.set_modulus(7).is_irreducible and quartic.count_roots()==2
    print("C,D thresholds",quartic.nroots(n=30))
    print("d23 zero",mp.findroot(R,.72))
    # Series for k by substitution. The near-1 residual is of order 7 since dP/dk vanishes linearly.
    k0=5*v/8+185*v**3/256+24005*v**5/32768
    k1=1-4*v**2/3-26*v**3/9-116*v**4/27-332*v**5/81
    for vk,ks in [(v,k0),(1-v,k1)]:
        assert sp.Poly(P(ks,vk),v).terms()[-1][0][0]>=7
        order=5 if vk==v else 4
        zz=sp.series(Z(ks,vk),v,0,order).removeO()
        u=sp.series(sp.sqrt((1-zz)*(1-ks**2*zz)),v,0,order).removeO()
        f=sp.Rational(1,4)+vk/8*(1+u+2*sp.sqrt(zz*(1+vk*ks+vk**2*ks**2-3*ks**2*zz/4)))
        print("B expansion at v =",vk,sp.series(f,v,0,order+int(vk==v)))
    w=sp.symbols('w')
    for p,q,odd in [(sp.Rational(1,4)+w*v,sp.Rational(3,4)+w*v/3,None),
                    ((1-w**2*v**2)/3,1-w**2*v**2,w*v)]:
        odd=sp.sqrt(1-q) if odd is None else odd
        f=sp.Rational(1,4)+(1-v)/8*(p+q+2*(2-v)*sp.sqrt(q*(1-p))+2*v*odd*sp.sqrt(p))
        sf=sp.series(f,v,0,4)
        w0=sp.solve(sp.diff(sf.coeff(v,2),w),w)[0]
        print('C or D at 1-v',w0,sp.simplify(sf.subs(w,w0)))

def bisect(fun,left,right):
    left,right=mp.mpf(left),mp.mpf(right)
    for _ in range(145):
        t=(left+right)/2
        if fun(t)>0:
            left=t
        else:
            right=t
    return (left+right)/2

def xy(k,v):
    z=Z(k,v)
    t=1+sqrt((1-z)*(1-k*k*z))
    return (t-k*z)/6,(t+k*z)/6

def FB(x,y,v):
    p,q=3*(3*x+y)/4,3*(x+3*y)/4
    a,b=q*(1-p),p*(1-q)
    h=3*sqrt(x*y*(1-3*x)*(1-3*y))-27*(y-x)**2/16
    Q=(1+v)**2*a+(1-v)**2*b+2*(1-v*v)*h
    return mp.mpf('.25')+v/8*(p+q+2*sqrt(Q)),((1-v)*b+(1+v)*h)/(2*sqrt(Q))

def F(p,q,v):
    return mp.mpf('.25')+v/8*(p+q+2*(1+v)*sqrt(q*(1-p))+2*(1-v)*sqrt(p*(1-q)))

def grad(p,q,v):
    a,b=sqrt(q/(1-p)),sqrt(p/(1-q))
    return (1-(1+v)*a+(1-v)/b,1+(1+v)/a-(1-v)*b)

def c_eq(p,v):
    a,b=grad(p,(2+p)/3,v)
    return 3*a+b

def d_eq(p,v):
    a,b=grad(p,3*p,v)
    return a+3*b

def peak():
    def eqs(k,p,v):
        x,y=xy(k,v)
        slope=mp.diff(lambda w: F(p,(2+p)/3,w)-FB(x,y,w)[0],v)
        return P(k,v),c_eq(p,v),slope
    k,p,v=mp.findroot(eqs,(.75,.39,.69))
    b=FB(*xy(k,v),v)[0]
    c=F(p,(2+p)/3,v)
    print("stationary peak",v,c-b,b,c,(c-b)/b)
    vs=mp.findroot(lambda v: (1-16*v*v)/sqrt(5*(1+4*v*v))+8*v-1,.0746)
    pu=lambda v: (1-4*v+(1-16*v*v)/sqrt(5*(1+4*v*v)))/2
    def gap(v):
        p=mp.findroot(lambda p: c_eq(p,v),.55)
        return F(pu(v),pu(v)+4*v,v)-F(p,(2+p)/3,v)
    print("onset coefficient",mp.diff(gap,vs,2)/2)

def optimizers(v):
    v=mp.mpf(v)
    pa=(5+sqrt(5))/10
    p0=(1-4*v+(1-16*v*v)/sqrt(5*(1+4*v*v)))/2
    pc=p0 if v<.125 and 2*p0+12*v<=2 else bisect(lambda p:c_eq(p,v),.25,.56)
    pd=p0 if v<.25 and 2*p0>=4*v else bisect(lambda p:d_eq(p,v),.30,mp.mpf(1)/3)
    qc=pc+4*v if pc==p0 else (2+pc)/3
    qd=pd+4*v if pd==p0 else 3*pd
    if v==1:
        pc,qc,pd,qd=mp.mpf('.25'),mp.mpf('.75'),mp.mpf(1)/3,mp.mpf(1)
    if 0<v<1:
        k=bisect(lambda k:P(k,v),0,1)
        x,y=xy(k,v)
    elif v==1:
        x,y=mp.mpf(0),mp.mpf(1)/3
    else:
        x=y=pa/3
    pb,qb=3*(3*x+y)/4,3*(x+3*y)/4
    b,d=FB(x,y,v)
    return dict(A=(F(pa,pa,v),pa,pa),B=(b,pb,qb),C=(F(pc,qc,v),pc,qc),D=(F(pd,qd,v),pd,qd)),d

def reorder(M,permutation):
    n=len(permutation)
    return M.reshape([2]*(2*n)).transpose(permutation+[n+i for i in permutation]).reshape(M.shape)

def ptr(M,*wires):
    n=M.shape[0].bit_length()-1
    A=M.reshape([2]*(2*n))
    for j in sorted(wires,reverse=True):
        A=A.trace(axis1=j,axis2=j+n)
        n-=1
    return A.reshape(2**n,2**n)

aa=np.array([0,1,-1,0])/np.sqrt(2)
Pa=np.outer(aa,aa)
Ps=np.eye(4)-Pa
E0=np.kron(np.eye(2),Pa)
P3=sum(np.outer(t,t)/np.sum(t) for t in (np.array([int(bin(i).count("1")==w) for i in range(8)]) for w in range(4)))
E1=np.eye(8)-P3-E0
# E01+E10 from projection onto the P,O1 singlet
X=(4*np.kron(Pa,np.eye(2))-E0-3*E1)/np.sqrt(3)
G=[reorder(np.kron(A,B),[0,3,1,4,2]) for A in [P3,E0,E1,X] for B in [Ps,Pa]]
PaPa=reorder(np.kron(Pa,Pa),[0,2,1,3])

def dual(v,which,val,p,q):
    mu3s,mu3a=(v*v+2*v+3)/8,(1-v*v)/8
    os,oa,ts,ta=3*(1-v*v)/16,(3*v*v+1)/16,(v*v+8*v+3)/16,(1-v*v)/16
    odd_s=odd_a=gamma=0
    if which=="B" and v>0:
        if v==1:
            H=mp.matrix([[mp.mpf(5)/8,sqrt(3)/8],[sqrt(3)/8,mp.mpf(3)/8]])
            J=mp.diag([mp.mpf('.5'),0])
        else:
            r=sqrt(3)*(q-p)/4
            U=mp.matrix([[(1-p)/2,-r],[-r,(1-q)/2]])
            V=mp.matrix([[q/2,r],[r,p/2]])
            L=mp.diag([v*(1+v)/2,v*(1-v)/2])
            c=mp.det(L)*sqrt(mp.det(U)*mp.det(V))
            B=L*V*L
            H=(B+c*U**(-1))/(2*sqrt(sum((U*B)[i,i] for i in range(2))+2*c))
            J=L*H**(-1)*L/4
        oa+=H[0,0]/2
        ta+=H[1,1]/2
        ts+=3*J[0,0]/2
        os+=3*J[1,1]/2
        odd_s,odd_a=3*J[0,1],H[0,1]
    else:
        t=sqrt(q/(1-p))
        oa+=v*(1+v)*t/8
        ts+=3*v*(1+v)/(8*t)
        if q<1:
            u=sqrt(p/(1-q))
            os+=3*v*(1-v)/(8*u)
            ta+=v*(1-v)*u/8
        else:
            ta=(4+sqrt(6))/24
        cx=mu3s-3*mu3a+(3*os-9*oa+ts-3*ta)/4
        cy=(os-3*oa+3*ts-9*ta)/4
        if which=="C":
            assert cy>=-1e-27
            gamma=cy/3
        if which=="D":
            assert cx<=1e-27
            mu3s-=cx
    mus=[mu3s,mu3a,os,oa,ts,ta,odd_s,odd_a]
    Y=sum(float(u)*g/(g*g).sum() for u,g in zip(mus,G))
    if which=="A":
        res=np.max(np.abs(ptr(Y,2,4)-float(val)/2*np.eye(8)))
    else:
        residuals=[]
        for Ybranch in ([Y] if which=="B" else [Y,reorder(Y,[0,3,4,1,2])]):
            B=ptr(Ybranch,4)+float(gamma)*PaPa
            Z=ptr(B,3)/2
            residuals.extend([np.max(np.abs(B-np.kron(Z,np.eye(2)))),np.max(np.abs(ptr(Z,2)-float(val)/2*np.eye(4)))])
        res=max(residuals)
    return Y,res

def checks():
    rows=json.load((root/'data/unreduced_crosschecks.json').open())
    for tag in ['QCCC_minus','SCS_minus','Hermitian_minus']:
        checks=[(abs(row[key]),row['v'],key) for row in rows for key in row if key.startswith(tag)]
        print(tag,sorted({v for _,v,_ in checks}),max(checks))
    ch.verify_all_omega_constructions()
    haar=ch.build_A_terms_clifford()
    saved=np.load(root/'data/optimal_W_matrices.npz')
    pre=E0@X@E1
    E=[[E0,pre],[pre.T,E1]]
    for tag in ['v0500','v1000']:
        W=reorder(saved['W_B_'+tag],[0,2,4,5,1,3])
        print("saved B",tag,"d02, d13",np.trace(np.kron(E0,pre.T)@W)/4,np.trace(np.kron(E1,pre)@W)/4)
    for name in ['unreduced_15points','unreduced_adaptive_scan','analytical_curves_dense']:
        rows=list(csv.DictReader((root/'data'/(name+'.csv')).open()))
        err=Counter()
        stats=Counter()
        is_dense=name.startswith('analytical')
        for row in rows:
            v=mp.mpf(row['v'])
            scores,d=optimizers(v)
            omega=ch.omega_operator(float(v),haar).real
            for key,(f,p,q) in scores.items():
                target='F_'+key
                if is_dense:
                    err[key]=max(err[key],abs(float(row[target])-float(f)))
                    if key!='A':
                        err['p,q '+key]=max(err['p,q '+key],abs(float(row['p'+key])-float(p)),abs(float(row['q'+key])-float(q)))
                    if v:
                        err['d23']=max(err['d23'],abs(float(row['d23_B'])-float(d)))
                    continue
                Y,res=dual(v,key,f,p,q)
                low=np.linalg.eigvalsh(np.kron(Y,np.eye(2))-omega)[0]
                err['negative slack '+key]=max(err['negative slack '+key],-low)
                err['linear residual '+key]=max(err['linear residual '+key],res)
                for src in ('primal','dual'):
                    err[src+' '+key]=max(err[src+' '+key],abs(float(row[target+'_'+src])-float(f)))
                err['max gap']=max(err['max gap'],abs(float(row['gap_'+key])))
                for side in ['P','D']:
                    stat='status_'+side+'_'+key
                    if stat in row:
                        stats[side+' '+row[stat]]+=1
                assert low>-1e-13 and res<1e-13
            if name=='unreduced_15points':
                print('S5',row['v'],*[f"{float(row['F_'+a+'_primal']):.8f}" for a in 'ABCD'],
                      *[f"{float(row['diff_'+a]):.3e}" for a in ['C_B','D_C']],
                      *[f"{max(abs(float(row[x+a])) for a in 'ABCD'):.1e}" for x in ['gap_','res_P_']])
        print(name,len(rows),'rows',stats)
        for key in sorted(err):
            print(key,'%.8g'%err[key])

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")

if __name__=='__main__':
    algebra()
    peak()
    checks()
