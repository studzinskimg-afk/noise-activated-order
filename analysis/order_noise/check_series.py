"""High-precision qubit endpoint checks. No project imports, no file writes.

Differentiate the Cartesian marginal objective, keeping every sign weight.
For interior stationary points we also evaluate the supporting-plane bound
over [0,1]^2 from concavity. These are floating-point diagnostics.
"""
import mpmath as mp
mp.mp.dps = 90
one = mp.mpf(1)
half = one/2
sixth = one/6


def bracket(U,V,v,e):
    # x=U^2, y=1-V^2. The positive square roots U,V are kept explicitly
    # to avoid loss of precision in sqrt(1-y) near a nearly ideal call.
    x,y = U*U, 1-V*V
    P,Q = (3*x+y)/4,(x+3*y)/4
    a2,b2 = Q*(1-P),P*(1-Q)
    h = U*V*mp.sqrt((1-U*U)*(1-V*V))-3*(x-y)**2/16
    def T(w):
        A,B = w*(1+v),(1-w)*(1-v)
        return mp.sqrt(a2*A*A + b2*B*B + 2*h*A*B)
    return x+y+2*(T(e)+T(1-e))


def maximize(v,e):
    eta = 1-v
    f = lambda U,V: bracket(U,V,v,e)
    def grads(U,V):
        return mp.diff(lambda u:f(u,V),U),mp.diff(lambda z:f(U,z),V)
    if v < half:
        s = (5+mp.sqrt(5))/10
        start = (mp.sqrt(s),mp.sqrt(1-s))
    else:
        gamma = e/eta
        if e==0:
            # S3.E ideal solution is on y=1 for all near-1 samples.
            root = mp.findroot(lambda U: grads(U,0)[0],mp.sqrt(3*eta/4),tol=mp.mpf('1e-70'))
            assert 0<root<1
            assert mp.diff(lambda t:f(root,t),0,2)<0   # boundary derivative in y positive
            residual = abs(grads(root,0)[0]/(2*root))
            assert residual < mp.mpf('1e-50')
            return one/4+v*f(root,0)/8,root**2,mp.mpf(0),residual
        if abs(gamma-sixth)<mp.mpf('1e-35'):
            start = ((mp.sqrt(3)*eta/4)**(one/3),eta/2)
        else:
            den = abs(1-6*gamma)
            U0 = mp.sqrt(eta*(1+1/den))
            start = (U0,eta*U0*(1+1/den))
    U,V = mp.findroot(grads,start,tol=mp.mpf('1e-70'),maxsteps=60)
    assert 0<U<1 and 0<V<1, (v,e,U,V)
    residual = sum(abs(a/(2*t)) for a,t in zip(grads(U,V),(U,V)))
    assert residual < mp.mpf('1e-50'), residual
    return one/4+v*f(U,V)/8,U*U,V,residual


def display(x, digits=15):
    return mp.nstr(x,digits)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    print("mpmath",mp.__version__,"decimal precision",mp.mp.dps)
    print("h=v at low visibility, h=1-v at high visibility.")
    print("mode parameter(e or gamma) h exponent G/h^exponent predicted_limit abs_error gradient_bound")
    count = 0
    limits = []
    refined = []
    for mode,cases in [
        ("low",[0,one/100,one/10,one/4,mp.mpf(".49")]),
        ("high",[one/100,one/10,one/4,mp.mpf(".49")]),
        ("joint",[0,one/12,one/7,sixth,one/5,half,one])]:
        for param in cases:
            errors = []
            for h in (mp.mpf('1e-4'),mp.mpf('1e-9'),mp.mpf('1e-18')):
                v = h if mode=="low" else 1-h
                e = param*h if mode=="joint" else param
                k = 1-2*e
                opt,x,Y,err = maximize(v,e)
                B,_,_,err_b = maximize(v,half)
                gap = opt-B
                assert gap>0
                if mode=="low":
                    pred = 15*mp.sqrt(5)*k**2/(64*(16-15*k**2))
                    power = 3
                    # Check the ordered small-v coefficient independently.
                    bcheck = (B-one/4-(1+mp.sqrt(5))*v/8)/v**3
                    assert abs(bcheck-mp.sqrt(5)/64)<10*v*v
                elif mode=="high":
                    pred = k**2/(36*e*(1-e))
                    power = 3
                    if h<mp.mpf('1e-17'):
                        assert abs(x/h-1)<mp.mpf('1e-14') and Y/h<mp.mpf('1e-8')
                else:
                    pred = max(1-6*param,0)*one/8
                    power = 1
                if mode!="low":
                    bcheck = (B-3*v/4-h*h/3)/(h**3)
                    assert abs(bcheck-one/36)<10*h
                observed = gap/h**power
                difference = abs(observed-pred)
                errors.append(difference)
                print(mode,display(param,8),display(h),power,display(observed),
                      display(pred),display(difference,5),display(max(err,err_b),3))
                if mode=="joint" and param>=sixth:
                    if param==sixth:
                        power = 4*one/3
                        pred = (3*one/16)**(2*one/3)/4
                    else:
                        power = 2
                        pred = (12*param-1)/(12*(6*param-1)**2)
                    observed = gap/h**power
                    refined.append((param,h,power,observed,pred,abs(pred-observed)))
                count += 1
            assert errors[-1] < errors[-2] < errors[0]
            limits.append(errors[-1])
            assert errors[-1] < (mp.mpf("1e-7") if param==sixth else mp.mpf("1e-14"))
    print(count,"optimizer comparisons passed, max limiting error at h=1e-18",
          display(max(limits),6))
    print("Higher-order diagnostics at or beyond gamma=1/6.")
    print("gamma h exponent G/h^exponent candidate_limit abs_error")
    for row in refined:
        print(" ".join(display(value) for value in row))
        if row[1]<mp.mpf('1e-17'):
            assert row[-1]<mp.mpf('1e-7')
    print("The sampled limits are floating-point checks and do not certify the expansions.")


if __name__=="__main__":
    main()
