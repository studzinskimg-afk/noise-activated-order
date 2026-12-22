"""Numerical gain sizes near the two thresholds and the high-dimension law."""
from ordered import ordered
import check_qudit as hd
import check_qubit as low
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import check_control_threshold as bit


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    v=.75
    a,b=v*v,v*(1-v)
    t=.25+a/(2*b)
    f2=low.ordered_root(v)
    j=ordered(3,t,True)[0]
    f3=(1+2*a+1.5*b+2*b*j)/9
    print("B (qubit, qutrit, bit) at v=.75",f2,f3,99/128)
    model=hd.loss_model()
    print("e      gains in percentage points (qubit, qutrit, bit)       statuses (2,3,bit)")
    for e in [0,.01,.05,.10,.13,bit.PC,.25,.49]:
        s,ss,r = low.reduced(v,e)
        j_e,_,hs,_ = hd.solve(model(3,a,b,e))
        bitopt,bs,_=bit.reduced(v,e)
        print(f"{e:.9f}   {(s-f2)*100:.9f}  {(j_e-j)*200*b/9:.9f}  {(bitopt-99/128)*100:.9f}  {ss} {hs} {bs}")
    print("Normalized J gain = (J_e-J_B)t/epsilon^2, e=.10. Expected to stay of constant order.")
    print("d  t     value    status  residual")
    for d in [3,4,8,16,32]:
        for t in [.25,.75,1.75,5,10]:
            beta=1/(2*t+1.5)
            alpha=1-2*beta
            eps=1/(d*(d+2))
            j=ordered(d,t,True)[0]
            val,resid,status,_=hd.solve(model(d,alpha,beta,.10))
            print(f"{d}  {t}    {(val-j)*t/eps**2:.7f}    {status} {resid:.2e}")
            assert val>j
if __name__=="__main__":
    main()
