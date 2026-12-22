"""Independent SCS primal solves at every archived adaptive visibility and flag-mixture tests."""
from pathlib import Path
import csv,json
import numpy as np
from run_numerical_scan import CompiledUnreducedSDPs
from choi_and_haar import build_A_terms_clifford,omega_operator,embed_three_pairs,choi_unitary,single_qubit_clifford_su2
from dense_analytical_and_metrics import solve_C_exact,solve_D_exact,solve_B_exact,F_A_exact
DATA=Path(__file__).resolve().parents[1]/'data'

def scores(v):
    return dict(A=F_A_exact(v), B=solve_B_exact(v)[0],C=solve_C_exact(v)[0],D=solve_D_exact(v)[0])

def solve(c,om,f):
    result=c.solve_all(om,with_dual=False)
    return {k:dict(status=r['status'],primal=r['primal'],primal_res=r['primal_res'],
                   primal_min_eig=r['primal_min_eig'],analytic=f[k],error=r['primal']-f[k]) for k,r in result.items()}

def main():
    c=CompiledUnreducedSDPs(solver_name='SCS')
    haar=build_A_terms_clifford()
    with (DATA/'unreduced_adaptive_scan.csv').open() as fp:
        old=list(csv.DictReader(fp))
    samples=[]
    for i,r in enumerate(old):
        v=float(r['v'])
        sol=solve(c,omega_operator(v,haar),scores(v))
        for k,d in sol.items():d['difference_to_clarabel']=d['primal']-float(r['F_'+k+'_primal'])
        samples.append(dict(v=v,classes=sol))
        if (i+1)%10==0:print('completed',i+1,flush=True)
    for k in 'ABCD':
        for name in ['error','difference_to_clarabel','primal_res','primal_min_eig']:
            values = [r['classes'][k][name] for r in samples]
            print(k,name,min(values) if name=='primal_min_eig' else max(map(abs, values)))
    mixtures=[]
    for a,b in [(0.4,.15),(.55,.05),(.5,0),(0,.3),(0,0)]:
        d=1-a-2*b
        o=np.zeros((64,64),complex)
        for u in single_qubit_clifford_su2():
            j,white=choi_unitary(u).T,np.eye(4)/2
            for left,right,p in [(j,j,a),(j,white,b),(white,j,b),(white,white,d)]:
                o+=p*embed_three_pairs(choi_unitary(u.conj().T),left,right)/96
        if a:
            t=a/(a+b)
            sc={k:.25+(a+b)/t*(s-.25) for k,s in scores(t).items()}
            pred=np.eye(64)/32+(a+b)/t*(omega_operator(t,haar)-np.eye(64)/32)
            assert np.max(abs(pred-o))<1e-14
        else:
            sc=dict.fromkeys('ABCD',.25+b*(1+np.sqrt(5))/8)
        sol=solve(c,o,sc)
        print('mixture',a,b,d,'gap',sc['C']-sc['B'],'err',max(abs(r['error']) for r in sol.values()))
        mixtures.append(dict(a=a,b=b,c=d,classes=sol))
    assert len(samples)==74
    assert max(abs(d['error']) for r in samples+mixtures for d in r['classes'].values())<1e-7
    out=dict(solver='SCS',eps=1e-9,adaptive=samples,exchangeable=mixtures)
    (DATA/'scs_full_crosscheck.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
