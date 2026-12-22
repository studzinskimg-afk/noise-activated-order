"""Tight-tolerance SCS estimates in the dip of the dephasing curve.
For certified points see check_noise_certificates.py. No interpolation is assumed.
"""
from pathlib import Path
import json
from prl_nondepol_noise_check import build_omega_general_noise, kraus_dephasing_post
from run_numerical_scan import CompiledUnreducedSDPs
def main():
    c=CompiledUnreducedSDPs("SCS")
    samples=[]
    for p in [.411,.4109,.4111,.41095,.41098,.41099,.41101,.41102,.41105]:
        om=build_omega_general_noise(lambda U:kraus_dephasing_post(U,p))
        row={"p":p}
        for label in ['pB','pC','dB']:
            prob=getattr(c,'prob_'+label)
            getattr(c,'Om_'+label).value=om.real
            prob.solve(solver='SCS',eps=1e-12,max_iters=80000)
            row[label]=prob.value
            row['status_'+label]=prob.status
            info=prob.solver_stats.extra_stats['info']
            row['diagnostics_'+label]={k:info[k] for k in ['res_pri','res_dual','gap','iter']}
        row['C_minus_B']=row['pC']-row['pB']
        print(p,row['C_minus_B'])
        samples.append(row)
    data=dict(tolerance=1e-12,solver='SCS',samples=samples)
    path=Path(__file__).resolve().parents[1]/'data'/'dephasing_refinement.json'
    path.write_text(json.dumps(data,indent=2,allow_nan=False))
if __name__=="__main__":main()
