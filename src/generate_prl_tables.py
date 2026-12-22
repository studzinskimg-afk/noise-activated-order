"""Write the supplementary tables of reconstructed circuits, switch scans and noise samples."""
from pathlib import Path
import json
base=Path(__file__).resolve().parents[1]
def data(name):
    return json.loads((base/'data'/name).read_text())
def sci(x):
    if not x:return '0'
    a,b=f'{x:.2e}'.split('e')
    return '$'+a+r'\times10^{'+str(int(b))+'}$'
def table(file,num,caption,headers,rows):
    lines=[r'\begin{table*}[htbp]',r'\centering',r'\caption{'+caption+'}',
           r'\label{tab:S'+str(num)+'}',r'\footnotesize',r'\setlength{\tabcolsep}{4.2pt}',
           r'\begin{tabular}{@{}l'+'c'*(len(headers)-1)+'@{}}',r'\toprule',
           ' & '.join(headers)+r' \\',r'\midrule']
    for row in rows:
        if row is None:
            lines.append(r'\midrule')
        else:
            assert len(row)==len(headers)
            lines.append(' & '.join(map(str,row))+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
    (base/'tables'/('table_'+file+'.tex')).write_text('\n'.join(lines))
def generate():
    (base/'tables').mkdir(exist_ok=True)
    rows=[]
    for r in data('minimal_analytic_qcqc_circuit.json'):
        iso=max(r[k] for k in ('iso0_err','iso_mid_err','isoF_err','max_tp_err'))
        rows.append([r['v'],f"{r['x']:.5f}",f"{r['y']:.5f}",r['rank_W_C'],r['rank_branch'],
                     r['qubits_a2'],sci(r['purif_err']),sci(iso),f"{r['fid_sim']:.9f}",sci(r['abs_err'])])
    table('circuit',2,r'Kraus simulation of the chosen circuit. The ranks refer to the full process and a single branch marginal. Memory counts exclude the target and control. The errors are the largest absolute entries of $AA^\dagger-\overline W_C$ and the isometry or trace-preservation residuals. The final column uses unrounded fidelities.',
          ['$v$','$x_C$','$y_C$',r'$r_W$',r'$r_{12}$','Qubits','Purification','Isometry/TP',r'$F_{\rm sim}$',r'$|F_{\rm sim}-F_C|$'],rows)
    rows=[]
    for r in data('prl_switch_and_causal_ineq.json')['memory_free_switches']['opt_switch_15']:
        if r['v']>0:
            rows.append([f"{r['v']:.5g}"]+[f"{r[k]:.8f}" for k in ('F_bare','F_IY','F_QS_max','F_A')]+[sci(abs(r['gap']))])
    table('switch',3,r'Numerical wrapper fidelities for the two endpoint angles and the best value found in the original angle search. The last column is the absolute primal--dual difference at the selected angle. The search provides candidate values only.',
          ['$v$',r'$\theta=0$',r'$\theta=\pi$','Best found','$F_A$','Fixed-angle gap'],rows)
    rows=[]
    model=''
    for r in data('prl_nondepol_noise.json')['rows']:
        if model and model!=r['model']:rows.append(None)
        model=r['model']
        name={'amplitude_damping_post':'AD after','amplitude_damping_pre':'AD before','dephasing_post':'Phase flip'}[model]
        rows.append([name,f"{r['param']:.4g}"]+[f"{r['F_'+k]:.8f}" for k in 'ABCD']+
                    [sci(r[k]) for k in ('C_minus_B','D_minus_C','max_gap')])
    table('noise',4,r'Numerical estimates at 35 noise settings. The parameter is $p$ for a phase flip and $\gamma$ for amplitude damping (AD). Differences use unrounded primal values. The last column is the largest absolute numerical primal--dual difference among A--D. Small negative differences are numerical residuals. The exact certificates in Sec.~\ref{sec:noiseCertificates} resolve the sign at $p=0.411$.',
          ['Noise','Parameter','$F_A$','$F_B$','$F_C$','$F_D$','$F_C-F_B$','$F_D-F_C$','Max. gap'],rows)
if __name__=='__main__':generate()
