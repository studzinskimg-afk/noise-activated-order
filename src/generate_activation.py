"""Gain curves and coherent routing in Paper I. All gaps are in percentage points."""
from pathlib import Path
import warnings
import cvxpy as cp
import numpy as np
from generate_prl_figures import OUT, DATA, A, B, C, D, dark, grid, save, plt, FancyBboxPatch, panel
from check_measurement import scalar_score
from check_qudit_sdp import problem, prediction

def samples():
    # Independently solve the reduced readout SDPs and the ordered qutrit SDP.
    # We sample both v and x=2 beta. In the fixed-marginal plot t=1-x.
    model, flags, parts, _=problem(3,'B')
    fixed=problem(3,'C')[3]
    rows=[]
    for i in range(81):
        v=i/80
        with warnings.catch_warnings(record=True) as alerts:
            b=scalar_score('B',v)
            c=scalar_score('C',v)
        if alerts:
            print('Checking less accurate solution at',v)
            from check_measurement import averages,full_score
            pay=averages(v)
            assert max(abs(full_score('B',pay)-b),abs(full_score('C',pay)-c))<1e-7
        alpha,beta=(1-v)/2,v/2
        flags.value=np.array([alpha,beta,beta,alpha])
        qb=model.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9,
                       warm_start=False,max_iter=400,max_threads=1)
        if model.status == cp.OPTIMAL_INACCURATE:
            print('Checking ordered qutrit score at',v)
            check=model.solve(solver='SCS',eps=1e-10,max_iters=60000,warm_start=False)
            assert abs(qb-check)<1e-7
        assert model.status in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE)
        assert max(float(np.max(k.violation())) for k in model.constraints)<1e-7
        qc=prediction(3,alpha,beta)[1]
        qf=flags.value@fixed
        assert abs(qf-(1+2*alpha+1.6*beta))<1e-10
        assert qf-qb>=beta*(1-6/15)/30-1e-8 and qc>=qf-1e-8
        if v>=.7:
            q=np.array([1+2*v,2+v])
            J=np.where(q<=5/np.sqrt(3),10+6*q*q/5,4*np.sqrt(3)*q)
            exact=.5+v*J/48
            assert np.max(abs(exact-[b,c]))<1e-7
            b,c=exact
        rows.append((v,b,c,qb/9,qf/9,qc/9))
    np.savetxt(DATA/'activation_samples.csv',np.array(rows),delimiter=',',fmt='%.16g',
               header='v_or_2beta,S_B,S_C,F3_B,F3_fixed,F3_C',comments='')

def route(f):
    ax=f.add_axes([.008,.676,.984,.315]); ax.axis('off'); ax.set(xlim=(0,100),ylim=(0,20))
    ax.text(.8,17.1,'(a)  Two orders of the same operations',size=8.5,weight='bold',color=dark)
    def box(x,y,w,h,txt,col,face):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.18,rounding_size=.7',
                    ec=col,fc=face,lw=.8,zorder=3))
        ax.text(x,y,txt,va='center',ha='center',color=col,fontsize=7.6,zorder=4,linespacing=1.2)
    def arrow(a,b):
        ax.annotate('',b,a,arrowprops=dict(arrowstyle='-|>',mutation_scale=6,lw=.82,color=A,
                    shrinkA=0,shrinkB=0),zorder=1)
    box(9,8,14,9,'Prepare'+ '\n'+r'$V_0$ and $|+\rangle$',dark,'#f1f4f7')
    for s,y,order,parity in [(0,12,(1,2),'+'),(1,4,(2,1),'-')]:
        box(27,y,10,5.1,'Call '+str(order[0]),B,'#edf6ff')
        box(41,y,10,5.1,r'$V_{\rm mid}$',dark,'#f1f4f7')
        box(55,y,10,5.1,'Call '+str(order[1]),B,'#edf6ff')
        box(87,y,16,5.1,r'Decode $D_{'+parity+'}$',C,'#fff2eb')
        for a,b in [(16.2,21.7),(32.2,35.7),(46.2,49.7),(60.2,65.8),(74.2,78.7),(95.2,98.8)]:
            arrow((a,y),(b,y))
        ax.text(19,y+1.2,'$|'+str(s)+r'\rangle$',ha='center',size=7)
        ax.text(76.4,y+1.2,'$'+parity+'$',ha='center',size=8)
    box(70,8,8,13.3,'Read\norder\n'+r'in $\pm$',D,'#f6f1fc')

def plot():
    t=np.genfromtxt(DATA/'analytical_curves_dense.csv',delimiter=',',names=True)
    s=np.genfromtxt(DATA/'activation_samples.csv',delimiter=',',names=True)
    t=np.sort(t,order='v')
    v=s['v_or_2beta']
    m=100*(s['S_C']-s['S_B'])
    assert abs(m[0])<1e-6 and abs(m[-1])<1e-6
    m[[0,-1]]=0
    q=100*(s['F3_fixed']-s['F3_B'])
    q[0]=0
    assert min(q[1:])>0
    f=plt.figure(figsize=(7,3.8))
    route(f)
    for i in range(3):
        ax=f.add_axes([[.069,.402,.734][i],.14,.244,.453])
        grid(ax)
        ax.set_xticks([0,.25,.5,.75,1],labels=['0','.25','.5','.75','1'])
        ax.set_xlabel(['Visibility $v$',r'Single replacement $2\beta$',r'Single replacement $2\beta$'][i])
        panel(ax,'bcd'[i],['Independent calls','Same qubit marginals','Same qutrit marginals'][i])
        if i==0:
            ax.set(ylim=(-.07,3.25),yticks=[0,1,2,3],ylabel='Gain (percentage points)')
            ax.plot(t['v'],100*t['diff_C_B'],color=B,lw=1.7)
            ax.plot(v,m,color=C,lw=1.7)
            ax.text(.04,2.77,'Bit readout',color=C,size=7)
            ax.text(.5,.46,'Inversion',color=B,size=7)
            ax.plot([.75],[100*63/2560],marker='o',ms=3,mec=C,mfc='white',zorder=4)
        elif i==1:
            ax.set(ylim=(-.06,2.22),yticks=[0,.5,1,1.5,2])
            ax.axvline(.5,ls=':',lw=.8,color=A)
            x=1-t['v'][1:]; val=50*t['diff_C_B'][1:]/t['v'][1:]
            ax.plot(np.r_[1,x],np.r_[0,val],color=B,lw=1.7)
            ax.text(.54,1.86,'Independent',color=A,size=6.6)
            ax.text(.14,.46,'Inversion',color=B,size=7)
        else:
            ax.set(ylim=(-.006,.19),yticks=[0,.05,.1,.15])
            ax.axvline(.5,ls=':',lw=.8,color=A)
            ax.plot(v,q,color=D,lw=1.7)
            ax.plot(v,100*v*(1-6/15)/(4*9*15),ls='--',color=A,lw=1.2)
            ax.text(.03,.153,'Fixed circuit',color=D,size=7)
            ax.text(.37,.026,'Lower bound',color=A,size=6.8)
            ax.plot([1],[q[-1]],'o',ms=3,mec=D,mfc=D,clip_on=False)
    save(f,'activation')

if __name__=='__main__':
    samples()
    plot()
