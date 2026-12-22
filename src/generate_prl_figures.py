"""Generate two supplemental figures and an overview. Run qubit_inset.py last for Fig. S1. Dimensions in inches."""
from pathlib import Path
import csv, json, os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
DATA=ROOT/'data'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.mplcache'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
  'legend.fontsize':7.2,'xtick.labelsize':7,'ytick.labelsize':7,'mathtext.fontset':'dejavusans',
  'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
  'axes.edgecolor':'#32414b','text.color':'#122636','axes.labelcolor':'#122636',
  'xtick.color':'#243846','ytick.color':'#243846','xtick.major.size':2.5,'ytick.major.size':2.5,
  'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.45,'legend.frameon':False})
A,B,C,D='#576771','#1261a3','#b83d17','#70429b'
dark='#122636'
def table(file):
    return np.genfromtxt(DATA/file,delimiter=',',names=True)
def save(fig,file):
    OUT.mkdir(exist_ok=True,parents=True)
    for ext in ('.pdf','.png'):
        from io import BytesIO
        with BytesIO() as buf:
            fig.savefig(buf,format=ext[1:],dpi=300,facecolor='white')
            (OUT/(file+ext)).write_bytes(buf.getvalue())
    plt.close(fig)
def panel(ax,number,title):
    ax.set_title('('+number+')  '+title,loc='left',fontweight='bold',fontsize=8.5,pad=6)
def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e0e5',linewidth=.45)
    ax.set_xlim(0,1.005)
    ax.set_xticks(np.arange(0,1.01,.2))
def plots():
    t=table('analytical_curves_dense.csv')
    v=t['v']
    M=json.loads((DATA/'exact_key_metrics.json').read_text())
    vp=M['peak_C_minus_B']['v_peak']
    vz=M['v_d23_B_zero_crossing']
    ctrl=M['v_star']
    sdp=table('unreduced_15points.csv')
    f=plt.figure(figsize=(7,2.72))
    ax=f.add_axes([.076,.19,.392,.695])
    panel(ax,'a','Gain over classical control')
    grid(ax)
    ax.set(ylim=(-.08,2.36),xlabel='Visibility $v$',ylabel='Gain (percentage points)')
    ax.plot(v,t['diff_C_B']*100,color=C,lw=2)
    ax.plot(vp,M['peak_C_minus_B']['max_diff']*100,'o',color=C,ms=4)
    ax.text(vp,2.135,'2.012 at $v=0.693$',ha='center',color=C,fontsize=7.2)
    ax.text(.61,.60,r'$100\,(F_C-F_B)$',color=C,fontsize=8.5)
    ins=ax.inset_axes([.083,.515,.295,.355])
    mm=(v>0)&(v<=.075)
    for y,c in [('diff_C_B',C),('diff_B_A',B)]:
        ins.plot(v[mm],t[y][mm]/v[mm]**3,color=c)
    ins.set(xlim=(0,.075),ylim=(0,.64),xticks=[0,.07],yticks=[0,.5])
    ins.tick_params(labelsize=6,pad=1)
    ins.text(.002,.658,r'Gain divided by $v^3$',fontsize=6.2)
    ins.text(.01,.365,'C over B',color=C,fontsize=6.4)
    ins.text(.01,.103,'B over A',color=B,fontsize=6.4)
    ins.text(.076,-.023,'$v$',fontsize=6)
    ax=f.add_axes([.57,.19,.403,.695])
    panel(ax,'b','Optimal inversion fidelity')
    grid(ax)
    ax.set(xlabel='Visibility $v$',ylabel='Entanglement fidelity',ylim=(.224,.86))
    for k,color,title,ls,marker in zip('ABCD',[A,B,C,D],['Parallel','Sequential','Coherent','General'],['--','-','-','-.'],['s','o','D','^']):
        ax.plot(v,t['F_'+k],c=color,ls=ls,label=k+'   '+title)
        sel=[3,6,9,10,11,12,14]
        ax.plot(sdp['v'][sel],sdp['F_'+k+'_primal'][sel],marker,ms=3.25,mew=.7,mfc='white',mec=color,clip_on=False)
    ax.legend(loc='upper left',borderpad=.1,handlelength=1.8,labelspacing=.33)
    save(f,'prl_fig1_fidelities_and_diffs')

    f=plt.figure(figsize=(7,3.55))
    ax=f.add_axes([.083,.429,.38,.485])
    panel(ax,'a','Geometry of the optimum')
    ax.set(xlim=(0,1.01),ylim=(0,1.04),xlabel='$p$',ylabel='$q$')
    ax.set_xticks([0,.25,.5,.75,1])
    ax.set_yticks([0,.25,.5,.75,1])
    ax.add_patch(Polygon([(0,0),(2/3,0),(1,1),(1/3,1)],fc='#e9e1f4',ec=D,lw=.8))
    ax.add_patch(Polygon([(0,0),(.75,.25),(1,1),(.25,.75)],fc='#fae6da',ec=C,lw=.8))
    ax.plot([0,1],[0,1],color=A,lw=.8,ls=':')
    for k,col,ls in [('D',D,'-'),('C',C,'--'),('B',B,'-')]:
        ax.plot(t['p'+k],t['q'+k],color=col,ls=ls,lw=1.35)
    ax.text(.38,.048,'D only',color=D,fontsize=6.8)
    ax.text(.40,.27,'C and D',color=dark,fontsize=7)
    for x,y,x1,y1,label,c in [(.55216,.85072,.59,.935,r'$v_*$',C),(.31447,.9434,.09,.91,r'$v_{**}$',D),
                                (.724,.724,.715,.52,r'$v\to0$',A),(.25,.75,.015,.64,'B, C',C)]:
        ax.plot(x,y,'o',color=c,ms=2.7)
        ax.annotate(label,(x,y),xytext=(x1,y1),color=c,fontsize=7.3,arrowprops=dict(arrowstyle='-',color=c,lw=.6))
    ax.text(.525,.665,'B',color=B,fontsize=7)
    ax=f.add_axes([.57,.429,.403,.485])
    panel(ax,'b','Coherence in the two circuits')
    grid(ax)
    ax.set(xlabel='Visibility $v$',ylabel=r'$d_{23}$',ylim=(-.152,.255),yticks=[-.125,0,.125,.25],
           yticklabels=[r'$-1/8$','0',r'$1/8$',r'$1/4$'])
    ax.axhline(0,color=A,lw=.65)
    ax.plot(v,t['d23_C'],c=C)
    ax.plot(v,t['d23_B'],c=B,ls='--')
    ax.plot(vp,np.interp(vp,v,t['d23_B']),'o',color=B,ms=3.2)
    ax.plot(vz,0,'o',mec=B,mfc='white',ms=3.4)
    ax.text(.25,.219,'B   Sequential',color=B,fontsize=7)
    ax.text(.53,.151,'C   Coherent',color=C,fontsize=7)
    ax.annotate('Peak gain at 0.693',(vp,.0229),(.055,.024),fontsize=7,arrowprops=dict(arrowstyle='-',lw=.65))
    ax.annotate('Zero at 0.723',(vz,0),(.33,-.105),fontsize=7,arrowprops=dict(arrowstyle='-',lw=.65))
    ax=f.add_axes([.082,.025,.889,.225])
    ax.axis('off')
    ax.set(xlim=(0,100),ylim=(0,10))
    ax.text(0,9.1,'(c)  Coherent routing and decoding',weight='bold',fontsize=8.5)
    def box(x,y,w,h,txt,col,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.09,rounding_size=.35',facecolor=fill,edgecolor=col,lw=.8,zorder=3))
        ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=7,color=col,zorder=4)
    def arrow(x,y,x2):
        ax.annotate('',(x2,y),(x,y),arrowprops=dict(arrowstyle='-|>',shrinkA=0,shrinkB=0,color=A,lw=.7,mutation_scale=6))
    box(.25,.35,20.75,6.8,'Store $P$'+'\n'+r'Singlet and $|+\rangle$',dark,'#f1f5f8')
    for y,j,k in [(4.35,1,2),(.35,2,1)]:
        for x,m in [(27,j),(62,k)]:
            box(x,y,10,2.8,'Call '+str(m),B,'#edf5fc')
        for x,z in [(21,27),(37,42),(57,62),(72,78)]:
            arrow(x,y+1.4,z)
        ax.text(23.95,y+1.83,'$|'+str(j-1)+r'\rangle$',fontsize=6,ha='center')
    box(42,.35,15,6.8,'Filter $V_{\\rm mid}$'+'\n'+'and store',C,'#fff0e8')
    box(78,.35,15,6.8,'Joint'+'\n'+'decoder',dark,'#f1f5f8')
    arrow(93,3.75,98)
    ax.text(99.5,3.75,'$F$',ha='left',va='center')
    save(f,'prl_fig2_mechanism_and_circuit')

    f=plt.figure(figsize=(7,2.58))
    ax=f.add_axes([.078,.596,.39,.286])
    panel(ax,'a','Reference to the past')
    grid(ax)
    ax.set(ylim=(-.12,1.5),yticks=[0,1],ylabel=r'$r_{\rm cn}$')
    ax.tick_params(labelbottom=False)
    ax.axvspan(0,ctrl,color='#eeeff0')
    ax.plot(v,t['r_cn'],color=D)
    ax.plot(v,v*0,color=A,ls='--',lw=1)
    ax.axvline(ctrl,c=D,ls=':',lw=.8)
    ax.text(.235,.60,r'$v_*\simeq0.075$',color=D,fontsize=6.8)
    ax.text(.67,.14,'Fixed past',color=A,fontsize=6.8)
    ax=f.add_axes([.078,.194,.39,.304])
    grid(ax)
    ax.set(ylim=(-.19,1.1),xlabel='Visibility $v$',ylabel='$L-1$',yticks=[0,.5,1])
    ax.axhline(0,lw=.65,color=A)
    ax.axvspan(.15,1,color='#f3ecfb')
    ax.axvline(.15,color=D,lw=.8,ls=':')
    ax.plot(v,t['exclusion_loss']-1,color=D)
    ax.text(.185,.72,r'$v=3/20$',fontsize=7,color=D)
    ax.text(.39,.27,'Violation for $L<1$',fontsize=7,color=D)
    ax=f.add_axes([.572,.194,.402,.688])
    grid(ax)
    panel(ax,'b','Other noise channels')
    ax.set(xlabel='Noise parameter $s$',ylabel='Gain (percentage points)',ylim=(-.12,2.95))
    ax.plot(1-v,100*t['diff_C_B'],c=C,lw=1.4,label='Depolarizing')
    rows=list(csv.DictReader((DATA/'prl_nondepol_noise.csv').open()))
    for model,col,mark,lab in [('amplitude_damping_post',B,'o','Damping after'),('amplitude_damping_pre',D,'D','Damping before'),('dephasing_post',dark,'^','Phase flip')]:
        xy=np.array([(float(r['param'])*(2 if model=='dephasing_post' else 1),float(r['C_minus_B'])*100)
                     for r in rows if r['model']==model and 0<float(r['param'])<1 and (model!='dephasing_post' or float(r['param']) in [.1,.2,.3,.375,.411,.45,.5])])
        ax.plot(*xy.T,ls='',marker=mark,mec=col,mfc='white',ms=4,mew=.95,label=lab,clip_on=False)
    ax.legend(loc='upper left',ncol=2,fontsize=6.55,bbox_to_anchor=(.015,1.018),handlelength=1.35,
              handletextpad=.3,columnspacing=.75,labelspacing=.26,borderpad=.15)
    ax.annotate(r'$p\simeq0.411$',(.822,0),(.445,.31),fontsize=7,arrowprops=dict(arrowstyle='-',lw=.6))
    save(f,'prl_fig3_robustness_and_noise')

if __name__=='__main__':
    plots()
