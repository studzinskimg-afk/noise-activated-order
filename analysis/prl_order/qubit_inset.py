"""Rebuild Fig. S1 showing qubit fidelities and the two cubic gains."""
from pathlib import Path
import csv, json, os
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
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
    ins.text(.000,.658,r'Fidelity difference / $v^3$',fontsize=6.2)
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
if __name__=="__main__":
    plots()
    print("Rebuilt Fig. S1. The inset uses unscaled fidelity differences divided by v cubed.")
