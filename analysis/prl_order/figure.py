"""Main Letter figure. Run from the project root using its Python environment."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'analysis/order_noise'))
from detector import bit
from plot import readout
out=root/'figures'
out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
def table(path):
    return np.genfromtxt(root/path,delimiter=',',names=True)
t=table('data/analytical_curves_dense.csv')
s=table('data/activation_samples.csv')
b=table('analysis/order_noise/boundaries.csv')
blue,teal,orange,slate,ink='#23538e','#007267','#ad431b','#4c6071','#10263b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.3,'axes.labelsize':7.3,
 'xtick.labelsize':6.8,'ytick.labelsize':6.8,'mathtext.fontset':'dejavusans',
 'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
 'axes.edgecolor':slate,'text.color':ink,'axes.labelcolor':ink,
 'xtick.color':ink,'ytick.color':ink,'xtick.major.size':2.3,'ytick.major.size':2.3,
 'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.4})
def reports():
    ec=readout(.75)
    data=[]
    for z in np.unique(np.r_[np.linspace(0,2*ec,55),np.linspace(0,1,51)]):
        e=z/2
        if e>=ec:
            g=0
        else:
            val,res,status,_=bit(.75,[(1-e,e),(e,1-e)])
            assert status=='SCS_optimal' and res<1e-7
            g=val-99/128
        l=1-z
        f=3*l*(20+l)/2560
        assert -1e-8<=g<=f+1e-8
        data.append((z,f,g))
    assert abs(data[0][2]-63/2560)<1e-8
    for z in [0,.15,.25,.5,.75,.9,1]:
        val,res,status,_=bit(.75,[(r,q) for r,q in [(1-z,0),(0,1-z),(z,z)] if r+q])
        assert abs(val-99/128-3*(1-z)*(21-z)/2560)<1e-8
    np.savetxt(here/'erasure.csv',data,delimiter=',',header='erased,flagged_gain,guessed_gain',comments='')
    return np.array(data).T
fig=plt.figure(figsize=(7.05,3.41))
a=fig.add_axes([.008,.698,.984,.296])
a.axis('off')
a.set(xlim=(0,100),ylim=(0,15))
def txt(x,y,label,size=7.4,col=ink,**kw):
    a.text(x,y,label,va='center',ha='center',color=col,fontsize=size,zorder=4,**kw)
def box(x,y,w,h,label,fc='#f2f5f8',c=ink):
    a.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=.12,rounding_size=.55',
               ec=c,fc=fc,lw=.72,zorder=3))
    txt(x,y,label,7.3,c)
def arrow(x,y,x1,y1,style='-',col=slate):
    a.annotate('',(x1,y1),(x,y),arrowprops=dict(arrowstyle='-|>',mutation_scale=6,lw=.8,
               color=col,ls=style,shrinkA=0,shrinkB=0),zorder=1)
a.text(0,13.2,'(a)   Coherent control of two calls',size=8,weight='bold',color=ink)
txt(1.7,6.6,'$P$',8)
arrow(3.1,6.6,6.2,6.6)
box(12.1,6.6,11.3,9.3,'Prepare\n'+r'$V_0,\ |+\rangle$')
for j,y in enumerate([10,3.2]):
    box(28.7,y,8.7,4.7,'Call '+str(j+1),'#eaf3ff',blue)
    box(42.4,y,8.7,4.7,r'$V_{\rm mid}$')
    box(56.1,y,8.7,4.7,'Call '+str(2-j),'#eaf3ff',blue)
    for begin,end in [(17.95,24.1),(33.2,37.8),(46.9,51.5),(60.65,65.35)]:
        arrow(begin,y,end,y)
    txt(21.05,y+1.6,'$|'+str(j)+r'\rangle$',7)
box(71.3,6.6,11.3,9.3,'Measure\n'+r'control in $\pm$','#e5f6ef',teal)
arrow(77.1,9.3,83.8,9.3)
arrow(77.1,3.9,83.8,3.9,'--',orange)
txt(80.4,10.9,'$R$',7.3)
txt(80.4,5.6,'$i$',7.3,orange)
box(89.45,6.6,10.9,9.3,'Decode\n'+r'$D_i$','#fff1e7',orange)
arrow(95.2,6.6,98.05,6.6)
txt(99.25,6.6,'$F$',8)
axes=[]
for j,(left,title) in enumerate(zip([.064,.401,.739],['Qubits, ideal control','Noisy sign','Bit readout at $v=3/4$'])):
    ax=fig.add_axes([left,.136,.241,.455])
    axes.append(ax)
    ax.set_title('('+'bcd'[j]+')   '+title,loc='left',size=7.9,fontweight='bold',pad=8)
    ax.set(xlim=(0,1))
    ax.set_xlabel('Visibility $v$' if j<2 else 'Erased signs (%)',labelpad=2)
    if j<2:ax.set_xticks(np.arange(5)/4,labels=['0','.25','.5','.75','1'])
    else: ax.set_xticks(np.arange(5)/4,labels=['0','25','50','75','100'])
    ax.tick_params(pad=2)
    if j!=1:
        ax.set(ylim=(-.06,3),yticks=[0,1,2,3])
        ax.set_ylabel('Gain (percentage points)',labelpad=2)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d9e0e5',linewidth=.45)
    else:
        ax.set(ylim=(0,50),yticks=[0,10,20,30,40,50])
        ax.set_ylabel('Sign error  $e$  (%)',labelpad=2)
ax=axes[0]
v=s['v_or_2beta']
# Resolve both bit decisions with the unscaled objective near v=0.
from check_measurement import blocks
import cvxpy as cp
def ideal(v,kind):
    x,y,z,w=[cp.Variable(nonneg=True) for _ in range(4)]
    M,N=blocks(kind,x,y,z,w)
    Z=cp.Variable((2,2))
    cone=cp.bmat([[M,Z],[Z.T,N]])
    R=16-10*(x+z)-6*(y+w)+2*np.sqrt(3)*cp.trace(np.diag([1+v,1-v])@Z)
    prob=cp.Problem(cp.Maximize(R),[x+z<=1,y+w<=1,cone>>0])
    val=prob.solve(solver="CLARABEL",max_threads=1,tol_gap_abs=1.e-9,tol_gap_rel=1.e-9,tol_feas=1.e-9)
    resid=max(float(np.max(c.violation())) for c in prob.constraints)
    assert prob.status==cp.OPTIMAL and resid<1.e-7,(v,kind,prob.status,resid)
    return .5+v*val/48,resid,prob.status
snew=[]
for x in v:
    if x>=.7:
        q=np.array([1+2*x,2+x])
        J=np.where(q<=5/np.sqrt(3),10+6*q*q/5,4*np.sqrt(3)*q)
        B,C=.5+x*J/48
        snew.append([x,B,C,np.nan,np.nan])
        continue
    base=ideal(x,'B')
    best=ideal(x,'C')
    assert base[2]==best[2]==cp.OPTIMAL
    snew.append([x,base[0],best[0],base[1],best[1]])
snew=np.array(snew)
assert np.max(abs(snew[:,1]-s['S_B']))<5.e-8
assert np.max(abs(snew[:,2]-s['S_C']))<5.e-8
np.savetxt(here/'qubit_readout.csv',snew,delimiter=',',header='v,S_B,S_C,res_B,res_C',comments='')
print("Checked all 162 bit scores with exact high-visibility expressions and direct optimizations.")
m=100*(snew[:,2]-snew[:,1])
m[[0,-1]]=0
ax.plot(t['v'],100*t['diff_C_B'],color=blue,lw=1.5)
ax.plot(v,m,color=teal,lw=1.45,ls='--')
ax.text(.045,2.52,'Bit readout',color=teal,size=7.2)
ax.text(.41,.44,'Inversion',color=blue,size=7.2)
ax.plot(.75,100*63/2560,marker='o',ms=3.3,mec=teal,mfc='white')
ax=axes[1]
v=np.r_[0,b['visibility'],1]
y=np.r_[50,100*b['bit_threshold'],0]
ax.fill_between(v,0,y,color='#d6f1ea')
ax.fill_between(v,y,50,color='#deeafa')
ax.plot(v,y,color=teal,lw=1.25)
ax.axvline(v[np.argmax(y<50)-1],c=teal,lw=.7,ls=':')
ax.text(.332,24,'Both tasks\ngain',ha='center',color=teal,size=7.2)
ax.text(.851,39,'Inversion\nonly',ha='center',color=blue,size=6.7)
ax.text(.57,44,r'$v_0$',color=teal)
ax.plot(.75,100*readout(.75),marker='o',ms=3.5,mec=teal,mfc='white',zorder=4)
ax.annotate('13.35%',(.75,100*readout(.75)),(.31,6),color=teal,fontsize=6.7,
            arrowprops=dict(arrowstyle='-',lw=.65,color=teal))
ax=axes[2]
z,f,g=reports()
ax.plot(z,100*f,color=teal)
ax.plot(z,100*g,color=orange,ls='--',clip_on=False)
ax.plot([.5,.5],[0,100*123/10240],color=slate,ls=':',lw=.85)
ax.plot(.5,100*123/10240,'o',mec=teal,mfc='white',ms=3.6)
ax.text(.405,2.18,'Keep flag',size=7.2,color=teal)
ax.annotate('Guess',(.085,.44),(.22,.85),color=orange,fontsize=7.1,arrowprops=dict(arrowstyle='-',lw=.65,color=orange))
ax.text(.53,1.31,'1.20',color=teal,size=6.8)
for ext in ['png','pdf']:
    fig.savefig(out/('order.'+ext),dpi=240,facecolor='white')
plt.close(fig)
print('Independent check of seven erasure probabilities passed.')

# Fixed circuits, two distinct quantifiers. Values in the CSV are probabilities.
from detector import critical
from ordered import crossings
fig=plt.figure(figsize=(7.04,2.7))
def two(x,name):
    ax=fig.add_axes([x,.19,.40,.675])
    ax.set_title(name,loc='left',size=8.2,pad=9,fontweight='bold')
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d9e0e5',linewidth=.45)
    return ax
ax=two(.078,'(a)   One prescribed inverter')
ax.set(xlim=(0,1),ylim=(0,1.5),yticks=np.arange(6)*.3,
       xlabel=r'Visibility $v$',ylabel='Tolerable sign flips (%)')
ax.set_xticks(np.arange(5)/4,labels=['0','0.25','0.5','0.75','1'])
vv=np.r_[0,b['visibility'],1]
for d,col,ls in [(3,blue,'-'),(4,orange,'--'),(8,teal,'-.')]:
    yy=100*np.r_[crossings(d,.25)[0],b['d%d_fixed'%d],0]
    ax.plot(vv,yy,c=col,ls=ls)
    ax.plot(0,yy[0],marker='o',ms=3,mec=col,mfc='white',clip_on=False)
    ax.text(.145,yy[np.searchsorted(vv,.145)]-.16,'$d=%s$'%d,color=col,fontsize=7.6)
ax.plot(.75,100*crossings(3,1.75)[0],marker='o',ms=3.4,mec=blue,mfc='white')
ax.annotate('0.658%',(.75,100*crossings(3,1.75)[0]),(.75,1.01),color=blue,fontsize=7.1,
             arrowprops=dict(arrowstyle='-',lw=.65,color=blue))
ax=two(.578,'(b)   Best inverter for all visibilities')
dims=np.arange(3,65)
erase=np.array([1-critical(int(d))[0] for d in dims])
assert abs(erase[0]-.058213850418)<1e-10
np.savetxt(here/'uniform.csv',np.column_stack([dims,erase]),delimiter=',',
           fmt=('%d','%.12g'),header='dimension,tolerable_flagged_erasure',comments='')
ax.set_xscale('log',base=2)
ax.minorticks_off()
ax.set(xlim=(2.65,70),ylim=(5.57,7.36),yticks=[5.75,6,6.25,6.5,6.75,7,7.25],xlabel=r'Dimension $d$',ylabel='Tolerable erasures (%)')
ax.set_xticks([3,4,8,16,32,64],labels=['3','4','8','16','32','64'])
ax.axhline(100/14,ls='--',c=slate,lw=.85)
ax.plot(dims,100*erase,linestyle='none',marker='o',c=teal,ms=2.7)
ax.annotate('5.82%',(3,100*erase[0]),(4.4,5.84),color=teal,fontsize=7.4,arrowprops=dict(arrowstyle='-',lw=.6,color=teal))
ax.text(14,6.79,r'Limit  $1/14$',fontsize=7.4,color=slate)
for ext in ['png','pdf']:
    fig.savefig(out/('fixed.'+ext),dpi=210,facecolor='white')
plt.close(fig)
print("Thresholds computed through d=64.")
