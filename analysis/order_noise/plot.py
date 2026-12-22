"""Compute boundaries from the closed readout expression and ordered dual root."""
import csv
from pathlib import Path
import math
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from ordered import crossings

def polynomial(v):
    return 9*v**4-32*v**3-74*v**2-8*v+49

def readout(v):
    if polynomial(v)>=0:
        return .5
    D,F=2+4*v,4*v-2
    r=min(1.,math.sqrt(3)*D/10)
    A,C=D/r-r*F,D*r-F/r
    H=A*C/(A/r+r*C)
    u=3*(1-v*v)*H/((4+2*v)**2*H-16*(1-v*v)*D)
    return 2*u/(1+math.sqrt(max(0,1-4*u)))

def main():
    folder=Path(__file__).resolve().parent
    out=folder.parents[1]/'figures'
    out.mkdir(exist_ok=True)
    cut=brentq(polynomial,.68,.70)
    dims=[3,4,8]
    v=np.unique(np.r_[np.linspace(0,1,401),cut,cut+np.geomspace(1e-10,.002,65)])
    v=v[(v>0)&(v<1)]
    arr=np.array([[x,readout(x)]+[val for d in dims for val in crossings(d,(1+x)/(4*(1-x)))] for x in v])
    with (folder/'boundaries.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['visibility','bit_threshold']+[f'd{d}_{key}' for d in dims for key in ['fixed','retuned']])
        writer.writerows(arr)
    v=np.r_[0,v,1]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    fig.subplots_adjust(left=.075,bottom=.18,right=.98,top=.84,wspace=.31)
    ink='#172c44'
    blue='#204e81'
    teal='#08685e'
    gold='#99511b'
    for title,ax in zip(['a   Optimized circuits','b   Fixed higher-dimensional inverter'],axes):
        ax.set_title(title,loc='left',size=12,fontweight='bold',pad=11,color=ink)
        ax.set_xlim(0,1);ax.set_xticks(np.arange(5)/4,labels=['0','0.25','0.5','0.75','1'])
        ax.set_xlabel('Gate visibility  $v$',color=ink,fontsize=10)
        ax.set_ylabel('Order-sign error  (%)',color=ink,fontsize=10,labelpad=6)
        ax.spines[['top','right']].set_visible(False)
        for key in ['left','bottom']:ax.spines[key].set_color('#678296')
        ax.tick_params(labelsize=9,colors=ink,length=3)
    ax=axes[0]
    ax.set_ylim(0,50);ax.set_yticks(range(0,51,10))
    b=np.r_[50,100*arr[:,1],0]
    ax.fill_between(v,0,b,color='#d3efe9')
    ax.fill_between(v,b,50,color='#fce7d2')
    ax.plot(v,b,color=teal,lw=2)
    ax.plot([cut,cut],[0,50],ls=':',lw=1,c=teal)
    ax.text(.31,26,'Inversion and bit readout',ha='center',color=teal,fontsize=10,weight='bold')
    ax.text(.31,21,'both improve',ha='center',color=teal,fontsize=10)
    ax.text(.858,40,'Inversion\nalone improves',ha='center',va='center',color=gold,fontsize=9.4,weight='bold')
    ax.text(cut-.026,46,'$v_0$',ha='right',va='center',color=teal,fontsize=11)
    y0=100*readout(.75)
    ax.scatter([.75],[y0],s=24,c='white',edgecolors=teal,zorder=4)
    ax.annotate('13.35%',(.75,y0),(.805,18.3),fontsize=9,color=teal,arrowprops={'arrowstyle':'-','color':teal,'lw':.8})
    ax=axes[1]
    ax.set_ylim(0,1.5);ax.set_yticks(np.arange(6)*.3)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.grid(axis='y',color='#dfe6ed',lw=.6)
    for i,(d,col,lstyle) in enumerate(zip(dims,[blue,'#a64234','#655094'],['-','--','-.'])):
        y0=100*crossings(d,.25)[0]
        y=np.r_[y0,100*arr[:,2+2*i],0]
        ax.plot(v,y,lw=2,color=col,ls=lstyle)
        ax.text(.14,y[np.searchsorted(v,.14)]-.13,f'$d={d}$',ha='center',color=col,fontsize=10)
        ax.scatter([0],[y0],c='white',s=22,edgecolors=col,zorder=4,clip_on=False)
    ax.text(.61,1.30,'Fixed circuit wins\nbelow its curve',color=ink,va='center',ha='center',fontsize=9.5)
    y0=100*crossings(3,1.75)[0]
    ax.scatter([.75],[y0],s=23,c='white',edgecolors=blue,zorder=4)
    ax.annotate('0.658%',(.75,y0),(.787,.858),fontsize=9,color=blue,arrowprops={'arrowstyle':'-','color':blue,'lw':.8})
    for ext in ['pdf','png']:
        fig.savefig(out/('phase_diagram.'+ext),dpi=210,facecolor='white')
    plt.close(fig)
    print("Interior visibilities",len(arr),"v0",cut)
    print("v=3/4",arr[arr[:,0]==.75])
if __name__=="__main__":
    main()
