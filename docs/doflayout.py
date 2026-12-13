import sys,io,contextlib,os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
sys.path.insert(0,sys.argv[1]); os.chdir(os.path.join(sys.argv[1],'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
from general_solve.variable import dof_offset
out=sys.argv[2]; N=8
with contextlib.redirect_stdout(io.StringIO()):
    s=StokesFlow(N,2,'stripe','vertfinecenter',vars=[None,None,None],ords=[2,1,1],zigzag=True)
H=1/N
style={'p':dict(c='#c0392b',m='o',lab='p  (cell, ords [1,1])'),
       'u':dict(c='#2471a3',m='>',lab='u  (x-face, ords [2,1])'),
       'v':dict(c='#1e8449',m='^',lab='v  (y-face, ords [1,2])')}
def collect(var):
    off=dof_offset(var.dofloc,var.ords,H)
    C=var.constraints; Id=np.asarray(C.Id).ravel(); unused=set(getattr(C,'unused',[]))
    shift=C.dof_id_shift; pts={}
    for L,p in enumerate(var.mesh.patches):
        ho=off/(2**L) if L else off   # offset is half the level spacing
        for k,d in p.dofs.items():
            g=d.ID+shift*L
            x=round((d.x+ho[0])%1,6); y=round((d.y+ho[1])%1,6)
            st='unused' if g in unused else ('true' if Id[g]==0 else 'ghost')
            rank={'true':0,'ghost':1,'unused':2}[st]
            if (x,y,L) not in pts or rank<pts[(x,y,L)][1]: pts[(x,y,L)]=(st,rank)
    return pts
vars_={'p':s.pressure,'u':s.velocity.u,'v':s.velocity.v}
P={k:collect(v) for k,v in vars_.items()}
def elements(ax,var,lw=.6):
    for L,p in enumerate(var.mesh.patches):
        for e in p.elements.values():
            c=getattr(e,'corners',None)
            if not c: continue
            ax.add_patch(Polygon(np.array(c)%1 if max(np.max(np.abs(np.array(c))),0)<=1 else np.array(c),
                         closed=True,fill=False,ec='0.6' if L==0 else '0.35',lw=lw))
def dots(ax,which=('p','u','v'),ms=26,win=None):
    for name in which:
        st=style[name]
        for (x,y,L),(state,_) in P[name].items():
            if win and not (win[0]-1e-9<=x<=win[1]+1e-9 and win[2]-1e-9<=y<=win[3]+1e-9): continue
            sz=ms*(1 if L==0 else .55)
            if state=='true': ax.scatter(x,y,s=sz,c=st['c'],marker=st['m'],zorder=3,lw=0)
            elif state=='ghost': ax.scatter(x,y,s=sz,facecolors='white',edgecolors=st['c'],marker=st['m'],zorder=3,lw=1)
            else: ax.scatter(x,y,s=sz*.8,c=st['c'],marker='x',zorder=3,lw=1)
fig,axs=plt.subplots(1,3,figsize=(19,6.6))
# (a) uniform schematic
ax=axs[0]; h=1.
for i in range(4): ax.plot([i,i],[0,3],c='0.6',lw=.8); ax.plot([0,3],[i,i],c='0.6',lw=.8)
for i in range(3):
    for j in range(3):
        ax.scatter(i+.5,j+.5,s=110,c=style['p']['c'],marker='o',zorder=3)
for i in range(4):
    for j in range(3):
        ax.scatter(i,j+.5,s=110,c=style['u']['c'],marker='>',zorder=3)
        ax.scatter(j+.5,i,s=110,c=style['v']['c'],marker='^',zorder=3)
ax.annotate('',xy=(1,1.5),xytext=(.5,1.5),arrowprops=dict(arrowstyle='<->',color='k'))
ax.text(.75,1.58,'H/2',ha='center',fontsize=9)
ax.set_title('(a) uniform cell: p at centres, u on x-faces, v on y-faces\n(u, v quadratics centred on their dofs; knots on cell centres)',fontsize=10)
ax.set_aspect('equal'); ax.set_xlim(-.3,3.3); ax.set_ylim(-.3,3.3); ax.set_xticks([]); ax.set_yticks([])
# (b) full mesh
ax=axs[1]; elements(ax,s.pressure,lw=.5); dots(ax,ms=18)
for xl in (.25,.75): ax.axvline(xl,c='k',lw=1.2,ls='--')
ax.set_title('(b) stripe vertfinecenter, N=8: all dofs, both levels\n(grey lines = pressure zigzag strip elements; dashed = technical interface)',fontsize=10)
ax.set_aspect('equal'); ax.set_xlim(0,1); ax.set_ylim(0,1)
# (c) zoom
win=(.125,.4375,.25,.5625)
ax=axs[2]; elements(ax,s.pressure,lw=.8); dots(ax,ms=70,win=win)
ax.axvline(.25,c='k',lw=1.2,ls='--')
ax.set_xlim(win[0]-.01,win[1]+.01); ax.set_ylim(win[2]-.01,win[3]+.01); ax.set_aspect('equal')
ax.set_title('(c) zoom at the left interface (x = .25)\nfine u|p alternate every h/2 inside the fine patch',fontsize=10)
from matplotlib.lines import Line2D
hs=[Line2D([],[],ls='',marker=style[k]['m'],color=style[k]['c'],label=style[k]['lab'],ms=8) for k in 'puv']
hs+=[Line2D([],[],ls='',marker='o',mfc='w',mec='k',label='ghost (constrained)',ms=8),
     Line2D([],[],ls='',marker='x',color='k',label='unused (pinned to 0)',ms=8),
     Line2D([],[],ls='',marker='o',color='k',label='large = coarse, small = fine',ms=5)]
fig.legend(handles=hs,loc='lower center',ncol=6,fontsize=9,frameon=False)
fig.text(.5,.005,'Dofs are drawn at their nominal positions; the coarse map warp (H/4 knot shift) is not drawn.',ha='center',fontsize=8,color='0.3')
plt.tight_layout(rect=(0,.06,1,.95)); plt.savefig(out,dpi=140)
for k in 'puv':
    c={}
    for (x,y,L),(st,_) in P[k].items(): c[(L,st)]=c.get((L,st),0)+1
    print(k,sorted(c.items()))
