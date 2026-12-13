'''Knots relative to dofs, and how the coarse knots must sit relative to the
fine knots at the refinement interface (set B, cell-grid geometry).

usage: python docs/knot_diagram.py <repo> <out.png> [--panels]
  --panels: also write panels (a)-(d) without titles, as <out>_a.png ... _d.png
  (for interface_warp.tex, where the captions carry the explanation)
'''
import sys,io,os,contextlib
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
repo,out = sys.argv[1],sys.argv[2]
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve import warp2d
N = 8; H = 1/N; h = H/2
CP,CU,CV,CF = '#c0392b','#2471a3','#1e8449','#e67e22'

def build(rtype,rname):
	with contextlib.redirect_stdout(io.StringIO()):
		v = SingleComponentVariable(N,2,'cell',rtype,rname,None,[1,1],zigzag=True)
	return v.mesh.patches[0].shift2d
sq = build('square','finecenter')
st = build('stripe','vertfinecenter')

def hat(t): return np.clip(1-np.abs(t),0,None)
def quad(t): # centred quadratic B-spline, knots at -1.5,-.5,.5,1.5
	t = np.abs(t)
	return np.where(t < .5,.75-t**2,np.where(t < 1.5,.5*(1.5-t)**2,0.))

fig = plt.figure(figsize=(17,13))
gs = fig.add_gridspec(3,2,height_ratios=[1,1.15,2.1],width_ratios=[1,1.05])

# ------------------------------------------------ (a) uniform: knots vs dofs
ax = fig.add_subplot(gs[0,0])
xs = np.linspace(-.2,4.2,800)
for i in range(5): ax.axvline(i,c='0.8',lw=.8)
ax.plot(xs,hat(xs-1.5),c=CP,lw=2,label='p, degree 1 (dof at cell centre 1.5)')
ax.plot(xs,quad(xs-3),c=CU,lw=2,label='u, degree 2 in x, centred (dof on face 3)')
for k in (.5,1.5,2.5):
	ax.plot([k,k],[-.08,0],c=CP,lw=2)
for k in (1.5,2.5,3.5,4.5):
	if k <= 4.2: ax.plot([k,k],[-.18,-.1],c=CU,lw=2)
ax.plot(1.5,1,'o',c=CP,ms=8); ax.plot(3,.75,'>',c=CU,ms=9)
for c in np.arange(.5,4,1): ax.plot(c,-.3,'o',c=CP,ms=6)
for f in range(5): ax.plot(f,-.3,'>',c=CU,ms=6)
ax.text(4.25,-.02,'p knots',color=CP,fontsize=8,va='center')
ax.text(4.25,-.16,'u knots',color=CU,fontsize=8,va='center')
ax.text(4.25,-.31,'dofs',fontsize=8,va='center')
ax.set_xlim(-.2,4.9); ax.set_ylim(-.42,1.75); ax.set_yticks([])
ax.set_xticks(range(5)); ax.set_xticklabels(['face']*5,fontsize=7)
ax.legend(fontsize=8,loc='upper left')
ax.set_title('(a) uniform grid, one direction (units of H): every knot is a cell centre.\n'
			 'p dofs ARE knots; u dofs sit midway between knots (centred even degree),\n'
			 'so du/dx (degree 1, same knots) lies in the pressure space',fontsize=9)

# ------------------------------------- (b) coarse knots must hit fine knots
ax = fig.add_subplot(gs[0,1])
fk = (np.arange(16)+.5)*h
ck = (np.arange(8)+.5)*H
for x in fk: ax.plot([x,x],[0,.35],c=CF,lw=1.5)
for x in ck: ax.plot([x,x],[.5,.85],c=CP,lw=1.5)
for x in ck+H/4: ax.plot([x,x],[1.0,1.35],c=CP,lw=1.5)
ax.text(1.01,.17,'fine knots  (i+\u00bd)h',fontsize=8,va='center',color=CF)
ax.text(1.01,.67,'coarse knots (j+\u00bd)H:\nhalf way between fine knots',fontsize=8,va='center',color=CP)
ax.text(1.01,1.17,'coarse knots + H/4:\nevery one is a fine knot',fontsize=8,va='center',color=CP)
ax.annotate('',xy=(ck[2]+H/4,.92),xytext=(ck[2],.92),arrowprops=dict(arrowstyle='->',lw=1.2))
ax.text(ck[2]+H/8,.95,'H/4',ha='center',fontsize=8)
ax.set_xlim(0,1); ax.set_ylim(-.05,1.45); ax.set_yticks([])
ax.set_title('(b) why the coarse map shifts by H/4: on the cell grid the coarse knots\n'
			 'fall midway between fine knots, so the coarse trace on an interface would\n'
			 'not be a fine spline. Shifted by H/4 they nest (every 2nd fine knot)',fontsize=9)

# ---------------------------------------- (c) the map a(u) along one axis
ax = fig.add_subplot(gs[1,:])
uu = np.linspace(0,1/H,2000)
for name,sh,c,dy in (('stripe (per-edge signs)',st,'C2',0.),('square (one uniform shift)',sq,'C4',0.)):
	f = sh.f[0]
	a = np.array([f(u)[0] for u in uu])
	X = H*(uu+.25*a)
	ax.plot(X,a,c=c,lw=2,label='a(u) on a '+name)
ax.axhline(0,c='0.6',lw=.6)
ax.axvspan(.34375,.65625,color='0.92',zorder=0)
ax.text(.5,1.3,'fine squares\n(no coarse elements: a unused)',ha='center',fontsize=8,color='0.4')
for x,l in ((.25,'technical\ninterface'),(.75,'technical\ninterface')):
	ax.axvline(x,c='k',ls='--',lw=1); ax.text(x,-1.55,l,ha='center',fontsize=7)
for x,l in ((.34375,"\u0393' (fine squares start)"),(.65625,"\u0393'")):
	ax.axvline(x,c='k',lw=1.4); ax.text(x,1.62,l,ha='center',fontsize=8)
ax.axvspan(.25,.34375,color='#f6e3c9',zorder=0); ax.axvspan(.65625,.75,color='#f6e3c9',zorder=0)
ax.text(.297,-1.3,'zigzag\nstrip',ha='center',fontsize=7)
# knots
for y0,sh,c in ((-.85,st,'C2'),(-1.15,sq,'C4')):
	f = sh.f[0]
	for m in range(-1,N+1):
		u = sh.k0[0]+m
		X = H*(u+.25*f(u)[0])
		on = min(abs(((X-h/2)/h+.5) % 1-.5),1) < 1e-6
		ax.plot([X,X],[y0-.1,y0+.1],c=c,lw=2.2 if on else 1.2,ls='-' if on else ':')
for x in fk: ax.plot([x,x],[-.55,-.4],c=CF,lw=1.2)
ax.text(1.005,-.48,'fine knots',fontsize=8,color=CF,va='center')
ax.text(1.005,-.85,'coarse knots, stripe',fontsize=8,color='C2',va='center')
ax.text(1.005,-1.15,'coarse knots, square',fontsize=8,color='C4',va='center')
ax.set_xlim(0,1); ax.set_ylim(-1.7,1.8)
ax.set_ylabel('shift a(u), units of H/4',fontsize=9)
ax.legend(fontsize=8,loc='upper left')
ax.set_title('(c) the coarse map along x, X = H(u + a(u)/4), N=8: a = \u00b11 makes the coarse knots fine knots (solid ticks; dotted = not a fine knot). '
			 'Each \u0393\' must be a knot of the\ncoarse map. On a stripe each edge gets its own sign (+ left, \u2212 right) so both are; '
			 'on a square the shift must be one constant along each edge of the closed frame, so both edges get +1:\n'
			 'the right \u0393\' is then a quarter cell off a coarse knot (allowed for continuity; weaker pressure control). Far away a ramps to 0 (RAMP = 0.15).',fontsize=9)

# ---------------------------------------------- (d) 2D near the square corner
ax = fig.add_subplot(gs[2,0])
win = (0.0,.55,0.0,.55)
def Xmap(sh,ax_,u): return H*(u+.25*sh.f[ax_](u)[0])
G = .34375
inside = lambda x,y: G-1e-12 <= x <= 1-G+1e-12 and G-1e-12 <= y <= 1-G+1e-12
# coarse knot lines (mapped), drawn outside the fine squares
for m in range(-1,N+1):
	X = Xmap(sq,0,sq.k0[0]+m)
	ys = np.linspace(win[2],win[3],400)
	seg = np.where([not inside(X,y) for y in ys],ys,np.nan)
	ax.plot(np.full_like(ys,X),seg,c=CP,lw=1.3)
	Y = Xmap(sq,1,sq.k0[1]+m)
	xs_ = np.linspace(win[0],win[1],400)
	seg = np.where([not inside(x,Y) for x in xs_],xs_,np.nan)
	ax.plot(seg,np.full_like(xs_,Y),c=CP,lw=1.3)
# fine knot lines inside
for x in fk:
	if G-1e-9 <= x <= 1-G+1e-9:
		ax.plot([x,x],[G,win[3]],c=CF,lw=.9)
		ax.plot([G,win[1]],[x,x],c=CF,lw=.9)
ax.plot([G,G,win[1]],[win[3],G,G],c='k',lw=2)
ax.plot([.25,.25,win[1]],[win[3],.25,.25],c='k',ls='--',lw=1)
# coarse dofs (nominal) and fine dofs
for i in range(N):
	for j in range(N):
		x,y = (i+.5)*H,(j+.5)*H
		if win[0] <= x <= win[1] and win[2] <= y <= win[3] and not inside(x,y):
			ax.plot(x,y,'o',c=CP,ms=5,mfc='w')
			ax.plot(Xmap(sq,0,sq.k0[0]+i),Xmap(sq,1,sq.k0[1]+j),'o',c=CP,ms=4)
for i in range(16):
	for j in range(16):
		x,y = (i+.5)*h,(j+.5)*h
		if inside(x,y) and x <= win[1] and y <= win[3]:
			ax.plot(x,y,'o',c=CF,ms=3)
ax.set_xlim(win[0],win[1]); ax.set_ylim(win[2],win[3]); ax.set_aspect('equal')
ax.set_title("(d) square, corner of the fine region (cell data, N=8). Red: coarse knot lines\n"
			 "after the map (they ramp from the plain grid, bottom left, to +H/4 at the frame);\n"
			 "orange: fine knot lines. Along \u0393' (thick) each coarse knot line continues as a fine one.\n"
			 "Open red: coarse p dof (nominal); filled red: its knot centre after the map",fontsize=9)

# ---------------------------------------------- (e) the failure mode
ax = fig.add_subplot(gs[2,1])
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis('off')
txt = ("Rules for continuity (cell-grid data: p [1,1], u [2,1], v [1,2] with CENTERED)\n\n"
	   "1. Knots, not dofs, must nest. With centring all knots lie on the cell-centre grid;\n"
	   "    p dofs are knots, u and v dofs are midpoints between knots.\n\n"
	   "2. Along each fine edge \u0393', the coarse knots in the TANGENTIAL direction must be\n"
	   "    fine knots, and the map must be affine there (a pure translation): then the\n"
	   "    coarse trace is a fine spline and the ghost fit is exact.\n"
	   "    Coarse cell-centre knots are midway between fine ones, so this needs a\n"
	   "    tangential shift of \u00b1H/4 along the whole edge.\n\n"
	   "3. In the NORMAL direction, \u0393' itself should be a coarse knot, so the coarse\n"
	   "    functions stop exactly there (pressure control). This is optional for\n"
	   "    continuity.\n\n"
	   "4. On a square the frame is closed: the x-shift is tangential along the\n"
	   "    horizontal edges, so it must be ONE constant from the left \u0393' to the right\n"
	   "    one. Since the two edges are +H/4 and \u2212H/4 off a coarse knot, rule 3 can\n"
	   "    hold on only one of them. Per-edge signs broke rule 2 instead (the shift\n"
	   "    changed sign along the perpendicular edges): jumps of 0.1-0.2 at N=8.\n"
	   "    EDGE_SIGNS = 'auto' keeps rule 2 everywhere on squares.\n\n"
	   "5. On a stripe there is no interface normal to the tangential axis, so the\n"
	   "    tangential shift is a global translation and both \u0393' can be knots.\n\n"
	   "6. The map must be affine on a band just outside \u0393' too: the ghost fit\n"
	   "    matches normal derivatives up to p_n, which see any curvature of the map.\n"
	   "    FRAME_MARGIN = 1 coarse cell; with it, jumps < 4e-8 on stripe and square.")
ax.text(0,1,txt,va='top',fontsize=9.5,family='monospace')

fig.suptitle('Knot placement relative to dofs, and coarse/fine knot nesting at the refinement interface (set B, cell-grid geometry, N = 8)',fontsize=12)
plt.tight_layout(rect=(0,0,1,.97)); plt.savefig(out,dpi=120)
print('saved',out)
if '--panels' in sys.argv:
	stem = out[:-4] if out.endswith('.png') else out
	fig.suptitle('')
	r = fig.canvas.get_renderer()
	import matplotlib.text as mtext
	scale = dict(a=1.3,b=1.4,c=1.45,d=1.25)
	for axp in fig.axes:
		axp.set_title('')
	fig.axes[4].texts[0].set_visible(False)   # the rules panel
	for axp,tag in zip(fig.axes[:4],'abcd'):
		# panels are shown at a fraction of the 17in figure width: enlarge text
		for t in axp.findobj(mtext.Text):
			t.set_fontsize(t.get_fontsize()*scale[tag])
		if tag == 'c':
			axp.legend(fontsize=8*scale[tag],loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,frameon=False)
		r = fig.canvas.get_renderer()
		bb = axp.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted()).padded(.08)
		fig.savefig(stem+'_'+tag+'.png',dpi=150,bbox_inches=bb)
		print('saved',stem+'_'+tag+'.png')
