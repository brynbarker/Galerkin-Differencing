'''Global basis functions near and away from the refinement interface.

usage: python docs/basis_functions.py <repo> <out.png> [N]

Builds two single variables of set B on square refinement, finecenter (fine
patch [.25,.75]^2), cell [1,1] and xside [2,1] (no Stokes solve: the shape
functions are the same), and plots, for each, the global basis function of a few true
dofs: column j of the constraint matrix C gives its coefficient on every dof
(its own, plus every ghost constrained to it), summed over all elements of both
levels through Integrator.element_phi_at (warped elements included).
'''
import sys,io,os,contextlib,time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.path import Path
from matplotlib.colors import TwoSlopeNorm
repo,out = sys.argv[1],sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve.variable import dof_offset
from general_solve import warp2d
H = 1/N
t0 = time.time()
def build(dofloc,ords):
	with contextlib.redirect_stdout(io.StringIO()):
		return SingleComponentVariable(N,2,dofloc,'square','finecenter',None,ords,zigzag=True)
pvar = build('cell',[1,1])
uvar = build('xside',[2,1])
print('built in {:.0f}s'.format(time.time()-t0))

def wrap_poly(P):
	c = P.mean(axis=0)
	return P-np.floor(c)  # periodic image with centroid in [0,1)^2

def sample(var,nref=7):
	'''per subsection: physical points, triangles, and (global ids, phi) per point'''
	C = var.constraints
	subs = warp2d.Subs(var.geom,var.ords)
	pieces = []
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for P in warp2d._polys(e,subs):
				P = np.asarray(P,float)
				sh = P.mean(axis=0)-wrap_poly(P).mean(axis=0)
				# fan-triangulate, refine each triangle with a barycentric grid
				pts,tris = [],[]
				for k in range(1,len(P)-1):
					A,B,Cc = P[0],P[k],P[k+1]
					base = len(pts)
					idx = {}
					for i in range(nref+1):
						for j in range(nref+1-i):
							idx[(i,j)] = len(pts)
							pts.append(A+(B-A)*i/nref+(Cc-A)*j/nref)
					for i in range(nref):
						for j in range(nref-i):
							tris.append((idx[(i,j)],idx[(i+1,j)],idx[(i,j+1)]))
							if j < nref-i-1:
								tris.append((idx[(i+1,j)],idx[(i+1,j+1)],idx[(i,j+1)]))
				pts = np.array(pts)
				ctr = P.mean(axis=0)
				phis = [var.integrator.element_phi_at(e,q+1e-9*(ctr-q)) for q in pts]
				pieces.append(dict(L=L,P=P-sh,pts=pts-sh,tris=np.array(tris),ids=ids,phi=np.array(phis),e=e,ctr=ctr,shift=sh))
	return pieces

def basis_values(var,pieces,g):
	'''values of the global basis function of true dof g on every piece'''
	C = var.constraints
	col = C.true_dofs.index(g)
	cvec = np.asarray(C.spC[:,[col]].todense()).ravel()
	return [pc['phi']@cvec[pc['ids']] for pc in pieces],cvec

def true_positions(var):
	'''(global id, level, x, y) of the true dofs, at their true positions'''
	C = var.constraints
	off = dof_offset(var.dofloc,var.ords,H)
	Id = np.asarray(C.Id).ravel()
	out = []
	for L,p in enumerate(var.mesh.patches):
		o = off/2**L
		for d in p.dofs.values():
			g = C._global_dof_id(d.ID,L)
			if Id[g] == 0 and g in C.true_dofs:
				out.append((g,L,(d.x+o[0]) % 1,(d.y+o[1]) % 1))
	return out

def pick(var,L,x,y):
	cand = [t for t in true_positions(var) if t[1] == L]
	w = lambda d: min(abs(d),1-abs(d))
	return min(cand,key=lambda t: w(t[2]-x)**2+w(t[3]-y)**2)

def line_values(pieces,vals,Q):
	"""values at the points Q (piecewise-linear interpolation of the samples)"""
	out = np.full(len(Q),np.nan)
	for pc,v in zip(pieces,vals):
		P = pc['P']
		lo,hi = P.min(0)-1e-12,P.max(0)+1e-12
		inbox = np.where(np.all((Q >= lo) & (Q <= hi),axis=1) & np.isnan(out))[0]
		if not len(inbox):
			continue
		path = Path(P)
		inside = path.contains_points(Q[inbox],radius=1e-12) | path.contains_points(Q[inbox],radius=-1e-12)
		for k in inbox[inside]:
			q = Q[k]
			for tri in pc['tris']:
				T = pc['pts'][tri]
				M = np.array([T[1]-T[0],T[2]-T[0]]).T
				a,b = np.linalg.solve(M,q-T[0])
				if a >= -1e-9 and b >= -1e-9 and a+b <= 1+1e-9:
					out[k] = v[tri]@np.array([1-a-b,a,b])
					break
	return out

def unit_values(var,pieces,g):
	"""the raw shape function of dof g (with its periodic images) on its own level"""
	C = var.constraints
	c = np.zeros(C.size)
	c[g] = 1.
	for h,k in C.d_periodic.items():
		if k == g:
			c[h] = 1.
	return [pc['phi']@c[pc['ids']] for pc in pieces]

def all_positions(var):
	"""(global id, level, x, y, state) for every canonical dof"""
	C = var.constraints
	off = dof_offset(var.dofloc,var.ords,H)
	Id = np.asarray(C.Id).ravel()
	unused = set(getattr(C,'unused',[]))
	out = []
	for L,p in enumerate(var.mesh.patches):
		o = off/2**L
		for d in p.dofs.values():
			g = C._global_dof_id(d.ID,L)
			if g in C.d_periodic or g in unused:
				continue
			st = 'true' if g in C.true_set else 'ghost'
			out.append((g,L,(d.x+o[0]) % 1,(d.y+o[1]) % 1,st))
	return out

def pick_dof(var,L,state,x,y,need_strip=False):
	w = lambda d: min(abs(d),1-abs(d))
	cand = [t for t in all_positions(var) if t[1] == L and t[4] == state]
	if need_strip:
		p = var.mesh.patches[0]
		C = var.constraints
		ok = set()
		for e in p.elements.values():
			if not e.regular:
				for d in e.dof_list:
					g = C._global_dof_id(d.ID,0)
					ok.add(C.d_periodic.get(g,g))
		cand = [t for t in cand if t[0] in ok]
	return min(cand,key=lambda t: w(t[2]-x)**2+w(t[3]-y)**2)

variables = [('cell  [1,1]',pvar),('xside  [2,1]',uvar)]
win = (-.0625,.5625,-.0625,.5625)
nr,nc = 2*len(variables),4
fig,axs = plt.subplots(nr,nc,figsize=(5.0*nc,4.9*nr))
def periodic_copies(pieces):
	out = []
	for sx in (0,-1):
		for sy in (0,-1):
			for pc in pieces:
				P = pc['P']+[sx,sy]
				if P[:,0].max() < win[0] or P[:,0].min() > win[1] or P[:,1].max() < win[2] or P[:,1].min() > win[3]:
					continue
				out.append(dict(pc,P=P,pts=pc['pts']+[sx,sy]))
	return out
def show(ax,shown,vals,title,star=None):
	vmax = max(v.max() for v in vals)
	vmin = min(0.,min(v.min() for v in vals))
	for pc,v in zip(shown,vals):
		tc = ax.tripcolor(Triangulation(pc['pts'][:,0],pc['pts'][:,1],pc['tris']),v,shading='gouraud',cmap='jet',vmin=vmin,vmax=vmax)
	for pc in shown:
		ax.add_patch(plt.Polygon(pc['P'],fill=False,ec='w',lw=.9 if pc['L']==0 else .45))
	ax.plot([.25,.25,1],[1,.25,.25],c='k',ls='--',lw=1)
	if star is not None:
		ax.plot(*star,'w*',ms=12,mec='k',mew=.6)
	fig.colorbar(tc,ax=ax,fraction=.046,pad=.03).ax.tick_params(labelsize=7)
	ax.set_title(title+'\nmin {:+.3f}, max {:.3f}'.format(vmin,vmax),fontsize=9)
	ax.set_aspect('equal'); ax.set_xlim(win[0],win[1]); ax.set_ylim(win[2],win[3]); ax.set_xticks([]); ax.set_yticks([])
def slice_plot(ax,shown,vals,A,B,title,xlabel):
	ss = np.linspace(0,1,700)
	Q = A[None,:]+ss[:,None]*(B-A)[None,:]
	lev = lambda L: [v if pc['L'] == L else np.zeros_like(v) for pc,v in zip(shown,vals)]
	tot = line_values(shown,vals,Q)
	c0 = line_values(shown,lev(0),Q)
	c1 = line_values(shown,lev(1),Q)
	t = Q[:,0] if xlabel == 'x' else Q[:,0]
	ax.plot(t,c0,c='C0',lw=1.2,label='coarse-level part')
	ax.plot(t,c1,c='C1',lw=1.2,label='fine-level part (ghosts)')
	ax.plot(t,tot,c='k',lw=1.6,ls=':',label='total')
	ax.axvline(.25,c='k',ls='--',lw=1)
	ax.axhline(0,c='0.6',lw=.5)
	ax.set_xlim(t[0],t[-1]); ax.tick_params(labelsize=7); ax.legend(fontsize=7)
	ax.set_title(title,fontsize=9); ax.set_xlabel(xlabel,fontsize=8)
for r,(vname,var) in enumerate(variables):
	t0 = time.time()
	C = var.constraints
	C.true_set = set(C.true_dofs)
	pieces = sample(var)
	print(vname,'sampled {} pieces in {:.0f}s'.format(len(pieces),time.time()-t0))
	shown = periodic_copies(pieces)
	gv = pick_dof(var,0,'true',.25,.5,need_strip=True)
	gc = pick_dof(var,0,'true',.25,.25,need_strip=True)
	fv = pick_dof(var,1,'ghost',.28,.5)
	fc = pick_dof(var,1,'ghost',.28,.28)
	spc = C.spC.tocsr()
	for c,(lab,t) in enumerate([('coarse dof in the vertical strip',gv),('coarse dof at the corner',gc),
								('fine ghost by the vertical interface',fv),('fine ghost at the corner',fc)]):
		g,L,x,y,st = t
		vals = unit_values(var,shown,g)
		extra = ''
		if st == 'ghost':
			row = spc[g]
			extra = ', = combination of {} true dofs'.format(row.nnz)
		show(axs[2*r,c],shown,vals,'{}: raw {} ({})\ndof ({:.4f}, {:.4f}), level {}{}'.format(vname,lab,st,x,y,L,extra),star=(x,y))
		print('  raw  {:36s} g={:4d} ({:.4f},{:.4f}) {}'.format(lab,g,x,y,extra))
	for c,(lab,t) in enumerate([('vertical strip',gv),('corner',gc)]):
		g,L,x,y,st = t
		vals,cvec = basis_values(var,shown,g)
		nother = int(np.sum(np.abs(cvec) > 1e-12))-1
		show(axs[2*r+1,c],shown,vals,'{}: global function of the coarse dof\nat the {} ({} ghosts use it)'.format(vname,lab,nother),star=(x,y))
		if c == 0:
			yy = y if y < win[3] else y-1
			# horizontal line through the peak row of the function
			allp = np.vstack([pc['pts'] for pc in shown]); allv = np.concatenate(vals)
			yy = allp[np.argmax(allv)][1]
			A,B = np.array([win[0],yy]),np.array([win[1],yy])
			axs[2*r+1,0].plot([A[0],B[0]],[A[1],B[1]],c='w',ls=':',lw=1)
			slice_plot(axs[2*r+1,2],shown,vals,A,B,'{}: vertical-strip function along y = {:.4f}'.format(vname,yy),'x')
		else:
			allp = np.vstack([pc['pts'] for pc in shown]); allv = np.concatenate(vals)
			mx,my = allp[np.argmax(allv)]
			A,B = np.array([win[0],win[0]+(my-mx)]),np.array([win[1],win[1]+(my-mx)])
			axs[2*r+1,1].plot([A[0],B[0]],[A[1],B[1]],c='w',ls=':',lw=1)
			slice_plot(axs[2*r+1,3],shown,vals,A,B,'{}: corner function along the diagonal through its peak'.format(vname),'x (along the diagonal)')
		print('  glob {:36s} g={:4d} ghosts={}'.format(lab,g,nother))
fig.suptitle('Shape functions with support on the interface, set B, square refinement finecenter, N={}\n'
			 'rows 1, 3: raw shape functions on their own level (ghosts included); rows 2, 4: global basis functions (own + every ghost constrained to it) and slices split by level.\n'
			 'dashed: technical interface; white: integration pieces (coarse thicker); star: nominal dof position'.format(N),fontsize=11)
plt.tight_layout(rect=(0,0,1,.955)); plt.savefig(out,dpi=115)
print('saved',out)
