'''Null space of the pressure Schur complement of the constrained Stokes system.

usage: python docs/schur_null.py <repo> <out.png> [N] [rtype] [rname] [nmodes]
  defaults: N=8, square finecenter, 8 modes

S = B A^+ B^T on the true dofs (A: constrained vector Laplacian, B: constrained
divergence, both from StokesFlow.sys). A is singular (periodic velocity
constants), but B kills constant velocities, so B^T p is in range(A) and
null(S) = null(B^T). Prints the smallest eigenvalues of S and the singular
values of B^T, and plots the pressure modes of the smallest eigenvalues.
Also measures the jump of a random u in the velocity space across the fine
edge of the strip (x = .34375 on square finecenter, N=8).
'''
import sys,io,os,contextlib,time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.path import Path
repo,out = sys.argv[1],sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
rtype = sys.argv[4] if len(sys.argv) > 4 else 'square'
rname = sys.argv[5] if len(sys.argv) > 5 else 'finecenter'
if rname == 'none': rname = None
nmodes = int(sys.argv[6]) if len(sys.argv) > 6 else 8
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
from general_solve import warp2d
from scipy import linalg as scla
H = 1/N
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[None,None,None],ords=[2,1,1],zigzag=True)
print('built in {:.0f}s'.format(time.time()-t0))

nu,nv,npr = s.C_sizes
nvel = nu+nv
sysd = s.sys.toarray()
A = sysd[:nvel,:nvel]
B = sysd[nvel:,:nvel]
print('sizes: u {}, v {}, p {} true dofs'.format(nu,nv,npr))
print('|B - (B^T block)^T| = {:.1e}'.format(np.abs(B-sysd[:nvel,nvel:].T).max()))
ea = np.linalg.eigvalsh((A+A.T)/2)
print('A: smallest |eig| {}'.format(np.sort(np.abs(ea))[:4]))
Ap = np.linalg.pinv(A,rcond=1e-10,hermitian=True)
S = B@Ap@B.T
S = (S+S.T)/2
# pressure mass matrix on the true dofs: M = C^T M_full C
from scipy import sparse
pvar_ = s.pressure
Cp = pvar_.constraints
rows,cols,vals = [],[],[]
for L,p in enumerate(pvar_.mesh.patches):
	for e in p.elements.values():
		m = pvar_.integrator.element_matrix(e,'m')
		ids = [Cp._global_dof_id(d.ID,L) for d in e.dof_list]
		for i,gi in enumerate(ids):
			for j,gj in enumerate(ids):
				rows.append(gi); cols.append(gj); vals.append(m[i,j])
Mf = sparse.coo_matrix((vals,(rows,cols)),shape=(Cp.size,Cp.size)).tocsc()
M = (Cp.spC.T@Mf@Cp.spC).toarray()
M = (M+M.T)/2
print('M_p: area check 1^T M 1 = {:.12f} (should be 1)'.format(np.ones(npr)@M@np.ones(npr)))
# generalized problem S p = lam M p: lam_min (nonzero) = discrete inf-sup constant^2
w,V = scla.eigh(S,M)
order = np.argsort(np.abs(w))
w,V = w[order],V[:,order]
sv = np.linalg.svd(B,compute_uv=False)
print('S p = lam M p: largest lam {:.4f}'.format(np.abs(w).max()))
print('smallest lam (beta^2 = first nonzero):')
for k in range(min(12,len(w))):
	print('  {:2d}  {:.3e}'.format(k,w[k]))
nnull = int(np.sum(np.abs(w) < 1e-8))
print('null space (lam < 1e-8): dim {};  inf-sup beta = sqrt(lam_{}) = {:.4f}'.format(nnull,nnull,np.sqrt(abs(w[nnull]))))
# ---------------------------------------------------------------- plotting
def sample(var,nref=5):
	C = var.constraints
	subs = warp2d.Subs(var.geom,var.ords)
	pieces = []
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for P in warp2d._polys(e,subs):
				P = np.asarray(P,float)
				sh = np.floor(P.mean(axis=0))
				pts,tris = [],[]
				for k in range(1,len(P)-1):
					A_,B_,C_ = P[0],P[k],P[k+1]
					idx = {}
					for i in range(nref+1):
						for j in range(nref+1-i):
							idx[(i,j)] = len(pts)
							pts.append(A_+(B_-A_)*i/nref+(C_-A_)*j/nref)
					for i in range(nref):
						for j in range(nref-i):
							tris.append((idx[(i,j)],idx[(i+1,j)],idx[(i,j+1)]))
							if j < nref-i-1:
								tris.append((idx[(i+1,j)],idx[(i+1,j+1)],idx[(i,j+1)]))
				pts = np.array(pts)
				ctr = P.mean(axis=0)
				phi = np.array([var.integrator.element_phi_at(e,q+1e-9*(ctr-q)) for q in pts])
				pieces.append(dict(L=L,P=P-sh,raw=P,pts=pts-sh,tris=np.array(tris),ids=ids,phi=phi,e=e))
	return pieces

def full_vec(var,x_true):
	return var.constraints.spC@x_true

pvar = s.pressure
t0 = time.time()
pp = sample(pvar)
print('pressure sampled in {:.0f}s'.format(time.time()-t0))
nshow = min(nmodes,len(w))
ncol = 4
nrow = int(np.ceil(nshow/ncol))
fig,axs = plt.subplots(nrow,ncol,figsize=(4.6*ncol,4.3*nrow),squeeze=False)
for k in range(nrow*ncol):
	ax = axs[k//ncol,k % ncol]
	if k >= nshow:
		ax.axis('off'); continue
	c = full_vec(pvar,V[:,k])
	vals = [pc['phi']@c[pc['ids']] for pc in pp]
	m = max(np.abs(v).max() for v in vals)
	for pc,v in zip(pp,vals):
		tc = ax.tripcolor(Triangulation(pc['pts'][:,0],pc['pts'][:,1],pc['tris']),v,shading='gouraud',cmap='RdBu_r',vmin=-m,vmax=m)
	for pc in pp:
		ax.add_patch(plt.Polygon(pc['P'],fill=False,ec='0.3' if pc['L']==0 else '0.6',lw=.3))
	if rtype == 'uniform':
		pass
	elif rtype == 'square':
		ax.plot([.25,.75,.75,.25,.25],[.25,.25,.75,.75,.25],c='k',ls='--',lw=.8)
	else:
		for xl in (.25,.75): ax.axvline(xl,c='k',ls='--',lw=.8)
	fig.colorbar(tc,ax=ax,fraction=.046,pad=.03).ax.tick_params(labelsize=7)
	ax.set_title('mode {}: $\\lambda$ = {:.2e}'.format(k,w[k]),fontsize=9)
	ax.set_aspect('equal'); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle('Pressure modes of S p = $\\lambda$ M$_p$ p, S = B A$^+$ B$^T$ (smallest $\\lambda$ first; $\\beta^2$ = first nonzero $\\lambda$), set B, {} {}, N={}\n'
			 'dim null = {} ($\\lambda$ < 1e-8); dashed: technical interface; darker lines: coarse pieces'.format(rtype,rname,N,nnull),fontsize=11)
plt.tight_layout(rect=(0,0,1,.93)); plt.savefig(out,dpi=110)
print('saved',out)

# ---------------------------------------------------- continuity of u at Gamma'
if False: # moved to continuity_square.py
	uvar = s.velocity.u
	up = sample(uvar,nref=1)
	def value_at(c,xy,level):
		for pc in up:
			if pc['L'] != level:
				continue
			Pr = pc['raw']
			for sx in (0,1,-1):
				for sy in (0,1,-1):
					q = np.array(xy)+[sx,sy]
					if Path(Pr).contains_point(q,radius=1e-12) or Path(Pr).contains_point(q,radius=-1e-12):
						return float(uvar.integrator.element_phi_at(pc['e'],q)@c[pc['ids']])
		return np.nan
	rng = np.random.default_rng(1)
	c = full_vec(uvar,rng.standard_normal(nu))
	xg = .25+3*H/4  # fine edge of the cell strip (h < d < 3h/2 past the technical line)
	ys = np.linspace(.36,.64,15)
	jumps = [value_at(c,(xg-1e-9,y),0)-value_at(c,(xg+1e-9,y),1) for y in ys]
	scale = np.abs(c).max()
	print("u jump across x = {:.5f} (random true coefficients, max |c| = {:.2f}):".format(xg,scale))
	print('  max |jump| = {:.2e}'.format(np.nanmax(np.abs(jumps))))
	print('  ' + ' '.join('{:+.1e}'.format(j) for j in jumps))
