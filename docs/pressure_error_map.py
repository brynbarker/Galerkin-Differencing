'''Where does the GD Stokes pressure error live, and is it an inf-sup effect?

usage: python docs/pressure_error_map.py <repo> <out.png> [N] [rtype] [rname] [RAMP]
  defaults: N=8, square finecenter, RAMP = warp2d default

Solves the manufactured Stokes problem (finite_difference.stokes._problem
'shifted') with GD, set B, consistent load. Then splits the pressure error
    p_h - p = (p_h - P_h p) + (P_h p - p)
into the discrete error q = p_h - P_h p (P_h the L2 projection onto Q_h) and
the best-approximation error. q is expanded in the M_p-orthonormal eigenvectors
of S p = lam M_p p (S = B A^+ B^T): q = sum a_k v_k, |q|^2 = sum a_k^2.
If |q| is carried by the smallest lam, the error is an inf-sup (stability)
effect; if it is spread over the spectrum, it is consistency.
Also: the velocity error map and the pressure the discrete velocity residual
sees (the "consistency pressure" r = B A^+ (F - A P_h u)).
'''
import sys,io,os,contextlib,time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
repo,out = sys.argv[1],sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
rtype = sys.argv[4] if len(sys.argv) > 4 else 'square'
rname = sys.argv[5] if len(sys.argv) > 5 else 'finecenter'
if rname == 'none': rname = None
sys.path.insert(0,repo)
from finite_difference.stokes import _problem
from finite_difference.gd_stencils import _patch_vectors,constrained_mass,bordered_solve,basis_centres
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
from general_solve import warp2d
if len(sys.argv) > 6: warp2d.RAMP = float(sys.argv[6])
from scipy import linalg as scla

u,v,p,fx,fy = _problem('shifted',1.)
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[u,v,p],ords=[2,1,1],zigzag=True,mu=1.)
print('built in {:.0f}s  (RAMP {}, FRAME_MARGIN {})'.format(time.time()-t0,warp2d.RAMP,getattr(warp2d,'FRAME_MARGIN',None)))
S = s.sys.tocsc()
nu,nv,npr = s.C_sizes
nvel = nu+nv
comps = [s.velocity.u,s.velocity.v,s.pressure]
offs = [0,nu,nvel]
sK = np.sign(S[:nu,:nu].diagonal().mean()); psign = -sK
Cs = [c.constraints.spC for c in comps]

# ---------------------------------------------------------------- GD solve
F = [Cs[0].T@_patch_vectors(comps[0],[fx])[0], Cs[1].T@_patch_vectors(comps[1],[fy])[0]]
cen = [basis_centres(c) for c in comps]
rhs = np.concatenate([sK*F[0],sK*F[1],np.zeros(npr)])
x,_,_ = bordered_solve(S,[(o,c[0]) for o,c in zip(offs,cen)],rhs)
X = [x[o:o+n] for o,n in zip(offs,[nu,nv,npr])]
X[2] = psign*X[2]

# ---------------------------------------------------------------- projections
Ms = [constrained_mass(c).toarray() for c in comps]
Pex = []
for c,f,C,M in zip(comps,[u,v,p],Cs,Ms):
	b = C.T@_patch_vectors(c,[f])[0]
	Pex.append(np.linalg.solve(M,b))
w_p = cen[2][0]
def zero_mean(c): return c-(w_p@c)/w_p.sum()
q = zero_mean(X[2])-zero_mean(Pex[2])          # discrete pressure error (coeffs)
Mp = Ms[2]

# ---------------------------------------------------------------- Schur modes
sysd = S.toarray()
A = sK*sysd[:nvel,:nvel]                         # positive Laplacian
B = sysd[nvel:,:nvel]
Ap = np.linalg.pinv(A,rcond=1e-10,hermitian=True)
Sc = B@Ap@B.T; Sc = (Sc+Sc.T)/2
lam,Vm = scla.eigh(Sc,Mp)
o = np.argsort(lam); lam,Vm = lam[o],Vm[:,o]
a = Vm.T@Mp@q                                    # M-orthonormal coefficients
qn2 = q@Mp@q
print('sizes u {} v {} p {}'.format(nu,nv,npr))
print('beta^2 = lam_1 = {:.4f}, lam_2..5 = {}'.format(lam[1],np.round(lam[2:6],4)))
e_tot = s.pressure.error(Cs[2]@zero_mean(X[2]))[0]
e_best = s.pressure.error(Cs[2]@zero_mean(Pex[2]))[0]
e_u = np.hypot(s.velocity.u.error(Cs[0]@X[0])[0],s.velocity.v.error(Cs[1]@X[1])[0])
e_ub = np.hypot(s.velocity.u.error(Cs[0]@Pex[0])[0],s.velocity.v.error(Cs[1]@Pex[1])[0])
print('L2: |p_h-p| = {:.3e}, |q| = {:.3e}, |P_h p - p| = {:.3e};  |u_h-u| = {:.3e}, |P_h u - u| = {:.3e}'.format(
	e_tot,np.sqrt(qn2),e_best,e_u,e_ub))
cum = np.cumsum(a**2)/qn2
for frac in (.01,.05,.1,.25,.5):
	k = max(1,int(frac*npr))
	print('  fraction of |q|^2 in the {:3d} smallest-lam modes ({:4.0%} of modes, lam <= {:.3f}): {:.3f}'.format(
		k,frac,lam[k-1],cum[k-1]))
# energy-weighted mean of lam: lam_eff = sum a^2 lam / sum a^2
print('  lam-weighted by error: {:.3f}  (uniform spread would be {:.3f})'.format(
	(a**2@lam)/qn2,lam[1:].mean()))

# ---------------------------------------------------------------- sampling
def sample(var,nref=4):
	C = var.constraints
	subs = warp2d.Subs(var.geom,var.ords)
	pieces = []
	for L,pt in enumerate(var.mesh.patches):
		for e in pt.elements.values():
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
				phi = np.array([var.integrator.element_phi_at(e,q_+1e-9*(ctr-q_)) for q_ in pts])
				pieces.append(dict(L=L,P=P-sh,raw=pts,pts=pts-sh,tris=np.array(tris),ids=ids,phi=phi))
	return pieces
t0 = time.time()
pp = [sample(c) for c in comps]
print('sampled in {:.0f}s'.format(time.time()-t0))
def field(k,coef):
	c = Cs[k]@coef
	return [pc['phi']@c[pc['ids']] for pc in pp[k]]
def exact(k,f):
	return [f(pc['raw'][:,0],pc['raw'][:,1]) for pc in pp[k]]

ph = field(2,zero_mean(X[2])); pe = exact(2,p)
ep = [a_-b_ for a_,b_ in zip(ph,pe)]
eq = field(2,q)                                   # discrete part
ebest = [a_-b_ for a_,b_ in zip(field(2,zero_mean(Pex[2])),pe)]
eu = [a_-b_ for a_,b_ in zip(field(0,X[0]),exact(0,u))]
ev = [a_-b_ for a_,b_ in zip(field(1,X[1]),exact(1,v))]
def peak(vals,k):
	i = int(np.argmax([np.abs(v_).max() for v_ in vals]))
	j = int(np.argmax(np.abs(vals[i])))
	return np.abs(vals[i][j]),pp[k][i]['pts'][j],pp[k][i]['L']
for name,vals,k in [('p_h - p',ep,2),('q = p_h - P_h p',eq,2),('P_h p - p',ebest,2),('u_h - u',eu,0),('v_h - v',ev,1)]:
	m,xy,L = peak(vals,k)
	print('  max |{}| = {:.3e} at ({:.3f}, {:.3f}) on level {}'.format(name,m,xy[0],xy[1],L))
# where are the largest discrete-error dofs, and the weak modes
cp = cen[2]
iq = np.argsort(-np.abs(q))[:6]
print('largest |q| dofs (centre x, y, q):')
for i in iq: print('   ({:.3f}, {:.3f})  {:+.3e}'.format(cp[1][i],cp[2][i],q[i]))
for k in (1,2,3):
	i = int(np.argmax(np.abs(Vm[:,k])))
	print('weak mode {} (lam {:.3f}): peak dof at ({:.3f}, {:.3f}); error coefficient a = {:+.3e} ({:.1%} of |q|^2)'.format(
		k,lam[k],cp[1][i],cp[2][i],a[k],a[k]**2/qn2))

# ---------------------------------------------------------------- plot
fig,axs = plt.subplots(2,3,figsize=(15,9.6))
def draw(ax,vals,k,title,sym=True):
	m = max(np.abs(v_).max() for v_ in vals)
	for pc,v_ in zip(pp[k],vals):
		tc = ax.tripcolor(Triangulation(pc['pts'][:,0],pc['pts'][:,1],pc['tris']),v_,shading='gouraud',
						  cmap='RdBu_r',vmin=-m,vmax=m)
	for pc in pp[k]:
		ax.add_patch(plt.Polygon(pc['P'],fill=False,ec='0.35' if pc['L']==0 else '0.7',lw=.25))
	if rtype == 'square':
		ax.plot([.25,.75,.75,.25,.25],[.25,.25,.75,.75,.25],c='k',ls='--',lw=.7)
	elif rtype == 'stripe':
		for xl in (.25,.75):
			(ax.axvline if rname.startswith('vert') else ax.axhline)(xl,c='k',ls='--',lw=.7)
	fig.colorbar(tc,ax=ax,fraction=.046,pad=.03).ax.tick_params(labelsize=7)
	ax.set_title(title,fontsize=10)
	ax.set_aspect('equal'); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_yticks([0,.25,.5,.75,1])
	ax.tick_params(labelsize=7)
draw(axs[0,0],ep,2,'pressure error $p_h-p$')
draw(axs[0,1],eq,2,'discrete part $q=p_h-P_hp$')
draw(axs[0,2],ebest,2,'best approximation $P_hp-p$')
draw(axs[1,0],eu,0,'velocity error $u_h-u$')
draw(axs[1,1],ev,1,'velocity error $v_h-v$')
ax = axs[1,2]
ax.semilogy(lam,np.maximum(a**2/qn2,1e-18),'o',ms=3,c='#257de0',label='share of $|q|^2$ in mode')
ax.set_xlabel('$\\lambda$ of $Sp=\\lambda M_p p$  ($\\beta^2=\\lambda_1$ = {:.3f})'.format(lam[1]),fontsize=9)
ax.set_ylabel('$a_k^2/|q|^2$',fontsize=9); ax.tick_params(labelsize=7)
ax.axvline(lam[1],c='0.5',lw=.7,ls=':')
ax2 = ax.twinx(); ax2.plot(lam,cum,c='#f47230',lw=1.5,label='cumulative')
ax2.set_ylim(0,1.02); ax2.set_ylabel('cumulative share',fontsize=9); ax2.tick_params(labelsize=7)
ax.set_title('discrete pressure error by Schur mode',fontsize=10)
h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,fontsize=8,loc='lower right')
fig.suptitle('GD Stokes, set B, {} {}, N={}, RAMP={}: pressure error split into discrete part and best approximation'.format(
	rtype,rname,N,warp2d.RAMP),fontsize=11)
plt.tight_layout(rect=(0,0,1,.96)); plt.savefig(out,dpi=110)
print('saved',out)
