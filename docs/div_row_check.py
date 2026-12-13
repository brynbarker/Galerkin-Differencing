'''Is B wrong at the defect column, or is div(P_h u) genuinely large there?
For a few pressure dofs, compare the assembled (B P_h u)_i with an independent
midpoint-rule integral of q_i div(P_h u) over a box around the dof (div by
central differences of the reconstructed field). Also prints div(P_h u) along
a horizontal line through the worst row.

usage: python docs/div_row_check.py <repo> [N] [rtype] [rname] [ngrid]
'''
import sys,io,os,contextlib,time
import numpy as np
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'stripe'
rname = sys.argv[4] if len(sys.argv) > 4 else 'vertfinecenter'
ng = int(sys.argv[5]) if len(sys.argv) > 5 else 80
sys.path.insert(0,repo)
from finite_difference.stokes import _problem
from finite_difference.gd_stencils import _patch_vectors,constrained_mass,basis_centres
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
u,v,p,fx,fy = _problem('shifted',1.)
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[u,v,p],ords=[2,1,1],zigzag=True,mu=1.)
print('built in {:.0f}s'.format(time.time()-t0))
S = s.sys.tocsr()
nu,nv,npr = s.C_sizes; nvel = nu+nv
comps = [s.velocity.u,s.velocity.v,s.pressure]
Cs = [c.constraints.spC for c in comps]
def load(k,f): return Cs[k].T@_patch_vectors(comps[k],[f])[0]
Pi = [np.linalg.solve(constrained_mass(c).toarray(),load(k,f)) for k,(c,f) in enumerate(zip(comps,[u,v,p]))]
B = S[nvel:,:nvel]
Bu = B@np.concatenate([Pi[0],Pi[1]])
cen = basis_centres(comps[2])
hf = 1/(2*N)

def evaluator(k,coef_true):
	var = comps[k]; C = var.constraints; c = Cs[k]@coef_true
	mesh,I = var.mesh,var.integrator
	def f(x,y):
		x,y = x%1.,y%1.
		e,sh = mesh.loc_to_el([min(x,1-1e-13),min(y,1-1e-13)])
		L = 1 if sh > 0 else 0
		ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
		return I.element_phi_at(e,np.array([x,y]))@c[ids]
	return f
fu = evaluator(0,Pi[0]); fv = evaluator(1,Pi[1])
d = 1e-6
def div(x,y):
	return (fu(x+d,y)-fu(x-d,y))/(2*d)+(fv(x,y+d)-fv(x,y-d))/(2*d)

sK = np.sign(S[:nu,:nu].diagonal().mean())
w = cen[0]
r = Bu/w
order = np.argsort(-np.abs(r))
med = np.argsort(np.abs(r-np.median(np.abs(r))))  # rows near the median
picks = list(order[:3])+[i for i in med if abs(cen[1][i]-cen[1][order[0]]) > .2][:2]
print('sign of B relative to +int q div u: to be read from the ratio column')
print('  dof (x, y)          (B Pi u)_i       int q_i div(Pi u)    ratio')
for i in picks:
	ei = np.zeros(npr); ei[i] = 1.
	fq = evaluator(2,ei)
	x0,y0 = cen[1][i],cen[2][i]
	a = 2.5*hf
	g = (np.arange(ng)+.5)/ng*2*a-a
	tot = 0.
	for gx in g:
		for gy in g:
			qv = fq(x0+gx,y0+gy)
			if qv != 0.:
				tot += qv*div(x0+gx,y0+gy)
	tot *= (2*a/ng)**2
	print('  ({:.3f}, {:.3f})   {:+.4e}     {:+.4e}      {:+.3f}'.format(x0,y0,Bu[i],tot,Bu[i]/tot if tot else np.nan))
	sys.stdout.flush()
i = order[0]; y0 = cen[2][i]
print('div(Pi u) along y = {:.4f}:'.format(y0))
for x in np.linspace(.28,.82,55):
	print('  x {:.3f}  div {:+.3e}'.format(x,div(x,y0)))
