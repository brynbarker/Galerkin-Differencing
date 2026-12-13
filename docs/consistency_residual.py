'''Which discrete equations are inconsistent? Plug the L2 projections of the
exact solution into the constrained GD Stokes system and look at the residual
row by row, split into the viscous part, the pressure-gradient part (B^T) and
the divergence rows (B). Each row is divided by its lumped mass int phi_i,
so the numbers are strong-form residuals (pointwise sizes).

usage: python docs/consistency_residual.py <repo> [N] [rtype] [rname]
'''
import sys,io,os,contextlib,time
import numpy as np
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'stripe'
rname = sys.argv[4] if len(sys.argv) > 4 else 'vertfinecenter'
if rname == 'none': rname = None
sys.path.insert(0,repo)
from finite_difference.stokes import _problem
from finite_difference.gd_stencils import _patch_vectors,constrained_mass,basis_centres
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
TP = 2*np.pi
u,v,p,fx,fy = _problem('shifted',1.)
c_,d_ = .2,.4
px = lambda x,y: -TP*np.sin(TP*(x+c_))*np.sin(TP*(y+d_))
py = lambda x,y: TP*np.cos(TP*(x+c_))*np.cos(TP*(y+d_))
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[u,v,p],ords=[2,1,1],zigzag=True,mu=1.)
print('built in {:.0f}s'.format(time.time()-t0))
S = s.sys.tocsr()
nu,nv,npr = s.C_sizes; nvel = nu+nv
comps = [s.velocity.u,s.velocity.v,s.pressure]
Cs = [c.constraints.spC for c in comps]
sK = np.sign(S[:nu,:nu].diagonal().mean()); psign = -sK
cen = [basis_centres(c) for c in comps]
def load(k,f): return Cs[k].T@_patch_vectors(comps[k],[f])[0]
Pi = [np.linalg.solve(constrained_mass(c).toarray(),load(k,f)) for k,(c,f) in enumerate(zip(comps,[u,v,p]))]
xu = np.concatenate([Pi[0],Pi[1]])
xp = psign*Pi[2]
Auu = S[:nvel,:nvel]; Bt = S[:nvel,nvel:]; B = S[nvel:,:nvel]
visc = sK*np.concatenate([load(0,lambda x,y: 2*TP**2*u(x,y)),load(1,lambda x,y: 2*TP**2*v(x,y))])
grad = sK*np.concatenate([load(0,px),load(1,py)])
r_visc = Auu@xu-visc
r_grad = Bt@xp-grad
r_div = B@xu
w = [c[0] for c in cen]
W = np.concatenate([w[0],w[1]])
pos = [(c[1],c[2]) for c in cen]
def report(name,r,ws,blocks):
	r = r/ws
	print('{}: max {:.2e}, median {:.2e}'.format(name,np.abs(r).max(),np.median(np.abs(r))))
	for i in np.argsort(-np.abs(r))[:6]:
		k = 0
		for kk,(o,n) in enumerate(blocks):
			if o <= i < o+n: k,j = kk,i-o
		print('    {:6s} dof at ({:.3f}, {:.3f}): {:+.2e}'.format(['u','v','p'][k],pos[k][0][j],pos[k][1][j],r[i]))
vb = [(0,nu),(nu,nv)]
report('viscous rows  A Pi u - (-lap u)',r_visc,W,vb)
report('gradient rows B^T Pi p - grad p',r_grad,W,vb)
report('sum (momentum residual)',r_visc+r_grad,W,vb)
print('divergence rows B Pi u (div u = 0):')
r = r_div/w[2]
print('    max {:.2e}, median {:.2e}'.format(np.abs(r).max(),np.median(np.abs(r))))
for i in np.argsort(-np.abs(r))[:6]:
	print('    p dof at ({:.3f}, {:.3f}): {:+.2e}'.format(pos[2][0][i],pos[2][1][i],r[i]))
