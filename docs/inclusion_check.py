'''Does d/dx map the constrained u-space into the constrained pressure space
(and d/dy the v-space)? With K_x = int dx(phi_i) dx(phi_j) (from the exact
factorization of pseudo_div_exact: K_x = G_x^T M_Wxx G_x) and B_x = int q dx(phi)
(the x-block of the assembled divergence),
    R_x = K_x - B_x^T M_p^-1 B_x  >= 0,
is the squared L2 norm of the part of dx(u) outside Q_h; R_x = 0 iff
dx U_h is a subset of Q_h. Reports the generalized spectrum of (R_x, K_x)
(fraction of each derivative outside Q_h, in [0,1]) and where the failing
directions live.

usage: python docs/inclusion_check.py <repo> [N] [rtype] [rname]
'''
import sys,io,os,contextlib,time
import numpy as np
from scipy import linalg as scla
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'stripe'
rname = sys.argv[4] if len(sys.argv) > 4 else 'vertfinecenter'
if rname == 'none': rname = None
sys.path.insert(0,repo); sys.path.insert(0,os.path.join(repo,'docs'))
from finite_difference.gd_stencils import constrained_mass,basis_centres
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
import pseudo_div_exact as pde
t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[None,None,None],ords=[2,1,1],zigzag=True)
print('{} {} N={}: built in {:.0f}s'.format(rtype,rname,N,time.time()-t0))
S = s.sys.tocsr()
nu,nv,npr = s.C_sizes; nvel = nu+nv
Mp = constrained_mass(s.pressure).toarray()
Mpi = np.linalg.inv(Mp)
cp = basis_centres(s.pressure)
for name,var,ax,cols in [('u, d/dx',s.velocity.u,0,slice(0,nu)),('v, d/dy',s.velocity.v,1,slice(nu,nvel))]:
	t0 = time.time()
	E,MW,Cc,chk,keys,starts,colmap = pde.build(var)
	rows = [k for k,key in enumerate(keys) if key[1] == ax]
	other = [k for k,key in enumerate(keys) if key[1] != ax]
	cross = np.abs(MW[np.ix_(rows,other)]).max() if other else 0.
	G = E[rows]@Cc
	K = G.T@MW[np.ix_(rows,rows)]@G; K = (K+K.T)/2
	Bd = S[nvel:,cols].toarray()
	R = K-Bd.T@Mpi@Bd; R = (R+R.T)/2
	cen = basis_centres(var)
	print('\n{}: {} true dofs (built in {:.0f}s); grad identity check {:.1e}; |M_W cross block| {:.1e}'.format(
		name,K.shape[0],time.time()-t0,chk,cross))
	print('  ||R|| / ||K|| = {:.2e}'.format(np.abs(R).max()/np.abs(K).max()))
	# generalized spectrum on range(K) (K has the constants in its kernel)
	wk,Vk = np.linalg.eigh(K)
	keep = wk > 1e-10*wk.max()
	Z = Vk[:,keep]/np.sqrt(wk[keep])
	mu,Y = np.linalg.eigh(Z.T@R@Z)
	print('  fraction of the derivative outside Q_h, largest: {}'.format(np.round(mu[::-1][:8],4)))
	print('  count above 1e-2: {},  above 1e-6: {},  of {}'.format(int((mu > 1e-2).sum()),int((mu > 1e-6).sum()),len(mu)))
	rel = np.sqrt(np.clip(np.diag(R),0,None)/np.maximum(np.diag(K),1e-300))
	print('  per basis function: |dphi - P_Q dphi| / |dphi|, largest:')
	for j in np.argsort(-rel)[:8]:
		print('    dof at ({:.3f}, {:.3f}): {:.3f}'.format(cen[1][j],cen[2][j],rel[j]))
	for k in (1,2):
		if len(mu) >= k:
			y = Z@Y[:,-k]
			j = np.argsort(-np.abs(y))[:4]
			print('  failing direction {} (fraction {:.3f}) lives on dofs at {}'.format(k,mu[-k],
				', '.join('({:.3f}, {:.3f})'.format(cen[1][i],cen[2][i]) for i in j)))
	sys.stdout.flush()
