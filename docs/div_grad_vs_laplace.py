'''Compare the "div grad" product of our divergence with our pressure Laplacian.

usage: python docs/div_grad_vs_laplace.py <repo> <out.png> [N]

B   : constrained divergence (rows p, cols u then v)          (from StokesFlow.sys)
M_u : constrained velocity mass matrix, diag(M_u, M_v)
A_p : constrained pressure Laplacian (grad p, grad q)
M_p : constrained pressure mass matrix
L_mix = B M_u^{-1} B^T = Dx Mu^-1 Dx^T + Dy Mv^-1 Dy^T

For periodic continuous v, (q, div v) = -(grad q, v), so p^T L_mix p = ||Pi_V grad p||^2
<= ||grad p||^2 = p^T A_p p, with equality iff grad Q_h is in V_h.
'''
import sys,io,os,contextlib,time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import sparse
from scipy import linalg as scla
repo,out = sys.argv[1],sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow

def constrained(var,kind):
	C = var.constraints
	rows,cols,vals = [],[],[]
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			m = var.integrator.element_matrix(e,kind)
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for i,gi in enumerate(ids):
				for j,gj in enumerate(ids):
					rows.append(gi); cols.append(gj); vals.append(m[i,j])
	F = sparse.coo_matrix((vals,(rows,cols)),shape=(C.size,C.size)).tocsc()
	X = (C.spC.T@F@C.spC).toarray()
	return (X+X.T)/2

meshes = [('uniform',None),('stripe','vertfinecenter'),('square','finecenter')]
fig,axs = plt.subplots(1,3,figsize=(17,5))
for col,(rtype,rname) in enumerate(meshes):
	t0 = time.time()
	with contextlib.redirect_stdout(io.StringIO()):
		s = StokesFlow(N,2,rtype,rname,vars=[None,None,None],ords=[2,1,1],zigzag=True)
	nu,nv,npr = s.C_sizes
	nvel = nu+nv
	sysd = s.sys.toarray()
	B = sysd[nvel:,:nvel]
	Bx,By = B[:,:nu],B[:,nu:]
	Mu,Mv = constrained(s.velocity.u,'m'),constrained(s.velocity.v,'m')
	Mp,Ap = constrained(s.pressure,'m'),constrained(s.pressure,'k')
	Lx = Bx@np.linalg.solve(Mu,Bx.T)
	Ly = By@np.linalg.solve(Mv,By.T)
	L = Lx+Ly
	print('== {} {} N={} ({:.0f}s): u {}, v {}, p {} true dofs'.format(rtype,rname,N,time.time()-t0,nu,nv,npr))
	print('   ||L_mix - A_p|| / ||A_p|| = {:.3f}'.format(np.linalg.norm(L-Ap,2)/np.linalg.norm(Ap,2)))
	# eigenbasis of the pressure Laplacian: frequencies sqrt(lam), and the
	# Rayleigh quotient of L_mix on each eigenvector
	lam,V = scla.eigh(Ap,Mp)
	keep = lam > 1e-8*lam.max()
	lam,V = lam[keep],V[:,keep]
	r = np.einsum('ik,ij,jk->k',V,L,V)/np.einsum('ik,ij,jk->k',V,Ap,V)
	freq = np.sqrt(lam)/(2*np.pi)
	# generalized eigenvalues of (L_mix, A_p) on the mean-zero space
	Z = V  # basis of the complement of the constant (A_p-orthogonal)
	mu = np.sort(np.linalg.eigvalsh(Z.T@L@Z))  # Z^T A_p Z = diag(lam)... normalise:
	mu = np.sort(scla.eigh(Z.T@L@Z,Z.T@Ap@Z,eigvals_only=True))
	print('   eig(L_mix, A_p): min {:.3f}, max {:.6f}, median {:.3f}'.format(mu.min(),mu.max(),np.median(mu)))
	for f0 in (1,2,4):
		sel = freq <= f0+1e-9
		if sel.any():
			print('   modes with |k| <= {} (2pi units): ratio {:.4f} .. {:.4f}'.format(f0,r[sel].min(),r[sel].max()))
	print('   lowest mode: lam/(4pi^2) = {:.4f}, ratio {:.6f}'.format(lam[0]/(4*np.pi**2),r[0]))
	ax = axs[col]
	ax.plot(freq,r,'.',ms=4)
	ax.axhline(1,c='k',lw=.6)
	ax.set_xlabel('frequency of the A$_p$ eigenmode  ($\\sqrt{\\lambda}/2\\pi$)')
	ax.set_ylabel('$p^T B M_u^{-1} B^T p \\;/\\; p^T A_p p$')
	ax.set_ylim(0,1.05)
	ax.set_title('{} {}, N={}\n$\\|L_{{mix}}-A_p\\|/\\|A_p\\|$ = {:.3f};  eig$(L_{{mix}},A_p)\\in$[{:.3f}, {:.4f}]'.format(
		rtype,rname or '',N,np.linalg.norm(L-Ap,2)/np.linalg.norm(Ap,2),mu.min(),mu.max()),fontsize=10)
fig.suptitle('"div grad" with our divergence vs our pressure Laplacian, set B (p $\\in$ S(1,1), u $\\in$ S(2,1), v $\\in$ S(1,2)): '
			 'ratio per pressure-Laplacian eigenmode (1 = identical)',fontsize=11)
plt.tight_layout(rect=(0,0,1,.93)); plt.savefig(out,dpi=110)
print('saved',out)
