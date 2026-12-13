'''Discrete fluctuation-dissipation balance for the GD velocity Laplacian.

usage: python docs/dfdb_check.py <repo> [N] [rtype rname] ...
   e.g. python docs/dfdb_check.py <repo> 8 uniform none stripe vertfinecenter square finecenter

System (one velocity component, k_B T = 1):  M du = -A u dt + sqrt(2) N dW.
DFDB: the equilibrium covariance is M^{-1} (on M-mean-zero fields) iff N N^T = A.

Noise operators checked:
  quadrature-point stress:  N = C^T Q^T, Q rows = sqrt(w_q) d_a phi(x_q)  (one white-noise
                            stress component per quadrature point and direction)
  derivative splines:       N = (E C)^T R^T,  M_W = R^T R (Cholesky)
Then: Monte Carlo covariance of samples N xi against A, and the exact stationary
covariance of Crank-Nicolson (discrete Lyapunov equation) against M^{-1}.
'''
import sys,io,os,contextlib,time
import numpy as np
from scipy import sparse,linalg
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rest = sys.argv[3:] or ['uniform','none']
meshes = [(rest[i],None if rest[i+1] == 'none' else rest[i+1]) for i in range(0,len(rest),2)]
sys.path.insert(0,repo); sys.path.insert(0,os.path.join(repo,'docs'))
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
import pseudo_div_exact as pde

def mass(var):
	C = var.constraints
	r,c,v = [],[],[]
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			m = var.integrator.element_matrix(e,'m')
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for i,gi in enumerate(ids):
				for j,gj in enumerate(ids):
					r.append(gi); c.append(gj); v.append(m[i,j])
	Mf = sparse.coo_matrix((v,(r,c)),shape=(C.size,C.size)).tocsc()
	M = (C.spC.T@Mf@C.spC).toarray()
	return (M+M.T)/2

def rel(X,Y):
	return np.abs(X-Y).max()/np.abs(Y).max()

def cn_stationary(M,A,Nm,dt):
	'''exact stationary covariance of Crank-Nicolson,
	(M + dt/2 A) u' = (M - dt/2 A) u + sqrt(2 dt) N xi, on 1^T M u = 0'''
	n = M.shape[0]
	one = np.ones(n)
	Mp = M+dt/2*A
	R = np.linalg.solve(Mp,M-dt/2*A)
	S = np.sqrt(2*dt)*np.linalg.solve(Mp,Nm)
	# deflate the conserved mode (eigenvalue 1 on constants); noise has no component on it
	R = R-np.outer(one,one@M)/(one@M@one)
	return linalg.solve_discrete_lyapunov(R,S@S.T)

def em_stationary(M,A,Nm,dt):
	'''stationary covariance of Euler-Maruyama, u' = (I - dt M^-1 A) u + sqrt(2 dt) M^-1 N xi'''
	n = M.shape[0]
	one = np.ones(n)
	R = np.eye(n)-dt*np.linalg.solve(M,A)
	S = np.sqrt(2*dt)*np.linalg.solve(M,Nm)
	R = R-np.outer(one,one@M)/(one@M@one)
	return linalg.solve_discrete_lyapunov(R,S@S.T)

rng = np.random.default_rng(1)
for rtype,rname in meshes:
	for dofloc,ords in (('xside',[2,1]),('yside',[1,2])):
		t0 = time.time()
		with contextlib.redirect_stdout(io.StringIO()):
			var = SingleComponentVariable(N,2,dofloc,rtype,rname,None,ords,zigzag=True)
			op = var.setup_laplace()
		C = var.constraints.spC.toarray()
		A = C.T@op.spA.toarray()@C
		A = (A+A.T)/2
		E,MW,Cc,check,keys,_,_ = pde.build(var,noise=True)
		Q = pde.build.Q
		NQ = (Q@Cc).T                              # n_true x 2 n_q
		G = E@Cc
		# M_W is only semidefinite in general: derivative splines with no (or
		# dependent) support on their level's active elements carry no mass
		lw,Qw = np.linalg.eigh(MW)
		tol = 1e-12*lw.max()
		Rw = (np.sqrt(np.clip(lw,0,None))[:,None]*Qw.T)  # M_W = Rw^T Rw
		nullW = Qw[:,lw < tol]
		hit = np.abs(nullW.T@(E@Cc)).max() if nullW.size else 0.
		NE = (Rw@G).T                               # n_true x n_W
		M = mass(var)
		n = A.shape[0]
		print('== {} {} {} {} N={} ({:.0f}s): {} true dofs, {} quadrature points, {} derivative splines'.format(
			dofloc,ords,rtype,rname,N,time.time()-t0,n,Q.shape[0]//2,len(keys)))
		print('   smallest quadrature weight: {:.2e}'.format(pde.build.wmin))
		print('   || N N^T - A || / ||A||   quadrature-point noise: {:.1e}   derivative-spline noise: {:.1e}'.format(
			rel(NQ@NQ.T,A),rel(NE@NE.T,A)))
		print('   || A - G^T M_W G || / ||A|| = {:.1e};  lambda(M_W) in [{:.2e}, {:.2e}]'.format(
			rel(G.T@MW@G,A),lw[0],lw[-1]))
		pos = lw[lw >= tol]
		print('   M_W: {} of {} eigenvalues below 1e-12 max (massless directions); smallest positive {:.2e}; |G into them| {:.1e}'.format(
			int((lw < tol).sum()),len(lw),pos.min(),hit))
		# Monte Carlo: the sampler itself
		ns,acc = 40000,np.zeros((n,n))
		for b in range(0,ns,4000):
			eta = NQ@rng.standard_normal((NQ.shape[1],4000))
			acc += eta@eta.T
		cov = acc/ns
		d = np.sqrt(np.diag(A))
		print('   Monte Carlo ({} samples): max |cov - A|_ij / sqrt(A_ii A_jj) = {:.3f}  (sampling level ~ {:.3f})'.format(
			ns,np.abs((cov-A)/np.outer(d,d)).max(),4*np.sqrt(2/ns)))
		# equilibrium of Crank-Nicolson: should be M^{-1} on 1^T M u = 0, for any dt
		one = np.ones(n)
		Ceq = np.linalg.inv(M)-np.outer(one,one)/(one@M@one)
		for dt in (1e-3,1e-1,10.):
			print('   Crank-Nicolson dt={:g}: || C_stat - M^-1 || / ||M^-1|| = {:.1e}'.format(
				dt,rel(cn_stationary(M,A,NQ,dt),Ceq)))
		lmax = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(M),np.linalg.solve(np.linalg.cholesky(M),A).T)).max()
		for f in (.01,.1,.5):
			dt = f/lmax
			print('   Euler-Maruyama dt={:.1e} (dt*lam_max={}): || C_stat - M^-1 || / ||M^-1|| = {:.1e}'.format(
				dt,f,rel(em_stationary(M,A,NQ,dt),Ceq)))
		sys.stdout.flush()
