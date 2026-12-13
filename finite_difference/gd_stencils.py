'''Finite differences with stencils extracted from Galerkin differencing.

GD assembles, on the true dofs, the constrained Stokes matrix
    S = C^T [[K, D^T], [D, 0]] C
(K the velocity stiffness, D the divergence, C the ghost constraints). Its rows
are the GD "stencils". Three solvers use the same manufactured problem as
finite_difference.stokes (phases .1 .3 .2 .4):

  gd     Galerkin: consistent load C^T int f phi; error of the reconstructed
         field sum_i c_i phi_i (L2 over the domain).
  fdgd   GD in finite-difference form: everything online is a sparse stencil
         applied to grid values, with no quadrature. Forcing: the mass stencil
         applied to point samples, M_C f(g). Output: the evaluation stencil
         V_ij = phi_j(g_i) turns coefficients into point values. Errors are
         pointwise at g_i (w-weighted RMS and max), as for MAC.
  gdfd   the naive reading (kept for comparison): every row divided by its
         lumped mass w_i = int phi_i, unknowns taken as point values at g_i,
         forcing f(g_i).
  mac    the composite MAC scheme of finite_difference.stokes.

gd and gdfd share the matrix, so they differ only in the right-hand side.
Basis centres are the circular means of the global (ghost-completed) basis
functions, g = arg(int e^{2 pi i x} phi) / 2pi, which equals the Greville point
to O(h^2) and needs no unwrapping on the periodic domain.

	python -m finite_difference.gd_stencils <rtype> <rname|none> N [N ...]
writes one JSON line per N to docs/fd_gd_results.jsonl, and caches the
extracted stencils (S, M_C, V, centres) in docs/stencil_cache/ so that the
finite-difference solves can be rerun without reassembly.
'''
import pickle
import os,sys,json,time
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,REPO)

from finite_difference.stokes import MACStokes,_problem

TP = 2*np.pi

def _gd_imports():
	cwd = os.getcwd()
	os.chdir(os.path.join(REPO,'general_solve'))
	from general_solve import globals as gl
	gl.init()
	from general_solve.stokes import StokesFlow
	os.chdir(cwd)
	return StokesFlow

def _ramp():
	from general_solve import warp2d
	return warp2d.RAMP

def _patch_vectors(var,funcs):
	'''for each func: the full-dof vector int func phi_d (funcs=None -> int phi_d)'''
	out = []
	for f in funcs:
		parts = []
		for patch in var.mesh.patches:
			v = np.zeros(len(patch.dofs))
			for e in patch.elements.values():
				vals = (var.integrator.element_phi_integrals(e) if f is None
						else var.integrator.element_load(e,f))
				for dof,val in zip(e.dof_list,vals):
					v[dof.ID] += val
			parts.append(v)
		out.append(np.concatenate(parts))
	return out

def basis_centres(var):
	'''lumped mass w and circular-mean centres (x, y) of the true basis functions'''
	C = var.constraints.spC
	z,cx,sx,cy,sy = [C.T@v for v in _patch_vectors(var,[None,
		lambda x,y: np.cos(TP*x),lambda x,y: np.sin(TP*x),
		lambda x,y: np.cos(TP*y),lambda x,y: np.sin(TP*y)])]
	gx = (np.arctan2(sx,cx)/TP) % 1.
	gy = (np.arctan2(sy,cy)/TP) % 1.
	return z,gx,gy

def constrained_mass(var):
	'''C^T M C, the mass stencil on the true dofs'''
	C = var.constraints
	r,c,v = [],[],[]
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			m = var.integrator.element_matrix(e,'m')
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for i,gi in enumerate(ids):
				for j,gj in enumerate(ids):
					r.append(gi); c.append(gj); v.append(m[i,j])
	Mf = sparse.coo_matrix((v,(r,c)),shape=(C.size,C.size)).tocsr()
	M = (C.spC.T@Mf@C.spC).tocsr()
	return ((M+M.T)/2).tocsr()

def evaluation_stencil(var,gx,gy):
	'''V_ij = (true basis function j)(g_i): coefficients -> point values'''
	r,c,v = [],[],[]
	for i,(x,y) in enumerate(zip(gx,gy)):
		x,y = (x % 1.) % 1.,(y % 1.) % 1.   # -1e-17 % 1 == 1.0
		x,y = min(x,1-1e-13),min(y,1-1e-13)
		e,shift = var.mesh.loc_to_el((x,y))
		for dof,val in zip(e.dof_list,var.integrator.element_phi_at(e,(x,y))):
			r.append(i); c.append(dof.ID+shift); v.append(val)
	Phi = sparse.coo_matrix((v,(r,c)),shape=(len(gx),var.constraints.spC.shape[0])).tocsr()
	V = (Phi@var.constraints.spC).tocsr()
	V.eliminate_zeros()
	return V

def bordered_solve(S,Zcols,rhs):
	'''solve S x = rhs with one mean constraint per column block (Zcols: list of
	(offset, weights)); returns x and the solve time'''
	n = S.shape[0]
	B = sparse.lil_matrix((n,len(Zcols)))
	for k,(off,w) in enumerate(Zcols):
		B[off:off+w.size,k] = w.reshape(-1,1)
	B = B.tocsc()
	M = sparse.bmat([[S,B],[B.T,None]],format='csc')
	t0 = time.time()
	x = sla.spsolve(M,np.concatenate([rhs,np.zeros(len(Zcols))]))
	return x[:n],time.time()-t0,M

def run(N,rtype,rname,mu=1.):
	u,v,p,fx,fy = _problem('shifted',mu)
	StokesFlow = _gd_imports()
	res = dict(N=N,rtype=rtype,rname=rname)

	# ---- GD assembly (offline) -------------------------------------------
	t0 = time.time()
	cwd = os.getcwd(); os.chdir(os.path.join(REPO,'general_solve'))
	s = StokesFlow(N,2,rtype,rname,vars=[u,v,p],ords=[2,1,1],zigzag=True,mu=mu)
	os.chdir(cwd)
	res['t_gd_assemble'] = time.time()-t0
	S = s.sys.tocsc()
	nu,nv,npr = s.C_sizes
	comps = [s.velocity.u,s.velocity.v,s.pressure]
	offs = [0,nu,nu+nv]
	sK = np.sign(S[:nu,:nu].diagonal().mean())   # +1: K is the stiffness
	psign = -sK                                   # unknown is psign * p
	res['n'] = int(S.shape[0]); res['n_comp'] = [int(nu),int(nv),int(npr)]
	rows = np.diff(S.indptr) if S.format == 'csr' else np.diff(S.tocsr().indptr)
	res['gd_nnz_per_row'] = dict(mean=float(rows.mean()),max=int(rows.max()),
		u=float(rows[:nu].mean()),p=float(rows[nu+nv:].mean()))

	t0 = time.time()
	cen = [basis_centres(c) for c in comps]
	res['t_centres'] = time.time()-t0
	Zcols = [(o,c[0]) for o,c in zip(offs,cen)]
	t0 = time.time()
	Mc = [constrained_mass(c) for c in comps[:2]]
	V = [evaluation_stencil(c,g[1],g[2]) for c,g in zip(comps,cen)]
	res['t_extract_MV'] = time.time()-t0
	res['V_nnz_per_row'] = float(np.mean([np.diff(v.indptr).mean() for v in V]))
	res['M_nnz_per_row'] = float(np.mean([np.diff(m.indptr).mean() for m in Mc]))
	cache = dict(N=N,rtype=rtype,rname=rname,S=S,sK=sK,offs=offs,
				 sizes=[nu,nv,npr],cen=cen,Mc=Mc,V=V)
	os.makedirs(os.path.join(REPO,'docs','stencil_cache'),exist_ok=True)
	with open(os.path.join(REPO,'docs','stencil_cache',
			'%s_%s_%d_ramp%g.pkl' % (rtype,rname,N,_ramp())),'wb') as f:
		pickle.dump(cache,f)

	# ---- GD: consistent load ---------------------------------------------
	t0 = time.time()
	Fu = s.velocity.u.constraints.spC.T@_patch_vectors(s.velocity.u,[fx])[0]
	Fv = s.velocity.v.constraints.spC.T@_patch_vectors(s.velocity.v,[fy])[0]
	res['t_gd_load'] = time.time()-t0
	rhs = np.concatenate([sK*Fu,sK*Fv,np.zeros(npr)])
	x,ts,_ = bordered_solve(S,Zcols,rhs)
	res['t_gd_solve'] = ts
	X = [x[o:o+n] for o,n in zip(offs,[nu,nv,npr])]
	X[2] = psign*X[2]
	eu = s.velocity.u.error(s.velocity.u.constraints.spC@X[0])
	ev = s.velocity.v.error(s.velocity.v.constraints.spC@X[1])
	ep = s.pressure.error(s.pressure.constraints.spC@X[2])
	res['gd'] = dict(u_L2=float(np.hypot(eu[0],ev[0])),u_Linf=float(max(eu[2],ev[2])),
					 p_L2=float(ep[0]),p_Linf=float(ep[2]))

	# ---- FD with GD stencils: lumped rows, point values ------------------
	(wu,gxu,gyu),(wv,gxv,gyv),(wp,gxp,gyp) = cen
	rhs = np.concatenate([sK*wu*fx(gxu,gyu),sK*wv*fy(gxv,gyv),np.zeros(npr)])
	x,ts,_ = bordered_solve(S,Zcols,rhs)
	res['t_gdfd_solve'] = ts
	U,V,P = [x[o:o+n] for o,n in zip(offs,[nu,nv,npr])]
	P = psign*P
	e_u = np.concatenate([U-u(gxu,gyu),V-v(gxv,gyv)]); w_u = np.concatenate([wu,wv])
	e_p = P-p(gxp,gyp); e_p -= (wp@e_p)/wp.sum()
	ru = s.velocity.u.error(s.velocity.u.constraints.spC@U)
	rv = s.velocity.v.error(s.velocity.v.constraints.spC@V)
	rp = s.pressure.error(s.pressure.constraints.spC@P)
	res['gdfd'] = dict(u_L2=float(np.sqrt(w_u@e_u**2)),u_Linf=float(np.abs(e_u).max()),
					   p_L2=float(np.sqrt(wp@e_p**2)),p_Linf=float(np.abs(e_p).max()),
					   recon_u_L2=float(np.hypot(ru[0],rv[0])),recon_p_L2=float(rp[0]))
	res.update(fd_solve(cache,u,v,p,fx,fy))
	# position shift of the coarse centres from the nominal dof grid (diagnostic)
	res['min_lumped_mass_ratio'] = float(min(c[0].min()/np.median(c[0]) for c in cen))

	# ---- MAC ---------------------------------------------------------------
	t0 = time.time()
	m = MACStokes(N,rtype,None if rtype=='uniform' else rname,mu=mu)
	res['t_mac_assemble'] = time.time()-t0
	t0 = time.time()
	r = m.solve('shifted')
	res['t_mac_solve'] = time.time()-t0
	mr = np.diff(m.A.tocsr().indptr)[:-3]
	res['mac_n'] = int(m.A.shape[0]-3)
	res['mac_nnz_per_row'] = dict(mean=float(mr.mean()),max=int(mr.max()))
	res['mac'] = {k:float(r[k]) for k in ['u_L2','u_Linf','p_L2','p_Linf']}
	return res

def fd_solve(cache,u,v,p,fx,fy,forcing='sample'):
	'''GD in finite-difference form, from extracted stencils only.
	forcing='sample': rhs = M_C f(g) (pure stencils; default).
	forcing='interp': rhs = M_C V^{-1} f(g) (spline-interpolate the samples
	first; one sparse solve with V, ~2.6 nonzeros per row). On the uniform mesh
	this halves the velocity error and doubles the pressure error.'''
	S,sK,offs = cache['S'],cache['sK'],cache['offs']
	nu,nv,npr = cache['sizes']
	(wu,gxu,gyu),(wv,gxv,gyv),(wp,gxp,gyp) = cache['cen']
	Mu,Mv = cache['Mc']; Vu,Vv,Vp = cache['V']
	Zcols = [(o,c[0]) for o,c in zip(offs,cache['cen'])]
	t0 = time.time()
	fu,fv = fx(gxu,gyu),fy(gxv,gyv)
	if forcing == 'interp':
		fu,fv = sla.spsolve(Vu.tocsc(),fu),sla.spsolve(Vv.tocsc(),fv)
	rhs = np.concatenate([sK*(Mu@fu),sK*(Mv@fv),np.zeros(npr)])
	t_rhs = time.time()-t0
	x,ts,_ = bordered_solve(S,Zcols,rhs)
	t0 = time.time()
	c = [x[o:o+n] for o,n in zip(offs,[nu,nv,npr])]
	U,Vv_,P = Vu@c[0],Vv@c[1],-sK*(Vp@c[2])
	t_out = time.time()-t0
	e_u = np.concatenate([U-u(gxu,gyu),Vv_-v(gxv,gyv)]); w_u = np.concatenate([wu,wv])
	e_p = P-p(gxp,gyp); e_p -= (wp@e_p)/wp.sum()
	return dict(t_fdgd_rhs=t_rhs,t_fdgd_solve=ts,t_fdgd_out=t_out,
		fdgd=dict(u_L2=float(np.sqrt(w_u@e_u**2)),u_Linf=float(np.abs(e_u).max()),
				  p_L2=float(np.sqrt(wp@e_p**2)),p_Linf=float(np.abs(e_p).max())))

def from_cache(path,mu=1.,forcing='sample'):
	'''rerun the finite-difference solve from a cached extraction'''
	with open(path,'rb') as f: cache = pickle.load(f)
	u,v,p,fx,fy = _problem('shifted',mu)
	return fd_solve(cache,u,v,p,fx,fy,forcing)

if __name__ == '__main__':
	# options: --ramp R (warp2d.RAMP; results go to fd_gd_results_rampR.jsonl)
	args = sys.argv[1:]
	ramp = None
	if '--ramp' in args:
		k = args.index('--ramp'); ramp = float(args[k+1]); del args[k:k+2]
	rtype = args[0]; rname = None if args[1] == 'none' else args[1]
	out = os.path.join(REPO,'docs','fd_gd_results.jsonl')
	if ramp is not None:
		from general_solve import warp2d
		warp2d.RAMP = ramp
		out = os.path.join(REPO,'docs','fd_gd_results_ramp%g.jsonl' % ramp)
	for N in map(int,args[2:]):
		r = run(N,rtype,rname)
		if ramp is not None: r['ramp'] = ramp
		print(json.dumps(r)); sys.stdout.flush()
		with open(out,'a') as f: f.write(json.dumps(r)+'\n')
