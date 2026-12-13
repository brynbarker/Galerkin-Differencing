'''Exact square root of the constrained Laplacian: A = (E C)^T M_W (E C).

usage: python docs/pseudo_div_exact.py <repo> [N] [rtype rname] ...
   e.g. python docs/pseudo_div_exact.py <repo> 8 uniform none stripe vertfinecenter square finecenter

For one velocity component u (xside [2,1], yside [1,2]; set B, CENTERED):
  E   : level-wise B-spline derivative, d/dA_ax N_p(. - s) = N_{p-1}(. - s) - N_{p-1}(. - s - 1),
        entries +-1 (MAC differences), from the canonical dofs to the derivative
        splines psi = N_{p-1} x N_q (ax = x) or N_p x N_{q-1} (ax = y), per level
  psi : pulled back covariantly through the patch's map: psi(X) = val * J[ax,:],
        J = dA/dX (divergence.KnotMap), so grad phi = sum (E y) psi exactly
  M_W : int psi_k . psi_l over each level's own elements, with A's own quadrature
        (integrator tables for plain elements, the warped quadrature for warped ones)
  C   : the constraint matrix (rows of canonical dofs)
Then A = C^T K C = G^T M_W G with G = E C (pseudo-gradient), pseudo-divergence -G^T.
'''
import sys,io,os,contextlib,time
from math import comb,factorial
import numpy as np
from scipy import sparse
if __name__ == '__main__':
	repo = sys.argv[1]
	N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
	rest = sys.argv[3:] or ['uniform','none']
	meshes = [(rest[i],None if rest[i+1] == 'none' else rest[i+1]) for i in range(0,len(rest),2)]
	sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
	from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve.divergence import KnotMap
from general_solve.integration import is_warped
from general_solve.variable import dof_offset

def ncard(p,t):
	'''cardinal B-spline of degree p on [0,p+1]'''
	t = np.asarray(t,float)
	if p == 0:
		return ((t >= 0) & (t < 1)).astype(float)
	s = np.zeros_like(t)
	for k in range(p+2):
		s += (-1)**k*comb(p+1,k)*np.clip(t-k,0,None)**p
	return s/factorial(p)

def wrapu(d,per):
	return (d+per/2) % per-per/2

def key_round(v,per):
	return round(float(v % per),7) % per

def build(var,mass=True,noise=False):
	C = var.constraints
	ords = list(var.ords)
	lo = [-((q+1)//2) for q in ords]
	canon = lambda g: C.d_periodic.get(g,g)
	maps = [KnotMap(p,var.geom) if p.dofs else None for p in var.mesh.patches]
	# ---------------- E: canonical dofs -> derivative splines (per level)
	cols,rows = {},{}
	Er,Ec,Ed = [],[],[]
	starts = {}
	kpos = {}   # nominal physical centre of each derivative spline
	for L,p in enumerate(var.mesh.patches):
		if not p.dofs:
			continue
		KM,H = maps[L],p.h
		per = int(round(1/H))
		for d in p.dofs.values():
			g = C._global_dof_id(d.ID,L)
			c = canon(g)
			s = [d.x/H+KM.off[0]+lo[0],d.y/H+KM.off[1]+lo[1]]
			starts[g] = (L,s)
			if c in cols:
				continue
			cols[c] = len(cols)
			for ax in (0,1):
				if ords[ax] < 1:
					continue
				o = 1-ax
				for shift,sign in ((0,1.),(1,-1.)):
					k = (L,ax,key_round(s[ax]+shift,per),key_round(s[o],per))
					if k not in rows:
						rows[k] = len(rows)
						P = np.array([d.x,d.y])+dof_offset(var.dofloc,ords,H)
						P[ax] += (shift-.5)*H
						kpos[k] = P % 1
					Er.append(rows[k]); Ec.append(cols[c]); Ed.append(sign)
	E = sparse.coo_matrix((Ed,(Er,Ec)),shape=(len(rows),len(cols))).tocsr()
	keys = sorted(rows,key=rows.get)
	col_rows = {}
	for r,c_ in zip(Er,Ec):
		col_rows.setdefault(c_,set()).add(r)
	order = sorted(cols,key=cols.get)
	Cc = C.spC.toarray()[order,:]
	build.kpos = np.array([kpos[k] for k in keys])
	if not mass:
		return E.toarray(),None,Cc,None,keys,starts,cols

	def psi(k,xy):
		L,ax,sa,so = k
		KM = maps[L]
		per = int(round(1/var.mesh.patches[L].h))
		A,J = KM.args(xy)
		o = 1-ax
		val = ncard(ords[ax]-1,wrapu(A[ax]-sa,per))*ncard(ords[o],wrapu(A[o]-so,per))
		return val*J[ax,:]

	def grad_phi(g,xy):
		L,s = starts[g]
		KM = maps[L]
		per = int(round(1/var.mesh.patches[L].h))
		A,J = KM.args(xy)
		t = [wrapu(A[0]-s[0],per),wrapu(A[1]-s[1],per)]
		dA = np.zeros(2)
		for ax in (0,1):
			o = 1-ax
			dA[ax] = (ncard(ords[ax]-1,t[ax])-ncard(ords[ax]-1,t[ax]-1))*ncard(ords[o],t[o])
		return dA@J

	# ---------------- M_W with A's own quadrature
	I = var.integrator
	Mr,Mc,Md = [],[],[]
	Qr,Qc,Qd = [],[],[]   # noise: row per (quadrature point, direction), sqrt(w) grad phi
	nq = 0
	wmin = np.inf
	check = 0.
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			assert getattr(e,'warp',None) is None, 'warp.py elements not handled here'
			if is_warped(e):
				XY,Wt,U = e._warp2_quad
				H = e.warp2['shift'].H
				pts,wts = XY,Wt*H**2
			else:
				pts,wts = [],[]
				for key,sid,op in I.active_subsections(e):
					tri = I.map_class.shape[key][sid]
					jw = I.jac_det_vals[key][sid][op].flatten()*I._flat_weights(tri)*e.h**2
					xs = I._subsection_func_vals(lambda x,y: x,e,key,sid,op)
					ys = I._subsection_func_vals(lambda x,y: y,e,key,sid,op)
					pts += list(zip(xs,ys)); wts += list(jw)
				pts,wts = np.array(pts),np.array(wts)
			gs = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			wmin = min(wmin,wts.min())
			if noise:
				sw = np.sqrt(np.clip(wts,0,None))
				for q,xy in enumerate(pts):
					for g in gs:
						gp = sw[q]*grad_phi(g,xy)
						for a in (0,1):
							if gp[a] != 0:
								Qr.append(2*(nq+q)+a); Qc.append(cols[canon(g)]); Qd.append(gp[a])
				nq += len(pts)
			ks = sorted(set().union(*[col_rows.get(cols[canon(g)],set()) for g in gs]))
			if not ks:
				continue
			Psi = np.array([[psi(keys[k],xy) for k in ks] for xy in pts])  # (npts, nk, 2)
			Me = np.einsum('q,qka,qla->kl',wts,Psi,Psi)
			for a,ka in enumerate(ks):
				for b,kb in enumerate(ks):
					Mr.append(ka); Mc.append(kb); Md.append(Me[a,b])
			# sanity: grad phi = sum (E y) psi at a few points
			for xy in pts[:2]:
				for g in gs[:3]:
					gp = grad_phi(g,xy)
					col = E[:,cols[canon(g)]].toarray().ravel()
					rec = sum(col[k]*psi(keys[k],xy) for k in np.nonzero(col)[0])
					check = max(check,np.abs(gp-rec).max())
	MW = sparse.coo_matrix((Md,(Mr,Mc)),shape=(len(rows),len(rows))).toarray()
	MW = (MW+MW.T)/2
	build.wmin = wmin
	if noise:
		# repeated (row, col) pairs: several ghost/periodic copies share a canonical column
		build.Q = sparse.coo_matrix((Qd,(Qr,Qc)),shape=(2*nq,len(cols))).tocsr()
	return E.toarray(),MW,Cc,check,keys,starts,cols

if __name__ == '__main__':
	for rtype,rname in meshes:
		for dofloc,ords in (('xside',[2,1]),('yside',[1,2])):
			t0 = time.time()
			with contextlib.redirect_stdout(io.StringIO()):
				var = SingleComponentVariable(N,2,dofloc,rtype,rname,None,ords,zigzag=True)
				op = var.setup_laplace()
			C = var.constraints.spC.toarray()
			A = C.T@op.spA.toarray()@C
			A = (A+A.T)/2
			E,MW,Cc,check,keys,_,_ = build(var)
			G = E@Cc
			R = G.T@MW@G
			wM = np.linalg.eigvalsh(MW)
			wA = np.linalg.eigvalsh(A)
			sv = np.linalg.svd(G,compute_uv=False)
			print('== {} {} {} {} N={} ({:.0f}s)'.format(dofloc,ords,rtype,rname,N,time.time()-t0))
			print('   E: {} x {} (+-1 per derivative), psi functions per level: {}'.format(
				E.shape[0],E.shape[1],{L: sum(1 for k in keys if k[0] == L) for L in (0,1)}))
			print('   grad phi = sum (E y) psi (pointwise):  {:.1e}'.format(check))
			print('   M_W: min eig {:.2e} (SPD?), max {:.2e}'.format(wM.min(),wM.max()))
			print('   || A - G^T M_W G || / ||A|| = {:.1e}'.format(np.abs(A-R).max()/np.abs(A).max()))
			print('   kernel of G = E C: dim {} (constants only = 1)'.format(int(np.sum(sv < 1e-10*sv.max()))+max(0,G.shape[1]-G.shape[0])))
