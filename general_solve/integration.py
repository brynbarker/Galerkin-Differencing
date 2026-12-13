import os
import numpy as np
import pickle
import copy
from general_solve import shape_functions
from general_solve import globals
from general_solve.integration_mappings import CellMaps,SideMaps
from general_solve.barycentric_quadrature import get_quad_pts as bary_quad

def get_map_class(dofloc):
	if dofloc == 'cell':
		my_map_class = CellMaps()
	else:
		my_map_class = SideMaps(dofloc)
	return my_map_class

def get_el_key(el):
	'''integration map key for an element (see integration_mappings maps dict)'''
	key = getattr(el,'int_key',None)
	if key is not None:
		return key
	if el.regular:
		return 'quad'
	if el.tri:
		return 'tri'
	return 'trap'

def test_inds(ords,key,op):
	'''shape-function reference indices (i,j) (i: y, j: x), in the order of
	an element's dof list. A triangle's dofs are the union of the stencils
	at its own index and at ind_shift (one row below for map types 0/2,
	one column left for 1/3), so one of its index ranges starts at -1.'''
	rows = range(ords[1]+1)
	cols = range(ords[0]+1)
	if key == 'tri':
		if op in [0,2]:
			rows = range(-1,ords[1]+1)
		else:
			cols = range(-1,ords[0]+1)
	return [(i,j) for i in rows for j in cols]

def is_warped(el):
	return getattr(el,'warp',None) is not None or getattr(el,'warp2',None) is not None

def warp_eval(warp,u):
	'''(s, ds/du, d, dd/du) of a warped square at normal input u'''
	spans = warp['spans']
	m = int(np.floor(u))
	m = min(max(m,min(spans)),max(spans))
	sp,dsp,dp,ddp = spans[m]
	return sp(u),dsp(u),dp(u),ddp(u)

def warp_u(warp,nu_n):
	'''normal input u with u + d(u) = nu_n (local normal coordinate)'''
	u = nu_n
	for _ in range(50):
		s_,ds_,d_,dd_ = warp_eval(warp,u)
		step = (u+d_-nu_n)/(1+dd_)
		u -= step
		if abs(step) < 1e-15:
			break
	return u

def warp_inputs(warp,nu,rho):
	'''shape-function input (xi,eta) of a warped square at local (nu,rho)'''
	n = warp['n']
	nu_n,nu_t = (nu,rho) if n == 0 else (rho,nu)
	u = warp_u(warp,nu_n)
	t = nu_t-warp_eval(warp,u)[0]
	return (u,t) if n == 0 else (t,u)

def element_inds(el,ords):
	'''reference indices of the dofs of el, in dof_list order'''
	warp = getattr(el,'warp',None)
	if warp is not None:
		return warp['inds']
	return test_inds(ords,get_el_key(el),getattr(el,'map_type',0) or 0)

class Integrator:
	def __init__(self,qpn,dim,ords,dofloc):
		self.qpn = qpn
		self.dim = dim
		self.ords = ords
		self.prod = np.prod([ord+1 for ord in self.ords])
		self.map_class = get_map_class(dofloc)

		[p,w] = np.polynomial.legendre.leggauss(qpn)
		tri_qpn = min(self.qpn-1,6)
		if tri_qpn == 3:
			# the degree-3 rule (Strang-Fix, 4 points) has a negative centroid
			# weight (-0.5625), so element stiffness matrices need not be
			# semidefinite; the 6-point degree-4 rule has positive weights
			tri_qpn = 4
		tri_w, tri_p = bary_quad(tri_qpn) # returns (weights, [alphas, betas])
		self.points = [p,tri_p]
		self.weights = [w,tri_w]
		self.qpn_cnt = [self.qpn, len(tri_w)] # gauss pts per dim, total tri pts
		self.W = np.array(w)

		chop = self.ords[0]+1
		total = (self.ords[0]+1)*(self.ords[1]+1)
		self.id_map = {ID:[int(ID/chop),ID%chop] for ID in range(total)}
		self.phi,self.dphi = shape_functions._get_phi_refs(self.ords,self.dim)

		self.quad_ref_eval_locs = {i:[] for i in range(4)}
		self._compute_quad_bounds()
		self._get_phi_and_dphi_vals()
		self._get_jac_vals()
		self._get_ref_matrices()

	def _compute_quad_bounds(self):
		self.quad_bounds = [[-1,0,-1,0],
				[0,1,-1,0],[-1,0,0,1],[0,1,0,1]]

		self.quad_bounds_shifted = copy.deepcopy(self.quad_bounds)

	def _ops(self,key):
		'''the op values of a key: quadrant id for squares, map type otherwise'''
		return [0,1,2,3] if key[0]=='q' else self.map_class.orient_ops

	def _get_jac_vals(self):
		'''per subsection, at the quadrature points, for h=1:
		jac_det_vals: |det dT/dlocal| * |det d local/d qp|
		jac_mat_vals: metric (G00,G01,G11) with grad_x phi . grad_x psi =
		              g_phi^T G g_psi / h^2 (g = gradient in shape-function input)'''
		self.jac_det_vals = {}
		self.jac_mat_vals = {}
		key_ops = ['tri','trap','quad','qin','qout']
		for key in key_ops:
			local_to_global = self.map_class.Jdets[key]
			local_to_transform = self.map_class.JKs[key]
			self.jac_det_vals[key] = {}
			self.jac_mat_vals[key] = {}
			sub_count = len(self.map_class.maps[key])
			for side_id in range(sub_count):
				qp_to_local = self.map_class.maps[key][side_id]
				tri = self.map_class.shape[key][side_id]
				self.jac_det_vals[key][side_id] = {}
				self.jac_mat_vals[key][side_id] = {}
				for op in self._ops(key):
					def jac_det_func(q0,q1,op=op,qp_to_local=qp_to_local):
						local = qp_to_local((q0,q1),op)
						return local_to_global(local,op)*qp_to_local((q0,q1),op,j=1)
					def jac_mat_func(q0,q1,op=op,qp_to_local=qp_to_local):
						out = local_to_transform(qp_to_local((q0,q1),op),op)
						A,B,C = out[:3]
						scale = out[3] if len(out) > 3 else 1
						return (scale*A,scale*B/2,scale*C)
					self.jac_det_vals[key][side_id][op] = self._evaluate_func_on_qpoints(jac_det_func,tri=tri)
					self.jac_mat_vals[key][side_id][op] = self._evaluate_func_on_qpoints(jac_mat_func,arr=3,tri=tri)

	def _get_phi_and_dphi_vals(self):
		self.phi_vals = {}
		self.dphi_vals = {}
		key_ops = ['tri','trap','quad','qin','qout']
		for key in key_ops:
			local_to_input = self.map_class.wrappers[key]
			self.phi_vals[key] = {}
			self.dphi_vals[key] = {}
			sub_count = len(self.map_class.maps[key])
			for side_id in range(sub_count):
				qp_to_local = self.map_class.maps[key][side_id]
				tri = self.map_class.shape[key][side_id]
				self.phi_vals[key][side_id] = {}
				self.dphi_vals[key][side_id] = {}

				for op in range(4):
					wrap_func = lambda q0q1: local_to_input(qp_to_local(q0q1,op),op)
					phi_tmp,dphi_tmp = [],[]
					for test_ind in self.test_inds(key,op):

						phi_test = lambda x,y: self.phi(x,y,test_ind)
						dphi_test = lambda x,y: self.dphi(x,y,test_ind)

						vals = self._evaluate_func_on_qpoints(phi_test,wrap_func,tri=tri)
						phi_tmp.append(vals)

						dvals = self._evaluate_func_on_qpoints(dphi_test,wrap_func,arr=self.dim,tri=tri)
						dphi_tmp.append(dvals)
					self.phi_vals[key][side_id][op] = phi_tmp
					self.dphi_vals[key][side_id][op] = dphi_tmp
				

	def test_inds(self,key,op):
		return test_inds(self.ords,key,op)

	def _flat_weights(self,tri):
		'''quadrature weights flattened like _evaluate_func_on_qpoints output'''
		w = self.weights[tri]
		if tri:
			return 0.5*np.asarray(w)
		return np.outer(w,w).flatten()

	def _get_ref_matrices(self):
		'''reference (h=1) element matrices per subsection:
		k_ref = int grad phi_a . grad phi_b, m_ref = int phi_a phi_b,
		z_ref = int phi_a. Physical: K = k_ref, M = h^2 m_ref, Z = h^2 z_ref (2D)'''
		self.k_ref,self.m_ref,self.z_ref = {},{},{}
		for key in self.phi_vals:
			self.k_ref[key],self.m_ref[key],self.z_ref[key] = {},{},{}
			for side_id in self.phi_vals[key]:
				tri = self.map_class.shape[key][side_id]
				wq = self._flat_weights(tri)
				self.k_ref[key][side_id],self.m_ref[key][side_id],self.z_ref[key][side_id] = {},{},{}
				for op in self._ops(key):
					jw = self.jac_det_vals[key][side_id][op].flatten()*wq
					G = self.jac_mat_vals[key][side_id][op].reshape(-1,3)
					phi = np.array([v.flatten() for v in self.phi_vals[key][side_id][op]])
					dphi = np.array([v.reshape(-1,2) for v in self.dphi_vals[key][side_id][op]])
					gx,gy = dphi[...,0],dphi[...,1]
					K = (gx*G[:,0]*jw) @ gx.T + (gx*G[:,1]*jw) @ gy.T \
						+ (gy*G[:,1]*jw) @ gx.T + (gy*G[:,2]*jw) @ gy.T
					self.k_ref[key][side_id][op] = K
					self.m_ref[key][side_id][op] = (phi*jw) @ phi.T
					self.z_ref[key][side_id][op] = phi @ jw

	### element level api: works for squares, trapezoids and triangles ###

	def active_subsections(self,el):
		'''(key,side_id,op) of the subsections of el that are in its patch
		(el.quads flags the subsections, in _subsections order)'''
		subs = self._subsections(el)
		act = getattr(el,'quads',None)
		if act is None:
			return subs
		assert len(act) == len(subs), 'element support flags do not match its subsections'
		return [sub for sub,a in zip(subs,act) if a]

	def _check_size(self,el,mat):
		assert mat.shape[0] == len(el.dof_list), \
			'{} has {} dofs but its shape function table has {}'.format(
				type(el).__name__,len(el.dof_list),mat.shape[0])

	def element_matrix(self,el,kind='k'):
		'''local matrix over the dofs of el: 'k' stiffness, 'm' mass'''
		if is_warped(el):
			return self._warp_matrix(el,kind)
		table = self.k_ref if kind == 'k' else self.m_ref
		scale = 1 if kind == 'k' else el.h**self.dim
		mat = 0
		for key,side_id,op in self.active_subsections(el):
			mat = mat + table[key][side_id][op]
		mat = np.atleast_2d(mat)*scale
		self._check_size(el,mat)
		return mat

	def element_phi_integrals(self,el):
		'''int_el phi_a for every dof of el'''
		if is_warped(el):
			pts,wts,phi,grad = self._warp_quad(el)
			return phi @ wts*el.h**self.dim
		vec = 0
		for key,side_id,op in self.active_subsections(el):
			vec = vec + self.z_ref[key][side_id][op]
		return np.atleast_1d(vec)*el.h**self.dim

	def _subsection_func_vals(self,func,el,key,side_id,op):
		qp_to_local = self.map_class.maps[key][side_id]
		tri = self.map_class.shape[key][side_id]
		wrap = lambda q: el.T(qp_to_local(q,op))
		return self._evaluate_func_on_qpoints(func,wrap,tri=tri).flatten()

	def element_load(self,el,func):
		'''int_el func phi_a for every dof of el'''
		if is_warped(el):
			pts,wts,phi,grad = self._warp_quad(el)
			fv = np.array([func(*xy) for xy in self._warp_xy(el,pts)])
			return phi @ (fv*wts)*el.h**self.dim
		vec = 0
		for key,side_id,op in self.active_subsections(el):
			tri = self.map_class.shape[key][side_id]
			jw = self.jac_det_vals[key][side_id][op].flatten()*self._flat_weights(tri)
			fv = self._subsection_func_vals(func,el,key,side_id,op)
			phi = np.array([v.flatten() for v in self.phi_vals[key][side_id][op]])
			vec = vec + phi @ (fv*jw)
		vec = np.atleast_1d(vec)*el.h**self.dim
		assert vec.size == len(el.dof_list)
		return vec

	def element_errors(self,el,func,coefs,prev=(0,0,0)):
		'''accumulate (L2^2, L1, Linf) of func - sum_a coefs[a] phi_a over el'''
		l2,l1,linf = prev
		coefs = np.asarray(coefs)
		if is_warped(el):
			pts,wts,phi,grad = self._warp_quad(el)
			jw = wts*el.h**self.dim
			fv = np.array([func(*xy) for xy in self._warp_xy(el,pts)])
			diff = np.abs(fv - coefs @ phi)
			return l2+np.sum(diff**2*jw),l1+np.sum(diff*jw),max(linf,diff.max())
		for key,side_id,op in self.active_subsections(el):
			tri = self.map_class.shape[key][side_id]
			jw = self.jac_det_vals[key][side_id][op].flatten()*self._flat_weights(tri)*el.h**self.dim
			fv = self._subsection_func_vals(func,el,key,side_id,op)
			phi = np.array([v.flatten() for v in self.phi_vals[key][side_id][op]])
			diff = np.abs(fv - coefs @ phi)
			l2 += np.sum(diff**2*jw)
			l1 += np.sum(diff*jw)
			linf = max(linf,diff.max())
		return l2,l1,linf

	def _input_coords(self,el,xy):
		'''shape-function input coordinates of the physical point xy on el'''
		key = get_el_key(el)
		local = el.Tinv(xy)
		if is_warped(el):
			return warp_inputs(el.warp,*local)[:2]
		if key in ['quad','qin','qout']:
			return local
		return self.map_class.wrappers[key](local,el.map_type)

	def _warp_xy(self,el,pts):
		'''physical points of a warped element's quadrature points'''
		if getattr(el,'warp2',None) is not None:
			return pts
		return [el.T(q) for q in pts]

	def element_phi_at(self,el,xy):
		'''values at xy of the shape functions of the dofs of el'''
		if getattr(el,'warp2',None) is not None:
			from general_solve import warp2d
			return warp2d.element_phi_at(el,xy)
		xi,eta = self._input_coords(el,xy)
		return np.array([self.phi(xi,eta,ind) for ind in element_inds(el,self.ords)])

	def element_sample_point(self,el):
		'''a point inside an active subsection of el'''
		key,side_id,op = self.active_subsections(el)[0]
		tri = self.map_class.shape[key][side_id]
		ctr = (1/3,1/3) if tri else (0,0)
		return el.T(self.map_class.maps[key][side_id](ctr,op))

	### warped squares (see warp.py): eta = rho - s(nu) (axis 1) or
	### xi = nu - s(rho) (axis 0); knot lines are the curves rho = m + s(nu)

	def _warp_pieces(self,warp,a0,a1,b0,b1,gp,gw):
		'''quadrature on the local rectangle (normal [a0,a1]) x (tangential
		[b0,b1]) of a warped square, in (u, v): u the normal input, v the
		tangential local coordinate. Split at knots u = m and along the knot
		lines v = k + s(u), so the integrand is a polynomial on each piece.
		returns u, v, local normal coordinate, weights (local area measure)'''
		ua,ub = warp_u(warp,a0),warp_u(warp,a1)
		cuts = {ua,ub}|{float(m) for m in range(int(np.ceil(ua)),int(np.floor(ub))+1) if ua < m < ub}
		ks = set()
		for m,(sp,dsp,dp,ddp) in warp['spans'].items():
			lo,hi = max(ua,m),min(ub,m+1)
			if hi <= lo:
				continue
			sv = sp(np.linspace(lo,hi,51))
			kr = range(int(np.floor(b0-sv.max()))-1,int(np.ceil(b1-sv.min()))+2)
			ks |= set(kr)
			for k in kr:
				for c in (b0-k,b1-k):
					for r in (sp-c).roots:
						if abs(np.imag(r)) < 1e-12 and lo+1e-13 < np.real(r) < hi-1e-13:
							cuts.add(float(np.real(r)))
		cuts = sorted(cuts)
		U,V,NU,W = [],[],[],[]
		for a,b in zip(cuts[:-1],cuts[1:]):
			if b-a < 1e-13:
				continue
			mid = (a+b)/2
			smid = warp_eval(warp,mid)[0]
			curves = sorted(k for k in ks if b0+1e-13 < k+smid < b1-1e-13)
			bnds = [None]+curves+[None]
			uu = a+(b-a)*gp
			ev = np.array([warp_eval(warp,u) for u in uu])
			su,du,ddu = ev[:,0],ev[:,2],ev[:,3]
			for lo,hi in zip(bnds[:-1],bnds[1:]):
				lo_v = np.full_like(uu,b0) if lo is None else lo+su
				hi_v = np.full_like(uu,b1) if hi is None else hi+su
				for l in range(len(gp)):
					U.append(uu)
					V.append(lo_v+gp[l]*(hi_v-lo_v))
					NU.append(uu+du)
					W.append((b-a)*gw*gw[l]*(hi_v-lo_v)*(1+ddu))
		return [np.concatenate(z) for z in (U,V,NU,W)]

	def _warp_quad(self,el):
		'''cached for a warped square: local points (nu,rho), weights (local
		area measure), phi (ndof,npts), local gradients d/d(nu,rho) (ndof,npts,2)'''
		cache = getattr(el,'_warp_cache',None)
		if cache is not None:
			return cache
		if getattr(el,'warp2',None) is not None:
			from general_solve import warp2d
			return warp2d.element_quad(el)
		warp = el.warp
		n = warp['n']
		ng = self.qpn+2*max(self.ords)
		gp,gw = np.polynomial.legendre.leggauss(ng)
		gp,gw = (gp+1)/2,gw/2
		P,Wt,IN = [],[],[]
		for key,side_id,op in self.active_subsections(el):
			assert key == 'quad', 'warped squares with split subsections are not supported'
			c = np.array([self.map_class.maps[key][side_id](q,op) for q in [(-1,-1),(1,1)]])
			r0,r1 = sorted(c[:,n]) # normal local range
			t0,t1 = sorted(c[:,1-n]) # tangential local range
			U,V,NU,W = self._warp_pieces(warp,r0,r1,t0,t1,gp,gw)
			P.append(np.stack([NU,V],1) if n == 0 else np.stack([V,NU],1))
			IN.append(np.stack([U,V],1))
			Wt.append(W)
		pts,wts,UV = np.concatenate(P),np.concatenate(Wt),np.concatenate(IN)
		inds = element_inds(el,self.ords)
		phi = np.zeros((len(inds),len(pts)))
		grad = np.zeros((len(inds),len(pts),2))
		for k,(u,v) in enumerate(UV):
			s_,ds_,d_,dd_ = warp_eval(warp,u)
			t = v-s_
			xi,eta = (u,t) if n == 0 else (t,u)
			for a_id,ind in enumerate(inds):
				phi[a_id,k] = self.phi(xi,eta,ind)
				gx,gy = self.dphi(xi,eta,ind)
				gn,gt = (gx,gy) if n == 0 else (gy,gx)
				dn = (gn-ds_*gt)/(1+dd_)
				grad[a_id,k] = (dn,gt) if n == 0 else (gt,dn)
		el._warp_cache = (pts,wts,phi,grad)
		return el._warp_cache

	def _warp_matrix(self,el,kind):
		pts,wts,phi,grad = self._warp_quad(el)
		if kind == 'k':
			g0,g1 = grad[...,0],grad[...,1]
			mat = (g0*wts) @ g0.T + (g1*wts) @ g1.T
		else:
			mat = (phi*wts) @ phi.T*el.h**self.dim
		self._check_size(el,mat)
		return mat

	def _get_vals(self,k=True):
		lab = 'k' if k else 'm'
		ord_string = '{}{}'.format(self.ords[0],self.ords[1])
		fpath = os.path.join(os.path.dirname(os.getcwd()),'pickled')
		if not os.path.exists(fpath):
			fpath = os.path.join(os.path.dirname(os.getcwd()),'general_solve','pickled')
		if not os.path.exists(fpath):
			fpath = os.path.join(os.path.dirname(os.getcwd()),'Galerkin-Differencing','general_solve','pickled')
		print(fpath)

		if globals.LAG:
			fname = '{}_vals_p{}_qpn{}.pickle'.format(lab,ord_string,self.qpn)
		else:
			fname = '{}_spline_vals_p{}_qpn{}.pickle'.format(lab,ord_string,self.qpn)
		tri_fname = os.path.join(fpath,'tri_'+fname)
		trap_fname = os.path.join(fpath,'trap_'+fname)
		sq_fname = os.path.join(fpath,fname)
		fnames = {'tri':tri_fname,'trap':trap_fname,'quad':sq_fname}

		vals = {}
		key_ops = ['tri','trap','quad']
		for key in key_ops:
			try:
				with open(fnames[key],'rb') as handle:
					vals[key] = pickle.load(handle)
			except:
				vals[key] = {}
				size = self.prod
				sub_count = len(self.map_class.maps[key])
				for side_id in range(sub_count):
					tri = self.map_class.shape[key][side_id]
					vals[key][side_id] = {}

					for op in range(4):

						local = np.zeros((size,size))
						if k: jmat = self.jac_mat_vals[key][side_id][op]
						jdet = self.jac_det_vals[key][side_id][op]
						for i in range(size):
							for j in range(size):
								if k:
									dphi_i = self.dphi_vals[key][side_id][op][i]
									dphi_j = self.dphi_vals[key][side_id][op][j]
									val = self._compute_k_product_integral(dphi_i,dphi_j,
									                jmat,jdet,tri)
								else:
									phi_i = self.phi_vals[key][side_id][op][i]
									phi_j = self.phi_vals[key][side_id][op][j]
									val = self._compute_product_integral(phi_i,phi_j,
									                jdet=jdet,tri=tri)

								local[i,j] = val
								local[j,i] = val
						vals[key][side_id][op] = local
				with open(fnames[key],'wb') as handle:
					pickle.dump(vals,handle,protocol=pickle.HIGHEST_PROTOCOL)
		if k:
			self.k_vals = vals
		else:
			self.m_vals = vals

	def _get_div_vals(self,uv_dphi_vals,uv_size):
		pord = self.ords[0]
		ord_string = str(pord+1)+str(pord)+str(pord)

		fpath = os.path.join(os.path.dirname(os.getcwd()),'pickled/')
		fname = fpath+'div_spline_vals_p{}_qpn{}.pickle'.format(ord_string,self.qpn)

		if not os.path.exists(fpath):
			fpath = os.path.join(os.path.dirname(os.getcwd()),'general_solve','pickled')
		if not os.path.exists(fpath):
			fpath = os.path.join(os.path.dirname(os.getcwd()),'Galerkin-Differencing','general_solve','pickled')
		print(fpath)

		if globals.LAG:
			fname = 'div_vals_p{}_qpn{}.pickle'.format(ord_string,self.qpn)
		else:
			fname = 'div_spline_vals_p{}_qpn{}.pickle'.format(ord_string,self.qpn)
		
		tri_fname = os.path.join(fpath,'tri_'+fname)
		trap_fname = os.path.join(fpath,'trap_'+fname)
		sq_fname = os.path.join(fpath,fname)
		fnames = {'tri':tri_fname,'trap':trap_fname,'quad':sq_fname}

		vals = {0:{},1:{}}
		key_ops = ['tri','trap','quad']
		if ord_string == "100":
			quad_maps = {i:[i]*3 for i in range(4)}
		else:
			quad_maps = {0:[2,1,3],1:[3,0,2],2:[0,3,1],3:[1,2,0]}
		for key in key_ops:
			try:
				with open(fnames[key],'rb') as handle:
					vals[key] = pickle.load(handle)
			except:
				vals[0][key] = {}
				vals[1][key] = {}
				sub_count = len(self.map_class.maps[key])
				for side_id in range(sub_count):
					tri = self.map_class.shape[key][side_id]
					vals[0][key][side_id] = {}
					vals[1][key][side_id] = {}

					for op in range(4):
						jdet = self.jac_det_vals[key][side_id][op]
						u_id,v_id,p_id = quad_maps[op]
						local_pux = np.zeros((self.prod,uv_size))
						local_pvy = np.zeros((self.prod,uv_size))
						for i in range(self.prod):
							for j in range(uv_size):
								phi_i = self.phi_vals[key][side_id][op][i]

								dphi_j_x = uv_dphi_vals[0][key][side_id][u_id][j][:,:,0]
								pux_val = self._compute_k_product_integral(phi_i,dphi_j_x,
									                jdet=jdet,tri=tri)
								local_pux[i,j] = pux_val

								dphi_j_y = uv_dphi_vals[1][key][side_id][v_id][j][0:0:1]
								pvy_val = self._compute_k_product_integral(phi_i,dphi_j_y,
									                jdet=jdet,tri=tri)
								local_pvy[i,j] = pvy_val

						vals[0][key][side_id][p_id] = local_pux
						vals[1][key][side_id][p_id] = local_pvy
				with open(fnames[key],'wb') as handle:
					pickle.dump(vals,handle,protocol=pickle.HIGHEST_PROTOCOL)
		self.div_vals = vals


	def get_k_vals(self):
		try:
			return self.k_vals
		except:
			self._get_vals(k=True)
			return self.k_vals
			
	def get_m_vals(self):
		try:
			return self.m_vals
		except:
			self._get_vals(k=False)
			return self.m_vals
	
	def get_div_vals(self,uv_dphi_vals,uv_size):
		try:
			return self.div_vals
		except:
			self._get_div_vals(uv_dphi_vals,uv_size)
			return self.div_vals

	def get_quad_eval_locs(self,bounds,xshft,yshft):
		a,b,c,d = bounds
		xmid, ymid = (a+b)/2, (c+d)/2
		xscale, yscale = (b-a)/2, (d-c)/2
		locs = np.zeros((self.qpn,self.qpn,self.dim))
		for j in range(self.qpn):
			for i in range(self.qpn):
				xinput = xscale * self.points[j] + xmid
				yinput = yscale * self.points[i] + ymid
				locs[i,j,:] = [xinput+xshft,yinput+yshft]
				# locs.append((xinput+xshft,yinput+yshft))
		return locs

	def _evaluate_func_on_line(self,func,bounds):
		'''gauss points mapped to [a,b], returns shape (qpn,)'''
		a,b = bounds
		xmid = (a+b)/2
		xscale = (b-a)/2
		vals = np.zeros((self.qpn))
		for j in range(self.qpn):
			xinput = xscale * self.points[0][j] + xmid
			vals[j] = func(xinput)
		return vals

	def _qpoints(self,tri=0):
		'''yields (index, point) for the quadrature rule
		tri=0: tensor gauss on [-1,1]^2, index (i,j) with point (p[j],p[i])
		tri=1: barycentric rule on (0,0),(1,0),(0,1), index k with point (alpha_k,beta_k)'''
		if tri:
			alphas,betas = self.points[1]
			for k in range(self.qpn_cnt[1]):
				yield k,(alphas[k],betas[k])
		else:
			p = self.points[0]
			for j in range(self.qpn):
				for i in range(self.qpn):
					yield (i,j),(p[j],p[i])

	def _evaluate_func_on_qpoints(self,func,wrap=None,arr=False,tri=0):
		'''evaluate func(*pt) at the quadrature points of one subsection
		wrap: maps a quadrature point (tuple) to the func input (tuple)
		returns (qpn,qpn[,arr]) for gauss or (npts[,arr]) for triangles'''
		shape = (self.qpn_cnt[1],) if tri else (self.qpn,self.qpn)
		if arr:
			shape = shape+(arr,)
		vals = np.zeros(shape)
		for ind,pt in self._qpoints(tri):
			if wrap is not None:
				pt = wrap(pt)
			vals[ind] = func(*pt)
		return vals

	def _subsections(self,el):
		'''list of (key,side_id,op) integration subsections covering el,
		ordered like phi_vals[key][side_id][op]'''
		key = get_el_key(el)
		if key in ['quad','qin','qout']:
			side_id = getattr(el,'int_side',0)
			return [(key,side_id,op) for op in range(4)]
		sub_count = len(self.map_class.maps[key])
		return [(key,side_id,el.map_type) for side_id in range(sub_count)]

	def _evaluate_func_on_element(self,func,el):
		'''evaluate physical func(x,y) on every integration subsection of el
		quad pt --maps[key][side_id]--> local --el.T--> (x,y)'''
		all_vals = []
		for key,side_id,op in self._subsections(el):
			qp_to_local = self.map_class.maps[key][side_id]
			tri = self.map_class.shape[key][side_id]
			wrap = lambda q,qp_to_local=qp_to_local,op=op: el.T(qp_to_local(q,op))
			all_vals.append(self._evaluate_func_on_qpoints(func,wrap,tri=tri))
		return all_vals

	def _compute_k_product_integral(self,vals0,vals1,ABC,jdets,shape):
		A,B,C = ABC[...,0],ABC[...,1],ABC[...,2]
		x0,y0 = vals0[...,0],vals0[...,1]
		x1,y1 = vals1[...,0],vals1[...,1]
		prod = A*x0*x1 + B*x0*y1 + B*y0*x1 + C*y0*y1
		return self._compute_product_integral(prod,jdet=jdets,tri=shape)

	def _quad_sum(self,vals,tri=0):
		'''apply the quadrature weights; dunavant weights sum to 1, so scale
		by the reference triangle area 1/2'''
		w = self.weights[tri]
		if tri:
			return 0.5*(vals @ w)
		return vals @ w @ w

	def _compute_product_integral(self,vals0,vals1=1,jdet=1,scale=1,tri=0):
		return self._quad_sum(vals0*vals1*jdet,tri) * scale

	def _compute_error_integral(self,vals0,vals1,volume=1,p=2,prev_val=0,jdet=1,tri=0):
		diff = abs(vals0-vals1)
		if p == "inf":
			new_max = max(diff.flatten())
			return max(prev_val,new_max)
		new_val = self._quad_sum(diff**p*jdet,tri) * volume
		return prev_val + new_val
