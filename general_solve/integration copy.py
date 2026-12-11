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

def el_to_qpfunc(el,mpclass):
	if el.regular:
		return mpclass.maps['quad'][0]
	elif el.tri:
		return mpclass.maps['tri']

class Integrator:
	def __init__(self,qpn,dim,ords,dofloc):
		self.qpn = qpn
		self.dim = dim
		self.ords = ords
		self.prod = np.prod([ord+1 for ord in self.ords])
		self.map_class = get_map_class(dofloc)

		[p,w] = np.polynomial.legendre.leggauss(qpn)
		tri_qpn = min(self.qpn-1,6)
		[tri_p, tri_w] = bary_quad(tri_qpn)
		self.points = [p,tri_p]
		self.weights = [w,tri_w]
		self.qpn_cnt = [self.qpn, tri_qpn]
		self.W = np.array(w)

		chop = self.ords[0]+1
		total = (self.ords[0]+1)*(self.ords[1]+1)
		self.id_map = {ID:[int(ID/chop),ID%chop] for ID in range(total)}
		self.phi,self.dphi = shape_functions._get_phi_refs(self.ords,self.dim)

		self.quad_ref_eval_locs = {i:[] for i in range(4)}
		self._compute_quad_bounds()
		self._get_phi_and_dphi_vals()
		# self._get_k_vals()

	def _compute_quad_bounds(self):
		self.quad_bounds = [[-1,0,-1,0],
				[0,1,-1,0],[-1,0,0,1],[0,1,0,1]]

		self.quad_bounds_shifted = copy.deepcopy(self.quad_bounds)

	def _get_jac_vals(self):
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

				ops = [0,1,2,3] if key[0]=='q' else self.map_class.orient_ops
				for op in ops:
					jdet_loc_to_glob = lambda q0q1: local_to_global(qp_to_local(q0q1,op),op)
					jdet_qp_to_loc = lambda q0q1: qp_to_local(q0q1,op,j=1)
					jac_det_func = lambda q0q1: jdet_loc_to_glob(q0q1)*jdet_qp_to_loc(q0q1)

					jac_mat_func = lambda v0v1: local_to_transform(v0v1,op)
					jac_mat_wrap = lambda q0q1: qp_to_local(q0q1,op)

					jdet_vals = self._evaluate_func_at_qpoints(jac_det_func,tri=tri)
					jmat_vals = self._evaluate_func_on_qpoints(jac_mat_func,jac_mat_wrap,arr=3,tri=tri)

					self.jac_det_vals[key][side_id][op] = jdet_vals
					self.jac_mat_vals[key][side_id][op] = jmat_vals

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
					for test_id in range(self.prod):
						test_ind = self.id_map[test_id]

						phi_test = lambda x,y: self.phi(x,y,test_ind)
						dphi_test = lambda x,y: self.dphi(x,y,test_ind)

						vals = self._evaluate_func_at_qpoints(phi_test,wrap_func,tri=tri)
						phi_tmp.append(vals)

						dvals = self._evaluate_func_at_qpoints(dphi_test,wrap_func,arr=self.dim,tri=tri)
						dphi_tmp.append(dvals)
					self.phi_vals[key][side_id][op] = phi_tmp
					self.dphi_vals[key][side_id][op] = dphi_tmp
				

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
		fname = fpath+'div_spline_vals_p{}_qpn{}.pickle'.format(ord_string,self.qpn_cnt[tri])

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
		locs = np.zeros((self.qpn_cnt[tri],self.qpn_cnt[tri],self.dim))
		for j in range(self.qpn_cnt[tri]):
			for i in range(self.qpn_cnt[tri]):
				xinput = xscale * self.points[j] + xmid
				yinput = yscale * self.points[i] + ymid
				locs[i,j,:] = [xinput+xshft,yinput+yshft]
				# locs.append((xinput+xshft,yinput+yshft))
		return locs

	def _evaluate_func_on_line(self,func,bounds):
		a,b = bounds
		xmid = (a+b)/2
		xscale = (b-a)/2
		vals = np.zeros((self.qpn_cnt[tri]))
		for j in range(self.qpn_cnt[tri]):
			xinput = xscale * self.points[j] + xmid
			vals[j] = func(xinput)
		return vals

	def _evaluate_func_on_qpoints(self,func,wrap=None,arr=False,tri=0):
		if arr:
			vals = np.zeros((self.qpn_cnt[tri],self.qpn_cnt[tri],arr))
		else:
			vals = np.zeros((self.gq[tri],self.gq[tri]))
		for j in range(self.qpn_cnt[tri]):
			for i in range(self.qpn_cnt[tri]):
				xin, yin = self.points[tri][j], self.points[tri][i]
				if wrap is not None: 
					(xin,yin) = wrap(xin,yin)
				vals[i,j] = func(xin,yin)
		return vals

	def _evaluate_func_on_element(self,func,el,wrap=None):
		local_to_global = el.T
		qp_to_local = self.map_class[]
		all_vals = []
		for quad in self.quad_bounds:
			quad_bound = []
			for ind,diff in enumerate(lens):
				quad_bound.append(bounds[2*ind]+quad[2*ind]*diff)
				quad_bound.append(bounds[2*ind]+quad[2*ind+1]*diff)
			quad_vals = self._evaluate_func_at_points(func,quad_bound,wrap=wrap)
			all_vals.append(quad_vals)
		return all_vals

	def _compute_k_product_integral(self,vals0,vals1,ABC,jdets,shape):
		n,m,_ = vals0.shape
		prod = np.zeros((n,m))
		for ii in range(n):
			for jj in range(m):
				prod[ii,jj] += ABC[0]*vals0[ii,jj][0]*vals1[ii,jj][0]
				prod[ii,jj] += ABC[1]*vals0[ii,jj][0]*vals1[ii,jj][1]
				prod[ii,jj] += ABC[1]*vals0[ii,jj][1]*vals1[ii,jj][0]
				prod[ii,jj] += ABC[2]*vals0[ii,jj][1]*vals1[ii,jj][1]
		return self._compute_product_integral(prod,jdet=jdets,tri=shape)

	def _compute_product_integral(self,vals0,vals1=1,jdet=1,scale=1,tri=0):
		return (vals0*vals1*jdet) @ self.W[tri] @ self.W[tri] * scale

	def _compute_error_integral(self,vals0,vals1,volume=1,p=2,prev_val=0,jdet=1,tri=0):
		diff = abs(vals0-vals1)
		if p == "inf":
			new_max = max(diff.flatten())
			return max(prev_val,new_max)
		if self.dim == 2:
			scale = volume / 4
			new_val = (diff**p*jdet)@ self.W[tri] @ self.W[tri] * scale
			return prev_val + new_val
		if self.dim == 3:
			scale = volume / 8
			return (diff**2)@ self.W[tri] @ self.W[tri] @ self.W[tri] * scale
