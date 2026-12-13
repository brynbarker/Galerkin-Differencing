import numpy as np
try:
	import krylov # optional (only in a commented-out solver)
except ImportError:
	krylov = None
import matplotlib.pyplot as plt
from scipy import linalg as scla
import scipy.sparse.linalg as sla
from general_solve.element import PseudoElement
from general_solve.differential_operators import *
from general_solve.variable import SingleComponentVariable, MultiComponentVariable
from general_solve.shape_functions import *

def gauss(f,a,b,c,d,n):
	xmid, ymid = (a+b)/2, (c+d)/2
	xscale, yscale = (b-a)/2, (d-c)/2
	[p,w] = np.polynomial.legendre.leggauss(n)
	outer = 0.
	for j in range(n):
		inner = 0.
		for i in range(n):
			inner += w[i]*f(xscale*p[j]+xmid,yscale*p[i]+ymid)
		outer += w[j]*inner
	return outer*xscale*yscale

class Pressure(SingleComponentVariable):
	def __init__(self,N,dim=2,dofloc='cell',
			  rtype='uniform',rname=None,var=None,
			  ords=[0,0],qpn=None,zigzag=False):
		if qpn is None: qpn = max(ords)+2
		super().__init__(N,dim,dofloc,rtype,rname,var,ords,qpn,zigzag=zigzag)

		# self.mesh.view()

	def compute_divergence(self,l_dphivals,local_test_size,
						global_test_sizes,el_map):
		self.div_op = self.setup_divergence(
							  l_dphivals,el_map,
							  local_test_size,global_test_sizes)
		# self.div_op = DivergenceOperator(self.mesh,self.integrator,
								#    l_dphivals,el_map,test_size)
		# self.div_op._build_system()

	def compute_errors(self,P):
		err = self.error(P) # (L2, L1, Linf)
		self.L2_err = err[0]
		self.Linf_err = err[2]
		return err[0],err[2]


class Velocity(MultiComponentVariable):
	def __init__(self, N, dim=2, doflocs=['xside','yside'], 
			  rtype='uniform', rname=None, 
			  vars=[None,None], ords=[1,0], qpn=None,mu=1,zigzag=False):
		if qpn is None: qpn = max(ords)+1
		super().__init__(N, dim, doflocs, 
				   rtype, rname, vars, ords, qpn, zigzag=zigzag)
		# self.u.mesh.view()
		# self.v.mesh.view()

		self.spC = sparse.bmat(np.array(
			[[self.u.constraints.spC,None],
			 [None,self.v.constraints.spC]]),
			 format='csc')

		self.lap_u_op = self.u.setup_laplace()
		self.lap_v_op = self.v.setup_laplace()

	def compute_errors(self,U,V):
		# variable.error returns (L2, L1, Linf)
		u_err = self.u.error(U)
		v_err = self.v.error(V)
		self.L2_err = np.sqrt(u_err[0]**2+v_err[0]**2)
		self.Linf_err = max(u_err[2],v_err[2])
		return [u_err[0],v_err[0]],[u_err[2],v_err[2]]


class StokesFlow:
	def __init__(self,N,dim=2,rtype='uniform',
				 rname=None,vars=[None,None,None],
				 ords=None,ord=1,qpn=None,mu=1,zigzag=True):
		if ords is None:
			ords = [ord,ord-1,ord-1]
		self.zero = 0 in ords
		if qpn is None: qpn = max(ords)+1
		self.N = N
		self.dim = dim
		self.pressure = Pressure(N,dim,qpn=qpn,rtype=rtype,
						   rname=rname,var=vars[-1],
						   ords=[ords[-1],ords[-1]],zigzag=zigzag)
		self.velocity = Velocity(N,dim,qpn=qpn,rtype=rtype,
						   rname=rname,vars=vars[:-1],
						   ords=ords[:-1],mu=mu,zigzag=zigzag)
		
		self.components = [self.velocity.u,self.velocity.v,self.pressure]

		self._setup_coupling()
		self._setup_operators()
		self._setup_system()
		self.F = None

	def _build_force(self,forces):
		if self.F is not None:
			return 

		myFs = []
		vars = [self.velocity.u,self.velocity.v]
		for var,ffunc in zip(vars,forces):
			for patch in var.mesh.patches:
				num_dofs = len(patch.dofs)
				F = np.zeros(num_dofs)

				for e in patch.elements.values():
					vals = var.integrator.element_load(e,ffunc)
					for dof,val in zip(e.dof_list,vals):
						F[dof.ID] += val
				myFs.append(F)

		# add rhs for second line of equation (0)
		myFs.append(np.zeros(self.sizes[-1]))
		self.F = np.hstack(myFs)

	def _setup_coupling(self):
		usize = [len(p.dofs) for p in self.velocity.u.mesh.patches]
		vsize = [len(p.dofs) for p in self.velocity.v.mesh.patches]
		psize = [len(p.dofs) for p in self.pressure.mesh.patches]
		self.sizes = [sum(usize),sum(vsize),sum(psize)]
		self.full_sizes = [usize,vsize,psize]
		self.test_sizes = psize

		self.C_sizes = [len(self.velocity.u.constraints.true_dofs),
				  		len(self.velocity.v.constraints.true_dofs),
						len(self.pressure.constraints.true_dofs)]


		# divergence over the common refinement of the pressure and
		# velocity subsections (see divergence.py)
		from general_solve import divergence
		self.divergence = divergence.assemble(self.pressure,
							self.velocity.u,self.velocity.v)


	def _split_vec(self,vec):
		if vec.size == sum(self.sizes):
			uv_split = self.sizes[0]
			vp_split = sum(self.sizes[:-1])
		else:
			uv_split = self.C_sizes[0]
			vp_split = sum(self.C_sizes[:-1])


		U = vec[:uv_split]
		V = vec[uv_split:vp_split]
		P = vec[vp_split:]
		return [U,V,P]


	def _merge_vec(self,vecs):
		full_size = sum([v.size for v in vecs])
		if full_size == sum(self.sizes):
			vec = np.zeros(sum(self.sizes))
			uv_split = self.sizes[0]
			vp_split = sum(self.sizes[:-1])
		else:
			vec = np.zeros(sum(self.C_sizes))
			uv_split = self.C_sizes[0]
			vp_split = sum(self.C_sizes[:-1])

		vec[:uv_split] = vecs[0].flatten()
		vec[uv_split:vp_split] = vecs[1].flatten()
		vec[vp_split:] = vecs[2].flatten()
		return vec

	def _setup_operators(self):
		self.laplace = sparse.bmat(np.array(
			[[self.velocity.lap_u_op.spA, None],
			 [None, self.velocity.lap_v_op.spA]]),
			 format='csc')

	def _setup_system(self):
		# build constraint matrix
		self.C = sparse.bmat(np.array(
			[[self.velocity.spC,None],
			 [None,self.pressure.constraints.spC]]),
			format='csc')

		self.A = sparse.bmat(np.array(
			[[self.laplace,self.divergence.T],
			 [self.divergence, None]]),
			 format='csc')

		self.sys = self.C.T @ self.A @ self.C

		zlist = [self.velocity.u.Z.T,
			  	 self.velocity.v.Z.T,
				 self.pressure.Z.T]
		Z = np.hstack(zlist).T
		self.mean_values = [sum(z.flatten()) for z in zlist]
		self.zTc = self.C.T.dot(Z)


		return

		# need to take care of the nullspace

	def _compute_mac_null_projection(self,vecs):
		new_vecs = []
		vars = [self.velocity.u,self.velocity.v]
		for comp in range(2):
			vec = vecs[comp]
			var = vars[comp]
			levels = np.split(vec,np.array([var.mesh.dof_id_shift]))
			projections = []

			for p_id,level in enumerate(levels):
				if len(level) > 0:
					p = var.mesh.patches[p_id]
					sum_arr = p.col_sum if comp else p.row_sum
					count_vec = p.col_counts if comp else p.row_counts

					sums = sum_arr @ level

					means = sums / count_vec

					proj = sum_arr.T @ means
					projections.append(level-proj)

			new_vecs.append(np.hstack(projections))

		new_vecs.append(vecs[-1])
		return new_vecs				

	def solve(self,forces,disp=True,err_only=True):
		self._build_force(forces)

		rhs = self.C.T.dot(self.F)
		l_rhs = self._split_vec(rhs)

		self.ns_ops = []
		for i in range(3):
			
			f_proj = sum(l_rhs[i])/l_rhs[i].size

			# check for nonzero projections into nullspace
			if abs(f_proj) > 1e-12: 
				l_rhs[i] = l_rhs[i] - f_proj

		if self.zero:
			for i,comp in enumerate(self.components[:-1]):
				self.ns_ops.append(comp.constraints.construct_null_space())
				for v in self.ns_ops[-1]:
					l_rhs[i] -= (v @ l_rhs[i]) * v

		self.rhs = self._merge_vec(l_rhs)

		# self.x_star, info = krylov.gmres(self.sys,self.rhs)
		# self.x_star = np.linalg.solve(self.sys.todense(),rhs)
		self.x_star, conv = sla.gmres(self.sys,self.rhs,rtol=1e-14)
		assert conv==0

		l_x = self._split_vec(self.x_star)
		l_zTc = self._split_vec(self.zTc)
		for i in range(3):
			alpha = (l_zTc[i].T@l_x[i]) / self.mean_values[i]
			print('alpha',alpha)
			l_x[i] = l_x[i] - alpha

		self.x = self._merge_vec(l_x)

		sol_vec = self.C.dot(self.x)
		[U,V,P] = self._split_vec(sol_vec)
		self.sol_vecs = [U,V,P]
		self.sol_vec=sol_vec

		vel_L2_errs, vel_Linf_errs = self.velocity.compute_errors(U,V)
		pr_L2, pr_Linf = self.pressure.compute_errors(P)
		

		if disp:
			print('L2 Errors:\tVelocity: {}\tPressure: {}'.format(round(self.velocity.L2_err,5),round(pr_L2,5)))
			print('Linf Errors:\tVelocity: {}\tPressure: {}'.format(round(self.velocity.Linf_err,5),round(pr_Linf,5)))
			if not err_only:
				self.view_sol([U,V,P],err=True)
		
		

	def view_sol(self,vecs,err=False,true_list=None):

		self.velocity.u.vis_dof_sol(vecs[0],err,true_list)
		self.velocity.v.vis_dof_sol(vecs[1],err,true_list)
		self.pressure.vis_dof_sol(vecs[2],err,true_list)

	def get_dof(self,full_system_index):
		vec_length = sum(self.sizes[:-1])
		if full_system_index < self.sizes[0]:
			comp = 0
			dof = self.velocity.u.constraints.get_dof(full_system_index)
		elif full_system_index < vec_length:
			comp = 1
			dof = self.velocity.v.constraints.get_dof(
				full_system_index-self.sizes[0])
		else:
			comp = 2
			dof = self.pressure.constraints.get_dof(
				full_system_index-vec_length)
		return dof,comp

	def test_laplace(self,u=None,f=None):
		if u is None or f is None:
			u =	lambda x,y:	x**4+y**4
			f =	lambda x,y:	12*x**2+12*y**2

		err0 = self.velocity.u.solve_laplace_truncation(u,f)
		err1 = self.velocity.v.solve_laplace_truncation(u,f)
		return (err0,err1)

	def test_divergence(self,uv=None,f=None):
		if uv is None or f is None:
			u = lambda x,y: np.sin(2*np.pi*y)+x**3
			v = lambda x,y: np.cos(2*np.pi*x)+y**3
			f0 = lambda x,y: 3*x**2
			f1 = lambda x,y: 3*y**2
		else:
			u,v = uv
			f0,f1 = f
		errs = self.pressure.solve_div_truncation(
				[self.velocity.u,self.velocity.v],[u,v],[f0,f1])
		return errs

	def test_operators(self):
		def res(errs):
			if errs[0]<1e-12 and errs[1]<1e-12:
				return 'Passed'
			return 'Failed'
		test_names = ['Laplace','Divergence']
		tests = [self.test_laplace,self.test_divergence]
		for name,test in zip(test_names,tests):
			print('{} Test\t:   {}'.format(name,res(test())))

	def check_schur_null(self):

		vel_size = self.C_sizes[0]+self.C_sizes[1]
		p_size = self.C_sizes[-1]

		constrained_div = self.sys[vel_size:,:-p_size]
		constrained_lap = self.sys[:vel_size,:vel_size]
		
		dense_div, dense_lap = constrained_div.todense(), constrained_lap.todense()
		
		# return dense_div,dense_lap
		schur = dense_div @ scla.inv(dense_lap) @ dense_div.T
		ns_schur = scla.null_space(schur)
		n,m = ns_schur.shape
		print(n,m)
		true_list = self.pressure.constraints.true_dofs
		for vec in range(m):
			self.pressure.vis_dof_sol(ns_schur[:,vec],true_list=true_list)
		return schur
