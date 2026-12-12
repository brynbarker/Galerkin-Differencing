import math
import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from scipy import linalg as scla
from drawarrow import ax_arrow

from general_solve import globals
from general_solve.debug import matvis

class ConstraintOperator:
	def __init__(self,mesh,zz_fills=None,integrator=None):
		self.mesh = mesh
		self.integrator = integrator
		self.patches = mesh.patches
		self.dof_id_shift = len(self.patches[0].dofs)

		self.size = self.dof_id_shift+len(self.patches[1].dofs)
		self.Id = np.zeros(self.size)
		self.bpatch = []
		self.d_periodic = {}

		self.Cr = []
		self.Cc = []
		self.Cd = []

		self.null_space = None
		self.zz_ghost_list = []

		self._set_patches()
		self._setup_interface(zz_fills)
		self._setup_boundary()
		self._construct_matrix()

	def _global_dof_id(self,dof_id,p_id):
		# input dof id relative to patch NOT LOOKUP IDS
		if isinstance(dof_id,list):
			output = []
			for d_id in dof_id:
				output.append(self._global_dof_id(d_id,p_id))
			return output
		return dof_id + self.dof_id_shift*p_id

	def construct_null_space(self):
		if self.null_space is None:
			full_sum_arr,cut = self.mesh.collapse_null_space()
			sum_arr = full_sum_arr[:,self.true_dofs]
			if cut is not None:
				mid = np.sum(sum_arr[cut:-cut],axis=0)
				outside = np.sum(sum_arr,axis=0)-mid
				sum_arr = np.vstack((sum_arr,mid,outside))
			# print(sum_arr)
			# print(1/np.linalg.norm(sum_arr,axis=1))
			# print(sum_arr @ sum_arr.T)
			normed_sum_arr = sum_arr / np.sqrt(sum_arr.sum(axis=1).reshape((-1,1)))
			self.null_space = normed_sum_arr
			# print(normed_sum_arr)
		
			# print(normed_sum_arr.sum(axis=1))
			# print(normed_sum_arr.shape)
			# print((sum_arr.T@normed_sum_arr).shape)
			# avec = sum_arr @ normed_sum_arr.T
			# print(self.spC.shape)

			# self.null_space = np.eye(len(self.true_dofs)) - sum_arr @ normed_sum_arr.T
		return self.null_space



	def _local_dof_id(self,dof_id):
		# input dof id for full system NOT LOOKUP IDS
		if isinstance(dof_id,list):
			output = []
			for d_id in dof_id:
				output.append(self._local_dof_id(d_id))
			return output
		if dof_id >= self.dof_id_shift:
			return (dof_id-self.dof_id_shift,1)
		else:
			return (dof_id,0)

	def get_dof(self,dof_id): # this input is the dof id used in C
		local_id,p_id = self._local_dof_id(dof_id)
		return self.patches[p_id].get_dof(local_id)

	def _set_patches(self):

		self.gpatch = None
		self.ghost_list = []
		for p_id,p in enumerate(self.patches):
			if len(p.periodic_pairs)>0:
				self.bpatch.append(p_id)

				for key in p.periodic_pairs:
					key_ID = p.dofs[key].ID
					val = p.periodic_pairs[key]
					val_ID = p.dofs[val].ID
					global_key_ID,global_val_ID = self._global_dof_id([key_ID,val_ID],p_id)
					self.d_periodic[global_key_ID] = global_val_ID
					# self.d_periodic[p.dofs[key].ID] = p.dofs[val].ID

			if len(p.interface_ghosts) > 0:
				self.gpatch = p_id
				self.nongpatch = 1-p_id
				assert len(self.patches[1-p_id].interface_ghosts) == 0
				self.interface_points = p.interface_points
				ghost_list = [p.dofs[lookup_id].ID for lookup_id in p.interface_ghosts]
				self.ghost_list = self._global_dof_id(ghost_list,p_id)
		
		return

	def _setup_boundary(self):
		# for per_dof_id in self.d_periodic:
		for per_id in self.d_periodic:
			if self.Id[per_id] == 0:
				# skip if this is a interface already set up
				per_pair_id = self.d_periodic[per_id]
				# per_dof_id_pair = self.d_periodic[per_dof_id]
				# per_id,per_pair_id = self._global_dof_id([per_dof_id,per_dof_id_pair],self.bpatch)
				self.Cr.append(per_id)
				self.Cc.append(per_pair_id)
				self.Cd.append(1)
				self.Id[per_id] = 1
		return


	def _setup_zigzag_interface(self,zz_fills):
		zz_fill_ids = self._global_dof_id(zz_fills,0)

		zz_ghosts = self.patches[self.gpatch].zigzag_ghosts
		zz_ghost_ids = self._global_dof_id(zz_ghosts,1)

		zCr, zCc, zCd = [],[],[]

		if self.mesh.dofloc == 'xside':
			fill =  {0:zz_fill_ids[::2],
		   			 1:zz_fill_ids[1::2]}
			ghost = {0:zz_ghost_ids[::2],
					 1:zz_ghost_ids[1::2]}
		elif self.mesh.dofloc == 'yside':
			fill_split = int(len(zz_fill_ids)/2)
			fill = {0: zz_fill_ids[:fill_split],
		   			1: zz_fill_ids[fill_split:]}
			ghost_split = int(len(zz_ghost_ids)/2)
			ghost = {0: zz_ghost_ids[:ghost_split],
		   			1: zz_ghost_ids[ghost_split:]}

		for side_id in [0,1]:
			for ghost_index,ghost_id in enumerate(ghost[side_id]):
				fill_index = int((ghost_index+1)/2)
				fill_id = fill[side_id][fill_index]

				self.Id[ghost_id] = 1
				
				# ghost_dof = self.get_dof(ghost_id)
				# fill_dof = self.get_dof(fill_id)

				# el_list = list(ghost_dof.elements.values())
				# for el in el_list:
				# 	el.reassign_dof(ghost_dof,fill_dof)

				zCr.append(ghost_id)
				zCc.append(fill_id)
				zCd.append(1)

		self.zz_ghost_list = zz_ghost_ids

		return zCr, zCc, zCd


	def _canonical(self,global_id):
		return self.d_periodic.get(global_id,global_id)

	def _interface_edges(self):
		'''Gauss points on Gamma: every edge of an active fine-patch quadrant
		whose far side is not in the fine patch. Returns a list of
		(point, weight, outward normal, fine element).'''
		mesh,I = self.mesh,self.integrator
		p,w = I.points[0],I.weights[0]
		inside_fine = lambda q: mesh.loc_to_el([q[0]%1,q[1]%1])[1] > 0
		out = []
		for e in self.patches[1].elements.values():
			if not e.regular:
				continue
			hh = e.h/2
			for k,act in enumerate(e.quads):
				if not act:
					continue
				x0,y0 = e.x+hh*(k%2),e.y+hh*(k//2)
				edges = [((x0,y0),(x0+hh,y0),(0,-1)),((x0+hh,y0),(x0+hh,y0+hh),(1,0)),
						 ((x0,y0+hh),(x0+hh,y0+hh),(0,1)),((x0,y0),(x0,y0+hh),(-1,0))]
				for a,b,nrm in edges:
					a,b,nrm = np.array(a),np.array(b),np.array(nrm,float)
					mid = (a+b)/2
					if not all(0 <= c <= 1 for c in mid):
						continue
					if inside_fine(mid+1e-9*nrm):
						continue
					for t,wt in zip(p,w):
						q = a+(b-a)*(t+1)/2
						out.append((q,wt*hh/2,nrm,e))
		return out

	def _setup_trace_interface(self):
		'''fine ghost dofs from L2 trace matching on Gamma (see _interface_edges):
		ghosts = fine dofs with a nonzero trace on Gamma whose centers are not in
		the fine patch; minimize || u_fine - u_coarse ||_Gamma over the ghost
		values (minimum norm least squares). Periodic images are canonicalized.'''
		mesh,I = self.mesh,self.integrator
		shift = self.dof_id_shift
		pts = self._interface_edges()
		if len(pts) == 0:
			return

		# rows: sqrt(w) h^k (d_n^k u_fine - d_n^k u_coarse) at each Gauss point
		# of Gamma, k = 0..K-1 with K = number of fine ghost layers crossing
		# the line (p_n+1, or p_n when the line runs through fine dofs/knots). One-sided
		# derivatives: fine from the fine side, coarse from the coarse side,
		# each from samples inside a single polynomial piece.
		ords = mesh.refinement.ords
		hf = self.patches[1].h
		dof0 = next(iter(self.patches[1].dofs.values()))
		d0 = [dof0.x,dof0.y]
		def layers(q,axis):
			p = ords[axis]
			frac = ((q[axis]-d0[axis])/hf) % 1
			at_dof = min(frac,1-frac) < 1e-6
			# B-spline knots sit at the dof positions for every p (even p
			# carries the -1/2 reference offset, support [-1,2])
			return p if at_dof else p+1
		def deriv_weights(M,delta):
			t = 1e-9+delta*np.arange(M+1)
			Vinv = np.linalg.inv(np.vander(t,M+1,increasing=True))
			return t,[math.factorial(k)*Vinv[k] for k in range(M+1)]

		rows = [] # per row: dict canonical global id -> coefficient
		for q,wt,nrm,ef in pts:
			axis = int(np.argmax(np.abs(nrm)))
			K = layers(q,axis)
			M = ords[axis]
			t,W = deriv_weights(M,hf/(2*M+2))
			fvals,cvals = [],[] # per sample: dict id -> phi value
			for tj in t:
				for side,pid,out in [(-1,1,fvals),(1,0,cvals)]:
					x = q+side*tj*nrm
					e,sh = mesh.loc_to_el([x[0]%1,x[1]%1])
					assert (sh > 0) == (pid == 1), 'interface sample on the wrong patch at {}'.format(x)
					d = {}
					for dof,v in zip(e.dof_list,I.element_phi_at(e,x)):
						if abs(v) > 1e-14:
							g = self._canonical(dof.ID+(shift if pid else 0))
							d[g] = d.get(g,0)+v
					out.append(d)
			for k in range(K):
				r = {}
				for j in range(M+1):
					for g,v in fvals[j].items():
						r[g] = r.get(g,0)+(-1)**k*W[k][j]*v
					for g,v in cvals[j].items():
						r[g] = r.get(g,0)-W[k][j]*v
				rows.append((np.sqrt(wt)*hf**k,r))

		# ghosts: fine dofs whose support is not entirely on active fine
		# quadrants (support counted in quadrants, periodic images merged)
		full = 4*int(np.prod([o+1 for o in ords]))
		cover = {}
		for e in self.patches[1].elements.values():
			if not e.regular:
				continue
			for dof in e.dof_list:
				g = self._canonical(dof.ID+shift)
				cover[g] = cover.get(g,0)+sum(bool(q) for q in e.quads)
		ghosts = sorted(g for g,c in cover.items() if c < full)
		gindex = {g:k for k,g in enumerate(ghosts)}
		others = sorted({g for _,r in rows for g in r if g not in gindex and abs(r[g]) > 1e-12})
		oindex = {g:k for k,g in enumerate(others)}

		A = np.zeros((len(rows),len(ghosts)))
		B = np.zeros((len(rows),len(others)))
		for k,(sw,r) in enumerate(rows):
			for g,v in r.items():
				if g in gindex:
					A[k,gindex[g]] = sw*v
				elif g in oindex:
					B[k,oindex[g]] = -sw*v
		X = np.linalg.lstsq(A,B,rcond=None)[0] # ghosts = X @ others
		self.trace_residual = np.linalg.norm(A@X-B)/max(np.linalg.norm(B),1e-300)

		ghost_set = set(ghosts)
		self.ghost_list = list(ghosts)
		# every dof whose canonical id is a ghost gets the ghost's row
		targets = {g:[g] for g in ghosts}
		for img,pair in self.d_periodic.items():
			if pair in ghost_set:
				targets[pair].append(img)
		for g in ghosts:
			coefs = X[gindex[g]]
			mask = np.abs(coefs) > 1e-14
			cols = [others[k] for k in np.where(mask)[0]]
			for row in targets[g]:
				self.Id[row] = 1
				self.Cr += [row]*len(cols)
				self.Cc += cols
				self.Cd += list(coefs[mask])

	def _setup_interface(self,zz_fills=None):
		if not globals.LAG and self.integrator is not None:
			self._setup_trace_interface()
			return

		if self.gpatch is None:
			return



		def swap_periodic(non_ghost_global_ids):
			to_return = []
			for global_id in non_ghost_global_ids:
				if global_id in self.d_periodic:
					to_return.append(self.d_periodic[global_id])
				else:
					to_return.append(global_id)
			return to_return

		if zz_fills is not None:
			zCr,zCc,zCd = self._setup_zigzag_interface(zz_fills)
			zCc = swap_periodic(zCc)

			self.Cr += zCr
			self.Cc += zCc
			self.Cd += zCd

		if globals.LAG:
			ghost_vals_arr = self.patches[self.gpatch].evaluate_interface_ghosts()
			ghost_vals_inv = np.linalg.inv(ghost_vals_arr)
		else:
			lines, weights, shifts = self.mesh.get_interface_lines()
			ghost_evals = self.patches[self.gpatch].evaluate_interface_ghosts(lines+shifts)
			ghost_count = ghost_evals.shape[0]


			mass_matrix = np.zeros((ghost_count,ghost_count))
			for i in range(ghost_count):
				for j in range(ghost_count):
					mass_matrix[i,j] += sum(
						ghost_evals[i]*ghost_evals[j]*weights)


		for p_id,p in enumerate(self.patches):
			p_dof_local_ids = [p.dofs[lookup_id].ID for lookup_id in p.interface_dofs]
			p_interface_dof_ids_tmp = self._global_dof_id(p_dof_local_ids,p_id)
			p_interface_dof_ids = swap_periodic(p_interface_dof_ids_tmp)
			if globals.LAG:
				nonghost_evals = p.evaluate_interface_points(self.interface_points)
				evals = ghost_vals_inv @ nonghost_evals
			else:
				if p_id == 1:
					nonghost_evals = p.evaluate_interface_lines(lines+shifts)
				else:
					nonghost_evals = p.evaluate_interface_lines(lines)
				nonghost_count = nonghost_evals.shape[0]

				projection_matrix = np.zeros((ghost_count,nonghost_count))
				for i in range(ghost_count):
					for j in range(nonghost_count):
						projection_matrix[i,j] += sum(
							ghost_evals[i]*nonghost_evals[j]*weights)
				# evals = np.linalg.solve(mass_matrix,projection_matrix)
				evals = np.linalg.lstsq(mass_matrix,projection_matrix,rcond=1)[0]
				if globals.DEBUG:
					resid = mass_matrix@evals - projection_matrix
					print('residual norm:',np.linalg.norm(resid))

			sgn = 1. if p_id==self.nongpatch else -1.

			for g_id_tmp,g_dof_id in enumerate(self.ghost_list):
				if g_dof_id in self.d_periodic:
					g_id = self.ghost_list.index(self.d_periodic[g_dof_id])
				else:
					g_id = g_id_tmp
				if p_id == 0: # just do this once
					self.Id[g_dof_id] = 1

				mask = abs(evals[g_id]) > 1e-14
				local_dofs = list(np.array(p_interface_dof_ids)[mask])
				local_vals = (evals[g_id])[mask]

				self.Cr += [g_dof_id]*sum(mask)
				self.Cc += local_dofs
				self.Cd += list(sgn*local_vals)

	def _drop_unused(self):
		'''dofs no element uses (directly or through a periodic image), e.g.
		coarse dofs under the fine patch once the warped coarse elements keep
		only the dofs nonzero on them, are fixed to 0: as unknowns they would
		have no equation (a pressure null mode for Stokes)'''
		used = set()
		for p_id,p in enumerate(self.patches):
			for e in p.elements.values():
				for d in e.dof_list:
					used.add(self._global_dof_id(d.ID,p_id))
		canon = lambda g: self.d_periodic.get(g,g)
		used |= {canon(g) for g in used}
		# columns referenced by real constraints (ghost rows); a reference
		# from an unused periodic image of the dof itself does not count
		refs = {}
		for r,c in zip(self.Cr,self.Cc):
			refs.setdefault(c,set()).add(r)
		self.unused = []
		for g in np.where(self.Id==0)[0]:
			if g in used:
				continue
			rows = refs.get(g,set())
			if all(self.d_periodic.get(r) == g and r not in used for r in rows):
				self.Id[g] = 1
				self.unused.append(int(g))
		drop = set(self.unused)
		keep = [k for k,c in enumerate(self.Cc) if c not in drop]
		self.Cr = [self.Cr[k] for k in keep]
		self.Cc = [self.Cc[k] for k in keep]
		self.Cd = [self.Cd[k] for k in keep]

	def _construct_matrix(self):
		self._drop_unused()
		self.true_dofs = list(np.where(self.Id==0)[0])
		for true_ind in self.true_dofs:
			self.Cr.append(true_ind)
			self.Cc.append(true_ind)
			self.Cd.append(1.)

		spC_full =	sparse.coo_array((self.Cd,(self.Cr,self.Cc)),shape=(self.size,self.size))
		c_data = {}
		for	i,r	in enumerate(spC_full.row):
			tup	= (spC_full.col[i],spC_full.data[i])
			if r in	c_data.keys():
				c_data[r].append(tup)
			else:
				c_data[r] =	[tup]
		self.C_full = c_data

		Cc_array = np.array(self.Cc)
		masks =	[]
		for	true_dof in	self.true_dofs:
			masks.append(Cc_array==true_dof)
		for	j,mask in enumerate(masks):
			Cc_array[mask] = j
		Cc = list(Cc_array)

		num_true = len(self.true_dofs)
		self.tocheck = [Cc]
		# return
		self.spC = sparse.coo_array((self.Cd,(self.Cr,Cc)),shape=(self.size,num_true)).tocsc()

		self.true_split = len(self.true_dofs)
		for index,dof_id in enumerate(self.true_dofs):
			if dof_id >= self.dof_id_shift:
				self.true_split = index
				break

		# sums = self.spC.sum(axis=1)

	def vis_boundary(self):
		color = 0
		fig,ax = plt.subplots(1,2,figsize=(20,10))
		for global_id,gbool in enumerate(self.Id):
			if gbool:
				if global_id not in self.ghost_list:

					ghost_id,gpatch = self._local_dof_id(global_id)
					ghost = self.patches[gpatch].get_dof(ghost_id)
					mycolor = 'C'+str(color % 10)
					color += 1
					ax[gpatch].plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none')


					pairs = self.C_full[global_id]
					assert len(pairs) == 1
					c,v = pairs[0]
					assert v == 1
					assert c in self.true_dofs
					c_id,cpatch = self._local_dof_id(c)
					assert gpatch == cpatch
					cdof = self.patches[cpatch].get_dof(c_id)
					ax[gpatch].plot(cdof.x,cdof.y,'.',c=mycolor)
					# ax[gpatch].plot([ghost.x,cdof.x],[ghost.y,cdof.y],c=mycolor)

					ax_arrow(tail_position=(ghost.x,ghost.y),
						head_position=(cdof.x,cdof.y),
						ax=ax[gpatch],color=mycolor,radius=.4)

		plt.show()
	
	def vis_one_constraint(self,global_id,rtype=None):
		color = 0
		fig,ax = plt.subplots(1,1,figsize=(10,10))
		plt.plot([0,0,1,1,0],[0,1,1,0,0],'k')
		if rtype is not None:
			if rtype=='stripe':
				plt.plot([0,1,1,0],[.25,.25,.75,.75],'k')
			elif rtype=='square':
				plt.plot([.25,.75,.75,.25,.25],[.25,.25,.75,.75,.25],'k')
		val_list = []
		assert self.Id[global_id] == 1# in self.ghost_list
		pairs = self.C_full[global_id]
		ghost_id,gpatch = self._local_dof_id(global_id)

		print(gpatch,global_id in self.d_periodic)
		# assert gpatch==1
		ghost = self.patches[gpatch].get_dof(ghost_id)
		mycolor = 'C'+str(color % 10)
		color += 1
		myval_list = []
		minx,maxx = 1,0
		miny,maxy = 1,0
		for (c,v) in pairs:
			val_list.append(v)
			myval_list.append(v)
			c_id,cpatch = self._local_dof_id(c)
			cdof = self.patches[cpatch].get_dof(c_id)
			print(((cdof.x-ghost.x)/(self.mesh.h/(1+cpatch)),(cdof.y-ghost.y)/(self.mesh.h/(1+cpatch))),v)
			if c not in self.true_dofs:
				print(ghost.loc,cdof.loc)
				print(ghost.h,cdof.h)

			# mycolor = 'C'+str(color % 10)
			# color += 1
			cm = '.' if cpatch==1 else 'o'
			ax.plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none')
			ax.plot(cdof.x,cdof.y,cm,c=mycolor)
			# ax[1].plot([ghost.x,cdof.x],[ghost.y,cdof.y],c=mycolor)
			ax_arrow(tail_position=(ghost.x,ghost.y),
				head_position=(cdof.x,cdof.y),
				ax=ax,color=mycolor,radius=.4)
			minx = min(minx,cdof.x)
			miny = min(miny,cdof.y)
			maxx = max(maxx,cdof.x)
			maxy = max(maxy,cdof.y)
		try:
			assert abs(sum(myval_list)-1)<1e-12
		except:
			print((ghost.x,ghost.y),sum(myval_list),len(pairs))
		plt.show()
		return val_list


	def vis_interface(self,mylevel=None,rtype=None):
		issue_spots = []
		color = 0
		labs0, labs1 =False,False
		fig,ax = plt.subplots(2,1,figsize=(10,20))
		val_list = []
		full_ghost_list = self.ghost_list+self.zz_ghost_list
		for i in range(2):
			ax[i].plot([0,0,1,1,0],[0,1,1,0,0],'k')
		if rtype is not None:
			for i in range(2):
				if rtype=='stripe':
					ax[i].plot([.25,.25,.75,.75],[0,1,1,0],'k')
				elif rtype=='square':
					ax[i].plot([.25,.75,.75,.25,.25],[.25,.25,.75,.75,.25],'k')
		for ghost_id_global in full_ghost_list:
			pairs = self.C_full[ghost_id_global]
			ghost_id,gpatch = self._local_dof_id(ghost_id_global)
			assert gpatch==1
			ghost = self.patches[gpatch].get_dof(ghost_id)
			mycolor = 'C'+str(color % 10)
			color += 1
			# ax[0].plot([.25,.25,.75,.75,.25],[.25,.75,.75,.25,.25],'grey')
			# ax[1].plot([.25,.25,.75,.75,.25],[.25,.75,.75,.25,.25],'grey')
			myval_list = []
			for (c,v) in pairs:
				if len(pairs) == 1:#if v == 1:
					# assert len(pairs)==1
					myval_list.append(v)
					assert c in self.true_dofs
					c_id,cpatch = self._local_dof_id(c)
					cdof = self.patches[cpatch].get_dof(c_id)
					# mycolor = 'C'+str(color % 10)
					# color += 1
					if not labs0:
						ax[0].plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none',label='ghost')
						ax[0].plot(cdof.x,cdof.y,'.',c=mycolor,label='true')
						labs0 = True
					else:
						ax[0].plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none')
						ax[0].plot(cdof.x,cdof.y,'.',c=mycolor)
					# ax[0].plot([ghost.x,cdof.x],[ghost.y,cdof.y],c=mycolor)
					maxd = max(abs(cdof.x-ghost.x),abs(cdof.y-ghost.y))
					r = .4 if maxd > .5 else 1.4
					ax_arrow(tail_position=(ghost.x,ghost.y),
						head_position=(cdof.x,cdof.y),head_length=2,
						ax=ax[0],color=mycolor,radius=r)


				else:
					val_list.append(v)
					myval_list.append(v)
					c_id,cpatch = self._local_dof_id(c)
					cdof = self.patches[cpatch].get_dof(c_id)
					if c not in self.true_dofs:
						print(ghost.loc,cdof.loc)
						print(ghost.h,cdof.h)

					# mycolor = 'C'+str(color % 10)
					# color += 1
					if not labs1:
						ax[1].plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none',label='ghost')
					else:
						ax[1].plot(ghost.x,ghost.y,'o',ms=10,c=mycolor,fillstyle='none')

					if mylevel is None or mylevel==cpatch:
						if not labs1:
							ax[1].plot(cdof.x,cdof.y,'.',c=mycolor,label='true')
							labs1=True
						else:
							ax[1].plot(cdof.x,cdof.y,'.',c=mycolor)
						# ax[1].plot([ghost.x,cdof.x],[ghost.y,cdof.y],c=mycolor)
						ax_arrow(tail_position=(ghost.x,ghost.y),
							head_position=(cdof.x,cdof.y),
							ax=ax[1],color=mycolor,radius=.4)
			try:
				assert abs(sum(myval_list)-1)<1e-12
			except:
				issue_spots.append(ghost_id_global)
				print(ghost_id_global,(ghost.x,ghost.y),sum(myval_list),len(pairs))

		if labs0: ax[0].legend()
		if labs1: ax[1].legend()
		ax[0].set_title(r'$C_{ij}=1$',fontsize=10)
		ax[1].set_title(r'$C_{ij}\neq 1$',fontsize=10)

		plt.show()

		for global_id in issue_spots:
			self.vis_one_constraint(global_id)
		return val_list, issue_spots

	def view_true_dofs(self):
		plt.plot([0,0,1,1,0],[0,1,1,0,0],'lightgrey')
		if self.size != self.dof_id_shift:
			plt.plot([.25,.25,.75,.75,.25],[.25,.75,.75,.25,.25],'lightgrey')
		for global_id in self.true_dofs:
			local_id,p_id = self._local_dof_id(global_id)
			dof = self.patches[p_id].get_dof(local_id)
			m = '.' if p_id else 'o'
			ms = 5 if p_id else 5
			plt.plot(dof.x,dof.y,'C'+str(1-p_id)+m,ms=ms)
		plt.show()

					
					
