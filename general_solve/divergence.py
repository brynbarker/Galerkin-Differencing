'''Divergence operator D[q,u] = int q du_x/dx  and  int q du_y/dy over the
common refinement of the pressure (cell) and velocity (xside / yside)
elements.

Every variable's elements, split into their integration subsections (see
Integrator._subsections, warp2d._polys), cover the domain once. The pressure
and velocity subsections nest (each overlapping pair is equal, or one contains
the other), so the integral is the sum over overlapping pairs (P, U) of the
integral over P n U (convex polygon clipping, which also covers any partial
overlap).

On P n U the integrand is q (piecewise polynomial in the pressure map's
parameters) times du (in the velocity map's). Each patch has one global map
(identity, the stripe warp of warp.py, or the 2D shift of warp2d.py), and its
knot lines are straight along one axis n and graphs over n along the other.
The region is cut into slabs at the straight knot lines of both maps, and
again where a knot curve crosses the region's boundary or another map's knot
curve, and at every Gauss point in n the section is split at every knot
curve. The integrand is then smooth on each piece.

Shape functions are evaluated through the patch's global map, the same map
that defines them on every element of that patch.
'''
import numpy as np
from scipy import sparse
from general_solve import warp, warp2d
from general_solve.integration import get_map_class

def _wrapu(d,per):
	return (d+per/2) % per-per/2

class KnotMap:
	'''the global map of one patch: shape-function arguments, knot lines'''
	def __init__(self,patch,dofloc):
		self.H = patch.h
		self.ords = list(patch.ords)
		self.per = int(round(1/self.H))
		self.B = [warp2d.Basis1D(p) for p in self.ords]
		mc = get_map_class(dofloc)
		self.kind,self.n = 'id',None
		if not patch.dofs:
			return # empty patch (uniform refinement)
		# input_shifts uses the square's plain inputs (not its warp): the
		# reference offset of the unwarped functions
		regs = [e for e in patch.elements.values() if e.regular]
		if regs:
			e0 = regs[0]
			self.off = warp.input_shifts(e0,e0.T((.37,.61)),self.ords,self.H,mc)[0]
		else:
			self.off = getattr(getattr(patch,'shift2d',None),'off',None)
		d = next(iter(patch.dofs.values()))
		self.base = [(d.x/self.H+self.off[0]) % 1,(d.y/self.H+self.off[1]) % 1]
		self.w = patch.warp if getattr(patch,'warp',None) is not None else None
		self.sh = getattr(patch,'shift2d',None)
		if self.w is not None:
			self.kind,self.n = 'warp',self.w.n
		elif self.sh is not None:
			self.kind,self.n = 'shift',self.sh.n
		else:
			self.kind,self.n = 'id',None

	# ---------------------------------------------------------- map pieces
	def _c_of(self,xn):
		'''stripe warp: c with c + H D(c) = xn'''
		w,H = self.w,self.H
		c = xn
		for _ in range(60):
			f = c+H*w.D(c)[0]-xn
			e = 1e-7*H
			df = 1+H*(w.D(c+e)[0]-w.D(c-e)[0])/(2*e)
			step = f/df
			c -= step
			if abs(step) < 1e-15:
				break
		return c

	def straight(self,ax):
		if self.kind == 'id' or ax == self.n:
			return True
		if self.kind == 'shift':
			return self.sh.separable
		return False

	def pos(self,ax,m,other=None):
		'''coordinate along ax of knot line m (at the other coordinate)'''
		H = self.H
		if self.kind == 'id':
			return H*(self.base[ax]+m)
		if self.kind == 'warp':
			w = self.w
			if ax == w.n:
				c = H*(self.base[ax]+m)
				return c+H*w.D(c)[0]
			c = self._c_of(other)
			return H*(self.base[ax]+m+w.S(c)[0])
		sh = self.sh
		if ax == sh.n:
			return sh.xn_of(sh.k0[ax]+m)
		v = sh.k0[ax]+m
		u = [0.,0.]
		u[sh.n] = sh.un_of(other) if other is not None else 0.
		u[sh.t] = v
		return H*(v+sh.S(u)[0])

	def mrange(self,ax,lo,hi):
		k = self.base[ax]
		return range(int(np.floor(lo/self.H-k))-2,int(np.ceil(hi/self.H-k))+3)

	# ------------------------------------------------------ shape functions
	def args(self,xy):
		'''shape-function arguments (without the dof) and their physical
		Jacobian: arg_ax = A[ax] - d_ax/H - off_ax, dA[ax][bx] = dA_ax/dX_bx'''
		H = self.H
		if self.kind == 'id':
			return [xy[0]/H,xy[1]/H],np.eye(2)/H
		if self.kind == 'warp':
			w,n = self.w,self.w.n
			t = 1-n
			c = self._c_of(xy[n])
			e = 1e-7*H
			dD = (w.D(c+e)[0]-w.D(c-e)[0])/(2*e)
			dS = (w.S(c+e)[0]-w.S(c-e)[0])/(2*e)
			dc = 1/(1+H*dD)
			A = [0.,0.]
			A[n] = c/H
			A[t] = xy[t]/H-w.S(c)[0]
			J = np.zeros((2,2))
			J[n,n] = dc/H
			J[t,n] = -dS*dc
			J[t,t] = 1/H
			return A,J
		sh = self.sh
		n,t = sh.n,sh.t
		u = sh.param(xy)
		s,sn,st = sh.S(u)
		dd = 1+sh.D(u[n])[1]
		J = np.zeros((2,2))
		J[n,n] = 1/(H*dd)
		J[t,t] = 1/(H*(1+st))
		J[t,n] = -sn/((1+st)*H*dd)
		return u,J

	def phi_grad(self,xy,dofpos):
		'''values and physical gradients of the dofs at dofpos, at xy'''
		A,J = self.args(xy)
		H,per = self.H,self.per
		vals = np.zeros(len(dofpos))
		grads = np.zeros((len(dofpos),2))
		for k,(dx,dy) in enumerate(dofpos):
			bx,dbx = self.B[0](_wrapu(A[0]-dx/H-self.off[0],per))
			by,dby = self.B[1](_wrapu(A[1]-dy/H-self.off[1],per))
			vals[k] = bx*by
			da = np.array([dbx*by,bx*dby])
			grads[k] = da @ J
		return vals,grads

# -------------------------------------------------------------- geometry

def _area(P):
	return .5*(np.dot(P[:,0],np.roll(P[:,1],-1))-np.dot(P[:,1],np.roll(P[:,0],-1)))

def _ccw(P):
	return P if _area(P) > 0 else P[::-1]

def clip(P,Q):
	'''convex polygon P n convex polygon Q (both counter-clockwise)'''
	out = list(P)
	for i in range(len(Q)):
		a,b = Q[i],Q[(i+1) % len(Q)]
		inp,out = out,[]
		if not inp:
			break
		side = lambda p: (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
		for j in range(len(inp)):
			c,d = inp[j],inp[(j+1) % len(inp)]
			sc,sd = side(c),side(d)
			if sc >= -1e-14:
				out.append(c)
			if (sc >= -1e-14) != (sd >= -1e-14):
				out.append(c+sc/(sc-sd)*(d-c))
	if len(out) < 3:
		return None
	R = np.array(out)
	keep = [0]
	for i in range(1,len(R)):
		if np.abs(R[i]-R[keep[-1]]).max() > 1e-13:
			keep.append(i)
	R = R[keep]
	if len(R) > 1 and np.abs(R[0]-R[-1]).max() <= 1e-13:
		R = R[:-1]
	if len(R) < 3 or abs(_area(R)) < 1e-15:
		return None
	return R

def _section(P,n,c):
	t = 1-n
	vals = []
	m = len(P)
	for i in range(m):
		a,b = P[i],P[(i+1) % m]
		if abs(b[n]-a[n]) < 1e-14:
			if abs(a[n]-c) < 1e-12:
				vals += [a[t],b[t]]
			continue
		s = (c-a[n])/(b[n]-a[n])
		if -1e-12 <= s <= 1+1e-12:
			vals.append(a[t]+s*(b[t]-a[t]))
	return min(vals),max(vals)

def region_quadrature(R,maps,n,ng,nsamp=9):
	'''physical points and weights on the convex polygon R, split along the
	knot lines of every map in maps (straight along n, curves along t)'''
	t = 1-n
	gp,gw = np.polynomial.legendre.leggauss(ng)
	gp,gw = (gp+1)/2,gw/2
	nlo,nhi = R[:,n].min(),R[:,n].max()
	cuts = set(np.round(R[:,n],14))
	for M in maps:
		for m in M.mrange(n,nlo,nhi):
			x = M.pos(n,m)
			if nlo+1e-13 < x < nhi-1e-13:
				cuts.add(x)
	cuts = sorted(cuts)
	tlo,thi = R[:,t].min(),R[:,t].max()
	curves = [(i,m) for i,M in enumerate(maps) for m in M.mrange(t,tlo,thi)]

	def breaks(xn):
		lo,hi = _section(R,n,xn)
		vals = [(lo,-1,0),(hi,-2,0)]
		for i,m in curves:
			vals.append((maps[i].pos(t,m,xn),i,m))
		return lo,hi,vals

	def signature(xn):
		lo,hi,vals = breaks(xn)
		inside = sorted(((round(v,11),i,m) for v,i,m in vals if lo-1e-12 <= v <= hi+1e-12))
		return tuple((i,m) for _,i,m in inside)

	XY,W = [],[]
	for a,b in zip(cuts[:-1],cuts[1:]):
		if b-a < 1e-13:
			continue
		sub = [a,b]
		xs = np.linspace(a,b,nsamp)
		sig = [signature(x) for x in xs]
		for k in range(nsamp-1):
			if sig[k] != sig[k+1]:
				x0,x1,s0 = xs[k],xs[k+1],sig[k]
				for _ in range(60):
					mid = (x0+x1)/2
					if signature(mid) == s0:
						x0 = mid
					else:
						x1 = mid
					if x1-x0 < 1e-14:
						break
				sub.append((x0+x1)/2)
		sub = sorted(sub)
		for c0,c1 in zip(sub[:-1],sub[1:]):
			if c1-c0 < 1e-13:
				continue
			for xn,wn in zip(c0+(c1-c0)*gp,(c1-c0)*gw):
				lo,hi,vals = breaks(xn)
				tb = sorted([lo,hi]+[v for v,i,m in vals if i >= 0 and lo+1e-13 < v < hi-1e-13])
				for t0,t1 in zip(tb[:-1],tb[1:]):
					if t1-t0 < 1e-14:
						continue
					for tv,wt in zip(t0+(t1-t0)*gp,(t1-t0)*gw):
						xy = [0.,0.]
						xy[n],xy[t] = xn,tv
						XY.append(xy)
						W.append(wn*wt)
	return np.array(XY),np.array(W)

# -------------------------------------------------------------- assembly

def _subsection_polys(var):
	'''(level, element, polygon) for every active subsection of var'''
	subs = warp2d.Subs(var.dofloc,var.ords)
	out = []
	for lvl,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			for P in warp2d._polys(e,subs):
				out.append((lvl,e,_ccw(np.asarray(P,float))))
	return out

def _choose_n(Mp,Mv):
	for M in (Mv,Mp):
		if M.n is not None and Mp.straight(M.n) and Mv.straight(M.n):
			return M.n
	for n in (0,1):
		if Mp.straight(n) and Mv.straight(n):
			return n
	raise RuntimeError('no common straight knot direction for the pressure and velocity maps')

def assemble(pressure,u,v,ng=None,check=True):
	'''sparse [Dx, Dy]: rows pressure dofs, columns u dofs then v dofs
	(global ids: dof.ID + level*len(patch 0 dofs), as in the constraints)'''
	if ng is None:
		ng = max(max(pressure.ords),max(u.ords),max(v.ords))+2
	pmaps = [KnotMap(p,pressure.dofloc) for p in pressure.mesh.patches]
	psubs = _subsection_polys(pressure)
	pshift = len(pressure.mesh.patches[0].dofs)
	np_tot = sum(len(p.dofs) for p in pressure.mesh.patches)
	blocks,total_area = [],[]
	for comp,var in enumerate((u,v)):
		vmaps = [KnotMap(p,var.dofloc) for p in var.mesh.patches]
		vsubs = _subsection_polys(var)
		vshift = len(var.mesh.patches[0].dofs)
		nv_tot = sum(len(p.dofs) for p in var.mesh.patches)
		# bucket the velocity subsections by bounding box
		cell = min(p.h for p in var.mesh.patches)
		grid = {}
		for k,(lv,ev,U) in enumerate(vsubs):
			lo,hi = U.min(0),U.max(0)
			for i in range(int(np.floor(lo[0]/cell+1e-9)),int(np.ceil(hi[0]/cell-1e-9))):
				for j in range(int(np.floor(lo[1]/cell+1e-9)),int(np.ceil(hi[1]/cell-1e-9))):
					grid.setdefault((i,j),set()).add(k)
		rows,cols,vals = [],[],[]
		area = 0.
		for lp,ep,P in psubs:
			lo,hi = P.min(0),P.max(0)
			cand = set()
			for i in range(int(np.floor(lo[0]/cell+1e-9)),int(np.ceil(hi[0]/cell-1e-9))):
				for j in range(int(np.floor(lo[1]/cell+1e-9)),int(np.ceil(hi[1]/cell-1e-9))):
					cand |= grid.get((i,j),set())
			ppos = [(d.x,d.y) for d in ep.dof_list]
			pid = [d.ID+lp*pshift for d in ep.dof_list]
			for k in sorted(cand):
				lv,ev,U = vsubs[k]
				R = clip(P,U)
				if R is None:
					continue
				Mp,Mv = pmaps[lp],vmaps[lv]
				n = _choose_n(Mp,Mv)
				XY,Wt = region_quadrature(R,[Mp,Mv],n,ng)
				area += Wt.sum()
				vpos = [(d.x,d.y) for d in ev.dof_list]
				vid = [d.ID+lv*vshift for d in ev.dof_list]
				loc = np.zeros((len(pid),len(vid)))
				for xy,w in zip(XY,Wt):
					q,_ = Mp.phi_grad(xy,ppos)
					_,g = Mv.phi_grad(xy,vpos)
					loc += w*np.outer(q,g[:,comp])
				for a in range(len(pid)):
					for b in range(len(vid)):
						if loc[a,b] != 0:
							rows.append(pid[a])
							cols.append(vid[b])
							vals.append(loc[a,b])
		total_area.append(area)
		blocks.append(sparse.csc_matrix((vals,(rows,cols)),shape=(np_tot,nv_tot)))
	if check:
		for a in total_area:
			assert abs(a-1) < 1e-10, 'divergence overlay covers area {}'.format(a)
	return sparse.hstack(blocks,format='csc')

def check_maps(var,npts=20,seed=0):
	'''max difference between KnotMap values and Integrator.element_phi_at'''
	rng = np.random.default_rng(seed)
	subs = warp2d.Subs(var.dofloc,var.ords)
	worst = 0.
	for lvl,p in enumerate(var.mesh.patches):
		if not p.dofs:
			continue
		M = KnotMap(p,var.dofloc)
		for e in p.elements.values():
			for P in warp2d._polys(e,subs):
				for _ in range(max(1,npts//10)):
					w = rng.random(len(P))
					w /= w.sum()
					xy = w @ P
					a = M.phi_grad(xy,[(d.x,d.y) for d in e.dof_list])[0]
					b = var.integrator.element_phi_at(e,xy)
					worst = max(worst,np.abs(a-b).max())
	return worst
