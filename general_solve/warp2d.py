'''2D knot shift of the coarse patch for side-centred data on square refinement.

Stripe meshes use warp.py: the tangential knot shift there depends on the
normal coordinate only. On a square the shift must also vanish (be constant)
along the unified edges, so here it depends on both coordinates.

With u the coarse parameter (knots at integers + offset, unit = H) and t the
tangential axis of the strips (the shift direction: y for xside, x for yside):
  physical normal coordinate      X_n = H u_n
  physical tangential coordinate  X_t = H (u_t + S(u_n, u_t))
  coarse shape functions          phi_d = B_px(u_x - u_d,x) B_py(u_y - u_d,y)
  S(u) = s0 a(u_n) b(u_t)
with a, b coarse splines (degree p_n, p_t on the coarse knots) and s0 the
strip shift at the fine edge (+-1/4). a = 1 on every coarse knot span that
meets the fine-square frame in n, b likewise in t, so S = s0 on the whole
frame: the coarse knots land on fine knots along the strips' fine edges, and
S is constant along the unified edges. Away from the frame a and b ramp to 0
(width RAMP in physical units; RAMP = 0: within p coarse cells).
Since S is in the coarse space, x and y are in the coarse space (1, x, y are
reproduced), and the shape functions stay continuous: the map is global.

Every coarse element where S != 0 (strip trapezoids/triangles included, their
own shear maps are then unused) gets el.warp2: its dof list becomes every
coarse dof whose function is nonzero on it, and the integrator uses
quadrature() below, split along the knot lines X_n = H*knot and the knot
curves X_t = H (k + S(u_n, k)), so the integrand is smooth on every piece and
polynomial in u_t.
'''
import numpy as np
from general_solve import shape_functions
from general_solve.integration import get_map_class, get_el_key

ENABLE = True
RAMP = 0.15 # physical width of the ramp of a, b from 1 to 0
# degree of the splines a, b of the cell-grid map. A fixed degree (not the
# variable's own) gives the pressure and both velocity components the very same
# map; 2 makes it C^1, which quadratic shape functions need. None: own order
MAP_DEGREE = 2
# cell-grid map, axis with an interface: 'per-edge' gives each fine edge its own
# +-1/4 shift so both edges sit on coarse knots; 'uniform' uses the first edge's
# shift for both (one translation of the whole frame). On square refinement the
# per-edge shift must change sign between the two edges, i.e. along the
# perpendicular fine edges, where the coarse knots then miss the fine knots and
# the trace does not nest (jumps ~0.1 at N=8); a closed frame admits only the
# uniform shift. 'auto': per-edge on stripes, uniform on squares
EDGE_SIGNS = 'auto'
# cell-grid map: coarse splines whose support comes within FRAME_MARGIN coarse
# cells of the fine frame get the edge value too, so the map is affine (a = edge
# value) on a band outside Gamma'. The ghost fit matches the trace and the
# normal derivatives up to p_n; with a still curving just outside Gamma' the
# coarse function is not a fine polynomial there and the fit is inexact (jumps
# ~1e-5 with RAMP=0.15, ~2e-4 with RAMP=0 on square refinement, N=8)
FRAME_MARGIN = 1.

def _support(p):
	lo = -((p+1)//2)
	return lo,lo+p+1

class Basis1D:
	'''degree-p reference B-spline as polynomials per unit span'''
	def __init__(self,p):
		self.p = p
		self.lo,self.hi = _support(p)
		f = lambda t: shape_functions.func_map[False][p](t,1)
		self.polys = {}
		for m in range(self.lo,self.hi):
			tt = m+np.linspace(.05,.95,2*p+3)
			P = np.poly1d(np.polyfit(tt,[f(t) for t in tt],p))
			self.polys[m] = (P,P.deriv())

	def __call__(self,t):
		'''value and derivative at t (scalar)'''
		m = int(np.floor(t))
		if m < self.lo or m >= self.hi:
			return 0.,0.
		P,dP = self.polys[m]
		return P(t),dP(t)

def _wrapu(d,per):
	'''periodic difference in [-per/2,per/2)'''
	return (d+per/2) % per-per/2

def _smoothstep(t):
	t = np.clip(t,0,1)
	return t**3*(10-15*t+6*t*t)

class Spline1D:
	'''sum_k c_k B(u - k - k0), k = 0..per-1, periodic in u with period per'''
	def __init__(self,p,k0,per,coefs):
		self.B,self.k0,self.per = Basis1D(p),k0,per
		self.c = np.asarray(coefs,float)

	def __call__(self,u):
		v,dv = 0.,0.
		for k in range(self.per):
			if self.c[k] == 0:
				continue
			b,db = self.B(_wrapu(u-k-self.k0,self.per))
			v += self.c[k]*b
			dv += self.c[k]*db
		return v,dv

class Shift2D:
	def __init__(self,H,ords,t,s0,k0,box,s_n=0.,separable=False):
		'''k0[ax]: parameter of the dof column/row 0 plus the reference offset,
		so coarse knots are at k0[ax] + integers. box[ax] = (lo,hi) physical
		extent of the fine-square frame'''
		self.H,self.ords,self.t,self.n = H,list(ords),t,1-t
		self.s0 = s0
		self.s_n = s_n # normal shift (cell data): X_n = H (u_n + s_n a(u_n))
		# separable: S = s0 b(u_t) (cell data: straight knot lines in x and y)
		self.separable = separable
		self.per = int(round(1/H))
		self.k0 = k0
		self.box = box
		self.f = [self._factor(ax) for ax in (0,1)]
		self.Bx,self.By = Basis1D(ords[0]),Basis1D(ords[1])

	def _cell_factor(self,ax,p):
		'''cell-grid map factor: the shift (in units of s_n = 1/4) puts each
		fine edge of the box on a coarse knot, so it is +1 or -1 per edge:
		wrap(edge/H - knot phase) = +-1/4. Coarse splines meeting an edge get
		that edge's value, those between the edges (under the fine patch, no
		coarse elements there) are interpolated, those outside ramp to 0'''
		H,per = self.H,self.per
		lo_,hi_ = _support(p)
		b0,b1 = self.box[ax]
		coefs = np.zeros(per)
		if b1-b0 >= 1-1e-12: # no interface normal to ax: translate
			coefs[:] = 1.
			return Spline1D(p,self.k0[ax],per,coefs)
		def edge_val(e):
			w = (e/H-self.k0[ax]+.5) % 1-.5
			assert abs(abs(w)-.25) < 1e-9, 'fine edge {} is not a quarter cell off a coarse knot'.format(e)
			return w/self.s_n
		v0,v1 = edge_val(b0),edge_val(b1)
		closed = all(self.box[a][1]-self.box[a][0] < 1-1e-12 for a in (0,1))
		if EDGE_SIGNS == 'uniform' or (EDGE_SIGNS == 'auto' and closed):
			v1 = v0 # one translation for the whole frame (the far edge is off a knot)
		for k in range(per):
			s0,s1 = H*(k+self.k0[ax]+lo_),H*(k+self.k0[ax]+hi_)
			best = None
			for sh in (-1,0,1):
				a0,a1 = s0+sh,s1+sh
				m0,m1 = a0 < b0+1e-12 and a1 > b0-1e-12,a0 < b1+1e-12 and a1 > b1-1e-12
				if m0 and m1: # narrow box: interpolated, fixed below
					t = ((a0+a1)/2-b0)/(b1-b0)
					best = (0.,(1-t)*v0+t*v1)
					break
				if m0 or m1:
					best = (0.,v0 if m0 else v1)
					break
				if a0 >= b0 and a1 <= b1: # under the fine patch
					t = ((a0+a1)/2-b0)/(b1-b0)
					best = (0.,(1-t)*v0+t*v1)
					break
				gap,val = (b0-a1,v0) if a1 < b0 else (a0-b1,v1)
				if best is None or gap < best[0]:
					best = (gap,val)
			gap,val = best
			gap = max(0.,gap-FRAME_MARGIN*H)
			if gap <= 1e-12:
				coefs[k] = val
			elif RAMP > 0:
				coefs[k] = val*_smoothstep(1-gap/RAMP)
		# what the map must do exactly: send the coarse knot u_e with
		# H (u_e + s_n a(u_e)) = e to each edge e, i.e. a(u_e) = v_e
		f = Spline1D(p,self.k0[ax],per,coefs)
		ue = [b0/H-self.s_n*v0,b1/H-self.s_n*v1]
		A = np.zeros((2,per))
		for r,u in enumerate(ue):
			for k in range(per):
				A[r,k] = f.B(_wrapu(u-k-self.k0[ax],per))[0]
		res = np.array([v0,v1])-A@coefs
		coefs = coefs+A.T@np.linalg.solve(A@A.T,res)
		return Spline1D(p,self.k0[ax],per,coefs)

	def _factor(self,ax):
		p,H,per = self.ords[ax],self.H,self.per
		if self.s_n != 0: # cell-grid map
			if MAP_DEGREE is not None:
				p = MAP_DEGREE
			return self._cell_factor(ax,p)
		lo,hi = _support(p)
		b0,b1 = self.box[ax]
		coefs = np.zeros(per)
		for k in range(per):
			# support of B_k in physical units: H (k + k0 + [lo,hi])
			s0,s1 = H*(k+self.k0[ax]+lo),H*(k+self.k0[ax]+hi)
			gap = np.inf
			for sh in (-1,0,1):
				a0,a1 = s0+sh,s1+sh
				gap = min(gap,max(0.,b0-a1,a0-b1))
			if gap <= 1e-12:
				coefs[k] = 1.
			elif RAMP > 0:
				coefs[k] = _smoothstep(1-gap/RAMP)
		return Spline1D(p,self.k0[ax],per,coefs)

	def S(self,u):
		'''S, dS/du_n, dS/du_t at parameter u = (u_x,u_y)'''
		b,db = self.f[self.t](u[self.t])
		if self.separable:
			return self.s0*b,0.,self.s0*db
		a,da = self.f[self.n](u[self.n])
		return self.s0*a*b,self.s0*da*b,self.s0*a*db

	def D(self,un):
		'''normal shift D and dD/du_n'''
		if self.s_n == 0:
			return 0.,0.
		a,da = self.f[self.n](un)
		return self.s_n*a,self.s_n*da

	def un_of(self,xn):
		'''u_n with H (u_n + D(u_n)) = xn'''
		target = xn/self.H
		if self.s_n == 0:
			return target
		u = target-self.s_n
		for _ in range(60):
			d,dd = self.D(u)
			step = (u+d-target)/(1+dd)
			u -= step
			if abs(step) < 1e-14:
				break
		return u

	def xn_of(self,un):
		return self.H*(un+self.D(un)[0])

	def param(self,xy,ut0=None):
		'''parameter u of the physical point xy'''
		H,n,t = self.H,self.n,self.t
		u = [0.,0.]
		u[n] = self.un_of(xy[n])
		target = xy[t]/H
		ut = target-self.s0 if ut0 is None else ut0
		for _ in range(60):
			u[t] = ut
			s,sn,st = self.S(u)
			step = (ut+s-target)/(1+st)
			ut -= step
			if abs(step) < 1e-14:
				break
		u[t] = ut
		return u

	def nonzero_on(self,umin,umax):
		'''can S (or D) be nonzero on the parameter box [umin,umax]?'''
		if self.separable:
			return any(self._hits(ax,umin,umax) for ax in (0,1))
		axes = [self.n] if self.s_n != 0 else [0,1]
		for ax in axes:
			f = self.f[ax]
			lo,hi = f.B.lo,f.B.hi
			hit = False
			for k in np.nonzero(f.c)[0]:
				for sh in (-self.per,0,self.per):
					a0,a1 = k+f.k0+lo+sh,k+f.k0+hi+sh
					if a0 < umax[ax]-1e-12 and a1 > umin[ax]+1e-12:
						hit = True
			if not hit:
				return False
		return True

	def _hits(self,ax,umin,umax):
		f = self.f[ax]
		for k in np.nonzero(f.c)[0]:
			for sh in (-self.per,0,self.per):
				a0,a1 = k+f.k0+f.B.lo+sh,k+f.k0+f.B.hi+sh
				if a0 < umax[ax]-1e-12 and a1 > umin[ax]+1e-12:
					return True
		return False

	def phi(self,u,dofpos):
		'''values and local gradients (H d/dX) at parameter u of the dofs at
		physical positions dofpos'''
		H,per,n,t = self.H,self.per,self.n,self.t
		s,sn,st = self.S(u)
		dn = 1+self.D(u[n])[1]
		vals = np.zeros(len(dofpos))
		grads = np.zeros((len(dofpos),2))
		for k,(dx,dy) in enumerate(dofpos):
			bx,dbx = self.Bx(_wrapu(u[0]-dx/H-self.off[0],per))
			by,dby = self.By(_wrapu(u[1]-dy/H-self.off[1],per))
			vals[k] = bx*by
			du = [dbx*by,bx*dby]
			g = [0.,0.]
			g[t] = du[t]/(1+st)
			g[n] = (du[n]-du[t]*sn/(1+st))/dn
			grads[k] = g
		return vals,grads

def _strip_shift_at_fine_edge(patch,mc,strips,subs,exact=True):
	'''(n, s0, off, normal extent of the strips' fine edges, tangential extent
	of the strips): s0 = tangential input shift on the strips' fine edge'''
	from general_solve.warp import input_shifts,_normal_axis
	ords,H = patch.ords,patch.h
	regs = [e for e in patch.elements.values() if e.regular]
	e0 = regs[0]
	off = input_shifts(e0,e0.T((.37,.61)),ords,H,mc)[0]
	n = _normal_axis(strips[0])
	t = 1-n
	verts = []
	for e in strips:
		for P in _polys(e,subs):
			ctr = P.mean(axis=0)
			for v in P:
				xy = v+1e-9*(ctr-v) # just inside the subsection
				sh = input_shifts(e,xy,ords,H,mc)[0]-off
				verts.append((v,sh[t]))
	shifts = np.array([s for _,s in verts])
	best = shifts[np.argmax(np.abs(shifts))]
	if exact:
		best = round(4*best)/4 # the samples sit 1e-9 inside
	fine_n = [v[n] for v,s in verts if abs(s-best) < 1e-6]
	t_ext = [v[t] for v,_ in verts]
	return n,best,off,(min(fine_n),max(fine_n)),(min(t_ext),max(t_ext))

def build_shift(patch,dofloc,subs):
	if not ENABLE:
		return None
	strips = [e for e in patch.elements.values() if not e.regular]
	if not strips:
		return None
	from general_solve.warp import _normal_axis
	mc = get_map_class(dofloc)
	if dofloc == 'cell':
		# strips along both directions: x = H (u + s a(u)), y = H (v + s b(v))
		# (separable: the knot lines stay straight, so the divergence overlay
		# with xside and yside data can be split exactly along them)
		box = [None,None]
		for ax in (0,1):
			grp = [e for e in strips if _normal_axis(e) == ax]
			if not grp:
				# stripe: no interface normal to ax, but the knots along the
				# interface still need the 1/4 shift everywhere (b = 1)
				box[ax] = (0.,1.)
				continue
			n_,s_,off,box_n,box_t = _strip_shift_at_fine_edge(patch,mc,grp,subs,exact=False)
			box[ax] = box_n
		H = patch.h
		d = next(iter(patch.dofs.values()))
		k0 = [((d.x/H+off[0]) % 1),((d.y/H+off[1]) % 1)]
		sh = Shift2D(H,patch.ords,1,.25,k0,box,s_n=.25,separable=True)
		sh.off = off
		return sh
	if dofloc not in ('xside','yside'):
		return None
	if len({_normal_axis(e) for e in strips}) > 1:
		return None
	n,s0,off,box_n,box_t = _strip_shift_at_fine_edge(patch,mc,strips,subs)
	assert abs(abs(s0)-.25) < 1e-9, 'strip shift on the fine edge is {}'.format(s0)
	t = 1-n
	H = patch.h
	d = next(iter(patch.dofs.values()))
	k0 = [((d.x/H+off[0]) % 1),((d.y/H+off[1]) % 1)]
	box = [None,None]
	box[n],box[t] = box_n,box_t
	sh = Shift2D(H,patch.ords,t,s0,k0,box)
	sh.off = off
	return sh

class Subs:
	'''the subsection bookkeeping of Integrator, without its tables'''
	def __init__(self,dofloc,ords):
		self.map_class = get_map_class(dofloc)
		self.ng = 6+2*max(ords)

	def active_subsections(self,el):
		key = get_el_key(el)
		if key in ['quad','qin','qout']:
			side_id = getattr(el,'int_side',0)
			subs = [(key,side_id,op) for op in range(4)]
		else:
			subs = [(key,side_id,el.map_type) for side_id in range(len(self.map_class.maps[key]))]
		act = getattr(el,'quads',None)
		if act is None:
			return subs
		return [sub for sub,a in zip(subs,act) if a]

def _polys(el,I):
	'''physical polygons of the active subsections of el'''
	out = []
	mc = I.map_class
	for key,sid,op in I.active_subsections(el):
		tri = mc.shape[key][sid]
		refs = [(0,0),(1,0),(0,1)] if tri else [(-1,-1),(1,-1),(1,1),(-1,1)]
		out.append(np.array([el.T(mc.maps[key][sid](q,op)) for q in refs]))
	return out

def _knots(sh,ax,lo,hi):
	'''knot parameters (k0 + integers) strictly inside (lo,hi)'''
	k = sh.k0[ax]
	return [k+m for m in range(int(np.ceil(lo-k-1e-12)),int(np.floor(hi-k+1e-12))+1) if lo+1e-12 < k+m < hi-1e-12]

def _section(P,ax,c):
	'''[lo,hi] of the convex polygon P along axis 1-ax at P[:,ax] = c'''
	o = 1-ax
	vals = []
	m = len(P)
	for i in range(m):
		a,b = P[i],P[(i+1) % m]
		if abs(b[ax]-a[ax]) < 1e-14:
			if abs(a[ax]-c) < 1e-12:
				vals += [a[o],b[o]]
			continue
		s = (c-a[ax])/(b[ax]-a[ax])
		if -1e-12 <= s <= 1+1e-12:
			vals.append(a[o]+s*(b[o]-a[o]))
	return min(vals),max(vals)

def quadrature(el,sh,ng,I):
	'''physical points, local weights (area / H^2) and the parameters of the
	points, for the active part of el'''
	H,n,t = sh.H,sh.n,sh.t
	gp,gw = np.polynomial.legendre.leggauss(ng)
	gp,gw = (gp+1)/2,gw/2
	XY,W,U = [],[],[]
	for P in _polys(el,I):
		cn = sorted(set(np.round(P[:,n],14)))
		cuts = set(cn)
		cuts |= {sh.xn_of(k) for k in _knots(sh,n,sh.un_of(cn[0]),sh.un_of(cn[-1]))}
		cuts = sorted(cuts)
		for a,b in zip(cuts[:-1],cuts[1:]):
			if b-a < 1e-13:
				continue
			# t-limits are linear in X_n on [a,b]; add the X_n where a limit
			# crosses a knot curve X_t = H (k + S(X_n/H, k))
			la,ha = _section(P,n,a)
			lb,hb = _section(P,n,b)
			sub = {a,b}
			ua = sh.param(_pt(n,a,la)),sh.param(_pt(n,a,ha))
			ub = sh.param(_pt(n,b,lb)),sh.param(_pt(n,b,hb))
			vmin = min(ua[0][t],ub[0][t])-1
			vmax = max(ua[1][t],ub[1][t])+1
			for k in [sh.k0[t]+m for m in range(int(np.floor(vmin-sh.k0[t])),int(np.ceil(vmax-sh.k0[t]))+1)]:
				for (l0,l1) in [(la,lb),(ha,hb)]:
					xs = a+(b-a)*np.linspace(0,1,4*max(sh.ords)+5)
					g = []
					for xn in xs:
						u = [0.,0.]
						u[n],u[t] = sh.un_of(xn),k
						g.append(H*(k+sh.S(u)[0])-(l0+(xn-a)/(b-a)*(l1-l0)))
					g = np.array(g)
					for i in range(len(xs)-1):
						if g[i] == 0 and 0 < i:
							sub.add(xs[i])
						elif g[i]*g[i+1] < 0:
							sub.add(_bisect(sh,n,t,k,a,b,l0,l1,xs[i],xs[i+1]))
			sub = sorted(sub)
			for c0,c1 in zip(sub[:-1],sub[1:]):
				if c1-c0 < 1e-13:
					continue
				w0,w1 = sh.un_of(c0),sh.un_of(c1)
				for un,gwn in zip(w0+(w1-w0)*gp,(w1-w0)*gw):
					xn = sh.xn_of(un)
					wn = H*(1+sh.D(un)[1])*gwn # dX_n
					lo,hi = _section(P,n,xn)
					if hi-lo < 1e-15:
						continue
					u_lo = sh.param(_pt(n,xn,lo))
					u_hi = sh.param(_pt(n,xn,hi),u_lo[t])
					vk = [u_lo[t]]+_knots(sh,t,u_lo[t],u_hi[t])+[u_hi[t]]
					for v0,v1 in zip(vk[:-1],vk[1:]):
						for vt,wt in zip(v0+(v1-v0)*gp,(v1-v0)*gw):
							u = [0.,0.]
							u[n],u[t] = un,vt
							s,sn,st = sh.S(u)
							xy = [0.,0.]
							xy[n],xy[t] = xn,H*(vt+s)
							XY.append(xy)
							U.append(list(u))
							# dX_n dX_t = dX_n H (1+S_t) du_t, local = / H^2
							W.append(wn*wt*(1+st)/H)
	return np.array(XY),np.array(W),np.array(U)

def _pt(n,xn,xt):
	p = [0.,0.]
	p[n],p[1-n] = xn,xt
	return p

def _bisect(sh,n,t,k,a,b,l0,l1,x0,x1):
	H = sh.H
	def g(xn):
		u = [0.,0.]
		u[n],u[t] = sh.un_of(xn),k
		return H*(k+sh.S(u)[0])-(l0+(xn-a)/(b-a)*(l1-l0))
	g0 = g(x0)
	for _ in range(200):
		m = (x0+x1)/2
		gm = g(m)
		if g0*gm <= 0:
			x1 = m
		else:
			x0,g0 = m,gm
		if x1-x0 < 1e-15:
			break
	return (x0+x1)/2

def apply_shift(patch,sh,I):
	'''flag the coarse elements where S != 0 and give them their dof lists'''
	if sh is None:
		return 0
	H,per = sh.H,sh.per
	by_pos = {}
	for l,d in patch.dofs.items():
		k = (round(d.x % 1,9) % 1,round(d.y % 1,9) % 1)
		inside = 0 <= d.x < 1 and 0 <= d.y < 1
		if k not in by_pos or inside:
			by_pos[k] = l
	lo = [_support(p)[0] for p in sh.ords]
	hi = [_support(p)[1] for p in sh.ords]
	ng = I.ng
	count,missing = 0,set()
	for e in patch.elements.values():
		polys = _polys(e,I)
		if not polys:
			continue
		samp = []
		for P in polys:
			for i in range(len(P)):
				for s in np.linspace(0,1,21):
					samp.append(P[i]+s*(P[(i+1) % len(P)]-P[i]))
		us = np.array([sh.param(p) for p in samp])
		if not sh.nonzero_on(us.min(axis=0),us.max(axis=0)):
			assert e.regular, 'strip element at {} is outside the 2D shift'.format(e.loc)
			continue
		XY,Wt,U = quadrature(e,sh,ng,I)
		umin,umax = U.min(axis=0),U.max(axis=0)
		# dofs (grid index k along each axis) with support meeting [umin,umax]
		rng = []
		for ax in (0,1):
			ks = range(int(np.floor(umin[ax]-sh.k0[ax]-hi[ax]))-1,int(np.ceil(umax[ax]-sh.k0[ax]-lo[ax]))+2)
			rng.append([k for k in ks if k+sh.k0[ax]+lo[ax] < umax[ax]-1e-12 and k+sh.k0[ax]+hi[ax] > umin[ax]+1e-12])
		lookups,pos = [],[]
		for ky in rng[1]:
			for kx in rng[0]:
				# dof whose shape-function knots start at k0 + k: position
				# (k + k0 - off) H
				px = H*(kx+sh.k0[0]-sh.off[0])
				py = H*(ky+sh.k0[1]-sh.off[1])
				key = (round(px % 1,9) % 1,round(py % 1,9) % 1)
				if key not in by_pos:
					missing.add(key)
					continue
				lookups.append(by_pos[key])
				pos.append((px,py))
		vals = np.array([sh.phi(u,pos)[0] for u in U]).T if len(pos) else np.zeros((0,len(U)))
		keep = [i for i in range(len(pos)) if np.abs(vals[i]).max() > 1e-14]
		lookups = [lookups[i] for i in keep]
		pos = [pos[i] for i in keep]
		old = set(getattr(e,'dof_lookup_ids',[]))
		e.dof_lookup_ids = lookups
		e.dof_list = [patch.dofs[l] for l in lookups]
		e.dof_ids = [d.ID for d in e.dof_list]
		for l,d in zip(lookups,e.dof_list):
			if l not in old:
				d.add_element(e)
		# the dofs e no longer uses forget it (else they stay active unknowns
		# with no support, e.g. coarse dofs under the fine patch)
		for l in old-set(lookups):
			patch.dofs[l].elements.pop(e.global_ID,None)
		e.warp2 = {'shift':sh,'pos':pos}
		e._warp2_quad = (XY,Wt,U)
		count += 1
	if missing:
		raise RuntimeError('2D shift needs coarse dofs that are not in the patch: {}'.format(sorted(missing)[:10]))
	return count

def element_quad(el):
	'''(physical points, local weights, phi (ndof,npts), local grads (ndof,npts,2))'''
	cache = getattr(el,'_warp_cache',None)
	if cache is not None:
		return cache
	sh,pos = el.warp2['shift'],el.warp2['pos']
	XY,Wt,U = el._warp2_quad
	phi = np.zeros((len(pos),len(U)))
	grad = np.zeros((len(pos),len(U),2))
	for k,u in enumerate(U):
		v,g = sh.phi(u,pos)
		phi[:,k] = v
		grad[:,k] = g
	el._warp_cache = (XY,Wt,phi,grad)
	return el._warp_cache

def element_phi_at(el,xy):
	sh,pos = el.warp2['shift'],el.warp2['pos']
	return sh.phi(sh.param(xy),pos)[0]
