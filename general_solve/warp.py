'''Spread-out coarse map next to a zigzag strip.

On a strip trapezoid/triangle the coarse shape-function inputs are warped so
the coarse knots land on fine dofs where the fine squares start:
  side data (xside, vertical strip): eta = Y - S(x)
  cell data (vertical strip):        xi = 2X_loc, eta = Y - xi_loc/2
(horizontal strips: x and y swapped). If the warp only lives in the strip, the
coarse space stops reproducing linears once p normal to the interface is >= 2:
the coarse dofs next to the strip also cover unwarped squares.

Here the warp is one map for the whole coarse patch, written with a parameter
c along the normal direction n (x for a vertical strip):
  physical normal coordinate  = c + H D(c)
  tangential input            = (tangential coordinate)/H - S(c)
  normal input                = c/H
with D and S coarse splines in c (the coarse shape-function basis in the normal
direction). D = 0 for side data. On every strip cell D and S equal the strip
maps; elsewhere they are the minimum-norm fit (MODE 'local': nonzero within p
cells of a strip) or the fit minimizing int (D^(p))^2 + (S^(p))^2 (MODE
'smooth': a fixed smooth deformation of the coarse region). Since c/H + D and
S are in the coarse space, 1, x and y stay in the coarse space; with 'smooth'
the map is smooth independent of H, so higher-order terms are approximated to
full order as well.

Coarse squares where D or S != 0 become "warped" squares (el.warp): their dof
list grows to every coarse dof whose function is nonzero there, and the
integrator splits them along the knot lines (c = knot, tangential input =
integer), which are no longer the square's edges.
'''
import numpy as np
from general_solve import shape_functions
from general_solve.integration import get_map_class, get_el_key, test_inds

TOL = 1e-12
SPREAD = True # False: warp only inside the strip (old behaviour)
MODE = 'smooth' # 'local' or 'smooth', see above
# degree of the spline D and S are fitted in. One common degree gives every
# variable (velocity components and pressure) the same coarse map, which
# div V in Q needs; it must be >= the largest normal order so the map is
# smooth enough for it (C^1 for quadratics). None: each variable's own order
FIT_DEGREE = None

def _support(p):
	'''support [lo,hi] of the degree-p reference B-spline (in its argument)'''
	lo = -((p+1)//2)
	return lo,lo+p+1

def _basis(p):
	return lambda t: shape_functions.func_map[False][p](t,1)

def _wrap(d):
	'''periodic difference in [-1/2,1/2)'''
	return (d+.5)%1-.5

def _pkey(x,y):
	return (round(x%1,9)%1,round(y%1,9)%1)

def input_shifts(el,xy,ords,H,map_class):
	'''per dof of el: (unwarped - actual) shape-function argument in x and y
	at the physical point xy; unwarped = (xy - dof)/H'''
	key = get_el_key(el)
	op = getattr(el,'map_type',0) or 0
	local = el.Tinv(xy)
	if key in ['quad','qin','qout']:
		xi,eta = local
	else:
		xi,eta = map_class.wrappers[key](local,op)
	xL,yL = ords[0]//2,ords[1]//2
	out = []
	for d,(i,j) in zip(el.dof_list,test_inds(ords,key,op)):
		out.append(((xy[0]-d.x)/H-(xi+xL-j),(xy[1]-d.y)/H-(eta+yL-i)))
	return np.array(out)

def _sample_local(el,rng):
	a,b = rng.random(2)*.96+.02
	if el.tri and a+b > 1:
		a,b = 1-a,1-b
	return (a,b)

def _normal_axis(el):
	'''0 for a vertical strip (map types 0/2), 1 for a horizontal one (1/3)'''
	return 0 if el.map_type in (0,2) else 1

class Warp:
	'''D(c), S(c) = sum_k coef_k B((c-C_k)/H - off), C_k the coarse dof
	positions along the normal axis n'''
	def __init__(self,n,p,H,cols,off):
		self.n,self.p,self.H = n,p,H
		self.cols,self.off = np.asarray(cols),off
		self.B = _basis(p)
		self.dcoefs = np.zeros(len(cols))
		self.scoefs = np.zeros(len(cols))

	def rows(self,c):
		c = np.atleast_1d(c)
		return np.array([[self.B(_wrap(ci-Ck)/self.H-self.off) for Ck in self.cols] for ci in c])

	def D(self,c):
		return self.rows(c) @ self.dcoefs

	def S(self,c):
		return self.rows(c) @ self.scoefs

	def knot0(self):
		'''a knot position of the basis in c'''
		return self.cols[0]+self.H*self.off

def _smooth_energy(w):
	'''E with d^T E d = sum over knot spans of (d^(p))^2 (in units of H)'''
	p,H = w.p,w.H
	ncol = len(w.cols)
	t = np.linspace(.05,.95,2*p+3)
	starts = sorted({round((w.knot0()+H*n) % 1,12) for n in range(int(round(1/H)))})
	E = np.zeros((ncol,ncol))
	for c0 in starts:
		R = w.rows(c0+H*t)
		a = np.zeros(ncol)
		for k in np.nonzero(np.abs(R).max(axis=0) > 0)[0]:
			a[k] = np.poly1d(np.polyfit(t,R[:,k],p)).deriv(p)(0)
		E += np.outer(a,a)
	return E

def _fit(w,A,vals,E):
	d0 = np.linalg.lstsq(A,vals,rcond=None)[0]
	if E is None:
		return d0
	from scipy.linalg import null_space
	Z = null_space(A)
	if Z.shape[1] == 0:
		return d0
	y = np.linalg.lstsq(Z.T@E@Z,-Z.T@E@d0,rcond=None)[0]
	return d0+Z@y

def build_warp(patch,dofloc,nsamp=8):
	'''global coarse map for the patch, or None if the patch has no strip
	(or strips in both directions, as for square refinement of cell data)'''
	strips = [e for e in patch.elements.values() if not e.regular]
	regs = [e for e in patch.elements.values() if e.regular]
	if not strips or not regs:
		return None
	normals = {_normal_axis(e) for e in strips}
	if len(normals) > 1:
		print('warp: strips in both directions: not spread out')
		return None
	n = normals.pop()
	ords,H = patch.ords,patch.h
	# only for stripes: a strip must run the whole period along the interface.
	# (square refinement: a warp in one direction also warps the coarse squares
	# next to the unified edges, where the coarse trace then no longer nests)
	rows = {int(np.floor(e.loc[1-n]/H+1e-9)) % int(round(1/H)) for e in strips if not e.tri}
	if len(rows) < int(round(1/H)):
		print('warp: strips do not run the whole period (square refinement): not spread out')
		return None
	mc = get_map_class(dofloc)
	e0 = regs[0]
	off = input_shifts(e0,e0.T((.37,.61)),ords,H,mc)
	assert np.ptp(off,axis=0).max() < 1e-9
	off = off[0]
	rng = np.random.default_rng(0)
	pts,shifts = [],[]
	for e in strips:
		for _ in range(nsamp):
			xy = e.T(_sample_local(e,rng))
			sh = input_shifts(e,xy,ords,H,mc)
			assert np.ptp(sh,axis=0).max() < 1e-9, 'strip shift depends on the dof'
			pts.append(xy)
			shifts.append(sh[0]-off)
	pts,shifts = np.array(pts),np.array(shifts)
	if np.abs(shifts).max() < 1e-10:
		return None
	# normal: input = (x - H*shift)/H = c/H, so c = x - H*shift and D(c) = shift
	c = pts[:,n]-H*shifts[:,n]
	cols = sorted({round(getattr(d,'xy'[n]) % 1,10) for d in patch.dofs.values()})
	pw = ords[n] if FIT_DEGREE is None else max(FIT_DEGREE,ords[n])
	w = Warp(n,pw,H,cols,off[n])
	A = w.rows(c)
	E = _smooth_energy(w) if MODE == 'smooth' else None
	w.dcoefs = _fit(w,A,shifts[:,n],E)
	w.scoefs = _fit(w,A,shifts[:,1-n],E)
	w.residual = max(np.abs(A@w.dcoefs-shifts[:,n]).max(),np.abs(A@w.scoefs-shifts[:,1-n]).max())
	if w.residual > 1e-9:
		print('warp: strip map is not one coarse spline (residual {:.1e})'.format(w.residual))
	cc = np.linspace(0,1,4001)
	slope = 1+np.gradient(w.D(cc),cc)*H
	assert slope.min() > 0, 'warp: normal map is not monotone'
	return w

def _inverse(f,target,lo,hi):
	'''u in [lo,hi] with f(u) = target, f increasing'''
	for _ in range(200):
		mid = (lo+hi)/2
		if f(mid) < target:
			lo = mid
		else:
			hi = mid
		if hi-lo < 1e-15:
			break
	return (lo+hi)/2

def apply_warp(patch,w):
	'''give every coarse square where D or S != 0 its local warp (polynomials
	per knot span) and the extra dofs it then needs'''
	if w is None:
		return 0
	ords,H,n = patch.ords,patch.h,w.n
	p,q = ords[n],ords[1-n] # normal, tangential orders
	pw = max(p,w.p) # D, S are polynomials of degree w.p on knot spans
	t = np.linspace(0,1,2*pw+5)
	by_pos = {}
	for l,d in patch.dofs.items():
		k = _pkey(d.x,d.y)
		inside = 0 <= d.x < 1 and 0 <= d.y < 1
		if k not in by_pos or inside:
			by_pos[k] = l
	count = 0
	for e in patch.elements.values():
		if not e.regular:
			continue
		e0 = e.loc[n]
		# knot spans in u (c = e0 + H u) are [m, m+1] when e0 is a knot
		phase = ((e0-w.knot0())/H) % 1
		assert min(phase,1-phase) < 1e-8, 'coarse square at {} is not on a knot'.format(e.loc)
		dfun = lambda u: w.D(e0+H*np.asarray(u))
		sfun = lambda u: w.S(e0+H*np.asarray(u))
		if np.abs(dfun(np.linspace(-.5,1.5,41))).max() < TOL and np.abs(sfun(np.linspace(-.5,1.5,41))).max() < TOL:
			continue
		nu_of_u = lambda u: float(u+dfun(u)[0])
		u0 = _inverse(nu_of_u,0.,-3.,3.)
		u1 = _inverse(nu_of_u,1.,-3.,3.)
		spans = {}
		for m in range(int(np.floor(u0+1e-12)),int(np.ceil(u1-1e-12))):
			uu = m+t
			sv,dv = sfun(uu),dfun(uu)
			sp,dp = np.poly1d(np.polyfit(uu,sv,pw)),np.poly1d(np.polyfit(uu,dv,pw))
			err = max(np.abs(sp(uu)-sv).max(),np.abs(dp(uu)-dv).max())
			assert err < 1e-9, 'warp is not polynomial on a knot span ({:.1e})'.format(err)
			spans[m] = (sp,sp.deriv(),dp,dp.deriv())
		uu = np.linspace(u0,u1,401)
		sv = sfun(uu)
		Ln,Lq = p//2,q//2
		lo_n,hi_n = _support(p)
		lo_q,hi_q = _support(q)
		# normal input u in [u0,u1], tangential input in [-max S, 1 - min S]
		a_lo,a_hi = u0+1e-12,u1-1e-12
		b_lo,b_hi = -sv.max()+1e-12,1-sv.min()-1e-12
		nrng = range(int(np.floor(a_lo+Ln-hi_n))+1,int(np.ceil(a_hi+Ln-lo_n)))
		trng = range(int(np.floor(b_lo+Lq-hi_q))+1,int(np.ceil(b_hi+Lq-lo_q)))
		if n == 0:
			inds = [(i,j) for i in trng for j in nrng]
		else:
			inds = [(i,j) for i in nrng for j in trng]
		strt = patch._stencil_start(e.ind)
		d00 = patch.dofs[strt]
		lookups = []
		for (i,j) in inds:
			l = strt+patch.lens[0]*i+j
			c = strt % patch.lens[0]+j
			if l not in patch.dofs or not 0 <= c < patch.lens[0]:
				# past the padded grid (a column past the row end would wrap
				# to the next row): use the periodic image
				key = _pkey(d00.x+j*H,d00.y+i*H)
				assert key in by_pos, 'warped square at {} needs dofs outside the patch'.format(e.loc)
				l = by_pos[key]
			lookups.append(l)
		old = set(e.dof_lookup_ids)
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
		e.warp = {'n':n,'spans':spans,'inds':inds,'u':(u0,u1)}
		count += 1
	return count
