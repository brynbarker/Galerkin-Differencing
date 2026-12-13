'''Steady periodic Stokes on a (composite) MAC grid:  -mu lap u + grad p = f,  div u = 0.

	s = MACStokes(N, rtype='uniform', rname=None, mu=1, grad='interp')
	s.solve('shifted')   -> dict of errors

Operators can be supplied instead of built (e.g. effective stencils extracted
from a Galerkin-differencing discretization on the same unknowns):
	MACStokes(N, ..., ops=dict(D=..., G=..., L=..., F=...))
D: cells x faces, G: faces x cells, L: faces x faces (the momentum equation is
-mu L u + G p = F f), F: faces x faces forcing operator applied to point values
of f (identity for finite differences; a consistent mass matrix, suitably
scaled, for Galerkin stencils). Any operator left out is built as usual.

Unknowns: the normal velocity on every face (u on x-normal faces, v on
y-normal faces) and the pressure at every cell centre. The three periodic
null modes (constant u, constant v, constant p) are removed by bordering the
system with the weighted mean of each and a multiplier per mean.
'''
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla
from .grid import CompositeGrid
from . import operators

TP = 2*np.pi

def _problem(name,mu):
	'''exact divergence-free velocity, pressure and the forcing they need'''
	if name == 'taylor':
		a,b,c,d = 0.,0.,0.,0.
	elif name == 'shifted':  # phases keep the solution off the grid's symmetry lines
		a,b,c,d = .1,.3,.2,.4
	else:
		raise ValueError(name)
	u = lambda x,y: np.sin(TP*(x+a))*np.cos(TP*(y+b))
	v = lambda x,y: -np.cos(TP*(x+a))*np.sin(TP*(y+b))
	p = lambda x,y: np.cos(TP*(x+c))*np.sin(TP*(y+d))
	px = lambda x,y: -TP*np.sin(TP*(x+c))*np.sin(TP*(y+d))
	py = lambda x,y: TP*np.cos(TP*(x+c))*np.cos(TP*(y+d))
	fx = lambda x,y: 2*TP**2*mu*u(x,y)+px(x,y)
	fy = lambda x,y: 2*TP**2*mu*v(x,y)+py(x,y)
	return u,v,p,fx,fy

class MACStokes:
	def __init__(self,N,rtype='uniform',rname=None,mu=1.,grad='interp',ops=None):
		self.g = g = CompositeGrid(N,rtype,rname)
		self.mu = mu
		given = ops or {}
		self.D = given['D'] if 'D' in given else operators.divergence(g)
		self.G = given['G'] if 'G' in given else operators.gradient(g,grad)
		self.L = given['L'] if 'L' in given else operators.laplacian(g)
		self.F = given.get('F')
		nf,nc = g.nf,g.nc
		wx = np.where(g.fax == 0,g.fvol,0.)
		wy = np.where(g.fax == 1,g.fvol,0.)
		Z = lambda m,n: sparse.csr_matrix((m,n))
		col = lambda w: sparse.csr_matrix(w.reshape(-1,1))
		# [ -mu L   G   wx  wy  0 ] [u ]   [f]
		# [  D      0   0   0   1 ] [p ] = [0]
		# [ wx^T    0               ] [lu]   [0]   mean u = 0
		# [ wy^T    0               ] [lv]   [0]   mean v = 0
		# [  0     V^T              ] [lp]   [0]   mean p = 0
		self.A = sparse.bmat([
			[-mu*self.L,self.G,col(wx),col(wy),Z(nf,1)],
			[self.D,Z(nc,nc),Z(nc,1),Z(nc,1),col(np.ones(nc))],
			[col(wx).T,Z(1,nc),None,None,None],
			[col(wy).T,Z(1,nc),None,None,None],
			[Z(1,nf),col(g.cvol).T,None,None,None]],format='csc')

	def solve(self,problem='shifted'):
		g = self.g
		u,v,p,fx,fy = _problem(problem,self.mu)
		X,Y = g.fc[:,0],g.fc[:,1]
		F = np.where(g.fax == 0,fx(X,Y),fy(X,Y))
		if self.F is not None:
			F = self.F@F
		rhs = np.concatenate([F,np.zeros(g.nc+3)])
		sol = sla.spsolve(self.A,rhs)
		U,P = sol[:g.nf],sol[g.nf:g.nf+g.nc]
		self.U,self.P = U,P
		Ue = np.where(g.fax == 0,u(X,Y),v(X,Y))
		Pe = p(g.cc[:,0],g.cc[:,1])
		eu = U-Ue
		ep = P-Pe
		ep -= (g.cvol@ep)/g.cvol.sum()
		return dict(
			u_L2=np.sqrt(g.fvol@eu**2),u_Linf=np.abs(eu).max(),
			p_L2=np.sqrt(g.cvol@ep**2),p_Linf=np.abs(ep).max(),
			div=np.abs(self.D@U).max(),
			multipliers=sol[-3:])

	def laplacian_symmetry(self):
		'''how far -L is from symmetric positive semidefinite in the face-volume
		inner product: ||WL - (WL)^T|| / ||WL||, and the extreme real parts of
		the eigenvalues of -L (dense; small grids only)'''
		W = sparse.diags(self.g.fvol)
		K = (-(W@self.L)).toarray()
		asym = np.abs(K-K.T).max()/np.abs(K).max()
		ev = np.linalg.eigvals(-self.L.toarray())
		return dict(asym=asym,min_re=ev.real.min(),max_im=np.abs(ev.imag).max(),
					min_eig_sym=np.linalg.eigvalsh((K+K.T)/2).min())
