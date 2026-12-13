'''MAC operators on a CompositeGrid, as sparse matrices.

divergence(g)        cells x faces, conservative: the flux through a coarse side
                     split into fine faces is the sum of the fine-face fluxes
gradient(g, kind)    faces x cells
	'adjoint'   G = -W^{-1} D^T V (W = face volumes, V = cell volumes): the exact
	            adjoint of D, so D G is symmetric in the V inner product, but the
	            difference across a coarse-fine face uses centres offset
	            tangentially by h/2 (O(1) local error there)
	'interp'    (p(x_f + s/2 n) - p(x_f - s/2 n)) / s, with the missing coarse-side
	            value interpolated: consistent, not the adjoint of D
laplacian(g)         faces x faces, componentwise 5-point stencil on each face's
                     own level; stencil points that are not faces of that
                     component and level (they fall on the other level) are
                     ghost values from a local least-squares quadratic fit
                     through nearby faces of the same component. On a uniform
                     grid this is the standard MAC Laplacian. With refinement
                     it is neither symmetric nor, in general, definite.
'''
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .grid import wrap

def _key(p):
	q = np.round(np.asarray(p) % 1,10) % 1
	return (float(q[0]),float(q[1]))

class LSInterp:
	'''value at a point as a linear combination of nearby point values,
	from a weighted least-squares quadratic fit (exact for quadratics)'''
	def __init__(self,pts):
		self.pts = np.asarray(pts) % 1
		self.tree = cKDTree(self.pts,boxsize=1)

	def weights(self,x,scale):
		x = np.asarray(x) % 1
		for k in (12,16,20,25,30):
			k = min(k,len(self.pts))
			dist,idx = self.tree.query(x,k=k)
			d = wrap(self.pts[idx]-x)/scale
			V = np.column_stack([np.ones(k),d[:,0],d[:,1],d[:,0]**2,d[:,0]*d[:,1],d[:,1]**2])
			om = 1/(1+(dist/scale)**2)**2
			A = V*om[:,None]
			if np.linalg.matrix_rank(A,tol=1e-8) == 6:
				coef = np.linalg.pinv(A)          # (6, k): fit = pinv(A) (om * values)
				return idx,coef[0]*om
		raise RuntimeError('degenerate interpolation stencil at {}'.format(x))

def divergence(g):
	r,c,v = [],[],[]
	for f in range(g.nf):
		a,b = g.fa[f],g.fb[f]
		r += [a,b]; c += [f,f]; v += [g.flen[f]/g.cvol[a],-g.flen[f]/g.cvol[b]]
	return sparse.csr_matrix((v,(r,c)),shape=(g.nc,g.nf))

def gradient(g,kind='interp'):
	if kind == 'adjoint':
		D = divergence(g)
		return (-sparse.diags(1/g.fvol)@D.T@sparse.diags(g.cvol)).tocsr()
	centres = {_key(x): i for i,x in enumerate(g.cc)}
	interp = LSInterp(g.cc)
	r,c,v = [],[],[]
	for f in range(g.nf):
		ax = g.fax[f]
		s = g.flen[f]  # spacing of the face's level
		n = np.zeros(2); n[ax] = 1
		for sgn in (1,-1):
			x = g.fc[f]+sgn*s/2*n
			i = centres.get(_key(x))
			if i is not None:
				r.append(f); c.append(i); v.append(sgn/s)
			else:
				idx,w = interp.weights(x,s)
				r += [f]*len(idx); c += list(idx); v += list(sgn*w/s)
	return sparse.csr_matrix((v,(r,c)),shape=(g.nf,g.nc))

def laplacian(g):
	r,c,v = [],[],[]
	for ax in (0,1):
		ids = np.where(g.fax == ax)[0]
		# same-level lookup: (position, spacing) -> face
		at = {(_key(g.fc[f]),round(g.flen[f],12)): f for f in ids}
		interp = LSInterp(g.fc[ids])
		for f in ids:
			s = g.flen[f]
			r.append(f); c.append(f); v.append(-4/s**2)
			for e in ((1,0),(-1,0),(0,1),(0,-1)):
				x = g.fc[f]+s*np.array(e)
				nb = at.get((_key(x),round(s,12)))
				if nb is not None:
					r.append(f); c.append(nb); v.append(1/s**2)
				else:
					idx,w = interp.weights(x,s)
					r += [f]*len(idx); c += list(ids[idx]); v += list(w/s**2)
	return sparse.csr_matrix((v,(r,c)),shape=(g.nf,g.nf))
