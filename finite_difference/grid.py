'''Composite two-level MAC grid on the periodic unit square.

The refinement options match general_solve: rtype in {'uniform','stripe','square'},
rname in
	stripe: 'vertfinecenter', 'vertcoarsecenter', 'horzfinecenter', 'horzcoarsecenter'
	square: 'finecenter', 'coarsecenter'
N is the number of coarse cells per side (H = 1/N); the fine level has h = H/2.
The region .25 <= t < .75 (in x for 'vert', in y for 'horz', in both for the
square) is fine for '*finecenter' and coarse for '*coarsecenter'. N must be a
multiple of 4 when refined so the region boundary is a coarse grid line.

Unlike the GD meshes there is no zigzag or overlap: the two levels tile the
domain with a sharp interface, as in block-structured AMR.

Indices are kept in fine units (spacing h). A cell is (i0, j0, s) covering
[i0, i0+s) x [j0, j0+s), with s = 1 (fine) or 2 (coarse). A face is a piece of a
cell side shared by exactly two cells; where a coarse cell meets fine cells its
side is split into two fine faces. Each face carries the normal velocity
component (u on faces normal to x, v on faces normal to y).
'''
import numpy as np

STRIPES = {'vertfinecenter':(0,True),'vertcoarsecenter':(0,False),
		   'horzfinecenter':(1,True),'horzcoarsecenter':(1,False)}
SQUARES = {'finecenter':True,'coarsecenter':False}

def fine_region(rtype,rname):
	'''predicate: is the point (x, y) covered by the fine level'''
	inside = lambda t: .25 <= t < .75
	if rtype == 'uniform' or rname is None:
		return lambda x,y: False
	if rtype == 'stripe':
		d,fc = STRIPES[rname]
		return lambda x,y: inside((x,y)[d]) == fc
	if rtype == 'square':
		fc = SQUARES[rname]
		return lambda x,y: (inside(x) and inside(y)) == fc
	raise ValueError('unknown rtype {}'.format(rtype))

def wrap(d):
	'''periodic displacement in (-1/2, 1/2]'''
	return (np.asarray(d)+.5) % 1-.5

class CompositeGrid:
	def __init__(self,N,rtype='uniform',rname=None):
		if rtype != 'uniform' and rname is not None and N % 4:
			raise ValueError('refined grids need N divisible by 4 (got {})'.format(N))
		self.N,self.rtype,self.rname = N,rtype,rname
		self.H = 1/N
		self.h = self.H/2
		M = self.M = 2*N
		fine = fine_region(rtype,rname)

		# ---- cells
		cells = []
		owner = -np.ones((M,M),dtype=int)  # owner[I,J]: cell holding fine unit (I,J)
		for j in range(N):
			for i in range(N):
				if fine((i+.5)/N,(j+.5)/N):
					for dj in (0,1):
						for di in (0,1):
							owner[2*i+di,2*j+dj] = len(cells)
							cells.append((2*i+di,2*j+dj,1))
				else:
					owner[2*i:2*i+2,2*j:2*j+2] = len(cells)
					cells.append((2*i,2*j,2))
		self.owner = owner
		self.cells = np.array(cells)
		h = self.h
		self.cs = self.cells[:,2]*h                       # cell size
		self.cc = (self.cells[:,:2]+self.cells[:,2:3]/2)*h  # cell centres
		self.cvol = self.cs**2
		self.cfine = self.cells[:,2] == 1

		# ---- faces: group unit segments by (normal axis, line, minus cell, plus cell)
		groups = {}
		for ax in (0,1):
			for I in range(M):
				for J in range(M):
					if ax == 0:
						a,b = owner[(I-1) % M,J],owner[I,J]
					else:
						a,b = owner[J,(I-1) % M],owner[J,I]
					if a != b:
						groups.setdefault((ax,I,a,b),[]).append(J)
		fax,fc,flen,fa,fb = [],[],[],[],[]
		for (ax,I,a,b),Js in groups.items():
			J0,J1 = min(Js),max(Js)+1
			t = (J0+J1)/2*h
			fax.append(ax)
			fc.append((I*h,t) if ax == 0 else (t,I*h))
			flen.append((J1-J0)*h)
			fa.append(a); fb.append(b)
		self.fax = np.array(fax)
		self.fc = np.array(fc) % 1
		self.flen = np.array(flen)
		self.fa,self.fb = np.array(fa),np.array(fb)
		# normal distance between the two cell centres (3h/2 across the interface)
		self.fd = np.array([wrap(self.cc[b,ax]-self.cc[a,ax]) for ax,a,b in zip(fax,fa,fb)])
		assert (self.fd > 0).all()
		self.fvol = self.flen*self.fd   # control volume of a face (sums to 1 per component)
		self.ffine = self.flen < 1.5*h
		self.nc,self.nf = len(self.cells),len(self.fax)

	def summary(self):
		return '{} {} N={}: {} cells ({} fine), {} faces ({} fine)'.format(
			self.rtype,self.rname,self.N,self.nc,self.cfine.sum(),self.nf,self.ffine.sum())
