'''Split of the velocity Laplacian into "div" and "curl" parts, MAC style.

usage: python docs/velocity_laplace_split.py <repo> [N] [rtype] [rname]

MAC: L_u = Dx^T Dx (face -> cell centre -> face) + Dy^T Dy (face -> corner -> face).
Ours (set B, centred): u in S(2,1), v in S(1,2), p in S(1,1), all knots at cell
centres. Since d/dx S(2,1) = S(1,1) = Q on a uniform grid,
  (du/dx, du'/dx) = Bx^T M_p^-1 Bx   exactly,
so A_u = Bx^T M_p^-1 Bx + (du/dy, du'/dy), and for the vector Laplacian
  A = B^T M_p^-1 B + (curl u, curl u')   (periodic: |grad u|^2 = div^2 + curl^2).
On the uniform grid the remainders are checked against tensor-product 1D
matrices (spectra). On any conforming periodic mesh A - B^T M_p^-1 B >= 0.
'''
import sys,io,os,contextlib,time
import numpy as np
from scipy import sparse
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'uniform'
rname = sys.argv[4] if len(sys.argv) > 4 else None
if rname == 'none': rname = None
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
h = 1/N

def constrained(var,kind):
	C = var.constraints
	rows,cols,vals = [],[],[]
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			m = var.integrator.element_matrix(e,kind)
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for i,gi in enumerate(ids):
				for j,gj in enumerate(ids):
					rows.append(gi); cols.append(gj); vals.append(m[i,j])
	F = sparse.coo_matrix((vals,(rows,cols)),shape=(C.size,C.size)).tocsc()
	X = (C.spC.T@F@C.spC).toarray()
	return (X+X.T)/2

t0 = time.time()
with contextlib.redirect_stdout(io.StringIO()):
	s = StokesFlow(N,2,rtype,rname,vars=[None,None,None],ords=[2,1,1],zigzag=True)
nu,nv,npr = s.C_sizes
nvel = nu+nv
sysd = s.sys.toarray()
A = (sysd[:nvel,:nvel]+sysd[:nvel,:nvel].T)/2
B = sysd[nvel:,:nvel]
Mp = constrained(s.pressure,'m')
X = B.T@np.linalg.solve(Mp,B)             # (Pi_Q div u, Pi_Q div u')
Bx = B[:,:nu]
Xu = Bx.T@np.linalg.solve(Mp,Bx)          # (Pi_Q du/dx, Pi_Q du'/dx)
Au = A[:nu,:nu]
ev = lambda Y: np.sort(np.linalg.eigvalsh((Y+Y.T)/2))
print('== {} {} N={} ({:.0f}s): u {}, v {}, p {} true dofs'.format(rtype,rname,N,time.time()-t0,nu,nv,npr))
print('  A - B^T Mp^-1 B   (curl part + projection loss): min eig {:+.2e}  (>= 0 expected)'.format(ev(A-X)[0]))
print('  A_u - Bx^T Mp^-1 Bx (du/dy part + loss):           min eig {:+.2e}'.format(ev(Au-Xu)[0]))

if rtype == 'uniform':
	# 1D periodic matrices by exact Gauss quadrature per knot span
	gp,gw = np.polynomial.legendre.leggauss(6)
	def b1(t): return np.clip(1-np.abs(t),0,None)
	def db1(t): return np.where(np.abs(t) < 1,-np.sign(t),0.)
	def b2(t):
		t = np.abs(t); return np.where(t < .5,.75-t**2,np.where(t < 1.5,.5*(1.5-t)**2,0.))
	def db2(t):
		a = np.abs(t); return np.sign(t)*np.where(a < .5,-2*a,np.where(a < 1.5,-(1.5-a),0.))
	# knots at cell centres (k+1/2)h: quadratic dofs at faces kh, linear dofs at centres (k+1/2)h
	spans = [((k+.5)*h,(k+1.5)*h) for k in range(N)]
	X1 = np.concatenate([(a+b)/2+(b-a)/2*gp for a,b in spans]); W1 = np.concatenate([(b-a)/2*gw for a,b in spans])
	def wrap(d): return (d+.5) % 1-.5
	q = lambda k: (b2(wrap(X1-k*h)/h),db2(wrap(X1-k*h)/h)/h)          # quadratic at face k
	l = lambda k: (b1(wrap(X1-(k+.5)*h)/h),db1(wrap(X1-(k+.5)*h)/h)/h) # hat at centre k
	def gram(f,g,df=False,dg=False):
		return np.array([[np.sum(W1*f(i)[int(df)]*g(j)[int(dg)]) for j in range(N)] for i in range(N)])
	M2,K2 = gram(q,q),gram(q,q,True,True)
	M1,K1 = gram(l,l),gram(l,l,True,True)
	P = gram(q,l,False,True)   # int quad_i hat_j'
	# u: x quad, y hat;  v: x hat, y quad
	Kxx_u = np.kron(K2,M1)     # (du/dx, du'/dx)
	Kyy_u = np.kron(M2,K1)     # (du/dy, du'/dy)
	Au_t = Kxx_u+Kyy_u
	# curl u = dv/dx - du/dy ; (curl, curl) blocks
	Cuu = np.kron(M2,K1); Cvv = np.kron(K1,M2)
	Cuv = -np.kron(P,P.T)      # -(du/dy, dv'/dx) = -(int quad hat')_x (int hat' quad)_y
	Ccurl = np.block([[Cuu,Cuv],[Cuv.T,Cvv]])
	d = lambda a,b: np.abs(ev(a)-ev(b)).max()
	print('  uniform, spectra (max |difference|):')
	print('    A_u(code)            vs K2(x)M1 + M2(x)K1      {:.1e}'.format(d(Au,Au_t)))
	print('    Bx^T Mp^-1 Bx        vs (du/dx,du\'/dx)=K2(x)M1 {:.1e}   <- exact "square root"'.format(d(Xu,Kxx_u)))
	print('    A_u - Bx^T Mp^-1 Bx  vs (du/dy,du\'/dy)=M2(x)K1 {:.1e}   <- corner (MAC Dy^T Dy) part'.format(d(Au-Xu,Kyy_u)))
	print('    A - B^T Mp^-1 B      vs (curl u, curl u\')      {:.1e}   <- grad-div + curl-curl'.format(d(A-X,Ccurl)))
	print('    (scale: max eig of A = {:.2f})'.format(ev(A)[-1]))
