'''Pseudo-divergence whose "div grad" is exactly our pressure Laplacian (uniform).

usage: python docs/pseudo_divergence.py <repo> [N]

p in S(1,1) (hats, cell-centre knots). Gradient tested against
V~ = S(0,1) x S(1,0): boxes between cell centres (centred on faces) times hats.
1D: D1 = face-cell difference (+-1), K1 = D1^T D1 / h, M1 = linear mass.
  G~x = D1 kron M1,  M~u = h I kron M1  =>  G~x^T M~u^-1 G~x = K1 kron M1
  A_p = K1 kron M1 + M1 kron K1 = B~ M~^-1 B~^T,  B~ = -G~^T.
Compares against the code's assembled (constrained) pressure Laplacian.
'''
import sys,io,os,contextlib
import numpy as np
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
h = 1/N
I = np.eye(N)
S = np.roll(I,1,axis=1)                    # periodic shift
D1 = I-S                                   # face j: p(cell j) - p(cell j-1) (up to sign/orientation)
M1 = h*(2/3*I+1/6*(S+S.T))                 # linear (hat) mass, periodic
K1 = (2*I-S-S.T)/h                         # linear stiffness
print('1D:  D1^T D1 / h == K1 :',np.abs(D1.T@D1/h-K1).max())
Gx,Gy = np.kron(D1,M1),np.kron(M1,D1)
Mux,Muy = np.kron(h*I,M1),np.kron(M1,h*I)
L = Gx.T@np.linalg.solve(Mux,Gx)+Gy.T@np.linalg.solve(Muy,Gy)
Ap_tensor = np.kron(K1,M1)+np.kron(M1,K1)
print('2D:  B~ M~^-1 B~^T == K1(x)M1 + M1(x)K1 :',np.abs(L-Ap_tensor).max())
with contextlib.redirect_stdout(io.StringIO()):
	var = SingleComponentVariable(N,2,'cell','uniform',None,None,[1,1],zigzag=True)
	op = var.setup_laplace()
C = var.constraints.spC.toarray()
Ap = C.T@op.spA.toarray()@C
e1,e2 = np.sort(np.linalg.eigvalsh((Ap+Ap.T)/2)),np.sort(np.linalg.eigvalsh(L))
print('code A_p ({} true dofs) vs pseudo-div product ({}): max eigenvalue difference {:.1e} (max eig {:.2f})'.format(
	Ap.shape[0],L.shape[0],np.abs(e1-e2).max(),e1.max()))
