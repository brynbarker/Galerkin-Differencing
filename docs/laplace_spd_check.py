'''Numerical check of the hypotheses and conclusion of the SPD proposition for
the constrained Laplacian A = C^T K C (docs/laplace_spd.tex).

usage: python docs/laplace_spd_check.py <repo> [N] [rtype] [rname]
'''
import sys,io,os,contextlib,time
import numpy as np
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'square'
rname = sys.argv[4] if len(sys.argv) > 4 else 'finecenter'
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve.integration import is_warped

for dofloc,ords in (('xside',[2,1]),('yside',[1,2]),('xside',[3,2]),('cell',[1,1])):
	t0 = time.time()
	with contextlib.redirect_stdout(io.StringIO()):
		var = SingleComponentVariable(N,2,dofloc,rtype,rname,None,ords,zigzag=True)
		op = var.setup_laplace()
	I = var.integrator
	print('== {} {} (geometry {}), {} {} N={} ({:.0f}s)'.format(dofloc,ords,var.geom,rtype,rname,N,time.time()-t0))
	# H1: positive weights; H2: SPD metric tensors (reference tables)
	minw,minG,asymKe,minKe = np.inf,np.inf,0.,np.inf
	for key in I.jac_det_vals:
		for sid in I.jac_det_vals[key]:
			tri = I.map_class.shape[key][sid]
			wq = I._flat_weights(tri)
			for op_ in I._ops(key):
				jw = I.jac_det_vals[key][sid][op_].flatten()*wq
				G = I.jac_mat_vals[key][sid][op_].reshape(-1,3)
				minw = min(minw,jw.min())
				for a,b,c in G:
					minG = min(minG,np.linalg.eigvalsh([[a,b],[b,c]]).min())
	nwarp = 0
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			Ke = I.element_matrix(e,'k')
			asymKe = max(asymKe,np.abs(Ke-Ke.T).max())
			minKe = min(minKe,np.linalg.eigvalsh((Ke+Ke.T)/2).min())
			if is_warped(e):
				nwarp += 1
				pts,wts,phi,grad = I._warp_quad(e)
				minw = min(minw,np.min(wts))
	print('  H1  min quadrature weight x |J|          {:+.3e}'.format(minw))
	print('  H2  min eigenvalue of the metric G_q      {:+.3e}'.format(minG))
	print('      element matrices: max |Ke-Ke^T| {:.1e}, min eig {:+.1e} ({} warped elements)'.format(asymKe,minKe,nwarp))
	C = var.constraints
	K = op.spA.toarray()
	Cd = C.spC.toarray()
	A = Cd.T@K@Cd
	ones = np.ones(Cd.shape[1])
	print('  C 1 = 1 (constants reproduced):            {:.1e}'.format(np.abs(Cd@ones-1).max()))
	# H4: linear independence of the global basis = full column rank of C
	sv = np.linalg.svd(Cd,compute_uv=False)
	print('  H4  rank C = {} of {} columns (min sv {:.2e})'.format(int(np.sum(sv > 1e-10*sv.max())),Cd.shape[1],sv.min()))
	w = np.linalg.eigvalsh((A+A.T)/2)
	print('  A: |A-A^T| = {:.1e};  eigenvalues: {:+.1e} {:+.1e} | {:+.3e} {:+.3e}  (max {:.2f})'.format(
		np.abs(A-A.T).max(),w[0],w[1] if len(w)>1 else 0,w[1],w[2],w[-1]))
	print('      kernel dim (eig < 1e-10 max): {};  |A 1| = {:.1e}'.format(int(np.sum(np.abs(w) < 1e-10*w[-1])),np.abs(A@ones).max()))
	Kw = np.linalg.eigvalsh((K+K.T)/2)
	print('      unconstrained K: kernel dim {} (per-level constants + unsupported dofs)'.format(int(np.sum(np.abs(Kw) < 1e-10*Kw[-1]))))
