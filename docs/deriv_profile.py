'''Derivative error of the L2 projection in one variable's space, along a line.
Isolates whether the constrained space approximates derivatives poorly next
to one fine edge (no Stokes, no divergence).

usage: python docs/deriv_profile.py <repo> [N] [rtype] [rname] [y0]
'''
import sys,io,os,contextlib,time
import numpy as np
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rtype = sys.argv[3] if len(sys.argv) > 3 else 'stripe'
rname = sys.argv[4] if len(sys.argv) > 4 else 'vertfinecenter'
y0 = float(sys.argv[5]) if len(sys.argv) > 5 else .15625
sys.path.insert(0,repo)
from finite_difference.gd_stencils import _patch_vectors,constrained_mass
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
TP = 2*np.pi
cases = [('xside',[2,1],'u(x,y)',lambda x,y: np.sin(TP*(x+.1))*np.cos(TP*(y+.3)),
		  lambda x,y: TP*np.cos(TP*(x+.1))*np.cos(TP*(y+.3)),0),
		 ('xside',[2,1],'g(x)',lambda x,y: np.sin(TP*(x+.1))+0*y,
		  lambda x,y: TP*np.cos(TP*(x+.1))+0*y,0),
		 ('yside',[1,2],'v(x,y)',lambda x,y: -np.cos(TP*(x+.1))*np.sin(TP*(y+.3)),
		  lambda x,y: -TP*np.cos(TP*(x+.1))*np.cos(TP*(y+.3)),1),
		 ('cell',[1,1],'g(x)',lambda x,y: np.sin(TP*(x+.1))+0*y,
		  lambda x,y: TP*np.cos(TP*(x+.1))+0*y,0)]
built = {}
xs = np.linspace(.02,.98,97)
out = {}
for dofloc,ords,name,f,df,ax in cases:
	key = (dofloc,tuple(ords))
	if key not in built:
		t0 = time.time()
		with contextlib.redirect_stdout(io.StringIO()):
			built[key] = SingleComponentVariable(N,2,dofloc,rtype,rname,None,ords,zigzag=True)
		var = built[key]
		print('{} {}: built in {:.0f}s, trace residual {:.1e}'.format(dofloc,ords,time.time()-t0,
			getattr(var.constraints,'trace_residual',np.nan)))
	var = built[key]
	C = var.constraints; spC = C.spC
	M = constrained_mass(var).toarray()
	c = spC@np.linalg.solve(M,spC.T@_patch_vectors(var,[f])[0])
	mesh,I = var.mesh,var.integrator
	def fh(x,y):
		x,y = x%1.,y%1.
		e,sh = mesh.loc_to_el([min(x,1-1e-13),min(y,1-1e-13)])
		L = 1 if sh > 0 else 0
		ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
		return I.element_phi_at(e,np.array([x,y]))@c[ids]
	d = 1e-6
	err,derr = [],[]
	for x in xs:
		err.append(fh(x,y0)-f(x,y0))
		if ax == 0: g = (fh(x+d,y0)-fh(x-d,y0))/(2*d)
		else: g = (fh(x,y0+d)-fh(x,y0-d))/(2*d)
		derr.append(g-df(x,y0))
	out[(dofloc,name)] = (np.array(err),np.array(derr))
	print('  {} {} {}: max |err| {:.2e},  max |d err| {:.2e}'.format(dofloc,ords,name,np.abs(err).max(),np.abs(derr).max()))
	sys.stdout.flush()
print('\nalong y = {}:  value error / derivative error (d/dx for xside, cell; d/dy for yside)'.format(y0))
hdr = '   x    '+''.join('{:>22s}'.format(k[0]+' '+k[1]) for k in out)
print(hdr)
for j,x in enumerate(xs):
	print('  {:.3f} '.format(x)+''.join('  {:+.1e} {:+.1e}'.format(out[k][0][j],out[k][1][j]) for k in out))
