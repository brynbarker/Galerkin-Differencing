'''Jumps across the four fine edges of square refinement, and where the coarse
knots land along them.

usage: python docs/continuity_square.py <repo> [N] [EDGE_SIGNS ...]
  e.g. python docs/continuity_square.py <repo> 8 per-edge uniform
'''
import sys,io,os,contextlib,time
import numpy as np
from matplotlib.path import Path
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
modes = sys.argv[3:] or ['per-edge']
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve import warp2d
H = 1/N
h = H/2

def pieces_of(var):
	subs = warp2d.Subs(var.geom,var.ords)
	C = var.constraints
	out = []
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for P in warp2d._polys(e,subs):
				out.append((L,e,np.asarray(P,float),ids))
	return out

def value_at(var,pcs,c,xy,level):
	for L,e,P,ids in pcs:
		if L != level:
			continue
		for sx in (0,1,-1):
			for sy in (0,1,-1):
				q = np.array(xy)+[sx,sy]
				path = Path(P)
				if path.contains_point(q,radius=1e-12) or path.contains_point(q,radius=-1e-12):
					return float(var.integrator.element_phi_at(e,q)@c[ids])
	return np.nan

def knot_report(sh):
	'''where coarse knots land, near each fine edge, along the edge direction'''
	fine = lambda z: abs(((z/h-.5)+.5) % 1-.5)*h  # distance to the nearest fine cell-centre knot
	for ax,name in ((0,'x'),(1,'y')):
		f = sh.f[ax]
		vals = []
		for m in range(-1,sh.per+1):
			u = sh.k0[ax]+m
			X = H*(u+.25*f(u)[0])
			if .3 < X % 1 < .7:
				vals.append((X % 1,f(u)[0],fine(X)))
		print('   {}-knots in [.3,.7]: '.format(name)+'  '.join('{:.4f}(f={:+.2f},off={:.3f})'.format(*v) for v in vals))

for mode in modes:
	warp2d.EDGE_SIGNS = mode
	print('===== EDGE_SIGNS =',mode)
	for dofloc,ords in (('xside',[2,1]),('cell',[1,1])):
		t0 = time.time()
		with contextlib.redirect_stdout(io.StringIO()):
			var = SingleComponentVariable(N,2,dofloc,'square','finecenter',None,ords,zigzag=True)
		print(' {} {} ({:.0f}s)'.format(dofloc,ords,time.time()-t0))
		sh = getattr(var.mesh.patches[0],'shift2d',None)
		if sh is not None:
			print('   map: separable={}, box={}'.format(sh.separable,[tuple(round(v,5) for v in b) for b in sh.box]))
			knot_report(sh)
		pcs = pieces_of(var)
		rng = np.random.default_rng(1)
		C = var.constraints
		c = C.spC@rng.standard_normal(len(C.true_dofs))
		ts = np.linspace(.36,.64,15)
		e1,e2 = .25+1.5*h,.75-1.5*h
		for name,pts,lev in (('left   x={:.5f}'.format(e1),[((e1-1e-9,t),(e1+1e-9,t)) for t in ts],(0,1)),
							 ('right  x={:.5f}'.format(e2),[((e2+1e-9,t),(e2-1e-9,t)) for t in ts],(0,1)),
							 ('bottom y={:.5f}'.format(e1),[((t,e1-1e-9),(t,e1+1e-9)) for t in ts],(0,1)),
							 ('top    y={:.5f}'.format(e2),[((t,e2+1e-9),(t,e2-1e-9)) for t in ts],(0,1))):
			j = np.array([value_at(var,pcs,c,a,0)-value_at(var,pcs,c,b,1) for a,b in pts])
			print('   {}: max |jump| = {:.1e}   ({})'.format(name,np.nanmax(np.abs(j)),' '.join('{:+.0e}'.format(x) for x in j[::3])))
