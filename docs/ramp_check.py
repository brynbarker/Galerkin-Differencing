'''Effect of the warp ramp width (warp2d.RAMP) on set B variables.

usage: python docs/ramp_check.py <repo> [N] [RAMP ...]

For each RAMP (default 0.15 and 0), refinement (stripe vertfinecenter, square
finecenter) and variable (xside [2,1], yside [1,2], cell [1,1]): build time,
number of warped elements, and the largest jump of a random function of the
space across every fine edge Gamma' (where the fine cells start, 1.5 h inside
the fine region), sampled at 15 points per edge, +-1e-9 off the edge.
'''
import sys,io,os,contextlib,time
import numpy as np
from matplotlib.path import Path
repo = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ramps = [float(r) for r in sys.argv[3:]] or [0.15,0.]
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve import warp2d
H = 1/N; h = H/2

def pieces_of(var):
	subs = warp2d.Subs(var.geom,var.ords)
	C = var.constraints
	out = []
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for P in warp2d._polys(e,subs):
				out.append((L,e,Path(np.asarray(P,float)),ids))
	return out

def value_at(var,pcs,c,xy,level):
	for L,e,path,ids in pcs:
		if L != level: continue
		for sx in (0,1,-1):
			for sy in (0,1,-1):
				q = np.array(xy)+[sx,sy]
				if path.contains_point(q,radius=1e-12) or path.contains_point(q,radius=-1e-12):
					return float(var.integrator.element_phi_at(e,q)@c[ids])
	return np.nan

def edges(rname):
	ts = np.linspace(.36,.64,15)
	e1,e2 = .25+1.5*h,.75-1.5*h
	E = [('left',[((e1-1e-9,t),(e1+1e-9,t)) for t in ts]),
		 ('right',[((e2+1e-9,t),(e2-1e-9,t)) for t in ts])]
	if rname == 'finecenter':
		E += [('bottom',[((t,e1-1e-9),(t,e1+1e-9)) for t in ts]),
			  ('top',[((t,e2+1e-9),(t,e2-1e-9)) for t in ts])]
	return E

for ramp in ramps:
	warp2d.RAMP = ramp
	print('===== RAMP = {} (N={})'.format(ramp,N)); sys.stdout.flush()
	for rtype,rname in (('stripe','vertfinecenter'),('square','finecenter')):
		for dofloc,ords in (('xside',[2,1]),('yside',[1,2]),('cell',[1,1])):
			t0 = time.time()
			with contextlib.redirect_stdout(io.StringIO()):
				var = SingleComponentVariable(N,2,dofloc,rtype,rname,None,ords,zigzag=True)
			tb = time.time()-t0
			nel = sum(len(p.elements) for p in var.mesh.patches)
			nw = sum(1 for p in var.mesh.patches for e in p.elements.values()
					 if getattr(e,'warp2',None) is not None)
			pcs = pieces_of(var)
			C = var.constraints
			c = C.spC@np.random.default_rng(1).standard_normal(len(C.true_dofs))
			J = []
			for name,pts in edges(rname):
				j = np.array([value_at(var,pcs,c,a,0)-value_at(var,pcs,c,b,1) for a,b in pts])
				J.append('{} {:.1e}'.format(name,np.nanmax(np.abs(j))))
			print(' {:6s} {:16s} {:5s} {}: build {:5.0f}s  warped {:4d}/{:4d}  true dofs {:4d}  jumps: {}'.format(
				rtype,rname,dofloc,ords,tb,nw,nel,len(C.true_dofs),', '.join(J)))
			sys.stdout.flush()
