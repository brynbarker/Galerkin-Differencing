'''Diagnose the velocity jump on square refinement (set B side data).
usage: python docs/square_jump_diag.py <repo> N RAMP [RAMP ...]
For xside [2,1] and cell [1,1], square finecenter: the ghost-fit residual,
the jump of a random function along the whole left edge Gamma' (41 points,
t along the whole edge), and the coarse true dofs whose unit function jumps most.'''
import sys,io,os,contextlib
import numpy as np
from matplotlib.path import Path
repo,N = sys.argv[1],int(sys.argv[2]); ramps = [float(r) for r in sys.argv[3:]]
sys.path.insert(0,repo); os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.variable import SingleComponentVariable
from general_solve import warp2d
H = 1/N; h = H/2
sys.path.insert(0,os.path.join(repo,'docs'))
def pieces_of(var):
	subs = warp2d.Subs(var.geom,var.ords); C = var.constraints; out = []
	for L,p in enumerate(var.mesh.patches):
		for e in p.elements.values():
			ids = [C._global_dof_id(d.ID,L) for d in e.dof_list]
			for P in warp2d._polys(e,subs):
				out.append((L,e,Path(np.asarray(P,float)),ids))
	return out
def phis_at(var,pcs,xy,level):
	for L,e,path,ids in pcs:
		if L != level: continue
		for sx in (0,1,-1):
			for sy in (0,1,-1):
				q = np.array(xy)+[sx,sy]
				if path.contains_point(q,radius=1e-12) or path.contains_point(q,radius=-1e-12):
					return ids,var.integrator.element_phi_at(e,q),e
	return None,None,None
e1 = .25+1.5*h
ts = np.linspace(e1+1e-6,1-e1-1e-6,41)
for ramp in ramps:
	warp2d.RAMP = ramp
	for dofloc,ords in (('xside',[2,1]),('cell',[1,1])):
		with contextlib.redirect_stdout(io.StringIO()):
			var = SingleComponentVariable(N,2,dofloc,'square','finecenter',None,ords,zigzag=True)
		C = var.constraints; S = C.spC.tocsr()
		pcs = pieces_of(var)
		c = S@np.random.default_rng(1).standard_normal(S.shape[1])
		J = []; per_dof = np.zeros(S.shape[1]); kinds = []
		for t in ts:
			ia,va,ea = phis_at(var,pcs,(e1-1e-9,t),0)
			ib,vb,eb = phis_at(var,pcs,(e1+1e-9,t),1)
			va,vb = np.atleast_1d(va),np.atleast_1d(vb)
			ja = float(va@c[ia]); jb = float(vb@c[ib])
			J.append(ja-jb)
			# jump of every true basis function: row vector (phi_a S - phi_b S)
			ra = np.asarray(va)@S[ia].toarray(); rb = np.asarray(vb)@S[ib].toarray()
			per_dof = np.maximum(per_dof,np.abs(ra-rb))
			kinds.append('W' if getattr(ea,'warp2',None) is not None else ('r' if ea.regular else 'z'))
		J = np.array(J)
		print('RAMP={} {} {}: trace_residual={:.1e}  max|jump|={:.1e}'.format(ramp,dofloc,ords,
			getattr(C,'trace_residual',float('nan')),np.abs(J).max()))
		print('   t:    '+' '.join('{:.3f}'.format(t) for t in ts[::4]))
		print('   jump: '+' '.join('{:+.0e}'.format(x) for x in J[::4]))
		print('   coarse-side element kind (W warped, z strip, r regular): '+''.join(kinds))
		top = np.argsort(per_dof)[::-1][:4]
		for k in top:
			g = C.true_dofs[k]; dof = C.get_dof(g) if hasattr(C,'get_dof') else None
			pos = (round(dof.x,4),round(dof.y,4)) if dof is not None else '?'
			print('   true dof {} at {} (level {}): max jump {:.1e}'.format(k,pos,int(g >= C.dof_id_shift),per_dof[k]))
		sys.stdout.flush()
