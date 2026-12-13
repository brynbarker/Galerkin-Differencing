'''Sparsity of the Stokes divergence B against the pseudo-gradient G = E C.

usage: python docs/pseudo_div_sparsity.py <repo> <ABSOLUTE out.png> [N_small] [N_refined]

row 1: matrix patterns on a small uniform mesh (u component, true dofs as columns)
         B_x (pressure x u),  G = E C (derivative splines x u, entries +-1),
         M_W G (pseudo-divergence, transposed)
row 2: footprint of one interior u dof, uniform mesh
row 3: footprint of the coarse u dof that the most ghosts depend on, square refinement
       circles: pressure dofs (B); squares: x-route splines d/dx, at cell centres;
       triangles: y-route splines d/dy, at corners; star: the u dof
'''
import sys,io,os,contextlib,time
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm,SymLogNorm
repo,out = sys.argv[1],sys.argv[2]
Ns = int(sys.argv[3]) if len(sys.argv) > 3 else 4
Nr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
sys.path.insert(0,repo); sys.path.insert(0,os.path.join(repo,'docs'))
os.chdir(os.path.join(repo,'general_solve'))
from general_solve import globals; globals.init()
from general_solve.stokes import StokesFlow
from general_solve.variable import dof_offset
import pseudo_div_exact as pde

def true_positions(var):
	C = var.constraints
	shift = C.dof_id_shift
	byid = [{d.ID: d for d in p.dofs.values()} for p in var.mesh.patches]
	P,L = [],[]
	for g in C.true_dofs:
		l = 0 if g < shift else 1
		d = byid[l][g-l*shift]
		P.append(np.array([d.x,d.y])+dof_offset(var.dofloc,var.ords,var.mesh.patches[l].h))
		L.append(l)
	return np.array(P) % 1,np.array(L)

def setup(N,rtype,rname,mass=True):
	t0 = time.time()
	with contextlib.redirect_stdout(io.StringIO()):
		s = StokesFlow(N,2,rtype,rname,vars=[None,None,None],ords=[2,1,1],zigzag=True)
	nu,nv,npr = s.C_sizes
	sysd = s.sys.tocsr()
	Bx = sysd[nu+nv:,:nu].toarray()
	u = s.velocity.u
	E,MW,Cc,_,keys,_,_ = pde.build(u,mass=mass)
	G = E@Cc
	kpos = pde.build.kpos.copy()
	route = np.array([k[1] for k in keys])
	klev = np.array([k[0] for k in keys])
	up,ul = true_positions(u)
	pp,pl = true_positions(s.pressure)
	print('{} {} N={}: built in {:.0f}s; u {} p {} W {}'.format(rtype,rname,N,time.time()-t0,nu,npr,len(keys)))
	return dict(N=N,Bx=Bx,G=G,MW=MW,kpos=kpos,route=route,klev=klev,
		up=up,ul=ul,pp=pp,pl=pl,u=u,p=s.pressure,Cc=Cc)

def nnz_cols(M,tol=1e-12):
	return (np.abs(M) > tol*np.abs(M).max()).sum(axis=0)

def spy(ax,M,title,signed=True):
	Mm = np.where(np.abs(M) > 1e-12*np.abs(M).max(),M,np.nan)
	v = np.nanmax(np.abs(Mm))
	ax.imshow(Mm,cmap='RdBu_r',norm=TwoSlopeNorm(0,-v,v),interpolation='nearest',aspect='auto')
	ax.set_title(title,fontsize=9)
	ax.set_xlabel('u dof (column)',fontsize=8); ax.tick_params(labelsize=7)

def grid(ax,D,lo,hi):
	H = 1/D['N']
	for t in np.arange(0,1+1e-9,H):
		ax.axvline(t,color='0.85',lw=.6,zorder=0); ax.axhline(t,color='0.85',lw=.6,zorder=0)
	fine = D['pp'][D['pl'] == 1]
	if len(fine):
		h = H/2
		x0,y0 = fine.min(axis=0)-h/2; x1,y1 = fine.max(axis=0)+h/2
		for t in np.arange(x0,x1+1e-9,h):
			ax.plot([t,t],[y0,y1],color='0.75',lw=.5,zorder=0)
		for t in np.arange(y0,y1+1e-9,h):
			ax.plot([x0,x1],[t,t],color='0.75',lw=.5,zorder=0)
		ax.plot([x0,x1,x1,x0,x0],[y0,y0,y1,y1,y0],'k--',lw=.8,zorder=1)
	ax.set_xlim(lo[0],hi[0]); ax.set_ylim(lo[1],hi[1]); ax.set_aspect('equal')
	ax.tick_params(labelsize=7)

def unwrap(P,c):
	return c+((P-c+.5) % 1-.5)

def footprint(axs,D,j,label):
	c = D['up'][j]
	lo,hi = c-2.6/D['N'],c+2.6/D['N']
	cols = [('B',D['Bx'][:,j]),('G',D['G'][:,j])]
	if D['MW'] is not None:
		cols.append(('MG',D['MW']@D['G'][:,j]))
	for ax,(name,col) in zip(axs,cols):
		grid(ax,D,lo,hi)
		nz = np.abs(col) > 1e-12*np.abs(col).max()
		v = np.abs(col[nz]).max()
		norm = SymLogNorm(linthresh=1e-3*v,vmin=-v,vmax=v,base=10)
		if name == 'B':
			P = unwrap(D['pp'][nz],c)
			sc = ax.scatter(P[:,0],P[:,1],c=col[nz],cmap='RdBu_r',norm=norm,s=40,marker='o',edgecolor='k',lw=.4,zorder=3)
			ttl = r'$B_x$ column: {} pressure dofs'.format(nz.sum())
		else:
			P = unwrap(D['kpos'][nz],c)
			for r,m in ((0,'s'),(1,'^')):
				sel = D['route'][nz] == r
				sc = ax.scatter(P[sel,0],P[sel,1],c=col[nz][sel],cmap='RdBu_r',norm=norm,s=36,marker=m,edgecolor='k',lw=.4,zorder=3)
			nf = (D['klev'][nz] == 1).sum()
			lev = ' ({} fine)'.format(nf) if nf else ''
			ttl = (r'$G=EC$ column: {} splines{}' if name == 'G' else r'$M_W G$ column: {} splines{}').format(nz.sum(),lev)
		ax.plot(*c,marker='*',color='gold',ms=13,mec='k',zorder=4)
		ax.set_title(ttl,fontsize=9)
		plt.colorbar(sc,ax=ax,fraction=.046,pad=.03).ax.tick_params(labelsize=7)
	axs[0].set_ylabel(label,fontsize=9)

U = setup(Ns,'uniform',None)
U8 = setup(Nr,'uniform',None) if Nr != Ns else U
R = setup(Nr,'square','finecenter')

fig,axs = plt.subplots(3,3,figsize=(15,14.5))
spy(axs[0,0],U['Bx'],r'Stokes $B_x$ ({}$\times${}), uniform N={}: {} nonzeros per column'.format(
	*U['Bx'].shape,Ns,int(np.median(nnz_cols(U['Bx'])))))
axs[0,0].set_ylabel('pressure dof (row)',fontsize=8)
spy(axs[0,1],U['G'],r'pseudo-gradient $G=EC$ ({}$\times${}): {} nonzeros ($\pm1$) per column'.format(
	*U['G'].shape,int(np.median(nnz_cols(U['G'])))))
axs[0,1].set_ylabel('derivative spline (row)',fontsize=8)
spy(axs[0,2],U['MW']@U['G'],r'$M_W G = -\tilde{{D}}^T$ (pseudo-div.): {} nonzeros per column'.format(
	int(np.median(nnz_cols(U['MW']@U['G'])))))
axs[0,2].set_ylabel('derivative spline (row)',fontsize=8)

# interior dof of the uniform mesh: the one nearest the centre
jU = int(np.argmin(np.linalg.norm(U8['up']-.5,axis=1)))
footprint(axs[1],U8,jU,'uniform N={}'.format(Nr))
# square: the coarse true u dof with the most ghost dependents
Cc = R['Cc']
shift = R['u'].constraints.dof_id_shift
ghost_dep = (np.abs(Cc) > 1e-12).sum(axis=0)
coarse = np.where(R['ul'] == 0)[0]
jR = coarse[np.argmax(ghost_dep[coarse])]
footprint(axs[2],R,jR,'square refinement N={}\n(symmetric log colour scale)'.format(Nr))
for D,j,name in ((U8,jU,'uniform'),(R,jR,'square')):
	print('{}: dof at {}, nnz B col {}, G col {}, M_W G col {}'.format(name,np.round(D['up'][j],4),
		nnz_cols(D['Bx'][:,[j]])[0],nnz_cols(D['G'][:,[j]])[0],nnz_cols((D['MW']@D['G'])[:,[j]])[0]))
print('median nnz per column  uniform: B {} G {} MG {};  square: B {} G {} MG {}'.format(
	*[int(np.median(nnz_cols(M))) for M in (U8['Bx'],U8['G'],U8['MW']@U8['G'],R['Bx'],R['G'],R['MW']@R['G'])]))
print('max nnz per column  square: B {} G {} MG {}'.format(
	*[int(nnz_cols(M).max()) for M in (R['Bx'],R['G'],R['MW']@R['G'])]))
fig.suptitle('Stokes divergence vs exact pseudo-divergence: sparsity (u component, set B)\n'
	r'circles: pressure dofs; squares: $\partial_x$ splines (cell centres); triangles: $\partial_y$ splines (corners); star: the u dof; dashed: fine patch',fontsize=11)
fig.tight_layout(rect=(0,0,1,.95))
fig.savefig(out,dpi=130)
print('saved',out)
