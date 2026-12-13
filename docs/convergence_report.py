'''Tables and plots from docs/fd_gd_results.jsonl (finite_difference/gd_stencils.py).

	python docs/convergence_report.py

writes
	docs/gd_stokes_tables.tex      GD errors and rates, one block per pattern
	docs/fd_gd_tables.tex          GD vs FD-with-GD-stencils vs MAC, and costs
	docs/gd_stokes_convergence.png GD error vs N, all refinement patterns
	docs/fd_gd_convergence.png     the three solvers on uniform / stripe / square
	docs/fd_gd_cost.png            assembly and solve time vs unknowns
'''
import os,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = [('uniform',None),
	('stripe','vertfinecenter'),('stripe','vertcoarsecenter'),
	('stripe','horzfinecenter'),('stripe','horzcoarsecenter'),
	('square','finecenter'),('square','coarsecenter')]
LABEL = {None:'uniform','vertfinecenter':'stripe, vert. fine centre',
	'vertcoarsecenter':'stripe, vert. coarse centre',
	'horzfinecenter':'stripe, horz. fine centre',
	'horzcoarsecenter':'stripe, horz. coarse centre',
	'finecenter':'square, fine centre','coarsecenter':'square, coarse centre'}
# categorical slots in fixed order (reference palette), marker as second encoding
COLOR = ['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2']
MARK = ['o','s','D','^','v','P','X']
INK,INK2,GRID = '#191919','#666666','#e6e6e6'
ERRS = [('u_L2',r'$\|u-u_h\|_{L^2}$'),('u_Linf',r'$\|u-u_h\|_{L^\infty}$'),
		('p_L2',r'$\|p-p_h\|_{L^2}$'),('p_Linf',r'$\|p-p_h\|_{L^\infty}$')]

def load():
	R = {}
	with open(os.path.join(HERE,'fd_gd_results.jsonl')) as f:
		for l in f:
			r = json.loads(l)
			R[(r['rtype'],r['rname'],r['N'])] = r   # latest wins
	out = {}
	for (rt,rn,N),r in R.items():
		out.setdefault((rt,rn),[]).append(r)
	return {k:sorted(v,key=lambda r:r['N']) for k,v in out.items()}

def rates(e):
	e = np.asarray(e,float)
	return [None]+list(np.log2(e[:-1]/e[1:]))

def fmt_e(x):
	m,ex = ('%.2e' % x).split('e')
	return r'$%s\!\times\!10^{%d}$' % (m,int(ex))

def fmt_r(r):
	return '--' if r is None else '%.2f' % r

def style(ax):
	ax.set_xscale('log',base=2); ax.set_yscale('log')
	ax.grid(True,which='major',color=GRID,lw=.8); ax.set_axisbelow(True)
	for s in ['top','right']: ax.spines[s].set_visible(False)
	for s in ['left','bottom']: ax.spines[s].set_color(INK2)
	ax.tick_params(colors=INK2,labelsize=8)
	ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x,_: '%d' % x))
	ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
	ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

def slope_ref(ax,Ns,e0,order=2,label=True):
	Ns = np.array([Ns[0],Ns[-1]],float)
	ax.plot(Ns,e0*(Ns/Ns[0])**(-order),color=INK2,lw=1,ls='--',zorder=1)
	if label:
		ax.text(Ns[-1],e0*(Ns[-1]/Ns[0])**(-order),'  slope %d' % order,
				color=INK2,fontsize=7,va='center')

def gd_tables(D):
	L = []
	for k,(rt,rn) in enumerate(PATTERNS):
		rs = D.get((rt,rn))
		if not rs: continue
		L.append(r'\multicolumn{9}{l}{\textbf{%s}}\\' % LABEL[rn])
		cols = [[r['gd'][key] for r in rs] for key,_ in ERRS]
		rr = [rates(c) for c in cols]
		for i,r in enumerate(rs):
			cells = []
			for c,q in zip(cols,rr):
				cells += [fmt_e(c[i]),fmt_r(q[i])]
			L.append('%d & ' % r['N']+' & '.join(cells)+r'\\')
		L.append(r'\midrule')
	if L and L[-1] == r'\midrule': L.pop()
	open(os.path.join(HERE,'gd_stokes_tables.tex'),'w').write('\n'.join(L)+'\n')

def fd_tables(D):
	L = []
	for rt,rn in PATTERNS:
		rs = D.get((rt,rn))
		if not rs: continue
		L.append(r'\multicolumn{7}{l}{\textbf{%s}}\\' % LABEL[rn])
		nan = float('nan')
		data = {s:([r[s]['u_L2'] if s in r else nan for r in rs],
				   [r[s]['p_L2'] if s in r else nan for r in rs])
				for s in ['gd','fdgd','mac']}
		R = {s:(rates(a),rates(b)) for s,(a,b) in data.items()}
		for i,r in enumerate(rs):
			# N + three (u, p) pairs, rate in parentheses
			cells2 = []
			for s in ['gd','fdgd','mac']:
				for k in (0,1):
					e,q = data[s][k][i],R[s][k][i]
					cells2.append('--' if e != e else '%s (%s)' % (
						fmt_e(e),'--' if (q is None or q != q) else '%.2f' % q))
			L.append('%d & ' % r['N']+' & '.join(cells2)+r'\\')
		L.append(r'\midrule')
	if L and L[-1] == r'\midrule': L.pop()
	open(os.path.join(HERE,'fd_gd_tables.tex'),'w').write('\n'.join(L)+'\n')

	C = []
	for rt,rn in PATTERNS:
		for r in D.get((rt,rn),[]):
			C.append(r'%s & %d & %d & %.1f & %.2f & %.3f & %d & %.1f & %.3f & %.3f\\' % (
				LABEL[rn],r['N'],r['n'],r['gd_nnz_per_row']['mean'],
				r['t_gd_assemble'],r['t_gd_solve'],r['mac_n'],
				r['mac_nnz_per_row']['mean'],r['t_mac_assemble'],r['t_mac_solve']))
	open(os.path.join(HERE,'fd_gd_cost_table.tex'),'w').write('\n'.join(C)+'\n')

def gd_plot(D):
	fig,axs = plt.subplots(2,2,figsize=(9,7),sharex=True)
	handles = []
	for ax,(key,title) in zip(axs.flat,ERRS):
		style(ax)
		ref = None
		for k,(rt,rn) in enumerate(PATTERNS):
			rs = D.get((rt,rn))
			if not rs: continue
			Ns = [r['N'] for r in rs]; e = [r['gd'][key] for r in rs]
			h, = ax.plot(Ns,e,color=COLOR[k],marker=MARK[k],ms=6,lw=2,
						 mec='white',mew=1,label=LABEL[rn])
			if ax is axs.flat[0]: handles.append(h)
			if rt == 'uniform': ref = (Ns,e[0])
		if ref:
			slope_ref(ax,ref[0],ref[1]*.45,2)
			if key.startswith('p'): slope_ref(ax,ref[0],ref[1]*6,1)
		ax.set_title(title,color=INK,fontsize=10,loc='left')
	for ax in axs[1]: ax.set_xlabel('$N$ (coarse cells per side)',color=INK2,fontsize=9)
	fig.suptitle('GD Stokes, set B ($u$ [2,1], $v$ [1,2], $p$ [1,1]): error vs $N$',
				 color=INK,fontsize=11,x=.02,ha='left',y=.99)
	fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.02,.955),ncol=4,
			   frameon=False,fontsize=8,labelcolor=INK)
	fig.tight_layout(rect=(0,0,1,.88))
	fig.savefig(os.path.join(HERE,'gd_stokes_convergence.png'),dpi=150)

def fd_plot(D):
	show = [('uniform',None),('stripe','vertfinecenter'),('square','finecenter')]
	SOL = [('gd','GD (Galerkin)','#257de0','o'),
		   ('fdgd','GD stencils, FD form','#f47230','s'),
		   ('mac','MAC','#00b894','D')]
	fig,axs = plt.subplots(2,3,figsize=(11,6.5),sharex=True)
	handles = []
	for j,(rt,rn) in enumerate(show):
		rs = D.get((rt,rn))
		for i,(key,title) in enumerate([('u_L2','velocity $L^2$'),('p_L2','pressure $L^2$')]):
			ax = axs[i,j]; style(ax)
			ax.set_title('%s: %s' % (LABEL[rn],title),color=INK,fontsize=9,loc='left')
			if not rs: continue
			Ns = [r['N'] for r in rs]
			for s,lab,c,m in SOL:
				pts = [(r['N'],r[s][key]) for r in rs if s in r]
				if not pts: continue
				h, = ax.plot(*zip(*pts),color=c,marker=m,ms=6,lw=2,
							 mec='white',mew=1,label=lab)
				if i == 0 and j == 0: handles.append(h)
			slope_ref(ax,Ns,min(rs[0][s][key] for s,*_ in SOL if s in rs[0])*.4,2)
	for ax in axs[1]: ax.set_xlabel('$N$',color=INK2,fontsize=9)
	fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,fontsize=9,
			   labelcolor=INK)
	fig.tight_layout(rect=(0,0,1,.94))
	fig.savefig(os.path.join(HERE,'fd_gd_convergence.png'),dpi=150)

	fig,ax = plt.subplots(figsize=(6.5,4.5)); style(ax); ax.set_xscale('log')
	for (lab,key,nk,c,m,ls) in [
			('GD assembly','t_gd_assemble','n','#257de0','o','-'),
			('GD / FD-GD solve','t_gd_solve','n','#257de0','o',':'),
			('MAC assembly','t_mac_assemble','mac_n','#00b894','D','-'),
			('MAC solve','t_mac_solve','mac_n','#00b894','D',':')]:
		uni = sorted((r[nk],r[key]) for r in D.get(('uniform',None),[]))
		ref = sorted((r[nk],r[key]) for k_,rs in D.items() if k_[0] != 'uniform' for r in rs)
		if ref:
			x,y = zip(*ref)
			ax.plot(x,y,color=c,marker=m,ls='none',ms=6,mfc='white',mew=1.5)
		if uni:
			x,y = zip(*uni)
			ax.plot(x,y,color=c,marker=m,ls='none',ms=6,mec='white',mew=1)
			ax.plot([],[],color=c,marker=m,ls=ls,lw=2,label=lab)
			if len(x) > 2:   # trend on the uniform meshes only
				k_,b_ = np.polyfit(np.log(x[1:]),np.log(y[1:]),1)
				xx = np.array([min(x),max(x)])
				ax.plot(xx,np.exp(b_)*xx**k_,color=c,ls=ls,lw=1.5)
				ax.text(xx[-1],np.exp(b_)*xx[-1]**k_,r'  $\propto n^{%.2f}$' % k_,
						color=INK2,fontsize=8,va='center')
	ax.plot([],[],color=INK2,marker='o',ls='none',mfc='white',label='refined meshes (hollow)')
	ax.set_xlabel('unknowns $n$',color=INK2,fontsize=9)
	ax.set_ylabel('seconds',color=INK2,fontsize=9)
	ax.legend(frameon=False,fontsize=8,labelcolor=INK)
	ax.set_title('Wall-clock cost, all meshes',color=INK,fontsize=10,loc='left')
	fig.tight_layout()
	fig.savefig(os.path.join(HERE,'fd_gd_cost.png'),dpi=150)

if __name__ == '__main__':
	D = load()
	for k,v in D.items(): print(k,[r['N'] for r in v])
	gd_tables(D); fd_tables(D); gd_plot(D); fd_plot(D)
