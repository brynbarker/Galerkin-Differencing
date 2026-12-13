'''Generate docs/element_maps_generated.tex from the element classes.

T, T^{-1}, S and P are taken from general_solve (trapezoids.py, triangles.py,
integration_mappings.py); J_T, |J_T|, J_P, J_D and the metric A, B, C are
derived with sympy and checked against the code's JK. Diagrams are drawn by
pushing reference shapes through the same maps.

run from the repo root:  python docs/gen_element_maps.py
'''
import sys, io, os, contextlib
import numpy as np
import sympy as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)
with contextlib.redirect_stdout(io.StringIO()):
	from general_solve.element import Element
	from general_solve.trapezoids import TrapSideElement, TrapCellElement
	from general_solve.triangles import TriSideElement, TriCellElement
	from general_solve import integration_mappings as IM

nu,rho,al,be,X,Y,h,xi,eta,om,ze = sp.symbols(r'nu rho alpha beta X Y h xi eta omega zeta')
Wa,Wb = sp.symbols(r'W_alpha W_beta')
out = []
def w(s=''):
	out.append(s)

def L(e):
	return sp.latex(sp.simplify(e))

def Lf(e):
	'''latex of a rational expression as one fraction'''
	e = sp.factor(sp.together(sp.simplify(e)))
	return sp.latex(e)

def mat(M):
	return r'\begin{bmatrix}'+r'\\'.join('&'.join(Lf(M[i,j]) for j in range(M.shape[1])) for i in range(M.shape[0]))+r'\end{bmatrix}'

def make(cls,m,side):
	args = (0,2,[0,0],[0.,0.],1,[1,1])
	with contextlib.redirect_stdout(io.StringIO()):
		el = cls(*args,'xside',m) if side else cls(*args,m)
		el.set_corners()
	return el

def nsT(el,u,v):
	return [sp.nsimplify(e) for e in el.T((u,v))]

def frac(v):
	return sp.latex(sp.nsimplify(round(v,10)))

def vert(v,pre):
	s = sp.nsimplify(round(v,10))
	if s == 0:
		return pre
	return pre+('+' if s > 0 else '-')+sp.latex(abs(s))

def KL(base,e):
	'''"k + e" without a "+ -"'''
	t = sp.latex(sp.expand(e))
	return base+('' if t.startswith('-') else '+')+t

# handwritten W (= B^*) for the trapezoids, types 0-3 (same for side and cell)
NOTES_W_EXPR = {0:(4-8*rho)/(2+nu)**2+(2*rho-1)/(2+nu), 1:(2*nu-1)/(2+rho)+(4-8*nu)/(2+rho)**2,
                2:(8*rho-4)/(3-nu)**2+(1-2*rho)/(3-nu), 3:(1-2*nu)/(3-rho)+(8*nu-4)/(3-rho)**2}
NOTES_W = {0:r'\frac{4-8\rho}{(2+\nu)^2}+\frac{2\rho-1}{2+\nu}', 1:r'\frac{2\nu-1}{2+\rho}+\frac{4-8\nu}{(2+\rho)^2}',
           2:r'\frac{8\rho-4}{(3-\nu)^2}+\frac{1-2\rho}{3-\nu}', 3:r'\frac{1-2\nu}{3-\rho}+\frac{8\nu-4}{(3-\rho)^2}'}

def jacobians(el,u,v,P):
	Tx,Ty = nsT(el,u,v)
	JT = sp.Matrix([[sp.diff(Tx,u),sp.diff(Tx,v)],[sp.diff(Ty,u),sp.diff(Ty,v)]])*h
	JP = sp.Matrix([[sp.diff(P[0],u),sp.diff(P[0],v)],[sp.diff(P[1],u),sp.diff(P[1],v)]])
	JD = sp.simplify((JT.T).inv()*JP.T)
	M = sp.simplify(JD.T*JD)
	return JT,sp.factor(JT.det()),JP,JD,M

# ---------------------------------------------------------------- trapezoids

def trap_section(cls,side,scale,name):
	mc = IM.SideMaps('xside') if side else IM.CellMaps()
	els = [make(cls,m,side) for m in range(4)]
	w(r'\paragraph{Vertices and bilinear coefficients.} With $T:\ x/h = k+a_x+b_x\nu+c_x\rho+d_x\nu\rho$ (and the same for $y$), '
	  r'$a=V_0$, $b=V_1-V_0$, $c=V_2-V_0$, $d=V_3-V_2-V_1+V_0$ (in units of $h$, relative to $(k,l)$).')
	w(r'\begin{center}\begin{tabular}{c|cccc}\toprule')
	w(r' & 0 & 1 & 2 & 3\\\midrule')
	for i in range(4):
		w('$V_{}$ & '.format(i)+' & '.join('$({},\\,{})$'.format(vert(e.corners[i][0],'k'),vert(e.corners[i][1],'l')) for e in els)+r'\\')
	w(r'\midrule')
	for lab in 'abcd':
		row = []
		for e in els:
			V = np.array(e.corners)
			c = {'a':V[0],'b':V[1]-V[0],'c':V[2]-V[0],'d':V[3]-V[2]-V[1]+V[0]}[lab]
			row.append('$({},\\,{})$'.format(frac(c[0]),frac(c[1])) if lab != 'a' else '$(k{},\\,l{})$'.format('' if c[0]==0 else '+'+frac(c[0]),'' if c[1]==0 else ('+' if c[1]>0 else '')+frac(c[1])))
		w('${}$ & '.format(lab)+' & '.join(row)+r'\\')
	w(r'\bottomrule\end{tabular}\end{center}')
	for m,el in enumerate(els):
		Tx,Ty = nsT(el,nu,rho)
		Ti = [sp.nsimplify(e) for e in el.Tinv((X,Y))]
		S = [sp.nsimplify(e) for e in el.S((X,Y))]
		P = [sp.nsimplify(e) for e in mc.P_trap_thesis((nu,rho),m)]
		assert all(sp.simplify(S[i].subs({X:Tx,Y:Ty})-P[i]) == 0 for i in range(2))
		# extension map S^{-1}: (xi,eta) -> (X,Y)
		sol = sp.solve([S[0]-xi,S[1]-eta],[X,Y],dict=True)[0]
		JT,det,JP,JD,M = jacobians(el,nu,rho,P)
		Mh = sp.simplify(M*h**2/scale)
		A,Bs,C = Mh[0,0],Mh[0,1],Mh[1,1]
		assert sp.simplify(Bs-NOTES_W_EXPR[m]) == 0, 'handwritten W differs'
		cA,cB,cC,_ = el.JK((nu,rho))
		assert sp.simplify(A-sp.nsimplify(cA)) == 0 and sp.simplify(2*Bs-sp.nsimplify(cB)) == 0 and sp.simplify(C-sp.nsimplify(cC)) == 0
		Ps = [sp.nsimplify(e) for e in mc.P_trap((nu,rho),m)] if (IM.SIDE_SHEAR if side else IM.CELL_SHEAR) else None
		w(r'\paragraph{Map type %d.}' % m)
		w(r'\begin{align*}')
		w(r'T:&\quad x = h\big(%s\big),\qquad y = h\big(%s\big),\\' % (KL('k',Tx),KL('l',Ty)))
		w(r'T^{-1}:&\quad \nu = %s,\qquad \rho = %s,\\' % (Lf(Ti[0]),Lf(Ti[1])))
		w(r'S:&\quad \xi^* = %s,\qquad \eta^* = %s,\\' % (Lf(S[0]),Lf(S[1])))
		w(r'S^{-1}:&\quad x = h\big(%s\big),\qquad y = h\big(%s\big),\\' % (KL('k',sp.expand(sol[X])),KL('l',sp.expand(sol[Y]))))
		w(r'P=S\circ T:&\quad \xi^* = %s,\qquad \eta^* = %s,\\' % (Lf(P[0]),Lf(P[1])))
		w(r'J_T &= %s,\qquad |J_T| = %s,\qquad J_P = %s,\\' % (mat(JT),L(det),mat(JP)))
		w(r'J_D &= (J_T^{T})^{-1}J_P^{T} = %s,\\' % mat(JD))
		w(r'J_D^TJ_D &= \frac{%s}{h^2}\begin{bmatrix}A & W\\ W & C\end{bmatrix},\quad W = %s,\quad A=%s,\quad B=2W,\quad C=%s.' %
		  (sp.latex(scale),NOTES_W[m],_wform(A,Bs),_wform(C,Bs)))
		w(r'\end{align*}')
		if Ps is not None:
			JTs,_,JPs,JDs,Ms = jacobians(el,nu,rho,Ps)
			Mhs = sp.simplify(Ms*h**2/scale)
			w(r'\emph{Shear map (code default):} $P = \big(%s,\ %s\big)$, $J_P=%s$, metric $(A,B,C)=(%s,\ %s,\ %s)$.' %
			  (L(Ps[0]),L(Ps[1]),mat(JPs),L(Mhs[0,0]),L(2*Mhs[0,1]),L(Mhs[1,1])))
		w()

def _wform(E,Wexpr):
	'''write E as W^2 + rest or rest + W^2 if possible'''
	Ws = sp.Symbol('W')
	rest = sp.simplify(E-Wexpr**2)
	if sp.simplify(rest) != sp.simplify(E) and len(str(sp.factor(rest))) < len(str(E)):
		return 'W^2+'+Lf(rest)
	return L(E)

# ----------------------------------------------------------------- triangles

def tri_section(cls,side,scale):
	mc = IM.SideMaps('xside') if side else IM.CellMaps()
	els = [make(cls,m,side) for m in range(4)]
	w(r'\paragraph{Vertices.} $V_\alpha=T(1,0)$, $V_\beta=T(0,1)$, $V_0=T(0,0)$ (the apex, on the coarse side):')
	w(r'\begin{center}\begin{tabular}{c|cccc}\toprule & 0 & 1 & 2 & 3\\\midrule')
	for lab,(a,b) in [(r'V_\alpha',(1,0)),(r'V_\beta',(0,1)),('V_0',(0,0))]:
		w('${}$ & '.format(lab)+' & '.join('$({},\\,{})$'.format(vert(e.T((a,b))[0],'k'),vert(e.T((a,b))[1],'l')) for e in els)+r'\\')
	w(r'\bottomrule\end{tabular}\end{center}')
	for m,el in enumerate(els):
		Tx,Ty = nsT(el,al,be)
		Ti = [sp.nsimplify(e) for e in el.Tinv((X,Y))]
		P = [sp.nsimplify(e) for e in mc.P_tri_thesis((al,be),m)]
		S = [sp.simplify(e.subs({al:Ti[0],be:Ti[1]},simultaneous=True)) for e in P]
		JT,det,JP,JD,M = jacobians(el,al,be,P)
		Mh = sp.simplify(M*h**2/scale)
		cA,cB,cC,_ = el.JK((al,be))
		assert sp.simplify(Mh[0,0]-sp.nsimplify(cA)) == 0 and sp.simplify(2*Mh[0,1]-sp.nsimplify(cB)) == 0 and sp.simplify(Mh[1,1]-sp.nsimplify(cC)) == 0
		form = {(0,1):('1','W_\\alpha-W_\\beta'),(1,0):(None,'W_\\beta-W_\\alpha')}
		k = 2 if side else 1
		sq = r'5(W_\alpha^2+W_\beta^2)+6W_\alpha W_\beta' if side else r'2(W_\alpha^2+W_\beta^2)'
		if m in (0,2):
			A,Bst,C = '1',r'W_\alpha-W_\beta',sq
		else:
			A,Bst,C = sq,r'W_\beta-W_\alpha','1'
		Ps = [sp.nsimplify(e) for e in mc.P_tri((al,be),m)] if (IM.SIDE_SHEAR if side else IM.CELL_SHEAR) else None
		w(r'\paragraph{Map type %d.}' % m)
		w(r'\begin{align*}')
		w(r'T:&\quad x = h\big(%s\big),\qquad y = h\big(%s\big),\\' % (KL('k',Tx),KL('l',Ty)))
		w(r'T^{-1}:&\quad \alpha = %s,\qquad \beta = %s,\\' % (L(Ti[0]),L(Ti[1])))
		w(r'P:&\quad \xi^* = %s,\qquad \eta^* = %s,\\' % (Lf(P[0]),Lf(P[1])))
		w(r'S=P\circ T^{-1}:&\quad \xi^* = %s,\qquad \eta^* = %s,\\' % (Lf(S[0]),Lf(S[1])))
		w(r'J_T &= %s,\qquad |J_T| = %s,\qquad J_P = %s,\\' % (mat(JT),L(det),mat(JP)))
		w(r'J_D^TJ_D &= \frac{%s}{h^2}\begin{bmatrix}A & B^*\\ B^* & C\end{bmatrix},\quad A=%s,\quad B^*=%s,\quad B=2B^*,\quad C=%s.' %
		  (sp.latex(scale),A,Bst,C))
		w(r'\end{align*}')
		if Ps is not None:
			_,_,JPs,_,Ms = jacobians(el,al,be,Ps)
			Mhs = sp.simplify(Ms*h**2/scale)
			w(r'\emph{Shear map (code default):} $P = \big(%s,\ %s\big)$, $J_P=%s$, metric $(A,B,C)=(%s,\ %s,\ %s)$.' %
			  (L(Ps[0]),L(Ps[1]),mat(JPs),L(Mhs[0,0]),L(2*Mhs[0,1]),L(Mhs[1,1])))
		w()

# ------------------------------------------------------------------- figures

def tikz_poly(P,style):
	return r'\draw[%s] ' % style+' -- '.join('(%.4f,%.4f)' % (x,y) for x,y in P)+' -- cycle;'

def shapes_figure(els,tri,title,scale=1.6):
	if tri: scale = 2.3
	w(r'\begin{center}')
	for m,el in enumerate(els):
		w(r'\begin{tikzpicture}[scale=%s]' % scale)
		w(r'\draw[gray!60] (0,0) rectangle (1,1);')
		if tri:
			Vs = [el.T(c) for c in [(0,0),(1,0),(0,1)]]
			w(tikz_poly(Vs,'thick,fill=red!12'))
			w(r'\node[font=\tiny,anchor=north east] at (%.3f,%.3f) {$0$};' % Vs[0])
			w(r'\node[font=\tiny,anchor=west] at (%.3f,%.3f) {$\alpha$};' % Vs[1])
			w(r'\node[font=\tiny,anchor=west] at (%.3f,%.3f) {$\beta$};' % Vs[2])
		else:
			C = [el.T(c) for c in [(0,0),(1,0),(1,1),(0,1)]]
			w(tikz_poly(C,'thick,fill=blue!10'))
			for i,c in enumerate(el.corners):
				w(r'\node[font=\tiny,fill=white,inner sep=.5pt] at (%.3f,%.3f) {%d};' % (c[0],c[1],i))
		w(r'\fill (0,0) circle (.025);')
		w(r'\node[font=\scriptsize] at (.5,-.22) {%d};' % m)
		w(r'\end{tikzpicture}\hspace{.6em}')
	w(r'\\[2pt]{\small %s}' % title)
	w(r'\end{center}')

def extension_figure(els,mc,title):
	'''element (blue) and the quadrilateral S^{-1}([0,1]^2) on which the
	input is the bilinear extension (red)'''
	w(r'\begin{center}')
	for m,el in enumerate(els):
		S = lambda xy: el.S(xy)
		# invert S numerically on a boundary sample of [0,1]^2
		import scipy.optimize as so
		def Sinv(q):
			r = so.fsolve(lambda z: np.array(S(z))-q,np.array(el.T((min(max(q[0],0),1),.5))) if False else np.array(q),xtol=1e-12)
			return r
		bd = []
		for t in np.linspace(0,1,9): bd.append((t,0))
		for t in np.linspace(0,1,9): bd.append((1,t))
		for t in np.linspace(1,0,9): bd.append((t,1))
		for t in np.linspace(1,0,9): bd.append((0,t))
		E = [Sinv(np.array(q,dtype=float)) for q in bd]
		w(r'\begin{tikzpicture}[scale=1.25]')
		w(r'\draw[gray!50] (-.5,-.5) grid[step=.5] (1.5,1.5);')
		w(r'\draw[gray!80] (0,0) rectangle (1,1);')
		w(tikz_poly(E,'red,thick,dashed'))
		C = [el.T(c) for c in [(0,0),(1,0),(1,1),(0,1)]]
		w(tikz_poly(C,'thick,fill=blue!15'))
		w(r'\fill (0,0) circle (.03);')
		w(r'\node[font=\scriptsize] at (.5,-.75) {%d};' % m)
		w(r'\end{tikzpicture}\hspace{.3em}')
	w(r'\\[2pt]{\small %s}' % title)
	w(r'\end{center}')

def subsection_polys(mc,key,side_id,op,el):
	tri = mc.shape[key][side_id]
	if tri:
		ref = [(t,0) for t in np.linspace(0,1,13)]+[(1-t,t) for t in np.linspace(0,1,13)]+[(0,1-t) for t in np.linspace(0,1,13)]
	else:
		s = np.linspace(-1,1,13)
		ref = [(t,-1) for t in s]+[(1,t) for t in s]+[(t,1) for t in s[::-1]]+[(-1,t) for t in s[::-1]]
	return [el.T(mc.maps[key][side_id](q,op)) for q in ref]

def quadrature_figure(rows,title):
	w(r'\begin{center}')
	cols = ['red!25','blue!20','green!25','orange!30']
	for (mc,key,el,ops,ids,label) in rows:
		w(r'\begin{tikzpicture}[scale=1.5]')
		w(r'\draw[gray!50] (0,0) rectangle (1,1);')
		for k,(sid,op) in enumerate([(s,o) for s in ids for o in ops]):
			P = subsection_polys(mc,key,sid,op,el)
			w(tikz_poly(P,'fill=%s,draw=black,line width=.3pt' % cols[k % 4]))
			c = np.mean(np.array(P),axis=0)
			w(r'\node[font=\tiny] at (%.3f,%.3f) {%d};' % (c[0],c[1],k))
		w(r'\node[font=\scriptsize,align=center] at (.5,-.25) {%s};' % label)
		w(r'\end{tikzpicture}\hspace{.4em}')
	w(r'\\[2pt]{\small %s}' % title)
	w(r'\end{center}')

def sub_map_table(mc,key,ids,ops,label):
	w(r'\begin{center}\renewcommand{\arraystretch}{1.25}\begin{tabular}{lll}\toprule')
	w(r'%s & $(\nu,\rho)$ & $|\partial(\nu,\rho)/\partial(\omega,\zeta)|$\\\midrule' % label)
	for sid in ids:
		for op in ops:
			f = mc.maps[key][sid]
			nr = f((om,ze),op)
			jd = f((om,ze),op,j=1)
			w(r'$%s$ & $\big(%s,\ %s\big)$ & $%s$\\' % ('(%d,%d)' % (sid,op),Lf(sp.nsimplify(nr[0])),Lf(sp.nsimplify(nr[1])),Lf(sp.nsimplify(jd))))
	w(r'\bottomrule\end{tabular}\end{center}')

def mesh_figure(dofloc,rname,ords,window,title):
	from general_solve.mesh import Mesh
	from general_solve.integration import Integrator
	from general_solve import globals as G
	with contextlib.redirect_stdout(io.StringIO()):
		G.init()
		m = Mesh(8,2,ords,dofloc,'square',rname,zigzag=True)
	from general_solve import warp2d
	subs = warp2d.Subs(dofloc,ords)
	x0,x1,y0,y1 = window
	sc = 9/(x1-x0)
	w(r'\begin{center}\begin{tikzpicture}[x=%.3fcm,y=%.3fcm]' % (sc,sc))
	w(r'\clip (%.4f,%.4f) rectangle (%.4f,%.4f);' % (x0,y0,x1,y1))
	for p_id,p in enumerate(m.patches):
		for e in p.elements.values():
			if e.regular:
				H = e.h
				for q,(a,b) in enumerate([(0,0),(.5,0),(0,.5),(.5,.5)]):
					if e.quads[q]:
						P = [(e.x+H*(a+u),e.y+H*(b+v)) for u,v in [(0,0),(.5,0),(.5,.5),(0,.5)]]
						w(tikz_poly(P,'%s,line width=.3pt' % ('blue!40,fill=blue!6' if p_id == 0 else 'green!50!black,fill=green!8')))
				w(r'\draw[%s] (%.4f,%.4f) rectangle (%.4f,%.4f);' % ('blue,line width=.7pt' if p_id == 0 else 'green!50!black,line width=.6pt',e.x,e.y,e.x+H,e.y+H) if all(e.quads) else '')
			else:
				# only the subsections the patch keeps (e.quads flags them),
				# e.g. the top half of the corner trapezoid
				tri = e.tri
				for P in warp2d._polys(e,subs):
					w(tikz_poly([tuple(v) for v in P],'red,line width=.8pt,fill=%s' % ('red!15' if tri else 'red!5')))
	for lvl,p in enumerate(m.patches):
		for d in p.dofs.values():
			if x0 <= d.x <= x1 and y0 <= d.y <= y1:
				w(r'\fill[%s] (%.4f,%.4f) circle (%.3f);' % ('blue' if lvl == 0 else 'green!50!black',d.x,d.y,(0.012 if lvl == 0 else 0.008)*(x1-x0)))
	w(r'\end{tikzpicture}\\[2pt]{\small %s}\end{center}' % title)

# ---------------------------------------------------------------------- main

if __name__ == '__main__':
	sm,cm = IM.SideMaps('xside'),IM.CellMaps()
	side_traps = [make(TrapSideElement,m,True) for m in range(4)]
	cell_traps = [make(TrapCellElement,m,False) for m in range(4)]
	side_tris = [make(TriSideElement,m,True) for m in range(4)]
	cell_tris = [make(TriCellElement,m,False) for m in range(4)]
	sq = Element(0,2,[0,0],np.array([0.,0.]),1,[1,1])

	w(r'% generated by docs/gen_element_maps.py -- do not edit')
	w(r'\section{Side-centred trapezoids}\label{sec:sidetrap}')
	shapes_figure(side_traps,False,r'Side-centred trapezoids, map types 0--3, in the coarse cell $[k,k+1]\times[l,l+1]$ (units of $h$); vertex numbers $V_0,\dots,V_3$.')
	trap_section(TrapSideElement,True,1,'side')
	w(r'\paragraph{Extension of the input map.} $S$ is the inverse of the bilinear map $S^{-1}$ of the unit square onto the dashed quadrilateral; the trapezoid (shaded) is the part of it inside the strip.')
	extension_figure(side_traps,sm,r'Side-centred trapezoids (shaded) and $S^{-1}([0,1]^2)$ (dashed).')

	w(r'\section{Side-centred triangles}\label{sec:sidetri}')
	w(r'Barycentric coordinates on the triangle with vertices $(x_1,y_1)$, $(x_2,y_2)$, $(x_3,y_3)$:')
	w(r'\[\alpha=\frac{(y_2-y_3)(x-x_3)+(x_3-x_2)(y-y_3)}{(y_2-y_3)(x_1-x_3)+(x_3-x_2)(y_1-y_3)},\qquad \beta=\frac{(y_3-y_1)(x-x_3)+(x_1-x_3)(y-y_3)}{(y_2-y_3)(x_1-x_3)+(x_3-x_2)(y_1-y_3)}.\]')
	w(r'In all four types $W_\alpha=\dfrac{2+2\alpha}{(2+\alpha+\beta)^2}$, $W_\beta=\dfrac{2+2\beta}{(2+\alpha+\beta)^2}$. A triangle uses the union of the stencils at its own index and at the index one row below (types 0, 2) or one column left (types 1, 3).')
	shapes_figure(side_tris,True,r'Side-centred triangles, map types 0--3; $\alpha$, $\beta$ mark $T(1,0)$, $T(0,1)$, and $0$ marks $T(0,0)$.')
	tri_section(TriSideElement,True,1)

	w(r'\section{Cell-centred trapezoids}\label{sec:celltrap}')
	shapes_figure(cell_traps,False,r'Cell-centred trapezoids, map types 0--3 (a quarter of the coarse cell wide).')
	trap_section(TrapCellElement,False,4,'cell')
	extension_figure(cell_traps,cm,r'Cell-centred trapezoids (shaded) and $S^{-1}([0,1]^2)$ (dashed).')

	w(r'\section{Cell-centred triangles}\label{sec:celltri}')
	shapes_figure(cell_tris,True,r'Cell-centred triangles, map types 0--3.')
	tri_section(TriCellElement,False,4)

	w(r'\section{Quadrature subdivisions}\label{sec:quad}')
	w(r'Every element is split into pieces that are common to side- and cell-centred data (so div/grad couplings integrate over the same regions). '
	  r'A four-sided piece uses tensor Gauss points $(\omega,\zeta)\in[-1,1]^2$; a three-sided piece uses the barycentric rule on the triangle $(0,0),(1,0),(0,1)$. '
	  r'The table gives $(\nu,\rho)$ (or $(\alpha,\beta)$ for triangles) as a function of the quadrature point, and the Jacobian of that map. Labels are (piece, map type or quadrant).')
	quadrature_figure([
		(sm,'tri',side_tris[0],[0],[0,1],'side triangle'),
		(sm,'trap',side_traps[0],[0],[0,1],'side trapezoid'),
		(sm,'quad',sq,[0,1,2,3],[0],'square'),
		(sm,'qout',sq,[0,1,2,3],[0],'square, split (out)'),
		(sm,'qin',sq,[0,1,2,3],[0],'square, split (in)'),
	],r'Side-centred elements (map type 0 shown). The ``out'' and ``in'' pieces of a split square are complementary: together they tile the square, cut along the slanted edges of the other grid.')
	quadrature_figure([
		(cm,'tri',cell_tris[0],[0],[0,1],'cell triangle'),
		(cm,'trap',cell_traps[0],[0],[0,1,2,3],'cell trapezoid'),
		(cm,'qout',sq,[0,1,2,3],[0],'split $x$ (out)'),
		(cm,'qin',sq,[0,1,2,3],[0],'split $x$ (in)'),
		(cm,'qout',sq,[0,1,2,3],[1],'split $y$ (out)'),
		(cm,'qin',sq,[0,1,2,3],[1],'split $y$ (in)'),
	],r'Cell-centred elements (map type 0 shown); as above, each ``out'' split and the matching ``in'' split tile the square.')
	w(r'\subsection*{Triangles (side and cell)}')
	sub_map_table(sm,'tri',[0,1],[0],'piece')
	w(r'\subsection*{Side-centred trapezoid}')
	sub_map_table(sm,'trap',[0,1],[0,1,2,3],'(half, type)')
	w(r'\subsection*{Side-centred square}')
	sub_map_table(sm,'quad',[0],[0,1,2,3],'quadrant')
	sub_map_table(sm,'qout',[0],[0,1,2,3],'split, out')
	sub_map_table(sm,'qin',[0],[0,1,2,3],'split, in')
	w(r'\subsection*{Cell-centred trapezoid}')
	sub_map_table(cm,'trap',[0,1,2,3],[0,1,2,3],'(piece, type)')
	w(r'\subsection*{Cell-centred square}')
	sub_map_table(cm,'qout',[0,1],[0,1,2,3],'(dir, quadrant), out')
	sub_map_table(cm,'qin',[0,1],[0,1,2,3],'(dir, quadrant), in')

	w(r'\section{Zigzag meshes near a corner}\label{sec:mesh}')
	w(r'Square refinement, $N=8$: coarse squares (blue, only the active quadrants shaded), strip trapezoids and triangles (red), fine squares (green); dots are coarse (blue) and fine (green) dofs.')
	mesh_figure('xside','finecenter',[2,1],(.125,.5,.125,.5),r'\texttt{xside}, \texttt{finecenter}, corner at $(0.25,0.25)$.')
	mesh_figure('cell','finecenter',[1,1],(.125,.5,.125,.5),r'\texttt{cell}, \texttt{finecenter}, corner at $(0.25,0.25)$.')

	with open(os.path.join(ROOT,'docs','element_maps_generated.tex'),'w',encoding='utf-8') as f:
		f.write('\n'.join(out))
	print('wrote docs/element_maps_generated.tex,',len(out),'lines')
