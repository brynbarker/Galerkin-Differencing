'''Convergence of the MAC Stokes solver.

usage (from the repo root):
	python -m finite_difference.run_convergence [rtype] [rname|none] [--Ns 8 16 32 64]
	        [--grad interp|adjoint] [--problem shifted|taylor] [--mu 1] [--spd]
e.g.
	python -m finite_difference.run_convergence
	python -m finite_difference.run_convergence stripe vertfinecenter
	python -m finite_difference.run_convergence square finecenter --grad adjoint --spd
'''
import argparse,time
import numpy as np
from .stokes import MACStokes

def rates(e):
	return ['']+['{:.2f}'.format(np.log2(e[i-1]/e[i])) for i in range(1,len(e))]

def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('rtype',nargs='?',default='uniform')
	ap.add_argument('rname',nargs='?',default='none')
	ap.add_argument('--Ns',type=int,nargs='+',default=[8,16,32,64])
	ap.add_argument('--grad',default='interp',choices=['interp','adjoint'])
	ap.add_argument('--problem',default='shifted')
	ap.add_argument('--mu',type=float,default=1.)
	ap.add_argument('--spd',action='store_true',help='report symmetry/definiteness of -L (dense, smallest N)')
	a = ap.parse_args()
	rname = None if a.rname == 'none' else a.rname

	res = []
	for N in a.Ns:
		t0 = time.time()
		s = MACStokes(N,a.rtype,rname,a.mu,a.grad)
		r = s.solve(a.problem)
		r['N'],r['t'],r['grid'] = N,time.time()-t0,s.g.summary()
		res.append(r)
		print(r['grid'],'({:.1f}s)'.format(r['t']),flush=True)
		if a.spd and N == a.Ns[0]:
			q = s.laplacian_symmetry()
			print('  -L: asymmetry {:.1e}, min eig of sym part {:.2e}, eigenvalues: min real part {:.2e}, max |imag| {:.2e}'.format(
				q['asym'],q['min_eig_sym'],q['min_re'],q['max_im']))
	print('\nMAC Stokes, {} {}, grad={}, problem={}'.format(a.rtype,rname,a.grad,a.problem))
	hdr = '{:>5} {:>10} {:>5} {:>10} {:>5} {:>10} {:>5} {:>10} {:>5} {:>9}'
	print(hdr.format('N','u L2','rate','u Linf','rate','p L2','rate','p Linf','rate','max|div|'))
	cols = {k: rates([r[k] for r in res]) for k in ('u_L2','u_Linf','p_L2','p_Linf')}
	for i,r in enumerate(res):
		print('{:>5} {:>10.3e} {:>5} {:>10.3e} {:>5} {:>10.3e} {:>5} {:>10.3e} {:>5} {:>9.1e}'.format(
			r['N'],r['u_L2'],cols['u_L2'][i],r['u_Linf'],cols['u_Linf'][i],
			r['p_L2'],cols['p_L2'][i],r['p_Linf'],cols['p_Linf'][i],r['div']))

if __name__ == '__main__':
	main()
