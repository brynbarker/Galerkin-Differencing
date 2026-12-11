import numpy as np
from general_solve import element

get_trap_map_type = {
	'xside': lambda checks: [2,0][int(checks[0])],
	'yside': lambda checks: [3,1][int(checks[1])]
}

# side centered
class TrapSideElement(element.TrapBase):
	def __init__(self,ID,dim,inds,loc,h,ords,dofloc,maptype=None):
		super().__init__(ID, dim, inds, loc, h, ords)
		# self.K = self.x*self.h
		# self.L = self.y*self.h

		if maptype is None: # legacy: interface lines at multiples of 1/4
			check = [round(4*self.x,12)%1==0, round(4*self.y,12)%1==0]
			maptype = get_trap_map_type[dofloc](check)
		self.map_type = maptype
		self.JK_scale = lambda *args: 1/self.h**2

	def set_corners(self):
		K,L,H = self.K,self.L,self.h
		if self.map_type == 0:
			self.corners = [(H*K,H*L),(H*(K+1/2),H*(L+1/4)),
				            (H*K,H*(L+1)),(H*(K+1/2),H*(L+3/4))]
		elif self.map_type == 1:
			self.corners = [(H*K,H*L),(H*(K+1),H*L),
				            (H*(K+1/4),H*(L+1/2)),(H*(K+3/4),H*(L+1/2))]
		elif self.map_type == 2:
			self.corners = [(H*(K+1/2),H*(L+1/4)),(H*(K+1),H*L),
				            (H*(K+1/2),H*(L+3/4)),(H*(K+1),H*(L+1))]
		elif self.map_type == 3:
			self.corners = [(H*(K+1/4),H*(L+1/2)),(H*(K+3/4),H*(L+1/2)),
				            (H*K,H*(L+1)),(H*(K+1),H*(L+1))]
		else:
			raise ValueError('invalid ID type')

	def T(self, nurho):
		nu,rho = nurho
		if self.map_type == 0:
			x = self.h*(self.K + nu/2)
			y = self.h*(self.L+nu/4+rho-nu*rho/2)
		elif self.map_type == 1:
			x=self.h*(self.K+ nu + +rho/4 -nu *rho/2 )
			y=self.h*(self.L+ rho/2 )
		elif self.map_type == 2:
			x=self.h*(self.K+1/2+ nu/2 )
			y=self.h*(self.L+1/4- nu/4 +rho/2+ nu *rho/2 )
		elif self.map_type == 3:
			x=self.h*(self.K+1/4+ nu/2 - rho/4 + nu* rho/2 )
			y=self.h*(self.L+1/2+ rho/2 )
		else:
			raise ValueError('invalid ID type')
		return (x,y)

	def Tinv(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			nu = 2*X
			rho =(-1/2*X+Y)/(1-X)
		elif self.map_type == 1:
			nu =(X-1/2*Y)/(1-Y)
			rho =2*Y
		elif self.map_type == 2:
			nu =2*X-1
			rho =(X+2*Y-1)/(2*X)
		elif self.map_type == 3:
			nu =(2*X+Y-1)/(2*Y)
			rho =2*Y-1
		else:
			raise ValueError('invalid ID type')
		return (nu,rho)
		
	def S(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			xi = X
			eta = (1/2*X+Y)/(1+X)
		elif self.map_type == 1:
			xi =(X+1/2*Y)/(1+Y)
			eta = Y
		elif self.map_type == 2:
			xi =X 
			eta =(-1/2*X+Y+1/2)/(2-X)
		elif self.map_type == 3:
			xi =(X-1/2*Y+1/2)/(2-Y)
			eta =Y
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)

	def P(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			xi = nu/2
			eta = (nu + 2*rho - nu*rho)/(2+nu)
		elif self.map_type == 1:
			xi =(2 *nu + rho - nu*  rho) /(2+ rho) 
			eta =1/2 *rho 
		elif self.map_type == 2:
			xi =1/2*( nu +1)
			eta =(- nu + rho + rho*  nu +1)/(3- nu) 
		elif self.map_type == 3:
			xi = (nu - rho + rho * nu +1)/(3- rho) 
			eta =1/2*( rho +1)
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)


	def JT_det(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			return self.h**2*(2-nu)/4
		elif self.map_type == 1:
			return self.h**2*(2-rho)/4
		elif self.map_type == 2:
			return self.h**2*(1+nu)/4
		elif self.map_type == 3:
			return self.h**2*(1+rho)/4
		else:
			raise ValueError('invalid ID type')

	# def JT(self,nurho):
	# 	nu,rho = nurho
	# 	if self.map_type == 0:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 1:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 2:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 3:
	# 		J = np.array([[,],[,]])
	# 	else:
	# 		raise ValueError('invalid ID type')
	# 	return J

	def JK(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			W = (4-8*rho)/(2+nu)**2+(2*rho-1)/(2+nu)
			A = 1
			C = W**2+4/(2+nu)**2
		elif self.map_type == 1:
			W = (2*nu-1)/(2+rho)+(4-8*nu)/(2+rho)**2
			A = 4/(2+rho)**2+W**2
			C = 1
		elif self.map_type == 2:
			W = (8*rho-4)/(3-nu)**2+(1-2*rho)/(3-nu)
			A = 1
			C = W**2+4/(3-nu)**2
		elif self.map_type == 3:
			W = (1-2*nu)/(3-rho)+(8*nu-4)/(3-rho)**2
			A = 4/(3-rho)**2+W**2
			C = 1
		else:
			raise ValueError('invalid ID type')
		B = 2*W
		return (A,B,C,1/self.h**2)

# cell centered
class TrapCellElement(element.TrapBase):
	def __init__(self,ID,dim,inds,loc,h,ords,maptype):
		super().__init__(ID, dim, inds, loc, h, ords)
		# self.K = self.x*self.h
		# self.L = self.y*self.h

		self.map_type = maptype
		self.JK_scale = lambda *args: 4/self.h**2


	def set_corners(self):
		K,L,H = self.K,self.L,self.h
		if self.map_type == 0:
			self.corners = [(H*K,H*L),(H*(K+1/4),H*(L+1/4)),
				            (H*K,H*(L+1)),(H*(K+1/4),H*(L+3/4))]
		elif self.map_type == 1:
			self.corners = [(H*K,H*L),(H*(K+1),H*L),
				            (H*(K+1/4),H*(L+1/4)),(H*(K+3/4),H*(L+1/4))]
		elif self.map_type == 2:
			self.corners = [(H*(K+3/4),H*(L+1/4)),(H*(K+1),H*L),
				            (H*(K+3/4),H*(L+3/4)),(H*(K+1),H*(L+1))]
		elif self.map_type == 3:
			self.corners = [(H*(K+1/4),H*(L+3/4)),(H*(K+3/4),H*(L+3/4)),
				            (H*K,H*(L+1)),(H*(K+1),H*(L+1))]
		else:
			raise ValueError('invalid ID type')

	def T(self, nurho):
		nu,rho = nurho
		if self.map_type == 0:
			x = self.h*(self.K + nu/4)
			y = self.h*(self.L+nu/4+rho-nu*rho/2)
		elif self.map_type == 1:
			x=self.h*(self.K+ nu + rho/4 -nu *rho/2 )
			y=self.h*(self.L+ rho/4 )
		elif self.map_type == 2:
			x=self.h*(self.K+3/4+ nu/4 )
			y=self.h*(self.L+1/4- nu/4 +rho/2+ nu *rho/2 )
		elif self.map_type == 3:
			x=self.h*(self.K+1/4+ nu/2 - rho/4 + nu* rho/2 )
			y=self.h*(self.L+3/4+ rho/4 )
		else:
			raise ValueError('invalid ID type')
		return (x,y)

	def Tinv(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			nu = 4*X
			rho =(-X+Y)/(1-2*X)
		elif self.map_type == 1:
			nu =(X-Y)/(1-2*Y)
			rho =4*Y
		elif self.map_type == 2:
			nu =4*X-3
			rho =(1-X-Y)/(1-2*X)
		elif self.map_type == 3:
			nu =(1-X-Y)/(1-2*Y)
			rho =4*Y-3
		else:
			raise ValueError('invalid ID type')
		return (nu,rho)
		
	def S(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			xi = 2*X
			eta = (X+Y)/(1+2*X)
		elif self.map_type == 1:
			xi =(X+Y)/(1+2*Y)
			eta = 2*Y
		elif self.map_type == 2:
			xi =2*X-1 
			eta =(-X+Y+1)/(3-2*X)
		elif self.map_type == 3:
			xi =(X-Y+1)/(3-2*Y)
			eta =2*Y-1
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)

	def P(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			xi = nu/2
			eta = (nu + 2*rho - nu*rho)/(2+nu)
		elif self.map_type == 1:
			xi =(2 *nu + rho - nu*  rho) /(2+ rho) 
			eta =1/2 *rho 
		elif self.map_type == 2:
			xi =1/2*( nu +1)
			eta =(- nu + rho + rho*  nu +1)/(3- nu) 
		elif self.map_type == 3:
			xi = (nu - rho + rho * nu +1)/(3- rho) 
			eta =1/2*( rho +1)
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)


	def JT_det(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			return self.h**2*(2-nu)/8
		elif self.map_type == 1:
			return self.h**2*(2-rho)/8
		elif self.map_type == 2:
			return self.h**2*(1+nu)/8
		elif self.map_type == 3:
			return self.h**2*(1+rho)/8
		else:
			raise ValueError('invalid ID type')

	# def JT(self,nurho):
	# 	nu,rho = nurho
	# 	if self.map_type == 0:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 1:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 2:
	# 		J = np.array([[,],[,]])
	# 	elif self.map_type == 3:
	# 		J = np.array([[,],[,]])
	# 	else:
	# 		raise ValueError('invalid ID type')
	# 	return J

	def JK(self,nurho):
		nu,rho = nurho
		if self.map_type == 0:
			W = (4-8*rho)/(2+nu)**2+(2*rho-1)/(2+nu)
			A = 1
			C = W**2+1/(2+nu)**2
		elif self.map_type == 1:
			W = (2*nu-1)/(2+rho)+(4-8*nu)/(2+rho)**2
			A = 1/(2+rho)**2+W**2
			C = 1
		elif self.map_type == 2:
			W = (8*rho-4)/(3-nu)**2+(1-2*rho)/(3-nu)
			A = 1
			C = W**2+1/(3-nu)**2
		elif self.map_type == 3:
			W = (1-2*nu)/(3-rho)+(8*nu-4)/(3-rho)**2
			A = 1/(3-rho)**2+W**2
			C = 1
		else:
			raise ValueError('invalid ID type')
		B = 2*W
		return (A,B,C,4/self.h**2)

