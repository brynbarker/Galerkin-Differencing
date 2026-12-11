import numpy as np
from general_solve import element

get_tri_map_type = {
	'xside': lambda checks: [2,0][int(checks[0])],
	'yside': lambda checks: [3,1][int(checks[1])]
}

# side centered
class TriSideElement(element.TriBase):
	def __init__(self,ID,dim,inds,loc,h,ords,dofloc,maptype=None):
		super().__init__(ID, dim, inds, loc, h, ords)
	# def __init__(self,ID,K,L,h):
		self.ID = ID
		# self.K = self.x/self.h
		# self.L = self.y/self.h
		if dofloc=='xside':
			self.ind_shift = [self.ind[0]-1,self.ind[1]]
		elif dofloc=='yside':
			self.ind_shift = [self.ind[0],self.ind[1]-1]
		else:
			raise ValueError('not able to handle this case')

		if maptype is None: # legacy: interface lines at multiples of 1/4
			check = [round(4*self.x,8)%1==0, round(4*self.y,8)%1==0]
			maptype = get_tri_map_type[dofloc](check)
		self.map_type = maptype

		self.tri = True
		self.JT_det = lambda *args: self.h**2/4 # |det T|
		self.JK_scale = lambda *args: 1/self.h**2

	def set_corners(self):
		K,L,H = self.K,self.L,self.h
		if self.map_type == 0:
			self.corners = [(H*(K+1/2),H*(L-1/4)),(H*(K+1/2),H*(L+1/4)),
				            (H*K,H*L)]
		elif self.map_type == 1:
			self.corners = [(H*(K+1/4),H*(L+1/2)),(H*(K-1/4),H*(L+1/2)),
				            (H*K,H*L)]
		elif self.map_type == 2:
			self.corners = [(H*(K+1/2),H*(L+1/4)),(H*(K+1/2),H*(L-1/4)),
				            (H*(K+1),H*L)]
		elif self.map_type == 3:
			self.corners = [(H*(K-1/4),H*(L+1/2)),(H*(K+1/4),H*(L+1/2)),
				            (H*K,H*(L+1))]
		else:
			raise ValueError('invalid ID type')

	def T(self, alphabeta):
		alpha,beta = alphabeta
		if self.map_type == 0:
			x = self.h*(self.K + (alpha+beta)/2)
			y = self.h*(self.L+(beta-alpha)/4)
		elif self.map_type == 1:
			x=self.h*(self.K+ (alpha-beta)/4 )
			y=self.h*(self.L+ (alpha+beta)/2 )
		elif self.map_type == 2:
			x=self.h*(self.K+1- (alpha+beta)/2 )
			y=self.h*(self.L+ (alpha-beta)/4)
		elif self.map_type == 3:
			x=self.h*(self.K+ (beta-alpha)/4 )
			y=self.h*(self.L+1- (alpha+beta)/2 )
		else:
			raise ValueError('invalid ID type')
		return (x,y)

	def Tinv(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			alpha = X-2*Y
			beta = X+2*Y
		elif self.map_type == 1:
			alpha = 2*X+Y
			beta = -2*X+Y
		elif self.map_type == 2:
			alpha = -X+2*Y+1
			beta = -X-2*Y+1
		elif self.map_type == 3:
			alpha = -2*X-Y+1
			beta = 2*X-Y+1
		else:
			raise ValueError('invalid ID type')
		return (alpha,beta)
		
	def P(self,alphabeta):
		alpha,beta = alphabeta
		if self.map_type == 0:
			xi = (alpha+beta)/2
			eta = (beta-alpha)/(2+alpha+beta)
		elif self.map_type == 1:
			xi =(alpha-beta)/(2+alpha+beta)
			eta =(alpha+beta)/2
		elif self.map_type == 2:
			xi =1-(alpha+beta)/2
			eta =(alpha-beta)/(2+alpha+beta)
		elif self.map_type == 3:
			xi = (beta-alpha)/(2+alpha+beta)
			eta =1-(alpha+beta)/2
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)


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

	def JK(self,alphabeta):
		alpha,beta = alphabeta
		Walpha = (2+2*alpha)/(2+alpha+beta)**2
		Wbeta = (2+2*beta)/(2+alpha+beta)**2
		if self.map_type == 0:
			A = 1
			W = Walpha-Wbeta
			C = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
		elif self.map_type == 1:
			A = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
			W = Wbeta-Walpha
			C = 1
		elif self.map_type == 2:
			A = 1
			W = Walpha-Wbeta
			C = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
		elif self.map_type == 3:
			A = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
			W = Wbeta-Walpha
			C = 1
		else:
			raise ValueError('invalid ID type')
		B = 2*W
		return (A,B,C,1/self.h**2)

# cell centered
class TriCellElement(element.TriBase):
	def __init__(self,ID,dim,inds,loc,h,ords,maptype):
		super().__init__(ID, dim, inds, loc, h, ords)
		# self.ID = ID
		# self.K = self.x/self.h
		# self.L = self.y/self.h

		self.map_type = maptype
		self.tri = True

		self.JT_det = lambda *args: self.h**2/8 # |det T|
		self.JK_scale = lambda *args: 4/self.h**2

	def set_corners(self):
		K,L,H = self.K,self.L,self.h
		if self.map_type == 0:
			self.corners = [(H*(K+1/4),H*(L-1/4)),(H*(K+1/4),H*(L+1/4)),
				            (H*K,H*L)]
		elif self.map_type == 1:
			self.corners = [(H*(K+1/4),H*(L+1/4)),(H*(K-1/4),H*(L+1/4)),
				            (H*K,H*L)]
		elif self.map_type == 2:
			self.corners = [(H*(K+3/4),H*(L+1/4)),(H*(K+3/4),H*(L-1/4)),
				            (H*(K+1),H*L)]
		elif self.map_type == 3:
			self.corners = [(H*(K-1/4),H*(L+3/4)),(H*(K+1/4),H*(L+3/4)),
				            (H*K,H*(L+1))]
		else:
			raise ValueError('invalid ID type')

	def T(self, alphabeta):
		alpha,beta = alphabeta
		if self.map_type == 0:
			x = self.h*(self.K + (alpha+beta)/4)
			y = self.h*(self.L+(beta-alpha)/4)
		elif self.map_type == 1:
			x=self.h*(self.K+ (alpha-beta)/4 )
			y=self.h*(self.L+ (alpha+beta)/4 )
		elif self.map_type == 2:
			x=self.h*(self.K+1- (alpha+beta)/4 )
			y=self.h*(self.L+ (alpha-beta)/4)
		elif self.map_type == 3:
			x=self.h*(self.K+ (beta-alpha)/4 )
			y=self.h*(self.L+1- (alpha+beta)/4 )
		else:
			raise ValueError('invalid ID type')
		return (x,y)

	def Tinv(self,xy):
		x,y = xy
		X,Y = x/self.h-self.K, y/self.h-self.L
		if self.map_type == 0:
			alpha = 2*(X-Y)
			beta = 2*(X+Y)
		elif self.map_type == 1:
			alpha = 2*(X+Y)
			beta = 2*(Y-X)
		elif self.map_type == 2:
			alpha = 2*(Y-X+1)
			beta = 2*(1-X-Y)
		elif self.map_type == 3:
			alpha = 2*(1-X-Y)
			beta = 2*(X-Y+1)
		else:
			raise ValueError('invalid ID type')
		return (alpha,beta)
		
	def P(self,alphabeta):
		alpha,beta = alphabeta
		if self.map_type == 0:
			xi = (alpha+beta)/2
			eta = (beta-alpha)/(2+alpha+beta)
		elif self.map_type == 1:
			xi =(alpha-beta)/(2+alpha+beta)
			eta =(alpha+beta)/2
		elif self.map_type == 2:
			xi =1-(alpha+beta)/2
			eta =(alpha-beta)/(2+alpha+beta)
		elif self.map_type == 3:
			xi = (beta-alpha)/(2+alpha+beta)
			eta =1-(alpha+beta)/2
		else:
			raise ValueError('invalid ID type')
		return (xi,eta)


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

	def JK(self,alphabeta):
		alpha,beta = alphabeta
		Walpha = (2+2*alpha)/(2+alpha+beta)**2
		Wbeta = (2+2*beta)/(2+alpha+beta)**2
		if self.map_type == 0:
			A = 1
			W = Walpha-Wbeta
			C = 2*(Walpha**2+Wbeta**2)
		elif self.map_type == 1:
			A = 2*(Walpha**2+Wbeta**2)
			W = Wbeta-Walpha
			C = 1
		elif self.map_type == 2:
			A = 1
			W = Walpha-Wbeta
			C = 2*(Walpha**2+Wbeta**2)
		elif self.map_type == 3:
			A = 2*(Walpha**2+Wbeta**2)
			W = Wbeta-Walpha
			C = 1
		else:
			raise ValueError('invalid ID type')
		B = 2*W
		return (A,B,C,4/self.h**2)




