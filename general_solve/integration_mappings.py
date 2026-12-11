import numpy as np

def left_tri_map(omegazeta,id=None,j=0):
    if j: return 1/2
    omega,zeta = omegazeta
    alpha = omega/2
    beta = omega/2+zeta
    return (alpha,beta)

def right_tri_map(omegazeta,id=None,j=0):
    if j: return 1/2
    omega,zeta = omegazeta
    alpha = omega+zeta/2
    beta = zeta/2
    return (alpha,beta)


SIDE_SHEAR = True # False: dissertation G_k stretch maps (do not nest)
CELL_SHEAR = True

class SideMaps():
    def __init__(self,side):
        self.side = side
        self.orient_ops = [0,1,2,3]
        # if side == 'xside':
        #     self.orient_ops = [0,2]
        # else:
        #     self.orient_ops = [1,3]
        self.tri_maps = [left_tri_map,right_tri_map]
        self.trap_maps = [self.trap_map_0,self.trap_map_1]
        self.square_quad_maps = [self.square_no_split_map]
        self.square_outside_maps = [self.square_outside_split_map]
        self.square_inside_maps = [self.square_inside_split_map]
        
        self.maps = {'tri':self.tri_maps,
                     'trap':self.trap_maps,
                     'quad':self.square_quad_maps,
                     'qin':self.square_inside_maps,
                     'qout':self.square_outside_maps}
        self.shape = {'tri':[1,1],
                     'trap':[0,0],
                     'quad':[0,0,0,0],
                     'qin':[1,1,1,1],
                     'qout':[1,1,1,1]}

        P_basic = lambda v0v1,*args: v0v1
        self.wrappers = {'tri':self.P_tri,
                         'trap':self.P_trap,
                         'quad':P_basic,
                         'qin':P_basic, 'qout':P_basic}


        # JKs return (A,B,C[,scale]): metric = scale*[[A,B/2],[B/2,C]] for h=1
        JK_basic = lambda v0v1,*args: (1,0,1)
        self.JKs = {'tri':self.JK_tri,
                    'trap':self.JK_trap,
                    'quad':JK_basic,'qin':JK_basic,'qout':JK_basic}

        self.JT_det_tri = lambda *args: 1/4

        # |det dT/dlocal| for h=1
        Jdet_basic = lambda v0v1,*args: 1
        self.Jdets = {'tri':self.JT_det_tri,
                    'trap':self.JT_det_trap,
                    'quad':Jdet_basic,'qin':Jdet_basic,'qout':Jdet_basic}

    # Sheared inputs (SIDE_SHEAR): in the strip the coarse input is the square
    # element input sheared along the interface, e.g. map 0:
    #   xi = X, eta = Y - X/2   (X,Y relative to the element origin, units H)
    # This is affine (reproduces polynomials), equals the square input on the
    # coarse edge, and puts the coarse knots on fine dofs on the fine edge.
    # Its knot line is the triangle's upper slant, so each trapezoid and
    # triangle lies in one knot interval (triangle: eta or xi in [-1/2,0]).
    def P_tri(self,alphabeta,map_type):
        if not SIDE_SHEAR: return self.P_tri_thesis(alphabeta,map_type)
        alpha,beta = alphabeta
        if map_type == 0:
            return ((alpha+beta)/2, -alpha/2)
        elif map_type == 1:
            return (-beta/2, (alpha+beta)/2)
        elif map_type == 2:
            return (1-(alpha+beta)/2, -beta/2)
        elif map_type == 3:
            return (-alpha/2, 1-(alpha+beta)/2)
        raise ValueError('invalid ID type')

    def P_trap(self,nurho,map_type):
        if not SIDE_SHEAR: return self.P_trap_thesis(nurho,map_type)
        nu,rho = nurho
        if map_type == 0:
            return (nu/2, rho*(1-nu/2))
        elif map_type == 1:
            return (nu*(1-rho/2), rho/2)
        elif map_type == 2:
            return ((nu+1)/2, rho*(1+nu)/2)
        elif map_type == 3:
            return (nu*(1+rho)/2, (rho+1)/2)
        raise ValueError('invalid ID type')

    def JK_shear(self,local,map_type):
        sg = -1 if map_type in [0,1] else 1
        if map_type in [0,2]:
            return 1, sg, 5/4
        return 5/4, sg, 1

    def JK_tri(self,alphabeta,map_type):
        if SIDE_SHEAR: return self.JK_shear(alphabeta,map_type)
        return self.JK_tri_thesis(alphabeta,map_type)

    def JK_trap(self,nurho,map_type):
        if SIDE_SHEAR: return self.JK_shear(nurho,map_type)
        return self.JK_trap_thesis(nurho,map_type)

    def P_tri_thesis(self,alphabeta,map_type):
        alpha,beta = alphabeta
        if map_type == 0:
            xi = (alpha+beta)/2
            eta = (beta-alpha)/(2+alpha+beta)
        elif map_type == 1:
            xi =(alpha-beta)/(2+alpha+beta)
            eta =(alpha+beta)/2
        elif map_type == 2:
            xi =1-(alpha+beta)/2
            eta =(alpha-beta)/(2+alpha+beta)
        elif map_type == 3:
            xi = (beta-alpha)/(2+alpha+beta)
            eta =1-(alpha+beta)/2
        else:
            raise ValueError('invalid ID type')
        return (xi,eta)



    def JK_tri_thesis(self,alphabeta,map_type):
        alpha,beta = alphabeta
        Walpha = (2+2*alpha)/(2+alpha+beta)**2
        Wbeta = (2+2*beta)/(2+alpha+beta)**2
        if map_type == 0:
            A = 1
            W = Walpha-Wbeta
            C = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
        elif map_type == 1:
            A = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
            W = Wbeta-Walpha
            C = 1
        elif map_type == 2:
            A = 1
            W = Walpha-Wbeta
            C = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
        elif map_type == 3:
            A = 5*(Walpha**2+Wbeta**2)+6*Walpha*Wbeta
            W = Wbeta-Walpha
            C = 1
        else:
            raise ValueError('invalid ID type')
        B = 2*W
        return A,B,C
    
 
    def P_trap_thesis(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            xi = nu/2
            eta = (nu + 2*rho - nu*rho)/(2+nu)
        elif map_type == 1:
            xi =(2 *nu + rho - nu*  rho) /(2+ rho) 
            eta =1/2 *rho 
        elif map_type == 2:
            xi =1/2*( nu +1)
            eta =(- nu + rho + rho*  nu +1)/(3- nu) 
        elif map_type == 3:
            xi = (nu - rho + rho * nu +1)/(3- rho) 
            eta =1/2*( rho +1)
        else:
            raise ValueError('invalid ID type')
        return (xi,eta)

    def JT_det_trap(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            return (2-nu)/4
        elif map_type == 1:
            return (2-rho)/4
        elif map_type == 2:
            return (1+nu)/4
        elif map_type == 3:
            return (1+rho)/4
        else:
            raise ValueError('invalid ID type')

    def JK_trap_thesis(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            W = (4-8*rho)/(2+nu)**2+(2*rho-1)/(2+nu)
            A = 1
            C = W**2+4/(2+nu)**2
        elif map_type == 1:
            W = (2*nu-1)/(2+rho)+(4-8*nu)/(2+rho)**2
            A = 4/(2+rho)**2+W**2
            C = 1
        elif map_type == 2:
            W = (8*rho-4)/(3-nu)**2+(1-2*rho)/(3-nu)
            A = 1
            C = W**2+4/(3-nu)**2
        elif map_type == 3:
            W = (1-2*nu)/(3-rho)+(8*nu-4)/(3-rho)**2
            A = 4/(3-rho)**2+W**2
            C = 1
        else:
            raise ValueError('invalid ID type')
        B = 2*W
        return A,B,C

    def trap_map_0(self,omegazeta,ID,j=0):
        if j: return 1/8
        omega,zeta = omegazeta
        if ID == 0:
            nu = (omega+1)/2
            rho = (zeta+1)/4
        elif ID == 1:
            nu = (omega+1)/4
            rho = (zeta+1)/2
        elif ID == 2:
            nu = (omega+1)/2
            rho = (zeta+1)/4
        elif ID == 3:
            nu = (omega+1)/4
            rho = (zeta+1)/2
        else:
            raise ValueError('invalid ID type')
        return (nu,rho)

    def trap_map_1(self,omegazeta,ID,j=0):
        if j: return 1/8
        omega,zeta = omegazeta
        if ID == 0:
            nu = (omega+1)/2
            rho = (zeta+3)/4
        elif ID == 1:
            nu = (omega+3)/4
            rho = (zeta+1)/2
        elif ID == 2:
            nu = (omega+1)/2
            rho = (zeta+3)/4
        elif ID == 3:
            nu = (omega+3)/4
            rho = (zeta+1)/2
        else:
            raise ValueError('invalid ID type')
        return (nu,rho)


    def square_no_split_map(self,omegazeta,q_id,j=0):
        if j : return 1/16
        omega,zeta = omegazeta
        if q_id == 0:
            nu = (omega+1)/4
            rho = (zeta+1)/4
        elif q_id == 1:
            nu = (omega+3)/4
            rho = (zeta+1)/4
        elif q_id == 2:
            nu = (omega+1)/4
            rho = (zeta+3)/4
        elif q_id == 3:
            nu = (omega+3)/4
            rho = (zeta+3)/4
        else:
            raise ValueError('invalid ID type')
        return (nu,rho)

    def square_outside_split_map(self,omegazeta,q_id,j=0):
        if j: return 1/4
        omega,zeta = omegazeta
        if q_id == 0:
            nu = (omega)/2
            rho = (zeta)/2
        elif q_id == 1:
            nu = (omega+zeta+1)/2
            rho = (zeta)/2
        elif q_id == 2:
            nu = (omega)/2
            rho = (omega+zeta+1)/2
        elif q_id == 3:
            nu = (2-zeta)/2
            rho = (omega+zeta+1)/2
        else:
            raise ValueError('invalid ID type')
        return (nu,rho)

    def square_inside_split_map(self,omegazeta,q_id,j=0):
        if j: return 1/4
        omega,zeta = omegazeta
        if q_id == 0:
            nu = (1-omega)/2
            rho = (omega+zeta)/2
        elif q_id == 1:
            nu = (omega+1)/2
            rho = (omega+zeta)/2
        elif q_id == 2:
            nu = (omega+zeta)/2
            rho = (zeta+1)/2
        elif q_id == 3:
            nu = (omega+1)/2
            rho = (zeta+1)/2
        else:
            raise ValueError('invalid ID type')
        return (nu,rho)

class CellMaps():
    def __init__(self):
        self.orient_ops = [0,1,2,3]
        self.tri_maps = [left_tri_map,right_tri_map]
        self.trap_maps = [self.trap_map_0,self.trap_map_1,
                         self.trap_map_2,self.trap_map_3]
        self.square_quad_maps = [self.square_no_split_map]
        self.square_outside_maps = [self.square_outside_split_x_map,
                                    self.square_outside_split_y_map]
        self.square_inside_maps = [self.square_inside_split_x_map,
                                   self.square_inside_split_y_map]

        self.maps = {'tri':self.tri_maps,
                     'trap':self.trap_maps,
                     'quad':self.square_quad_maps,
                     'qin':self.square_inside_maps,
                     'qout':self.square_outside_maps}
        self.shape = {'tri':[1,1],
                     'trap':[1,0,0,1],
                     'quad':[0,0,0,0],
                     'qin':[0,0,0,0],
                     'qout':[1,1,1,1]}
        self.JT_det_tri = lambda *args: 1/8

        P_basic = lambda v0v1,*args: v0v1
        self.wrappers = {'tri':self.P_tri,
                         'trap':self.P_trap,
                         'quad':P_basic,
                         'qin':P_basic, 'qout':P_basic}

        # JKs return (A,B,C[,scale]): metric = scale*[[A,B/2],[B/2,C]] for h=1
        JK_basic = lambda v0v1,*args: (1,0,1)
        self.JKs = {'tri':self.JK_tri,
                    'trap':self.JK_trap,
                    'quad':JK_basic,'qin':JK_basic,'qout':JK_basic}

        # |det dT/dlocal| for h=1
        Jdet_basic = lambda v0v1,*args: 1
        self.Jdets = {'tri':self.JT_det_tri,
                    'trap':self.JT_det_trap,
                    'quad':Jdet_basic,'qin':Jdet_basic,'qout':Jdet_basic}
                



    # sheared inputs (CELL_SHEAR), same idea as SideMaps: the normal input is
    # the dissertation's (xi = 2X over the quarter-width strip) and the
    # tangential input is sheared, eta = Y - xi/2 (map 0), so the knots land on
    # fine dofs on the fine edge and on the triangle slant inside the strip.
    def P_tri(self,alphabeta,map_type):
        if CELL_SHEAR: return SideMaps.P_tri(self,alphabeta,map_type)
        return self.P_tri_thesis(alphabeta,map_type)

    def P_trap(self,nurho,map_type):
        if CELL_SHEAR: return SideMaps.P_trap(self,nurho,map_type)
        return self.P_trap_thesis(nurho,map_type)

    def JK_shear(self,local,map_type):
        sg = -1 if map_type in [0,1] else 1
        if map_type in [0,2]:
            return (1, sg, 1/2, 4)
        return (1/2, sg, 1, 4)

    def JK_tri(self,alphabeta,map_type):
        if CELL_SHEAR: return self.JK_shear(alphabeta,map_type)
        return self.JK_tri_thesis(alphabeta,map_type)

    def JK_trap(self,nurho,map_type):
        if CELL_SHEAR: return self.JK_shear(nurho,map_type)
        return self.JK_trap_thesis(nurho,map_type)

    def P_tri_thesis(self,alphabeta,map_type):
        alpha,beta = alphabeta
        if map_type == 0:
            xi = (alpha+beta)/2
            eta = (beta-alpha)/(2+alpha+beta)
        elif map_type == 1:
            xi =(alpha-beta)/(2+alpha+beta)
            eta =(alpha+beta)/2
        elif map_type == 2:
            xi =1-(alpha+beta)/2
            eta =(alpha-beta)/(2+alpha+beta)
        elif map_type == 3:
            xi = (beta-alpha)/(2+alpha+beta)
            eta =1-(alpha+beta)/2
        else:
            raise ValueError('invalid ID type')
        return (xi,eta)

    def JK_tri_thesis(self,alphabeta,map_type):
        alpha,beta = alphabeta
        Walpha = (2+2*alpha)/(2+alpha+beta)**2
        Wbeta = (2+2*beta)/(2+alpha+beta)**2
        if map_type == 0:
            A = 1
            W = Walpha-Wbeta
            C = 2*(Walpha**2+Wbeta**2)
        elif map_type == 1:
            A = 2*(Walpha**2+Wbeta**2)
            W = Wbeta-Walpha
            C = 1
        elif map_type == 2:
            A = 1
            W = Walpha-Wbeta
            C = 2*(Walpha**2+Wbeta**2)
        elif map_type == 3:
            A = 2*(Walpha**2+Wbeta**2)
            W = Wbeta-Walpha
            C = 1
        else:
            raise ValueError('invalid ID type')
        B = 2*W
        return (A,B,C,4)

    def P_trap_thesis(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            xi = nu/2
            eta = (nu + 2*rho - nu*rho)/(2+nu)
        elif map_type == 1:
            xi =(2 *nu + rho - nu*  rho) /(2+ rho) 
            eta =1/2 *rho 
        elif map_type == 2:
            xi =1/2*( nu +1)
            eta =(- nu + rho + rho*  nu +1)/(3- nu) 
        elif map_type == 3:
            xi = (nu - rho + rho * nu +1)/(3- rho) 
            eta =1/2*( rho +1)
        else:
            raise ValueError('invalid ID type')
        return (xi,eta)


    def JT_det_trap(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            return (2-nu)/8
        elif map_type == 1:
            return (2-rho)/8
        elif map_type == 2:
            return (1+nu)/8
        elif map_type == 3:
            return (1+rho)/8
        else:
            raise ValueError('invalid ID type')

    def JK_trap_thesis(self,nurho,map_type):
        nu,rho = nurho
        if map_type == 0:
            W = (4-8*rho)/(2+nu)**2+(2*rho-1)/(2+nu)
            A = 1
            C = W**2+1/(2+nu)**2
        elif map_type == 1:
            W = (2*nu-1)/(2+rho)+(4-8*nu)/(2+rho)**2
            A = 1/(2+rho)**2+W**2
            C = 1
        elif map_type == 2:
            W = (8*rho-4)/(3-nu)**2+(1-2*rho)/(3-nu)
            A = 1
            C = W**2+1/(3-nu)**2
        elif map_type == 3:
            W = (1-2*nu)/(3-rho)+(8*nu-4)/(3-rho)**2
            A = 1/(3-rho)**2+W**2
            C = 1
        else:
            raise ValueError('invalid ID type')
        B = 2*W
        return (A,B,C,4)

    def trap_map_0(self,omegazeta,ID,j=0):
        if ID not in [0,1,2,3]: raise ValueError('invalid ID type')
        omega,zeta = omegazeta
        if j:
            if ID == 0: jdet = 1/(4-2*omega)
            elif ID == 1: jdet = 1/(4-2*zeta)
            elif ID == 2: jdet = 1/2/(1+omega+zeta)
            elif ID == 3: jdet = 1/2/(1+omega+zeta)
            return jdet
        if ID == 0:
            nu = omega
            rho = zeta/4/(1-omega/2)
        elif ID == 1:
            nu = omega/(4-zeta*2)
            rho = zeta
        elif ID == 2:
            nu = omega+zeta
            rho = (zeta/2)/(1+omega+zeta)
        elif ID == 3:
            nu = (omega/2)/(1+omega+zeta)
            rho = omega+zeta
        return (nu,rho)

    def trap_map_1(self,omegazeta,ID,j=0):
        omega,zeta = omegazeta
        if ID not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j:
            if ID == 0: jdet = 1/(12-4*omega)
            elif ID == 1: jdet = 1/(12-4*zeta)
            elif ID == 2: jdet = 1/(4*omega+12)
            elif ID == 3: jdet = 1/(4*zeta+12)
            return jdet
        if ID == 0:
            nu = (omega+1)/2
            rho = (zeta-1)/2/(3-omega)+1/2
        elif ID == 1:
            nu = 1/2 + (omega-1)/2/(3-zeta)
            rho = (zeta+1)/2
        elif ID == 2:
            nu = (1+omega)/2
            rho = 1/2+(zeta-1)/2/(3+omega)
        elif ID == 3:
            nu = 1/2+(omega-1)/2/(3+zeta)
            rho = (zeta+1)/2
        return (nu,rho)

    def trap_map_2(self,omegazeta,ID,j=0):
        omega,zeta = omegazeta
        if ID not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j:
            if ID == 0: jdet = 1/(12-4*omega)
            elif ID == 1: jdet = 1/(12-4*zeta)
            elif ID == 2: jdet = 1/(4*omega+12)
            elif ID == 3: jdet = 1/(4*zeta+12)
            return jdet
        if ID == 0:
            nu = (omega+1)/2
            rho = (zeta+1)/2/(3-omega)+1/2
        elif ID == 1:
            nu = 1/2+(omega+1)/2/(3-zeta)
            rho = (zeta+1)/2
        elif ID == 2:
            nu = (1+omega)/2
            rho = 1/2+(zeta+1)/2/(3+omega)
        elif ID == 3:
            nu = (omega+1)/2/(3+zeta)+1/2
            rho = (zeta+1)/2
        return (nu,rho)

    def trap_map_3(self,omegazeta,ID,j=0):
        omega,zeta = omegazeta
        if ID not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j:
            if ID == 0: jdet = 1/(4-2*omega)
            elif ID == 1: jdet = 1/(4-2*zeta)
            elif ID == 2: jdet = 1/2/(omega+zeta+1)
            elif ID == 3: jdet = 1/2/(omega+zeta+1)
            return jdet
        if ID == 0:
            nu = omega
            rho = (zeta+3-omega)/(4-2*omega)
        elif ID == 1:
            nu = (omega+3-zeta)/(4-zeta*2)
            rho = zeta
        elif ID == 2:
            nu = omega+zeta
            rho = (1+omega/2+zeta)/(1+omega+zeta)
        elif ID == 3:
            nu = (omega+1+zeta/2)/(1+omega+zeta)
            rho = omega+zeta
        return (nu,rho)


    def square_no_split_map(self,omegazeta,q_id,j=0):
        omega,zeta = omegazeta
        if q_id not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j: return 1/16
        if q_id == 0:
            nu = (omega+1)/4
            rho = (zeta+1)/4
        elif q_id == 1:
            nu = (omega+3)/4
            rho = (zeta+1)/4
        elif q_id == 2:
            nu = (omega+1)/4
            rho = (zeta+3)/4
        elif q_id == 3:
            nu = (omega+3)/4
            rho = (zeta+3)/4
        return (nu,rho)

    def square_outside_split_x_map(self,omegazeta,q_id,j=0):
        omega,zeta = omegazeta
        if q_id not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j: return 1/8
        if q_id == 0:
            nu = omega/2
            rho = zeta/4
        elif q_id == 1:
            nu = (omega+zeta+1)/2
            rho = (zeta)/4
        elif q_id == 2:
            nu = (omega)/2
            rho = (omega+zeta+3)/4
        elif q_id == 3:
            nu = (omega+zeta+1)/2
            rho = (4-zeta)/4
        return (nu,rho)

    def square_inside_split_x_map(self,omegazeta,q_id,j=0):
        omega,zeta = omegazeta
        if q_id not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j:
            if q_id == 0: jdet = (3+omega)/64
            elif q_id == 1: jdet = (3-omega)/64
            elif q_id == 2: jdet = (3+omega)/64
            elif q_id == 3: jdet = (3-omega)/64
            return jdet
        if q_id == 0:
            nu = (1+omega)/4
            rho = (zeta+3)/8+(omega+1)/16*(zeta-1)
        elif q_id == 1:
            nu = (omega+3)/4
            rho = (zeta+3)/8-(omega-1)/16*(zeta-1)
        elif q_id == 2:
            nu = (omega+1)/4
            rho = (zeta+5)/8+(omega+1)/16*(zeta+1)
        elif q_id == 3:
            nu = (omega+3)/4
            rho = (zeta+5)/8-(omega-1)/16*(zeta+1)
        return (nu,rho)

    def square_outside_split_y_map(self,omegazeta,q_id,j=0):
        omega,zeta = omegazeta
        if q_id not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j: return 1/8
        if q_id == 0:
            nu = omega/4
            rho = zeta/2
        elif q_id == 1:
            nu = (omega+zeta+3)/4
            rho = (zeta)/2
        elif q_id == 2:
            nu = (omega)/4
            rho = (omega+zeta+1)/2
        elif q_id == 3:
            nu = (omega+zeta+3)/4
            rho = (2-zeta)/2
        return (nu,rho)

    def square_inside_split_y_map(self,omegazeta,q_id,j=0):
        omega,zeta = omegazeta
        if q_id not in [0,1,2,3]: raise ValueError('invalid ID type')
        if j:
            if q_id == 0: jdet = (3+zeta)/64
            elif q_id == 1: jdet = (3+zeta)/64
            elif q_id == 2: jdet = (3-zeta)/64
            elif q_id == 3: jdet = (3-zeta)/64
            return jdet
        if q_id == 0:
            nu = (omega+3)/8+(zeta+1)/16*(omega-1)
            rho = (zeta+1)/4
        elif q_id == 1:
            nu = (omega+5)/8+(zeta+1)/16*(omega+1)
            rho = (zeta+1)/4
        elif q_id == 2:
            nu = (omega+3)/8-(zeta-1)/16*(omega-1)
            rho = (zeta+3)/4
        elif q_id == 3:
            nu = (omega+5)/8-(zeta-1)/16*(omega+1)
            rho = (zeta+3)/4
        return (nu,rho)