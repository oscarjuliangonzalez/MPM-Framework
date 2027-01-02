import taichi as ti

def create_particles(Np, dtype, dim=3):

    # N being number of particles, dim being the dimension of the problem (2D or 3D)
    # [a, b, c] being a column vector, [a b c] being a row vector, [[a b], [c d]] being a square matrix whose first row is [a b]
    
    X_P = ti.Vector.field(dim, dtype=dtype, shape=Np) # Particle position [[X1 Y1 Z1], [X2 Y2 Z2] ... [XN YN ZN]]
    V_P = ti.Vector.field(dim, dtype=dtype, shape=Np) # Velocidad de las partículas [[X1 Y1 Z1], [X2 Y2 Z2] ... [XN YN ZN]]

    L_P = ti.Matrix.field(dim, dim, dtype=dtype, shape=Np) # Gradiente de velocidad [[grad(v_1)] [grad(v_2)] ... [grad(v_N)]]
    E_P = ti.Matrix.field(dim, dim, dtype=dtype, shape=Np) # Tensor gradiente de deformación (o gradiente de posición) [[E_1] [E_2] ... [E_N]]
    S_P = ti.Matrix.field(dim, dim, dtype=dtype, shape=Np) # Tensor de esfuerzo por partícula [[cauchy_stress_1] [cauchy_stress_2] ... [cauchy_stress_N]] 
    s_P = ti.Matrix.field(dim, dim, dtype=dtype, shape=Np) # Tensor de esfuerzo específico por partícula [[cauchy_stress_1] [cauchy_stress_2] ... [cauchy_stress_N]]
    
    Vol_P_0 = ti.field(dtype=dtype, shape=Np) # Volumen inicial por partícula [Vol_1, Vol_2, ... , Vol_N] 
    Vol_P_t = ti.field(dtype=dtype, shape=Np) # Volumen actualizado por partícula [Vol_1, Vol_2, ... , Vol_N]
    rho_P_t = ti.field(dtype=dtype, shape=Np) # Densidad actualizada por partícula [rho_1, rho_2, ... , rho_N]
    
    t_P = ti.Vector.field(dim, dtype=dtype, shape=Np) # Vector de tracción específica por partícula  [[tx1 ty1 tz1], [tx2 ty2 tz2] ... [txN tyN tzN]] supposing traction remains constant.
    T_P = ti.Vector.field(dim, dtype=dtype, shape=Np) # Vector de tracción por partícula  [[tx1 ty1 tz1], [tx2 ty2 tz2] ... [txN tyN tzN]]
    B_P = ti.Vector.field(dim, dtype=dtype, shape=Np) # Vector de campo de aceleración por partícula [[bx1 by1 bz1], [bx2 by2 bz2] ... [bxN byN bzN]]
    M_P = ti.field(dtype=dtype, shape=Np) # Masa por partícula [m1, m2, ... , mN]

    return X_P, V_P, L_P, E_P, S_P, s_P, Vol_P_0, Vol_P_t, rho_P_t, T_P, B_P, M_P