import taichi as ti

def create_particles(Np, dim=3):

    # N being number of particles, dim being the dimension of the problem (2D or 3D)
    # [a, b, c] being a column vector, [a b c] being a row vector, [[a, b], [c, d]] being a matrix
    
    X_P = ti.Vector.field(dim, dtype=ti.f32, shape=Np) # Posición de las partículas [[X1, Y1, Z1] [X2, Y2, Z2] ... [XN, YN, ZN]]
    V_P = ti.Vector.field(dim, dtype=ti.f32, shape=Np) # Velocidad de las partículas [[X1, Y1, Z1] [X2, Y2, Z2] ... [XN, YN, ZN]]
    L_P = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=Np) # Gradiente de velocidad [[grad(v_1)] [grad(v_2)] ... [grad(v_N)]]
    E_P = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=Np) # Tensor de deformación [[E_1] [E_2] ... [E_N]]
    S_P_0 = ti.field(dtype=ti.f32, shape=Np) # Tensor de esfuerzo inicial por partícula [[cauchy_stress_1] [cauchy_stress_2] ... [cauchy_stress_N]]
    S_P_S = ti.field(dtype=ti.f32, shape=Np) # Tensor de esfuerzo actualizado por partícula [[cauchy_stress_1] [cauchy_stress_2] ... [cauchy_stress_N]]
    Vol_P_0 = ti.field(dtype=ti.f32, shape=Np) # Volumen inicial por partícula [Vol_1, Vol_2, ... , Vol_N] 
    Vol_P_t = ti.field(dtype=ti.f32, shape=Np) # Volumen actualizado por partícula [Vol_1, Vol_2, ... , Vol_N]
    T_P = ti.field(dtype=ti.f32, shape=Np) # Vector de tracción por partícula  [[tx1, ty1, tz1] [tx2, ty2, tz2] ... [txN, tyN, tzN]]
    B_P = ti.field(dim, dtype=ti.f32, shape=Np) # Vector de campo de aceleración por partícula [[bx1, by1, bz1] [bx2, by2, bz2] ... [bxN, byN, bzN]]
    M_P = ti.field(dtype=ti.f32, shape=Np) # Masa por partícula [m1, m2, ... , mN]

    return X_P, V_P, L_P, E_P, S_P_0, S_P_S, Vol_P_0, Vol_P_t, T_P, B_P, M_P