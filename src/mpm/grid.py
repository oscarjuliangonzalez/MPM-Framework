import taichi as ti

@ti.kernel
def create_grid(n_nodes, dim=3):

    M_I = ti.field(dtype=ti.f32, shape=n_nodes) # Matriz de masa concentrada 

    V_I = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes) # Velocidad nodal [[XI] [YI] [ZI]]
    MV_I = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes) # Momento nodal (a partir de masa concentrada) [[XI] [YI] [ZI]]
    f_int_I = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes) # Fuerza interna nodal [[XI] [YI] [ZI]]
    f_ext_I = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes) # Fuerza externa nodal [[XI] [YI] [ZI]]

    return M_I, V_I, MV_I, f_int_I, f_ext_I
