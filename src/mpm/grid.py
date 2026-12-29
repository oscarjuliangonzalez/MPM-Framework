import taichi as ti

def create_grid(n_nodes, dim=3):

    mass = ti.field(dtype=ti.f32, shape=n_nodes)

    velocity = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes)
    f_int = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes)
    f_ext = ti.Vector.field(dim, dtype=ti.f32, shape=n_nodes)

    return mass, velocity, f_int, f_ext
