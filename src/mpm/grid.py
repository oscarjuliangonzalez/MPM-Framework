import taichi as ti

def create_grid_properties(n_nodes, dtype, dim=3):

    # N being number of particles, dim being the dimension of the problem (2D or 3D)
    # [a, b, c] being a column vector, [a b c] being a row vector, [[a, b], [c, d]] being a matrix

    M_I = ti.field(dtype=dtype, shape=n_nodes) # Lumped mass matrix diagonal [M1, M2, ... , MN]

    V_I = ti.Vector.field(dim, dtype=dtype, shape=n_nodes) # Nodal velocity [[XI] [YI] [ZI]]
    P_I = ti.Vector.field(dim, dtype=dtype, shape=n_nodes) # Momento nodal (a partir de masa concentrada) [[XI] [YI] [ZI]]
    f_int_I = ti.Vector.field(dim, dtype=dtype, shape=n_nodes) # Fuerza interna nodal [[XI] [YI] [ZI]]
    f_ext_I = ti.Vector.field(dim, dtype=dtype, shape=n_nodes) # Fuerza externa nodal [[XI] [YI] [ZI]]

    return M_I, V_I, P_I, f_int_I, f_ext_I


# Placeholder function por implementation p2g accounting only for neighboring nodes
def create_support(Np, max_support, dtype, dim=3):

    count = ti.field(ti.i32, shape=Np) # Number of neighboring nodes for each particle

    nodes = ti.field( # Index of neighboring nodes for each particle
        ti.i32, shape=(Np, max_support)
    ) 

    weights = ti.field( # Weight of each neighboring node for each particle
        dtype, shape=(Np, max_support)
    )

    gradients = ti.Vector.field( # Gradient of the shape function for each neighboring node for each particle
        dim, dtype=dtype, shape=(Np, max_support)
    )

    return count, nodes, weights, gradients


