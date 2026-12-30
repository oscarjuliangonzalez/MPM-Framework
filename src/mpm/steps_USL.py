import taichi as ti

@ti.kernel
def compute_lumped_mass_matrix(M_P: ti.template(), M_I: ti.template(), p2g: ti.template(), dim=3):

    for p in range(M_P.shape[0]):
        for i in range(M_I.shape[0]):
            M_I[i] += M_P[p] * p2g[p, i]

    return M_I
