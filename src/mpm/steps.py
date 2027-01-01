import taichi as ti

@ti.kernel
def compute_lumped_mass_matrix(
    M_P: ti.template(), # Mass of each particle [m1, m2, ... , mN]
    M_I: ti.template(), # Mass of each node [M1, M2, ... , MN]
    count: ti.template(), # Number of neighboring nodes for each particle
    nodes: ti.template(), # Index of neighboring nodes for each particle
    weights: ti.template()): # Weight of each neighboring node for each particle

    for p in range(M_P.shape[0]): # For each particle p:

        for k in range(count[p]): # How many neighboring nodes for particle p ? For each neighbor:

            i = nodes[p, k] # Index i of a neighboring node for particle p
            w = weights[p, k] # Weight of the neighboring node i for particle p

            M_I[i] += M_P[p] * w # Add the contribution of the particle p to the mass of the node i

    return M_I

@ti.kernel
def _compute_particle_momentum(M_P, V_P):

    # Compute the momentum of each particle p: P_p = m_p * v_p
    P_P = M_P * V_P

    return P_P

@ti.kernel
def compute_nodal_momentum(
        M_I: ti.template(), # Lumped mass matrix
        P_P: ti.template(), # Momentum of each particle
        P_I: ti.template(), # Momentum of each node
        count: ti.template(), # Number of neighboring nodes for each particle
        nodes: ti.template(), # Index of neighboring nodes for each particle
        weights: ti.template()): # Weight of each neighboring node for each particle

    for p in range(P_P.shape[0]): # For each particle p:

        for k in range(count[p]): # How many neighboring nodes for particle p ? For each neighbor:

            i = nodes[p, k] # Index i of a neighboring node for particle p
            w = weights[p, k] # Weight of the neighboring node i for particle p

            P_I[i] += P_P[p] * w # Add the contribution of the particle p to the momentum of the node i

    return P_I

@ti.kernel
def _compute_subdomain_density(
        Vol_P_t: ti.template(), # Volume of each particle
        M_P: ti.template(), # Mass of each particle
        rho_P_t: ti.template()): # Density of each particle

    # Compute the density of each particle p: rho_p = m_p / V_p
    rho_P_t = M_P / Vol_P_t

    return rho_P_t

@ti.kernel
def _compute_specific_traction_vector(
        rho_P_t: ti.template(), # Density of each particle at time t
        T_P: ti.template(), # Traction vector of each particle at time t
        t_P: ti.template()): # Specific traction vector of each particle at time t 

    # Compute the specific traction vector of each particle p: t_p = T_p / rho_p
    t_P = T_P / rho_P_t

    return t_P

# def _compute_specific_stress_tensor():

# def compute_external_force():

# def compute_internal_force():

# def compute_nodal_force():

# def update_nodal_momentum():

# def compute_particle_velocity():

# def compute_particle_position():
