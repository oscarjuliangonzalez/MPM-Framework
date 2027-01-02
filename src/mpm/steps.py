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

            # By this, we lower computation time by only accounting for nonzero weighting nodes (as non updated remain zero).

    return M_I

@ti.kernel
def _compute_particle_momentum(M_P, V_P):

    # Compute the momentum of each particle p: P_p = m_p * v_p
    P_P = M_P * V_P

    return P_P

@ti.kernel
def compute_nodal_momentum(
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

# @ti.kernel
# def _compute_specific_stress_tensor(
#         rho_P_t: ti.template(), # Density of each particle at time t
#         S_P: ti.template(), # Stress tensor of each particle at time t
#         s_P: ti.template()): # Specific stress tensor of each particle at time t

#     # Compute the specific stress tensor of each particle p: s_p = S_p / rho_p
#     s_P = S_P / rho_P_t

#     return s_P

def compute_external_force(
        t_P:ti.template(), # Specific traction vector of each particle at time t
        M_P:ti.template(), # Mass of each particle
        B_P:ti.template(), # Body force vector (acceleration field) of each particle
        F_ext:ti.template(), # External force vector per node
        count: ti.template(), # Number of neighboring nodes for each particle
        nodes: ti.template(), # Index of neighboring nodes for each particle
        weights: ti.template()): # Weight of each neighboring node for each particle

    for p in range(M_P.shape[0]): # For each particle p

        for k in range(count[p]): 

            i = nodes[p, k]
            w = weights[p, k]

            # Compute the external force on each node
            F_ext[i] += w * M_P[p] * (t_P[p] + B_P[p])

    return F_ext

def compute_internal_force(
        Vol_P_t: ti.template(), # Volume of each particle at time t
        S_P: ti.template(), # Stress tensor of each particle at time t
        F_int: ti.template(), # Internal force vector per node
        count: ti.template(), # Number of neighboring nodes for each particle
        nodes: ti.template(), # Index of neighboring nodes for each particle
        gradients: ti.template()): # Interpolation gradient of each neighboring node for each particle

    for p in range(Vol_P_t.shape[0]): # For each particle p

        for k in range(count[p]): # How many neighboring nodes for particle p ? For each neighbor:

            i = nodes[p, k]
            g = gradients[p, k]

            # Compute the internal force on each node
            F_int[i] += (-Vol_P_t[p] * S_P[p] @ g)

    return F_int

def compute_nodal_force(
        
        F_ext: ti.template(), # External force per node
        F_int: ti.template(), # Internal force per node
        F_tot: ti.template()): # Internal force per node

    F_tot = F_ext + F_int
    
    return F_tot

def update_nodal_momentum(
        F_tot: ti.template(), # Total force per node
        P_I: ti.template(), # Nodal momentum
        dt: float): # Time step

    # Update the nodal momentum
    P_I += F_tot * dt

    return P_I

def update_particle_velocity(
    V_P: ti.template(), # Particle velocity at time t
    F_tot: ti.template(), # Total force per node
    M_I: ti.template(), #Lumped mass matrix
    count: ti.template(), # Number of neighboring nodes for each particle
    nodes: ti.template(), # Index of neighboring nodes for each particle
    weights: ti.template(), # Weight of each neighboring node for each particle
    dt:float):  # Time step

    for p in range(V_P.shape[0]): # For each particle p

        for k in range(count[p]):
            i = nodes[p, k]
            w = weights[p, k]

            V_P[p] += w * F_tot[i] / M_I[i] * dt

    return V_P

def update_particle_position(
        X_P: ti.template(), # Particle position at time t
        P_I: ti.template(), # Nodal momentum
        M_I: ti.template(), # Lumped mass matrix
        count: ti.template(), # Number of neighboring nodes for each particle
        nodes: ti.template(), # Index of neighboring nodes for each particle
        weights: ti.template(), # Weight of each neighboring node for each particle
        dt: float):  #Time step

    for p in range(X_P.shape[0]):

        for k in range(count[p]):
            i = nodes[p, k]
            w = weights[p, k]

            X_P[p] += w * P_I[i] / M_I[i] * dt

    return X_P

# def update_nodal_velocities():

# def update_velocity_gradient():

# def_update_gradient_deformation()

# def update_volume()

# Implement stess update module 

# Implement grid reset 