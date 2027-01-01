# MPM-Framework

A Python framework for computational solid mechanics based on the **Material Point Method (MPM)**, using Taichi for parallel computation on CPU and GPU.

The code is intended to use Update Stress Last (USL).

> **Development status:** Early development. Field allocation and initial transfer kernels are being developed; a complete, validated time-stepping solver is not yet available.

## Numerical approach

MPM represents the material with Lagrangian particles carrying physical state variables, while a background grid is used to solve the equations of motion. Information is transferred between particles and nodes during each time step, allowing the material to undergo large deformations without requiring the computational grid to deform with it.

The initial implementation follows the explicit USL algorithm described by Vinh Phu Nguyen in *Material point method: basics and applications*.

The numerical formulation uses lumped nodal masses and local particle–node interactions. For a particle $p$ and a node $I$, let $N_I(\mathbf{x}_p)$ denote the interpolation weight:

$$
m_I = \sum_p M_p N_I(\mathbf{x}_p), \qquad
\mathbf{P}_I = \sum_p M_p N_I(\mathbf{x}_p)\mathbf{v}_p.
$$

Rather than assembling a dense particle-to-grid interpolation matrix, the implementation is designed to accumulate contributions only over the nodes in each particle's interpolation support.

## Repository structure

```text
MPM-Framework/
├── README.md
└── src/
    └── mpm/
        ├── __init__.py
        ├── backend.py          # Taichi initialization and numerical precision
        ├── grid.py             # Nodal fields and local interpolation support
        ├── particles.py        # Material-point state fields
        ├── shape_functions.py  # Interpolation module (placeholder)
        └── steps.py            # Numerical operations for the MPM algorithm
```

## Computing backends

[Taichi](https://www.taichi-lang.org/) is a programming language embedded in Python for high-performance numerical computing. It uses just-in-time (JIT) compilation to translate computational kernels into native CPU or GPU instructions, automatically parallelizing outer loops. In MPM, this enables particles and nodes to be processed concurrently, with atomic operations ensuring that contributions from different particles are accumulated correctly at shared nodes. The same codebase can target multiple computing architectures.

| Backend | Typical device | Configurable precision |
| --- | --- | --- |
| `cpu` | Multicore CPU | `float32`, `float64` |
| `metal` | Apple GPU | `float32` |
| `cuda` | Compatible NVIDIA GPU | `float32`, `float64` |

## Getting started

Clone the repository and install Taichi in a dedicated Python environment:

```bash
git clone git@github.com:oscarjuliangonzalez/MPM-Framework.git
cd MPM-Framework
conda create -n mpm_framework python=3.12 -y
conda activate mpm_framework
python -m pip install taichi==1.7.4
```

## Reference

Vinh Phu Nguyen, *Material point method: basics and applications*, particularly Sections 4–6 for the discretization, explicit time integration and implementation, and Section 8 for GIMP.
