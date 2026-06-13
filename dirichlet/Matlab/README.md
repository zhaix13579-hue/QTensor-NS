# MATLAB Dirichlet-Legendre Core

This folder contains the MATLAB reference core for the homogeneous Dirichlet
Legendre solver.

## Entry Point

Use `run_dirichlet_core` for a compact deterministic run:

```matlab
addpath('/Users/haixin/Desktop/Legender_with_analysis_tools/problem/dirichlet/Matlab');
run_dirichlet_core(4, 1e-6, 3, 'normal', 3, '/private/tmp/dirichlet_core_matlab_n4');
```

Arguments are:

```matlab
run_dirichlet_core(n, dt, nmax, profile, ntime, out_prefix)
```

The output files are:

- `<out_prefix>_q.txt`
- `<out_prefix>_p.txt`
- `<out_prefix>_meta.txt`

MATLAB timing prepares any required parallel pool before the timed solver region.
`elapsed_seconds` excludes parallel-pool startup; `parallel_pool_setup_seconds`
records that startup separately.

## Core Files

The folder includes the dependency closure required by the Dirichlet solver:
initial condition setup, Legendre grid and derivatives, first- and second-order
steps, closure tensor construction, residual/Jacobian-vector products, pressure
projection, quasi-entropy routines, BFGS/line-search helpers, and energy/history
diagnostics.
