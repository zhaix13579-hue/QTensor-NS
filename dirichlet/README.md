# Dirichlet-Legendre Core Solver

This folder is a trimmed handoff of the homogeneous Dirichlet Legendre solver
core. It separates the translated C++ implementation from the MATLAB reference
implementation without moving or changing the original project files.

## Layout

- `C++/`: Eigen/FFTW C++17 solver core, public header, source file, CMake file,
  and small command-line examples.
- `Matlab/`: MATLAB reference solver core and the same benchmark/export entry
  used for MATLAB/C++ numerical comparison.

The solver math path is intentionally kept aligned with the source
implementation: first-order startup, second-order pressure correction,
Legendre-Gauss-Lobatto derivatives, homogeneous Dirichlet state and pressure
projection, and MATLAB-compatible GMRES residual stopping semantics.

## Quick Smoke Commands

From `C++/`:

```sh
c++ -std=c++17 -I/opt/homebrew/Cellar/eigen/5.0.1/include/eigen3 \
  -I/opt/homebrew/Cellar/fftw/3.3.10_3/include -Iinclude \
  src/qtflow_core.cpp examples/qtflow_smoke.cpp \
  -L/opt/homebrew/Cellar/fftw/3.3.10_3/lib -lfftw3 \
  -O3 -DNDEBUG -o /private/tmp/qtflow_smoke

/private/tmp/qtflow_smoke 4 1e-6 3 normal 3
```

From MATLAB:

```matlab
addpath('/Users/haixin/Desktop/Legender_with_analysis_tools/problem/dirichlet/Matlab');
run_dirichlet_core(4, 1e-6, 3, 'normal', 3, '/private/tmp/dirichlet_core_matlab_n4');
```
