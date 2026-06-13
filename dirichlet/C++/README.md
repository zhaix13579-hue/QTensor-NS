# Q-tensor Dirichlet-Legendre C++ port

This directory contains the C++17 core implementation of the Dirichlet-Legendre
Q-tensor flow solver. The implementation keeps the MATLAB state layout and
solver structure:

- `8*n*n` interleaved state: five Q components followed by three velocity
  components at each Legendre-Gauss-Lobatto point.
- Homogeneous Dirichlet state and pressure boundary conditions.
- First-order startup step followed by the second-order pressure-correction
  step.
- Eigen for dense linear algebra, eigensolves, block operations, and Poisson
  solves.
- FFTW is linked and retained for Fourier helper paths; the active
  Dirichlet-Legendre solver does not call Fourier transforms.
- MATLAB-compatible GMRES residual stopping semantics:
  `norm(P * (b - A*x)) / norm(P*b) <= tol`, where `P` is the left
  preconditioner passed to MATLAB `gmres(A,b,[],tol,maxiter,P)`.

The GMRES implementation uses Arnoldi iteration internally. The convergence
decision is made with the same left-preconditioned residual definition used by
the MATLAB call.

## Files

- `include/qtflow/qtflow.hpp`: public API and data structures.
- `src/qtflow_core.cpp`: translated solver implementation.
- `examples/qtflow_smoke.cpp`: small end-to-end driver.
- `examples/qtflow_export_state.cpp`: state-export driver for MATLAB/C++
  comparisons.
- `CMakeLists.txt`: CMake build definition.

## Build

With CMake:

```sh
cmake -S . -B build
cmake --build build
```

Direct compiler command used for verification on this machine:

```sh
c++ -std=c++17 -I/opt/homebrew/Cellar/eigen/5.0.1/include/eigen3 \
  -I/opt/homebrew/Cellar/fftw/3.3.10_3/include -Iinclude \
  src/qtflow_core.cpp examples/qtflow_smoke.cpp \
  -L/opt/homebrew/Cellar/fftw/3.3.10_3/lib -lfftw3 \
  -O3 -DNDEBUG -o /private/tmp/qtflow_smoke
```

## Smoke Runs

```sh
/private/tmp/qtflow_smoke 4 1e-6 3 uniform_x 3
/private/tmp/qtflow_smoke 4 1e-6 3 normal 3
/private/tmp/qtflow_smoke 4 1e-6 3 annihilation_pair 3
```

Validated profiles currently include `uniform_x`, `normal`, and
`annihilation_pair`, matching the deterministic branches of
`initial_BE_dirichlet.m`.
