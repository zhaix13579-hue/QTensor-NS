# Q-tensor periodic solver C++ port

This directory contains a C++17 port of the MATLAB periodic Q-tensor solver in
the parent directory. The port keeps the MATLAB mathematical structure and uses:

- Eigen for dense linear algebra and eigensolves.
- FFTW for periodic Fourier derivatives.
- MATLAB-compatible GMRES stopping semantics for the residual test:
  `norm(P * (b - A*x)) / norm(P*b) <= tol`, where `P` is the left
  preconditioner passed to MATLAB `gmres(A,b,[],tol,maxiter,P)`.

The GMRES implementation uses Arnoldi iteration internally rather than
MATLAB's internal implementation, but the convergence decision is made with the
same left-preconditioned residual definition used by the MATLAB call.

## Files

- `include/qtflow/qtflow.hpp`: public API and data structures.
- `src/qtflow_core.cpp`: translated solver implementation.
- `examples/qtflow_smoke.cpp`: small end-to-end driver.
- `examples/qtflow_export_state.cpp`: state-export driver for MATLAB/C++ comparisons.
- `tools/run_matlab_reference.m`: MATLAB reference runner used by the validation report.
- `VALIDATION_REPORT.md`: error and efficiency comparison against MATLAB.
- `CMakeLists.txt`: CMake build definition.

## Build

With CMake:

```sh
cmake -S cpp_port -B cpp_port/build
cmake --build cpp_port/build
```

Direct compiler command used for verification on this machine:

```sh
c++ -std=c++17 $(pkg-config --cflags eigen3 fftw3) \
  -Icpp_port/include \
  cpp_port/src/qtflow_core.cpp cpp_port/examples/qtflow_smoke.cpp \
  $(pkg-config --libs fftw3) -O0 -g -o /tmp/qtflow_smoke
```

## Smoke Runs

```sh
/tmp/qtflow_smoke 4 1e-6 3 uniform_x
/tmp/qtflow_smoke 4 1e-6 3 normal
/tmp/qtflow_smoke 4 1e-6 3 annihilation_pair
```

Pass a fifth argument to run the program-level time loop after the two-step
smoke calculation:

```sh
/tmp/qtflow_smoke 4 1e-6 3 normal 3
```

Validation used `n=4`, `dt=1e-6`, `nmax=3`, `c02=20`, `c21=1.6`,
`c22=2.0`, `c24=1.5`, `rhos=1`, `eta=1`, and initial options
`s0=0.52`, `flowAmp=0`, `theta0=pi/6`.

| profile | C++ q_norm1 | MATLAB q_norm1 | C++ q_norm2 | MATLAB q_norm2 | C++ GMRES | MATLAB GMRES |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| uniform_x | 2.080004571257752 | 2.0800045712577515 | 2.080009142555337 | 2.0800091425553373 | 1, 1 | 1, 1 |
| normal | 2.218730954393711 | 2.2187309543937141 | 2.218735314228966 | 2.2187353142289687 | 18, 18 | 18, 18 |
| annihilation_pair | 1.990669880237824 | 1.9906698802378284 | 1.990668204539542 | 1.9906682045395467 | 17, 17 | 17, 17 |

The program-level loop was also checked with `normal`, `ntime=3`: C++ produced
`q_norm3=2.218739674045088`, `p_norm3=0.6543118832217097`; MATLAB produced
`q_norm3=2.2187396740450911`, `p_norm3=0.6543118839228477`, with GMRES
iteration count `18`.

## Supported Initial Profiles

Implemented deterministic profiles:

- `uniform_x`
- `uniform_y`
- `stable`
- `normal`
- `planar_wave`
- `bend_splay`
- `shear_band`
- `taylor_green`
- `escaped_3d`
- `biaxial_patch`
- `defect_pair`
- `annihilation_pair`
- `defect_quartet`
- `isotropic_droplet`

Randomized MATLAB profiles and visualization/export helpers are intentionally
not approximated in this C++ core port. The C++ time-loop API also omits the
MATLAB script's `.mat` step-file export and adaptive first-order startup
substep retry logic; it preserves the same core first-order and second-order
step formulas.
