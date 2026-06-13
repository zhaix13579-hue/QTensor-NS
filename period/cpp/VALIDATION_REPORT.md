# MATLAB vs C++ Validation Report

Date: 2026-06-13

This report compares the C++ port against the original MATLAB periodic
Q-tensor solver under identical numerical conditions.

## Test Conditions

- Domain length: `2*pi`
- Parameters: `c02=20`, `c21=1.6`, `c22=2.0`, `c24=1.5`, `rhos=1`, `eta=1`
- Time step: `dt=1e-6`
- Newton maximum iterations: `nmax=3`
- Initial options: `s0=0.52`, `flowAmp=0`, `theta0=pi/6`
- C++ build: `-O3 -DNDEBUG`
- Eigen version from `pkg-config`: `5.0.1`
- FFTW version from `pkg-config`: `3.3.10`

The timing numbers are internal solver timings:

- C++: `std::chrono` around `run_periodic_solver`.
- MATLAB: `tic/toc` inside `run_matlab_reference`, excluding MATLAB process startup.

## Build Command

```sh
c++ -std=c++17 $(pkg-config --cflags eigen3 fftw3) \
  -Icpp_port/include \
  cpp_port/src/qtflow_core.cpp cpp_port/examples/qtflow_export_state.cpp \
  $(pkg-config --libs fftw3) -O3 -DNDEBUG \
  -o /tmp/qtflow_compare/qtflow_export_state
```

## Run Commands

Example C++ command:

```sh
/tmp/qtflow_compare/qtflow_export_state 8 1e-6 3 normal 3 /tmp/qtflow_compare/cpp_n8_normal_t3
```

Example MATLAB command:

```sh
/Applications/MATLAB_R2025b.app/bin/matlab -nojvm -batch \
  "addpath('/Users/haixin/Desktop/problem/cpp_port/tools'); \
   run_matlab_reference(8,1e-6,3,'normal',3,'/tmp/qtflow_compare/mat_n8_normal_t3')"
```

## Results

| case | `||q_cpp-q_mat||` | relative q error | `||p_cpp-p_mat||` | relative p error | C++ seconds | MATLAB seconds | speedup | C++ GMRES | MATLAB GMRES |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `n=4`, `normal`, `ntime=3` | `5.615e-14` | `2.531e-14` | `1.175e-09` | `1.796e-09` | `0.091351` | `1.258717` | `13.78x` | `18,18,18` | `18,18,18` |
| `n=4`, `annihilation_pair`, `ntime=3` | `5.140e-14` | `2.582e-14` | `6.548e-09` | `3.169e-09` | `0.106022` | `1.281013` | `12.08x` | `17,17,17` | `17,17,17` |
| `n=8`, `normal`, `ntime=3` | `6.768e-14` | `1.527e-14` | `1.198e-08` | `1.216e-08` | `0.117447` | `1.413152` | `12.03x` | `19,19,19` | `19,19,19` |
| `n=16`, `normal`, `ntime=2` | `1.979e-13` | `2.233e-14` | `3.269e-08` | `1.654e-08` | `0.128560` | `1.250430` | `9.73x` | `19,19` | `19,19` |

## Conclusion

For the tested conditions, the C++ port preserves the MATLAB solution to
roundoff-level accuracy in `q` and small pressure errors around `1e-9` to
`1e-8` relative scale. GMRES iteration counts match MATLAB exactly in all
tested runs, which confirms the residual stopping semantics are aligned.

The optimized C++ executable is about `9.7x` to `13.8x` faster than the MATLAB
reference script on these small validation cases.

