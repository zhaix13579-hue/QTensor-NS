function run_dirichlet_core(n, dt, nmax, profile, ntime, out_prefix)
%RUN_DIRICHLET_CORE Compact entry point for the Dirichlet-Legendre solver core.

    root_dir = fileparts(mfilename('fullpath'));
    addpath(root_dir);
    run_matlab_reference(n, dt, nmax, profile, ntime, out_prefix);
end
