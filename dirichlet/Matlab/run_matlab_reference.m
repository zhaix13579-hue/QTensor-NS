function run_matlab_reference(n, dt, nmax, profile, ntime, out_prefix)
%RUN_MATLAB_REFERENCE Run the MATLAB solver with the C++ validation settings.

    n = double(n);
    dt = double(dt);
    nmax = double(nmax);
    ntime = double(ntime);
    profile = char(profile);
    out_prefix = char(out_prefix);

    root_dir = fileparts(mfilename('fullpath'));
    addpath(root_dir);

    Length = 2;
    c02 = 20;
    c21 = 1.6;
    c22 = 2.0;
    c24 = 1.5;
    rhos = 1;
    eta = 1;

    opts = struct();
    opts.s0 = 0.52;
    opts.flowAmp = 0;
    opts.theta0 = pi / 6;

    [parallel_pool_started, parallel_pool_setup_seconds, parallel_pool_num_workers] = ...
        local_prepare_parallel_pool(n);

    t_start = tic;
    [q, p] = initial_BE_dirichlet(n, Length, profile, opts);
    history = zeros(max(1, ntime + 1), 6);
    history(1, :) = local_history_row(0, q, p, n, Length, c02, c21, c22, c24, rhos, 0, 0);

    if ntime >= 1
        [~, mesh_eigenvalue, mesh_eigenvector] = Eigenvector(q, n);
        a0 = cell(n, n);
        [q1, p1, ni1, gi1, a1] = Qtensor_flow2D_step_fd(q, p, mesh_eigenvalue, ...
            mesh_eigenvector, n, nmax, dt, Length, c02, c21, c22, c24, a0, 1, rhos, eta);
        history(2, :) = local_history_row(1, q1, p1, n, Length, c02, c21, c22, c24, rhos, ni1, gi1);

        q_prev = q;
        q_cur = q1;
        p_cur = p1;
        a_cur = a1;

        for step = 2:ntime
            [q_next, p_next, ni, gi, a_next] = Qtensor_flow2D_2nd_step(q_prev, q_cur, p_cur, ...
                n, nmax, dt, Length, c02, c21, c22, c24, a_cur, step, rhos, eta);
            history(step + 1, :) = local_history_row(step, q_next, p_next, n, Length, ...
                c02, c21, c22, c24, rhos, ni, gi);
            q_prev = q_cur;
            q_cur = q_next;
            p_cur = p_next;
            a_cur = a_next;
        end

        q = q_cur;
        p = p_cur;
    end
    elapsed_seconds = toc(t_start);

    writematrix(q, [out_prefix '_q.txt'], 'Delimiter', ' ');
    writematrix(p, [out_prefix '_p.txt'], 'Delimiter', ' ');

    fid = fopen([out_prefix '_meta.txt'], 'w');
    if fid < 0
        error('failed to open metadata output file');
    end
    fprintf(fid, 'profile %s\n', profile);
    fprintf(fid, 'n %d\n', n);
    fprintf(fid, 'dt %.17g\n', dt);
    fprintf(fid, 'ntime %d\n', ntime);
    fprintf(fid, 'elapsed_seconds %.17g\n', elapsed_seconds);
    fprintf(fid, 'elapsed_excludes_parallel_pool_setup 1\n');
    fprintf(fid, 'parallel_pool_started %d\n', parallel_pool_started);
    fprintf(fid, 'parallel_pool_setup_seconds %.17g\n', parallel_pool_setup_seconds);
    fprintf(fid, 'parallel_pool_num_workers %d\n', parallel_pool_num_workers);
    fprintf(fid, 'q_norm %.17g\n', norm(q));
    fprintf(fid, 'p_norm %.17g\n', norm(p));
    fprintf(fid, 'history_size %d\n', ntime + 1);
    for row = 1:(ntime + 1)
        fprintf(fid, 'history %d %.17g %.17g %.17g %d %d\n', history(row, :));
    end
    fclose(fid);

    fprintf('elapsed_seconds %.17g\n', elapsed_seconds);
    fprintf('elapsed_excludes_parallel_pool_setup 1\n');
    fprintf('parallel_pool_started %d\n', parallel_pool_started);
    fprintf('parallel_pool_setup_seconds %.17g\n', parallel_pool_setup_seconds);
    fprintf('parallel_pool_num_workers %d\n', parallel_pool_num_workers);
    fprintf('q_norm %.17g\n', norm(q));
    fprintf('p_norm %.17g\n', norm(p));
end

function [pool_started, setup_seconds, num_workers] = local_prepare_parallel_pool(n)
    pool_started = false;
    setup_seconds = 0;
    num_workers = 0;

    if n * n < 512
        return;
    end

    if license('test', 'Distrib_Computing_Toolbox') ~= 1
        return;
    end

    t_pool = tic;
    try
        pool = gcp('nocreate');
        if isempty(pool)
            pool_started = true;
            try
                pool = parpool('threads');
            catch
                pool = parpool('local');
            end
        end
        setup_seconds = toc(t_pool);
        if ~isempty(pool)
            num_workers = pool.NumWorkers;
        end
    catch
        setup_seconds = toc(t_pool);
        pool_started = false;
        num_workers = 0;
    end
end

function row = local_history_row(step, q, p, n, Length, c02, c21, c22, c24, rhos, ni, gi)
    qx = local_derivative_state(q, n, Length, 1);
    qy = local_derivative_state(q, n, Length, 2);
    energy = TotalEnergy(q, qx, qy, n, Length, c02, c21, c22, c24, rhos);
    row = [step, energy, norm(q), norm(p), ni, gi];
end

function out = local_derivative_state(q, n, Length, direction)
    out = zeros(8 * n * n, 1);
    for comp = 1:8
        f = zeros(n, n);
        f(:) = q(comp:8:end);
        [fx, fy] = legendre_spectral_derivatives(f, n, Length);
        if direction == 1
            df = fx;
        else
            df = fy;
        end
        out(comp:8:end) = df(:);
    end
end
