%**************************************************************************
% Sovle nonlinear system G(Q^{n+1})=0 by the modified Newton's iteration.
% The nonlinear system comes from the first-order scheme for the gradient
% flow \partial_tQ=-\CM_Q\mu_Q, where \CM_Q is the fourth-order tensor.
% Newton's method applied to the nonlinear system requires at each step the
% solution of a linear system with matrix Jacobi_G.
%==========================================================================
function [q_new, p_new, niter, iter_number, a_now, M_eig, M_inv_eig] ...
        = Qtensor_flow2D_2nd_step(qn, qnn, p_old, ...
        n, nmax, dt, Length, c02, c21, c22, c24, a_i, iter_time, rhos, eta)
    % Input variables: qn, nmax, dt, Length.
    % Output variables: qnew, niter.
    % qn is the initial approx vector and nmax is the max iterative number of
    % Newton's method.
    % qn and qnew are 8*n^2 vectors, and we need to reshape into matrices when
    % computing derivatives.
    %==========================================================================
    % Global c02 c21 c22 c24
    % beta = 1 / dt;
    maxiter_number = min(5000, 8 * n * n);
    [q_index, v_index] = state_indices(n);

    % Interface inherited from main:
    %   qn  = Q^{n-1}
    %   qnn = Q^n
    % Residual/Jacobi functions expect:
    %   first history argument  = Q^n
    %   second history argument = Q^{n-1}
    q_prev = qn;
    q_cur = qnn;

    % We now initialize the iteration.
    q_new = q_cur;
    q_bar = 3/2 * q_cur - 1/2 * q_prev;
    [~, mesh_eigenvalues, mesh_eigenvector] = Eigenvector(q_bar, n);

    tic;
    [M, M_inv, m4P, Q4, a_now, M_eig, M_inv_eig, M_blk, M_inv_blk] = build_closure_matrices( ...
        mesh_eigenvalues, mesh_eigenvector, a_i, iter_time, n);
    time_m4tensor = toc;
    fprintf('The time for Q4Tensor is: %f. \n', time_m4tensor);
    b_right = b_right_vec_2nd(q_cur, q_prev, p_old, n, Length, M, c02, c24, dt, m4P, rhos, Q4, eta);

    n0 = norm(Res(q_new, q_cur, q_prev, p_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta, b_right), 2);
    nr_current = n0;
    fprintf('Second-order initial residual n0 = %.16e. \n', n0);

    % tol = 0.01 * norm(b_right) * n0;
    tol = 1e-6;
    alpha_min = 1e-10;
    alpha_shrink = 0.5;

    niter = 0;
    iter_number = 0;

    % We set up a loop to perform Newton's iteration.
    if n0 >= tol

        for iter_step = 1:nmax
            niter = iter_step;
            % ------------GMRES--------------
            % We use GMRES to solve the linear system Jacobi_G*w=b
            % Specifying a preconditioner matrix function P_fun
            jacobi_ctx = make_Jacobi_2nd_context(q_new, q_cur, q_prev, ...
                Length, c21, c22, c24, rhos, n, M, m4P, Q4, dt, eta, M_blk);
            A_fun = @(be) Jacobi_2nd_ctx(be, jacobi_ctx); % Return the value of A_fun*w
            %         P_fun = @(be) P_inv(be, n, Length, c21, c22, c24, A_inv, dt); % function of preoptimized matrix
            % P_fun = @(be) be;
            P_fun = @(be) block_preconditioner(be, M_inv, q_index, v_index, rhos, M_inv_blk);
            b_fun = b_function(q_new, q_cur, q_prev, p_old, n, Length, M, m4P, Q4, rhos, eta, dt, b_right, c21, c22, c24);
            % [w_new, FL, ~, iter_number] = bicgstab(A_fun, b_fun, tol, maxiter_number, P_fun);
            tic;
            [w_new, FL, ~, gmres_iter] = gmres(A_fun, b_fun, [], tol, maxiter_number, P_fun);
            time_gmres = toc;
            iter_number = gmres_iter(end);
            fprintf('The time for gmres is: %f. \n', time_gmres);
            fprintf('The iteration flag of gmres is %d. \n', FL);

            if FL ~= 0
                warning('QtensorFlow:GMRESNotConverged', ...
                    'GMRES did not converge cleanly. flag=%d, iterations=%s.', FL, mat2str(gmres_iter));
            end

            if (iter_number > maxiter_number)
                maxiter_number = iter_number;
            end

            w = w_new;
            % ------------GMRES------------------------------------------------

            % -----------------------------------------------------------------
            % 下面开始进行合适步长的线搜索。候选步必须同时保持 Q 可行，
            % 并且让当前非线性残差下降；否则不能接受。
            alpha = 1;
            accepted = false;
            q_trial = q_new;
            nr_trial = nr_current;

            while alpha >= alpha_min
                candidate = q_new - alpha * w;
                Label_PD_Qs2 = Quasi_entropy2_Flag(candidate, n);
                if Label_PD_Qs2 == 1
                    candidate_residual = norm(Res(candidate, q_cur, q_prev, p_old, ...
                        n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta, b_right), 2);
                    if candidate_residual < nr_current
                        accepted = true;
                        q_trial = candidate;
                        nr_trial = candidate_residual;
                        break;
                    end
                end
                alpha = alpha_shrink * alpha;
            end

            if ~accepted
                error('QtensorFlow:SecondOrderLineSearchFailed', ...
                    ['Second-order line search failed to find an admissible ' ...
                    'residual-decreasing Newton step. current residual=%.16e, alpha_min=%.1e.'], ...
                    nr_current, alpha_min);
            end

            q_new = q_trial;
            nr_current = nr_trial;
            fprintf('Second-order residual after Newton step %d: nr = %.16e, nr/n0 = %.16e, alpha = %.3e. \n', ...
                iter_step, nr_current, nr_current / n0, alpha);

            if nr_current / n0 < tol
                break;
            end

        end

    end

    K = [0:(n / 2), (-n / 2 + 1):-1]' * (2 * pi / Length);

    [J1, J2] = meshgrid(K, K);

    K2 = J1 .^ 2 + J2 .^ 2;

    % ----------------------------
    % 提取 v_tilde
    % ----------------------------
    v_tilde_1 = zeros(n, n);
    v_tilde_2 = zeros(n, n);
    v_tilde_3 = zeros(n, n);

    v_tilde_1(:) = q_new(6:8:end);
    v_tilde_2(:) = q_new(7:8:end);
    v_tilde_3(:) = q_new(8:8:end);

    % ----------------------------
    % Fourier transform
    % ----------------------------
    v_tilde_1_fft = fft2(v_tilde_1);
    v_tilde_2_fft = fft2(v_tilde_2);

    % ----------------------------
    % pressure correction
    % rho_s*(v_new-v_tilde)/dt + 0.5*grad(phi) = 0,
    % phi = p_new - p_old, so Δ phi = 2*rhos/dt * div(v_tilde)
    % p_new = p_old + phi
    % ----------------------------

    div_v_tilde_fft = 1i * J1 .* v_tilde_1_fft ...
        + 1i * J2 .* v_tilde_2_fft;

    phi_fft = zeros(n, n);

    idx = (K2 ~= 0);

    phi_fft(idx) =- (2 * rhos / dt) * div_v_tilde_fft(idx) ./ K2(idx);

    % 周期边界下零频不可除，设 pressure correction 平均值为 0
    phi_fft(1, 1) = 0;

    phi = real(ifft2(phi_fft));

    % ----------------------------
    % 这里 p_old, p_new 都是 n^2 × 1 的向量
    % ----------------------------
    p_new = p_old + phi(:);
    p_new = p_new - mean(p_new);

    phi_fft = fft2(phi);
    v_new_1 = v_tilde_1(:) - dt / (2 * rhos) * reshape(real(ifft2(1i * J1 .* phi_fft)), [], 1);
    v_new_2 = v_tilde_2(:) - dt / (2 * rhos) * reshape(real(ifft2(1i * J2 .* phi_fft)), [], 1);
    v_new_3 = v_tilde_3(:);

    q_new(6:8:end) = v_new_1;
    q_new(7:8:end) = v_new_2;
    q_new(8:8:end) = v_new_3;

end

%==========================================================================
function Re = Res(q_new, qn, qnn, p_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta, b_right)
    %==========================================================================
    % This function can return the residual vector of this Netwon iteration.

    bl = b_left_vec_2nd(q_new, qn, qnn, p_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta);
    Re = bl - b_right;
end

function Gradi_b_fun = b_function(q_new, qn, qnn, p_old, n, Length, M, m4P, Q4, rhos, eta, dt, br_vec, c21, c22, c24)
    % 此函数返回每个时间步下的线性方程组的右端项。
    Gradi_b_fun = b_left_vec_2nd(q_new, qn, qnn, p_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta) - br_vec;

end

function z = block_preconditioner(be, M_inv, q_index, v_index, rhos, M_inv_blk)
    z = be;
    if nargin >= 6 && ~isempty(M_inv_blk)
        z(q_index) = blockmul5(M_inv_blk, be(q_index));
    else
        z(q_index) = M_inv * be(q_index);
    end
    z(v_index) = be(v_index) / rhos;
end

function [q_index, v_index] = state_indices(n)
    persistent cached_n cached_q_index cached_v_index

    if isempty(cached_n) || cached_n ~= n
        v_l = 8 * n * n;
        cached_q_index = zeros(5 * n * n, 1);
        cached_v_index = zeros(3 * n * n, 1);

        for comp = 1:5
            cached_q_index(comp:5:end) = comp:8:v_l;
        end

        for comp = 1:3
            cached_v_index(comp:3:end) = 5 + comp:8:v_l;
        end

        cached_n = n;
    end

    q_index = cached_q_index;
    v_index = cached_v_index;
end

function [M, M_inv, m4P, Q4, a_now, M_eig, M_inv_eig, M_blk, M_inv_blk, m4P_blk, Q4_blk] = build_closure_matrices( ...
        mesh_eigenvalues, mesh_eigenvector, a_i, iter_time, n)
    N = n * n;
    block_count = 25;

    M_vals = zeros(block_count, N);
    M_inv_vals = zeros(block_count, N);
    m4P_vals = zeros(block_count, N);
    Q4_vals = zeros(block_count, N);
    M_eig_vals = zeros(5, N);
    M_inv_eig_vals = zeros(5, N);
    a_now_vec = cell(N, 1);

    if should_use_parallel(N)

        parfor k = 1:N
            mesh_eigenvalue_temp_projection = diag(Projection2Qepsilon(mesh_eigenvalues{k}, 1e-6));
            [M_temp, M_inv_temp, m4P_temp, Q4_temp, a_temp] = M4tensor_Q( ...
                mesh_eigenvalue_temp_projection, mesh_eigenvector{k}, a_i{k}, iter_time);
            M_vals(:, k) = M_temp(:);
            M_inv_vals(:, k) = M_inv_temp(:);
            m4P_vals(:, k) = m4P_temp(:);
            Q4_vals(:, k) = Q4_temp(:);
            M_eig_vals(:, k) = eig(M_temp);
            M_inv_eig_vals(:, k) = eig(M_inv_temp);
            a_now_vec{k} = a_temp;
        end

    else

        for k = 1:N
            mesh_eigenvalue_temp_projection = diag(Projection2Qepsilon(mesh_eigenvalues{k}, 1e-6));
            [M_temp, M_inv_temp, m4P_temp, Q4_temp, a_temp] = M4tensor_Q( ...
                mesh_eigenvalue_temp_projection, mesh_eigenvector{k}, a_i{k}, iter_time);
            M_vals(:, k) = M_temp(:);
            M_inv_vals(:, k) = M_inv_temp(:);
            m4P_vals(:, k) = m4P_temp(:);
            Q4_vals(:, k) = Q4_temp(:);
            M_eig_vals(:, k) = eig(M_temp);
            M_inv_eig_vals(:, k) = eig(M_inv_temp);
            a_now_vec{k} = a_temp;
        end

    end

    [block_rows, block_cols] = ndgrid(1:5, 1:5);
    offsets = 5 * (0:N - 1);
    rows = block_rows(:) + offsets;
    cols = block_cols(:) + offsets;
    matrix_size = 5 * N;

    M = sparse(rows(:), cols(:), M_vals(:), matrix_size, matrix_size);
    M_inv = sparse(rows(:), cols(:), M_inv_vals(:), matrix_size, matrix_size);
    m4P = sparse(rows(:), cols(:), m4P_vals(:), matrix_size, matrix_size);
    Q4 = sparse(rows(:), cols(:), Q4_vals(:), matrix_size, matrix_size);
    M_blk = reshape(M_vals, 5, 5, N);
    M_inv_blk = reshape(M_inv_vals, 5, 5, N);
    m4P_blk = reshape(m4P_vals, 5, 5, N);
    Q4_blk = reshape(Q4_vals, 5, 5, N);
    M_eig = M_eig_vals(:)';
    M_inv_eig = M_inv_eig_vals(:)';
    a_now = reshape(a_now_vec, n, n);
end

function tf = should_use_parallel(N)
    persistent checked can_parallel

    if N < 512
        tf = false;
        return;
    end

    if isempty(checked)
        checked = true;
        can_parallel = license('test', 'Distrib_Computing_Toolbox') == 1;

        if can_parallel

            try
                pool = gcp('nocreate');

                if isempty(pool)

                    try
                        parpool('threads');
                    catch
                        parpool('local');
                    end

                end

            catch
                can_parallel = false;
            end

        end

    end

    tf = can_parallel;
end
