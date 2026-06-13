function ctx = make_Jacobi_2nd_context(q_new, qn, qnn, Length, c21, c22, c24, rhos, n, M, m4P, Q4, dt, eta, M_blk)
    %MAKE_JACOBI_2ND_CONTEXT  Cache fixed data for one Newton-step matvec.
    %
    % The context is valid only for the exact q_new, qn, qnn, closure matrices,
    % and parameters used to build it. Rebuild it at every Newton step.

    N = n * n;
    v_l = 8 * N;

    if numel(q_new) ~= v_l || numel(qn) ~= v_l || numel(qnn) ~= v_l
        error('q_new, qn, and qnn must all have length 8*n*n.');
    end

    [index1, index2] = state_indices(n);

    qbar = 1.5 * qn - 0.5 * qnn;
    Qn = vec8_to_field(qn, n);
    Qnn = vec8_to_field(qnn, n);

    [Qnx, Qny] = legendre_spectral_derivatives(Qn, n, Length);
    [Qnnx, Qnny] = legendre_spectral_derivatives(Qnn, n, Length);

    qbar_x = 1.5 * Qnx - 0.5 * Qnnx;
    qbar_y = 1.5 * Qny - 0.5 * Qnny;

    [s, wg] = gauss_radau(5);

    if nargin < 16
        M_blk = [];
    end

    ctx.n = n;
    ctx.N = N;
    ctx.v_l = v_l;
    ctx.Length = Length;
    ctx.c21 = c21;
    ctx.c22 = c22;
    ctx.c24 = c24;
    ctx.rhos = rhos;
    ctx.M = M;
    ctx.M_blk = M_blk;
    ctx.m4P = m4P;
    ctx.Q4 = Q4;
    ctx.dt = dt;
    ctx.eta = eta;
    ctx.index1 = index1;
    ctx.index2 = index2;
    ctx.qbar = qbar;
    ctx.qbar_v = reshape(vec8_to_field(qbar, n), N, 8);
    ctx.qbar_xv = reshape(qbar_x, N, 8);
    ctx.qbar_yv = reshape(qbar_y, N, 8);
    ctx.gauss_s = s;
    ctx.gauss_w = wg;
    ctx.Qnew = q_new(index1);
    ctx.Qold = qn(index1);
end

function [index1, index2] = state_indices(n)
    persistent cache_n cache_index1 cache_index2

    if isempty(cache_n) || cache_n ~= n
        v_l = 8 * n * n;
        cache_index1 = zeros(5 * n * n, 1);
        cache_index2 = zeros(3 * n * n, 1);

        cache_index1(1:5:end) = 1:8:v_l;
        cache_index1(2:5:end) = 2:8:v_l;
        cache_index1(3:5:end) = 3:8:v_l;
        cache_index1(4:5:end) = 4:8:v_l;
        cache_index1(5:5:end) = 5:8:v_l;

        cache_index2(1:3:end) = 6:8:v_l;
        cache_index2(2:3:end) = 7:8:v_l;
        cache_index2(3:3:end) = 8:8:v_l;
        cache_n = n;
    end

    index1 = cache_index1;
    index2 = cache_index2;
end

function F = vec8_to_field(v, n)
    F = permute(reshape(v, 8, n, n), [2, 3, 1]);
end
