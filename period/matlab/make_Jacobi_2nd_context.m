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

    [J1, J2] = spectral_grid(n, Length);
    D_x = 1i * J1;
    D_y = 1i * J2;
    D_xx = -(J1 .^ 2);
    D_xy = -(J1 .* J2);
    D_yy = -(J2 .^ 2);

    [index1, index2] = state_indices(n);

    qbar = 1.5 * qn - 0.5 * qnn;
    Qn = vec8_to_field(qn, n);
    Qnn = vec8_to_field(qnn, n);

    [Qnx, Qny] = spectral_derivatives(Qn, D_x, D_y, D_xx, D_xy, D_yy);
    [Qnnx, Qnny] = spectral_derivatives(Qnn, D_x, D_y, D_xx, D_xy, D_yy);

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
    ctx.D_x = D_x;
    ctx.D_y = D_y;
    ctx.D_xx = D_xx;
    ctx.D_xy = D_xy;
    ctx.D_yy = D_yy;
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

function [Fx, Fy, Fxx, Fxy, Fyy] = spectral_derivatives(F, D_x, D_y, D_xx, D_xy, D_yy)
    Fhat = fft2(F);
    Fx = real(ifft2(D_x .* Fhat));
    Fy = real(ifft2(D_y .* Fhat));

    if nargout > 2
        Fxx = real(ifft2(D_xx .* Fhat));
        Fxy = real(ifft2(D_xy .* Fhat));
        Fyy = real(ifft2(D_yy .* Fhat));
    end
end

function [J1, J2] = spectral_grid(n, Length)
    persistent cache_n cache_Length cache_J1 cache_J2

    if isempty(cache_n) || cache_n ~= n || cache_Length ~= Length
        K = [0:(n / 2), (-n / 2 + 1):-1]' * (2 * pi / Length);
        [cache_J1, cache_J2] = meshgrid(K, K);
        cache_n = n;
        cache_Length = Length;
    end

    J1 = cache_J1;
    J2 = cache_J2;
end
