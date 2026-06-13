function b_left = b_left_vec(q_new, q_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta)
    % This function can calculate the left vector of A*x=b;
    v_l = 8 * n * n;
    b_left = zeros(v_l, 1);

    [J1, J2] = spectral_grid(n, Length);

    [index1, index2] = state_indices(n);

    nu_p = nu_plus(q_new(index1), n, Length, c21, c22, c24);

    [v1_old, v2_old, q1_old_x, q2_old_x, q3_old_x, q4_old_x, q5_old_x, ...
        q1_old_y, q2_old_y, q3_old_y, q4_old_y, q5_old_y] = old_state_cache(q_old, n, Length, v_l, J1, J2);

    v1_new = zeros(n, n); v2_new = zeros(n, n); v3_new = zeros(n, n);
    v1_new(:) = q_new(6:8:v_l); v2_new(:) = q_new(7:8:v_l); v3_new(:) = q_new(8:8:v_l);

    v1_new_fft = fft2(v1_new); v2_new_fft = fft2(v2_new); v3_new_fft = fft2(v3_new);
    v1_new_x_temp = real(ifft2(1i * J1 .* v1_new_fft)); v2_new_x_temp = real(ifft2(1i * J1 .* v2_new_fft));
    v3_new_x_temp = real(ifft2(1i * J1 .* v3_new_fft));
    v1_new_x = v1_new_x_temp(:); v2_new_x = v2_new_x_temp(:); v3_new_x = v3_new_x_temp(:);

    v1_new_y_temp = real(ifft2(1i * J2 .* v1_new_fft));
    v2_new_y_temp = real(ifft2(1i * J2 .* v2_new_fft));
    v3_new_y_temp = real(ifft2(1i * J2 .* v3_new_fft));
    v1_new_y = v1_new_y_temp(:); v2_new_y = v2_new_y_temp(:); v3_new_y = v3_new_y_temp(:);

    v1_new_xx_temp = real(ifft2(-J1 .^ 2 .* v1_new_fft)); v2_new_xx_temp = real(ifft2(-J1 .^ 2 .* v2_new_fft));
    v3_new_xx_temp = real(ifft2(-J1 .^ 2 .* v3_new_fft));
    v1_new_xx = v1_new_xx_temp(:); v2_new_xx = v2_new_xx_temp(:); v3_new_xx = v3_new_xx_temp(:);

    v1_new_yy_temp = real(ifft2(-J2 .^ 2 .* v1_new_fft)); v2_new_yy_temp = real(ifft2(-J2 .^ 2 .* v2_new_fft));
    v3_new_yy_temp = real(ifft2(-J2 .^ 2 .* v3_new_fft));
    v1_new_yy = v1_new_yy_temp(:); v2_new_yy = v2_new_yy_temp(:); v3_new_yy = v3_new_yy_temp(:);

    v1_new_xy_temp = real(ifft2(-J1 .* J2 .* v1_new_fft)); v2_new_xy_temp = real(ifft2(-J1 .* J2 .* v2_new_fft));
    v1_new_xy = v1_new_xy_temp(:); v2_new_xy = v2_new_xy_temp(:);

    compQ = computeKappaTNProjection(q_new, q_old, m4P, n, Length);
    b_left(index1) = q_new(index1) + b_left(index1) + dt * M * nu_p - dt * compQ;

    b_left(1:8:end) = b_left(1:8:end) + dt * (v1_new(:) .* q1_old_x + v2_new(:) .* q1_old_y);
    b_left(2:8:end) = b_left(2:8:end) + dt * (v1_new(:) .* q2_old_x + v2_new(:) .* q2_old_y);
    b_left(3:8:end) = b_left(3:8:end) + dt * (v1_new(:) .* q3_old_x + v2_new(:) .* q3_old_y);
    b_left(4:8:end) = b_left(4:8:end) + dt * (v1_new(:) .* q4_old_x + v2_new(:) .* q4_old_y);
    b_left(5:8:end) = b_left(5:8:end) + dt * (v1_new(:) .* q5_old_x + v2_new(:) .* q5_old_y);

    compV1 = computeDivNMuS(q_old, nu_p, m4P, n, Length);
    compV2 = computeDivKappaM4(q_new, q_old, Q4, n, Length);
    b_left(index2) = b_left(index2) + rhos * q_new(index2) - dt * (compV1 + compV2);

    b_left(6:8:end) = b_left(6:8:end) + dt * rhos * (v1_old(:) .* v1_new_x + v2_old(:) .* v1_new_y) - 2 * dt * eta * (2 * v1_new_xx + v1_new_yy + v2_new_xy) - dt * (q1_old_x .* nu_p(1:5:end) + q2_old_x .* nu_p(2:5:end) + q3_old_x .* nu_p(3:5:end) + q4_old_x .* nu_p(4:5:end) + q5_old_x .* nu_p(5:5:end));

    b_left(7:8:end) = b_left(7:8:end) + dt * rhos * (v1_old(:) .* v2_new_x + v2_old(:) .* v2_new_y) - 2 * dt * eta * (v2_new_xx + 2 * v2_new_yy + v1_new_xy) - dt * (q1_old_y .* nu_p(1:5:end) + q2_old_y .* nu_p(2:5:end) + q3_old_y .* nu_p(3:5:end) + q4_old_y .* nu_p(4:5:end) + q5_old_y .* nu_p(5:5:end));

    b_left(8:8:end) = b_left(8:8:end) + dt * rhos * (v1_old(:) .* v3_new_x + v2_old(:) .* v3_new_y) - 2 * dt * eta * (v3_new_xx + v3_new_yy);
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

function [v1_old, v2_old, q1_old_x, q2_old_x, q3_old_x, q4_old_x, q5_old_x, ...
        q1_old_y, q2_old_y, q3_old_y, q4_old_y, q5_old_y] = old_state_cache(q_old, n, Length, v_l, J1, J2)
    persistent cache_n cache_Length cache_q_old cache_v1_old cache_v2_old ...
        cache_qx cache_qy

    cache_hit = ~isempty(cache_n) ...
        && cache_n == n ...
        && cache_Length == Length ...
        && isequal(cache_q_old, q_old);

    if ~cache_hit
        v1_old_mat = zeros(n, n);
        v2_old_mat = zeros(n, n);
        v1_old_mat(:) = q_old(6:8:v_l);
        v2_old_mat(:) = q_old(7:8:v_l);

        Q_old = zeros(n, n, 5);

        for comp = 1:5
            q_temp = zeros(n, n);
            q_temp(:) = q_old(comp:8:v_l);
            Q_old(:, :, comp) = q_temp;
        end

        Q_old_fft = fft2(Q_old);
        Q_old_x = real(ifft2(1i * J1 .* Q_old_fft));
        Q_old_y = real(ifft2(1i * J2 .* Q_old_fft));

        cache_n = n;
        cache_Length = Length;
        cache_q_old = q_old;
        cache_v1_old = v1_old_mat(:);
        cache_v2_old = v2_old_mat(:);
        cache_qx = reshape(Q_old_x, [], 5);
        cache_qy = reshape(Q_old_y, [], 5);
    end

    v1_old = cache_v1_old;
    v2_old = cache_v2_old;
    q1_old_x = cache_qx(:, 1); q2_old_x = cache_qx(:, 2); q3_old_x = cache_qx(:, 3);
    q4_old_x = cache_qx(:, 4); q5_old_x = cache_qx(:, 5);
    q1_old_y = cache_qy(:, 1); q2_old_y = cache_qy(:, 2); q3_old_y = cache_qy(:, 3);
    q4_old_y = cache_qy(:, 4); q5_old_y = cache_qy(:, 5);
end
