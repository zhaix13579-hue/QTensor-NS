function b_left = b_left_vec_2nd(q_new, qn, qnn, p_old, n, Length, c21, c22, c24, dt, M, m4P, Q4, rhos, eta)
    % This function can calculate the left vector of A*x=b;
    v_l = 8 * n * n;
    b_left = zeros(v_l, 1);

    [J1, J2] = spectral_grid(n, Length);

    [index1, index2] = state_indices(n);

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

    Qn = permute(reshape(qn, 8, n, n), [2, 3, 1]); Qnn = permute(reshape(qnn, 8, n, n), [2, 3, 1]);

    % n时间层求导
    qn_1 = zeros(n, n); qn_2 = zeros(n, n); qn_3 = zeros(n, n); qn_4 = zeros(n, n); qn_5 = zeros(n, n);
    qn_1(:) = qn(1:8:end); qn_2(:) = qn(2:8:end); qn_3(:) = qn(3:8:end); qn_4(:) = qn(4:8:end); qn_5(:) = qn(5:8:end);
    qn_1_fft = fft2(qn_1); qn_2_fft = fft2(qn_2); qn_3_fft = fft2(qn_3); qn_4_fft = fft2(qn_4); qn_5_fft = fft2(qn_5);

    qn_1_x = real(ifft2(1i .* J1 .* qn_1_fft)); qn_2_x = real(ifft2(1i .* J1 .* qn_2_fft));
    qn_3_x = real(ifft2(1i .* J1 .* qn_3_fft)); qn_4_x = real(ifft2(1i .* J1 .* qn_4_fft));
    qn_5_x = real(ifft2(1i .* J1 .* qn_5_fft));

    qn_1_y = real(ifft2(1i .* J2 .* qn_1_fft)); qn_2_y = real(ifft2(1i .* J2 .* qn_2_fft));
    qn_3_y = real(ifft2(1i .* J2 .* qn_3_fft)); qn_4_y = real(ifft2(1i .* J2 .* qn_4_fft));
    qn_5_y = real(ifft2(1i .* J2 .* qn_5_fft));

    % n-1时间层求导
    qnn_1 = zeros(n, n); qnn_2 = zeros(n, n); qnn_3 = zeros(n, n); qnn_4 = zeros(n, n); qnn_5 = zeros(n, n);
    qnn_1(:) = qnn(1:8:end); qnn_2(:) = qnn(2:8:end); qnn_3(:) = qnn(3:8:end); qnn_4(:) = qnn(4:8:end); qnn_5(:) = qnn(5:8:end);
    qnn_1_fft = fft2(qnn_1); qnn_2_fft = fft2(qnn_2); qnn_3_fft = fft2(qnn_3); qnn_4_fft = fft2(qnn_4); qnn_5_fft = fft2(qnn_5);

    qnn_1_x = real(ifft2(1i .* J1 .* qnn_1_fft)); qnn_2_x = real(ifft2(1i .* J1 .* qnn_2_fft));
    qnn_3_x = real(ifft2(1i .* J1 .* qnn_3_fft)); qnn_4_x = real(ifft2(1i .* J1 .* qnn_4_fft));
    qnn_5_x = real(ifft2(1i .* J1 .* qnn_5_fft));

    qnn_1_y = real(ifft2(1i .* J2 .* qnn_1_fft)); qnn_2_y = real(ifft2(1i .* J2 .* qnn_2_fft));
    qnn_3_y = real(ifft2(1i .* J2 .* qnn_3_fft)); qnn_4_y = real(ifft2(1i .* J2 .* qnn_4_fft));
    qnn_5_y = real(ifft2(1i .* J2 .* qnn_5_fft));

    % 外插时间层
    q_bar = 1.5 * qn - 0.5 * qnn;
    q_bar_1_x = 1.5 * qn_1_x - 0.5 * qnn_1_x;
    q_bar_2_x = 1.5 * qn_2_x - 0.5 * qnn_2_x;
    q_bar_3_x = 1.5 * qn_3_x - 0.5 * qnn_3_x;
    q_bar_4_x = 1.5 * qn_4_x - 0.5 * qnn_4_x;
    q_bar_5_x = 1.5 * qn_5_x - 0.5 * qnn_5_x;

    q_bar_1_y = 1.5 * qn_1_y - 0.5 * qnn_1_y;
    q_bar_2_y = 1.5 * qn_2_y - 0.5 * qnn_2_y;
    q_bar_3_y = 1.5 * qn_3_y - 0.5 * qnn_3_y;
    q_bar_4_y = 1.5 * qn_4_y - 0.5 * qnn_4_y;
    q_bar_5_y = 1.5 * qn_5_y - 0.5 * qnn_5_y;

    % 开始算数值积分I_+
    [x, w] = gauss_radau(5);
    nu = zeros(5 * n * n, 1);

    for i = 1:5
        qn_temp = x(i) * q_new(index1) + (1 - x(i)) * qn(index1);
        nu = nu + w(i) * nu_plus(qn_temp, n, Length, c21, c22, c24);
    end

    Mnu = M * nu;

    % 开始算N的作用
    KappaN = computeKappaTNProjection(q_new, q_bar, m4P, n, Length);
    Nmu = computeDivNMuS(q_bar, nu, m4P, n, Length);
    NM4 = computeDivKappaM4(q_new, q_bar, Q4, n, Length);

    % 开始拼向量，注意前面这些目前全是矩阵。
    b_left(index1) = q_new(index1);
    b_left(1:8:end) = b_left(1:8:end) + 0.5 * dt * (q_new(6:8:end) .* q_bar_1_x(:) + q_new(7:8:end) .* q_bar_1_y(:)) ...
        + dt * Mnu(1:5:end) - 0.5 * dt * KappaN(1:5:end);
    b_left(2:8:end) = b_left(2:8:end) + 0.5 * dt * (q_new(6:8:end) .* q_bar_2_x(:) + q_new(7:8:end) .* q_bar_2_y(:)) ...
        + dt * Mnu(2:5:end) - 0.5 * dt * KappaN(2:5:end);
    b_left(3:8:end) = b_left(3:8:end) + 0.5 * dt * (q_new(6:8:end) .* q_bar_3_x(:) + q_new(7:8:end) .* q_bar_3_y(:)) ...
        + dt * Mnu(3:5:end) - 0.5 * dt * KappaN(3:5:end);
    b_left(4:8:end) = b_left(4:8:end) + 0.5 * dt * (q_new(6:8:end) .* q_bar_4_x(:) + q_new(7:8:end) .* q_bar_4_y(:)) ...
        + dt * Mnu(4:5:end) - 0.5 * dt * KappaN(4:5:end);
    b_left(5:8:end) = b_left(5:8:end) + 0.5 * dt * (q_new(6:8:end) .* q_bar_5_x(:) + q_new(7:8:end) .* q_bar_5_y(:)) ...
        + dt * Mnu(5:5:end) - 0.5 * dt * KappaN(5:5:end);

    b_left(6:8:end) = rhos * q_new(6:8:end) + 0.5 * dt * rhos * (q_bar(6:8:end) .* v1_new_x + q_bar(7:8:end) .* v1_new_y) ...
        - dt * Nmu(1:3:end) - eta * dt * (2 * v1_new_xx + v1_new_yy + v2_new_xy) - 0.5 * dt * NM4(1:3:end) ...
        - dt * (q_bar_1_x(:) .* nu(1:5:end) +q_bar_2_x(:) .* nu(2:5:end) +q_bar_3_x(:) .* nu(3:5:end) +q_bar_4_x(:) .* nu(4:5:end) +q_bar_5_x(:) .* nu(5:5:end));

    b_left(7:8:end) = rhos * q_new(7:8:end) + 0.5 * dt * rhos * (q_bar(6:8:end) .* v2_new_x + q_bar(7:8:end) .* v2_new_y) ...
        - dt * Nmu(2:3:end) - eta * dt * (v1_new_xy + 2 * v2_new_yy + v2_new_xx) - 0.5 * dt * NM4(2:3:end) ...
        - dt * (q_bar_1_y(:) .* nu(1:5:end) +q_bar_2_y(:) .* nu(2:5:end) +q_bar_3_y(:) .* nu(3:5:end) +q_bar_4_y(:) .* nu(4:5:end) +q_bar_5_y(:) .* nu(5:5:end));

    b_left(8:8:end) = rhos * q_new(8:8:end) + 0.5 * dt * rhos * (q_bar(6:8:end) .* v3_new_x + q_bar(7:8:end) .* v3_new_y) ...
        - dt * Nmu(3:3:end) - eta * dt * (v3_new_xx + v3_new_yy) - 0.5 * dt * NM4(3:3:end);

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
