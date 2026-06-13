function b_fun = b_right_vec(q_old, p, n, Length, M, c02, c24, dt, m4P, rhos)
    % This function return the right vector of linear system A*x=b.

    v_l = 8 * n * n;
    b_fun = zeros(v_l, 1);

    % ===========================================================================================
    % 求q的各类求导
    % *******************************BEGIN*******************************************************
    [J1, J2] = spectral_grid(n, Length);

    Q = zeros(n, n, 5);
    v1 = zeros(n, n); v2 = zeros(n, n); v3 = zeros(n, n);
    p1 = zeros(n, n);

    for comp = 1:5
        q_temp = zeros(n, n);
        q_temp(:) = q_old(comp:8:v_l);
        Q(:, :, comp) = q_temp;
    end

    v1(:) = q_old(6:8:v_l); v2(:) = q_old(7:8:v_l); v3(:) = q_old(8:8:v_l);
    p1(:) = p(:);

    q_fft = fft2(Q);
    p1_fft = fft2(p1);

    q_x = reshape(real(ifft2(1i * J1 .* q_fft)), [], 5);
    q_y = reshape(real(ifft2(1i * J2 .* q_fft)), [], 5);
    p1_x_temp = real(ifft2(1i * J1 .* p1_fft));
    p1_x = p1_x_temp(:);

    p1_y_temp = real(ifft2(1i * J2 .* p1_fft));
    p1_y = p1_y_temp(:);
    q_flat = reshape(Q, [], 5);

    % ***********************END*******************************************************************
    % =============================================================================================
    % Lambda = [2/3, 2, 1/2, 1/2, 1/2];
    nu_min = nu_minus(q_old, n, Length, c02, c24);
    num = dt * M * nu_min;
    b_fun(1:8:end) = q_flat(:, 1) + num(1:5:end);
    b_fun(2:8:end) = q_flat(:, 2) + num(2:5:end);
    b_fun(3:8:end) = q_flat(:, 3) + num(3:5:end);
    b_fun(4:8:end) = q_flat(:, 4) + num(4:5:end);
    b_fun(5:8:end) = q_flat(:, 5) + num(5:5:end);

    DivNMuS = computeDivNMuS(q_old, nu_min, m4P, n, Length);

    b_fun(6:8:end) = rhos * v1(:) - dt * p1_x(:) - dt * DivNMuS(1:3:end) ...
        - dt * sum(q_x .* reshape(nu_min, 5, []).', 2);
    b_fun(7:8:end) = rhos * v2(:) - dt * p1_y(:) - dt * DivNMuS(2:3:end) ...
        - dt * sum(q_y .* reshape(nu_min, 5, []).', 2);
    b_fun(8:8:end) = rhos * v3(:) - dt * DivNMuS(3:3:end);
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
