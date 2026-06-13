function b_fun = b_right_vec_2nd(qn, qnn, p, n, Length, M, c02, c24, dt, m4P, rhos, Q4, eta)
    % This function returns the right vector of linear system A*x=b.
    %
    % qn   : 第 n 个时间层，长度 8*n*n
    % qnn  : 第 n-1 个时间层，长度 8*n*n
    % p    : 压力场，n*n
    % n    : 每个方向网格点数
    % M    : 高阶张量 mM 对应的矩阵
    % m4P  : 高阶张量 N 对应的矩阵
    % Q4   : 高阶张量 Q4 对应的矩阵
    % eta  : 粘性系数

    N = n * n;
    v_l = 8 * N;

    % ===========================================================================================
    % 基本检查
    % ===========================================================================================
    if numel(qn) ~= v_l || numel(qnn) ~= v_l
        error('qn and qnn must have length 8*n*n.');
    end

    % ===========================================================================================
    % 谱网格
    % ===========================================================================================
    [J1, J2] = spectral_grid(n, Length);

    % ===========================================================================================
    % 把 qn, qnn 从 8*N 向量转成 n*n*8 数组
    %
    % Qn(:,:,1:5) = Q 分量
    % Qn(:,:,6)   = v1
    % Qn(:,:,7)   = v2
    % Qn(:,:,8)   = v3
    % ===========================================================================================
    Qn = permute(reshape(qn, 8, n, n), [2, 3, 1]);
    Qnn = permute(reshape(qnn, 8, n, n), [2, 3, 1]);

    % ===========================================================================================
    % 压力导数
    % ===========================================================================================
    if isvector(p)
        if numel(p) ~= N
            error('Pressure vector p must have length n*n.');
        end

        p_mat = reshape(p, n, n);
    else
        if ~isequal(size(p), [n, n])
            error('Pressure p must be either n*n vector or n-by-n matrix.');
        end

        p_mat = p;
    end

    p_fft = fft2(p_mat);

    p_x = real(ifft2(1i * J1 .* p_fft));
    p_y = real(ifft2(1i * J2 .* p_fft));

    p_x = p_x(:);
    p_y = p_y(:);

    % ===========================================================================================
    % 第 n 层变量的导数
    % ===========================================================================================
    qn_fft = fft2(Qn);
    qnn_fft = fft2(Qnn);

    qn_x = real(ifft2(1i * J1 .* qn_fft));
    qn_y = real(ifft2(1i * J2 .* qn_fft));

    qn_xx = real(ifft2(-J1 .* J1 .* qn_fft));
    qn_yy = real(ifft2(-J2 .* J2 .* qn_fft));
    qn_xy = real(ifft2(-J1 .* J2 .* qn_fft));

    qnn_x = real(ifft2(1i * J1 .* qnn_fft));
    qnn_y = real(ifft2(1i * J2 .* qnn_fft));

    qnn_xx = real(ifft2(-J1 .* J1 .* qnn_fft));
    qnn_yy = real(ifft2(-J2 .* J2 .* qnn_fft));
    qnn_xy = real(ifft2(-J1 .* J2 .* qnn_fft));

    % ===========================================================================================
    % 外插速度
    %
    % vbar = 1.5*v^n - 0.5*v^{n-1}
    % ===========================================================================================
    Q_bar = 1.5 * Qn - 0.5 * Qnn;

    vbar1 = Q_bar(:, :, 6);
    vbar2 = Q_bar(:, :, 7);

    % ===========================================================================================
    % 外插 q 向量，用于 nu_min, KappaN, DivNMuS, DivKappaM4
    % ===========================================================================================
    q_bar = 1.5 * qn - 0.5 * qnn;

    nu_min = nu_minus(q_bar, n, Length, c02, c24);
    KappaN = computeKappaTNProjection(qn, q_bar, m4P, n, Length);
    DivNMuS = computeDivNMuS(q_bar, nu_min, m4P, n, Length);
    DivKappaM4 = computeDivKappaM4(qn, q_bar, Q4, n, Length);

    % ===========================================================================================
    % num 已经包含 dt
    %
    % num = dt * M * nu_min
    % ===========================================================================================
    num = dt * (M * nu_min);

    % reshape 成逐点形式，方便后面相乘
    num_mat = reshape(num, 5, N).';
    KappaN_mat = reshape(KappaN, 5, N).';
    DivNMuS_mat = reshape(DivNMuS, 3, N).';
    DivKappaM4_mat = reshape(DivKappaM4, 3, N).';

    % ===========================================================================================
    % 初始化右端项矩阵
    %
    % rhs_mat(:,1:5) = Q 方程右端
    % rhs_mat(:,6:8) = v 方程右端
    %
    % 最后再转回 b_fun 的交错排列：
    % [q1, q2, q3, q4, q5, v1, v2, v3, q1, q2, ...]^T
    % ===========================================================================================
    rhs_mat = zeros(N, 8);

    % ===========================================================================================
    % Q 方程对流项
    %
    % 当前写法：
    %   - 0.5*dt * (vbar1 * q_x^n + vbar2 * q_y^n)
    %
    % 如果你的 Q 方程公式要求用 q_bar 的导数，需要额外计算 q_bar_x, q_bar_y。
    % 但你给的 v 方程公式明确是 grad(v^n)，所以这里暂时统一用 qn_x, qn_y。
    % ===========================================================================================
    % 外插 Q 的导数
    q_bar_x = 1.5 * qn_x - 0.5 * qnn_x;
    q_bar_y = 1.5 * qn_y - 0.5 * qnn_y;

    % v^n
    vn1 = Qn(:, :, 6);
    vn2 = Qn(:, :, 7);

    conv_Q = bsxfun(@times, vn1, q_bar_x(:, :, 1:5)) ...
        + bsxfun(@times, vn2, q_bar_y(:, :, 1:5));

    b_Q = Qn(:, :, 1:5) - 0.5 * dt * conv_Q;

    rhs_mat(:, 1:5) = reshape(b_Q, N, 5) ...
        + num_mat ...
        + 0.5 * dt * KappaN_mat;

    % ===========================================================================================
    % v 方程对流项
    %
    % 对应你图里的公式：
    %
    %   - rho_s*dt/2 * vbar^{n+1/2} · grad(v^n)
    %
    % 展开为二维：
    %
    %   - rho_s*dt/2 * (vbar1 * partial_x v_i^n + vbar2 * partial_y v_i^n)
    %
    % i = 1,2,3
    % ===========================================================================================
    conv_v = bsxfun(@times, vbar1, qn_x(:, :, 6:8)) ...
        + bsxfun(@times, vbar2, qn_y(:, :, 6:8));

    b_v = rhos * Qn(:, :, 6:8) ...
        - 0.5 * rhos * dt * conv_v;

    rhs_mat(:, 6:8) = reshape(b_v, N, 3);

    % ===========================================================================================
    % 拉直导数
    % ===========================================================================================
    qn_x_flat = reshape(qn_x, N, 8);
    qn_y_flat = reshape(qn_y, N, 8);
    qn_xx_flat = reshape(qn_xx, N, 8);
    qn_yy_flat = reshape(qn_yy, N, 8);
    qn_xy_flat = reshape(qn_xy, N, 8);

    qnn_x_flat = reshape(qnn_x, N, 8);
    qnn_y_flat = reshape(qnn_y, N, 8);
    qnn_xx_flat = reshape(qnn_xx, N, 8);
    qnn_yy_flat = reshape(qnn_yy, N, 8);
    qnn_xy_flat = reshape(qnn_xy, N, 8);

    % ===========================================================================================
    % grad(Q) : num
    %
    % 注意：
    % 原来你代码里第 2 个分量写了两遍：
    %   qn_x(:,:,2).*num(2:5:end) + qn_x(:,:,2).*num(2:5:end)
    %
    % 这里改成了 1,2,3,4,5 五个分量。
    % ===========================================================================================
    nu_min_mat = reshape(nu_min, 5, N).';

    q_bar_x_flat = 1.5 * qn_x_flat(:, 1:5) - 0.5 * qnn_x_flat(:, 1:5);
    q_bar_y_flat = 1.5 * qn_y_flat(:, 1:5) - 0.5 * qnn_y_flat(:, 1:5);

    force_x = dt * sum(q_bar_x_flat .* nu_min_mat, 2);
    force_y = dt * sum(q_bar_y_flat .* nu_min_mat, 2);

    % ===========================================================================================
    % 粘性项
    % ===========================================================================================
    visc_x = 2 * qn_xx_flat(:, 6) ...
        + qn_yy_flat(:, 6) ...
        + qn_xy_flat(:, 7);

    visc_y = qn_xx_flat(:, 7) ...
        + 2 * qn_yy_flat(:, 7) ...
        + qn_xy_flat(:, 6);

    visc_z = qn_xx_flat(:, 8) ...
        + qn_yy_flat(:, 8);

    % ===========================================================================================
    % 动量方程剩余项
    % ===========================================================================================
    rhs_mat(:, 6) = rhs_mat(:, 6) ...
        - dt * p_x ...
        - dt * DivNMuS_mat(:, 1) ...
        + dt * eta * visc_x ...
        + 0.5 * dt * DivKappaM4_mat(:, 1) ...
        - force_x;

    rhs_mat(:, 7) = rhs_mat(:, 7) ...
        - dt * p_y ...
        - dt * DivNMuS_mat(:, 2) ...
        + dt * eta * visc_y ...
        + 0.5 * dt * DivKappaM4_mat(:, 2) ...
        - force_y;

    rhs_mat(:, 8) = rhs_mat(:, 8) ...
        - dt * DivNMuS_mat(:, 3) ...
        + dt * eta * visc_z ...
        + 0.5 * dt * DivKappaM4_mat(:, 3);

    % ===========================================================================================
    % 转回交错排列的 b_fun
    % ===========================================================================================
    b_fun = reshape(rhs_mat.', [], 1);

end

function [J1, J2] = spectral_grid(n, Length)
    persistent cache_n cache_Length cache_J1 cache_J2

    if mod(n, 2) ~= 0
        error('spectral_grid assumes n is even.');
    end

    if isempty(cache_n) || cache_n ~= n || cache_Length ~= Length
        K = [0:(n / 2), (-n / 2 + 1):-1]' * (2 * pi / Length);

        [cache_J1, cache_J2] = meshgrid(K, K);

        cache_n = n;
        cache_Length = Length;
    end

    J1 = cache_J1;
    J2 = cache_J2;
end
