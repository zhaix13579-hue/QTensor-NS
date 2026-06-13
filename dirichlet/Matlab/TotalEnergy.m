%**************************************************************************
function energy = TotalEnergy(qn, qn_x, qn_y, n, Length, c02, c21, c22, c24, rhos)
    % compute the discrete total energy
    % *************************************************************************
    if nargin < 10
        rhos = 1;
    end

    q1 = qn(1:8:end); q1_x = qn_x(1:8:end); q1_y = qn_y(1:8:end);
    q2 = qn(2:8:end); q2_x = qn_x(2:8:end); q2_y = qn_y(2:8:end);
    q3 = qn(3:8:end); q3_x = qn_x(3:8:end); q3_y = qn_y(3:8:end);
    q4 = qn(4:8:end); q4_x = qn_x(4:8:end); q4_y = qn_y(4:8:end);
    q5 = qn(5:8:end); q5_x = qn_x(5:8:end); q5_y = qn_y(5:8:end);
    v1 = qn(6:8:end); v2 = qn(7:8:end); v3 = qn(8:8:end); 

    Gradient_xx = 2/3 * q1_x .^ 2 + 2 * q2_x .^ 2 +1/2 * q3_x .^ 2 +1/2 * q4_x .^ 2 +1/2 * q5_x .^ 2;
    Gradient_yy = 2/3 * q1_y .^ 2 + 2 * q2_y .^ 2 +1/2 * q3_y .^ 2 +1/2 * q4_y .^ 2 +1/2 * q5_y .^ 2;
    Gradient_xy = 2/3 * q1_x .* q1_y + 2 * q2_x .* q2_y +1/2 * q3_x .* q3_y +1/2 * q4_x .* q4_y +1/2 * q5_x .* q5_y;
    norm_Q = 2/3 * q1 .^ 2 + 2 * q2 .^ 2 +1/2 * q3 .^ 2 +1/2 * q4 .^ 2 +1/2 * q5 .^ 2;
    Xi_2 = Quasi_entropy2(qn);
    en_matrix = 1/2 * rhos * (v1.*v1 + v2.*v2 + v3.*v3) + Xi_2 -1/2 * c02 * norm_Q +1/2 * c21 * (Gradient_xx + Gradient_yy) ...
        +1/2 * c22 * (4/9 * q1_x .* q1_x +1/4 * q3_x .* q3_x +1/4 * q4_x .* q4_x +2/3 * q1_x .* q3_y -1/3 * q3_x .* q1_y ...
        +q3_x .* q2_y +1/2 * q4_x .* q5_y +1/4 * q3_y .* q3_y +1/9 * q1_y .* q1_y -2/3 * q1_y .* q2_y + q2_y .* q2_y +1/4 * q5_y .* q5_y) ...
        +1/2 * c24 * (2/3 * q1 .* Gradient_xx -1/3 * q1 .* Gradient_yy + q2 .* Gradient_yy + q3 .* Gradient_xy);

    % en_matrix = +1/2 * c24 * (2/3 * q1 .* Gradient_xx -1/3 * q1 .* Gradient_yy + q2 .* Gradient_yy + q3 .* Gradient_xy);

    [~, w] = legendre_lobatto_grid(n, Length);
    energy_density = reshape(en_matrix, n, n);
    energy = w.' * energy_density * w;
end
