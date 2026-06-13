%==========================================================================
function Xi_2 = Quasi_entropy2(q)
    %==========================================================================
    % bar_s = cell(5, 1);
    q1 = q(1:8:end); q2 = q(2:8:end);
    q3 = q(3:8:end); q4 = q(4:8:end);
    q5 = q(5:8:end);
    % bar_s{1} = [2/3, 0, 0; 0, -1/3, 0; 0, 0, -1/3];
    % bar_s{2} = [0, 0, 0; 0, 1, 0; 0, 0, -1];
    % bar_s{3} = [0, 1/2, 0; 1/2, 0, 0; 0, 0, 0];
    % bar_s{4} = [0, 0, 1/2; 0, 0, 0; 1/2, 0, 0];
    % bar_s{5} = [0, 0, 0; 0, 0, 1/2; 0, 1/2, 0];

    Q1_11 = 2/3 * q1 +1/3; Q1_22 = -1/3 * q1 + q2 +1/3; Q1_33 = -1/3 * q1 - q2 +1/3;
    Q2_11 = 1/3 -1/3 * q1; Q2_22 = 1/3 +1/6 * q1 -1/2 * q2; Q2_33 = 1/3 +1/6 * q1 +1/2 * q2;

    det_Q_1 = Q1_11 .* Q1_22 .* Q1_33 +1/4 * q3 .* q4 .* q5 -1/4 * q4 .^ 2 .* Q1_22 -1/4 * q3 .^ 2 .* Q1_33 -1/4 * q5 .^ 2 .* Q1_11;
    det_Q_2 = Q2_11 .* Q2_22 .* Q2_33 -1/32 * q3 .* q4 .* q5 -1/16 * q4 .^ 2 .* Q2_22 -1/16 * q3 .^ 2 .* Q2_33 -1/16 * q5 .^ 2 .* Q2_11;

    Xi_2 =- log(det_Q_1) - 2 * log(det_Q_2);

    % for k = 1:1:(n ^ 2)
    %     j = floor((k - 1) / n) + 1;
    %     i = k - j * n + n;

    %     Q = q(5 * k - 4) * bar_s{1} +q(5 * k - 3) * bar_s{2} +q(5 * k - 2) * bar_s{3} +q(5 * k - 1) * bar_s{4} +q(5 * k) * bar_s{5};
    %     bar_Q = Q +1/3 * eye(3);
    %     hat_Q = 1/3 * eye(3) -1/2 * Q;
    %     % bar_Q_11 = 1/3 * (2 * q1_m(i, j) + 1);
    %     % bar_Q_22 = -1/3 * (1 + q1_m(i, j)) + q2_m(i, j);
    %     % bar_Q_33 = -1/3 * (1 + q1_m(i, j)) - q2_m(i, j);

    %     % hat_Q_11 = 1/3 * (1 - q1_m(i, j));
    %     % hat_Q_22 = 1/6 * (2 + q1_m(i, j) - 3 * q2_m(i, j));
    %     % hat_Q_33 = 1/6 * (2 + q1_m(i, j) + 3 * q2_m(i, j));

    %     % bar_Q = [bar_Q_11, 1/2 * q3_m(i, j), 1/2 * q4_m(i, j); 1/2 * q3_m(i, j), ...
    %     %              bar_Q_22, 1/2 * q5_m(i, j); 1/2 * q4_m(i, j), 1/2 * q5_m(i, j), bar_Q_33];
    %     % hat_Q = [hat_Q_11, -1/4 * q3_m(i, j), -1/4 * q4_m(i, j); -1/4 * q3_m(i, j), ...
    %     %              hat_Q_22, -1/4 * q5_m(i, j); -1/4 * q4_m(i, j), -1/4 * q5_m(i, j), hat_Q_33];

    %     [bar_L, Flag_bar_L] = chol(bar_Q); % Cholesky decomposition
    %     [hat_L, Flag_hat_L] = chol(hat_Q);

    %     if Flag_hat_L ~= 0 || Flag_bar_L ~= 0
    %         Xi_2(i, j) = 0;
    %         return;
    %     else
    %         Label_PD = 1;
    %     end

    %     if Label_PD == 1 % If a matrix cannot perform the Cholesky decomp, then it is not positive definite
    %         % disp('hat_Q is positive definite.');
    %         % Computing the quasi-entropy of second two Xi_2 by Cholesky decomposition
    %         Xi_2(i, j) =- log(det(bar_L)) - log(det(bar_L')) - 2 * log(det(hat_L)) - 2 * log(det(hat_L'));

    %     end

    %     % Computing the quasi-entropy of second two Xi_2 by Cholesky decomposition

    % end

end
