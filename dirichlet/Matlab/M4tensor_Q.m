%**************************************************************************
function [M, M_inv, m4P, Q4, a_now] = M4tensor_Q(eigenvalues, eigenvector, a_i, iter_time)
    % Compute the inverse of coordinate matrix M of the M_Q
    % Input: qn is a cell i.e. qn{i} = q_i. It has the meshgrid values.
    %**************************************************************************

    % q_1 = qn{1}; q_2 = qn{2}; q_3 = qn{3}; q_4 = qn{4}; q_5 = qn{5};

    n1 = eigenvector(:, 1);
    n2 = eigenvector(:, 2);
    n3 = eigenvector(:, 3);

    lambda_1 = eigenvalues(1, 1);
    lambda_2 = eigenvalues(2, 2);
    lambda_3 = eigenvalues(3, 3);

    if lambda_1 > -1/3 && lambda_1 < 2/3 && lambda_2 > -1/3 && lambda_2 < 2/3 && lambda_3 > -1/3 && lambda_3 < 2/3
    else
        fprintf("特征值不在区域内 \n");
        M = eye(5); M_inv = eye(5);
        m4P = zeros(5); Q4 = zeros(5); a_now = a_i;
        return;
    end

    s = 3/2 * lambda_1;
    b = 1/2 * (lambda_2 - lambda_3);
    % Compute (a_1, a_2, a_3) by using BFGS.
    %--------------------------------------------------------------------------
    % Q_4 = a_1(n^4_1)_0 + a_2(n^4_2)_0 + a_3(n^2_1n^2_2)_0.
    % Compute initial values of (a_1, a_2, a_3).
    % lambda_1, lambda_2, -(lambda_1 + lambda_2) are eigenvalues of the initial
    % second-order tensor Q^(0).

    %==========================================================================
    % Set the initial value of a1,a2,a3

    if iter_time ~= 1
        [~, ~, FL_a_i] = quasi_entropy4(a_i, s, b);

        if FL_a_i == 1
            a0 = a_i;
        else
            theta_1 = 1/3 + lambda_1;
            theta_2 = 1/3 + lambda_2;
            theta_3 = 1/3 + lambda_3;
            Theta = [theta_1, theta_2, theta_3];
            MinTheta = min(Theta);

            a1_initial = theta_1 + theta_3 - MinTheta;
            a2_initial = theta_2 + theta_3 - MinTheta;
            a3_initial = 2 * theta_3 - MinTheta;

            pre_a0 = [a1_initial, a2_initial, a3_initial]'; % Initial value of (a_1, a_2, a_3)

            a0 = pre_a0;
        end

    else
        theta_1 = 1/3 + lambda_1;
        theta_2 = 1/3 + lambda_2;
        theta_3 = 1/3 + lambda_3;
        Theta = [theta_1, theta_2, theta_3];
        MinTheta = min(Theta);

        a1_initial = theta_1 + theta_3 - MinTheta;
        a2_initial = theta_2 + theta_3 - MinTheta;
        a3_initial = 2 * theta_3 - MinTheta;

        pre_a0 = [a1_initial, a2_initial, a3_initial]'; % Initial value of (a_1, a_2, a_3)

        a0 = pre_a0;

    end

    %--------------------------------------------------------------------------
    % 用BFGS迭代求解(a1,a2,a3)
    %--------------------------------------------------------------------------
    n = length(a0);
    Hessian = eye(n);
    max_iter = 100;
    tol = 1.0e-6;

    [a, iter] = bfgs(Hessian, a0, max_iter, tol, s, b);
    % if iter ~= 0
    %     fprintf('\n');
    %     fprintf(' BFGS Method:  \n');
    %     fprintf(' ============  \n');
    %     fprintf(' Iterative number:  \n        %d \n', iter);
    %     fprintf(' Solution:  \n');
    %     fprintf('     %10.6f\n', a);
    %     fprintf(' ============  \n');
    % end

    %--------------------------------------------------------------------------
    % 开始定义在bar_s下，Q4tensor的坐标d_ij.
    %--------------------------------------------------------------------------

    % Denote the polynomials in terms of a1,a2,a3
    % P = zeros(5, 5);
    % P(1, 1) = [18/35, 27/140, -9/35] * a;
    % P(1, 2) = [0, -3/28, 3/28] * a;
    % P(2, 1) = [0, -3/28, 3/28] * a;
    % P(2, 2) = [1/35, 19/140, -1/70] * a;
    % P(3, 3) = [-16/35, -16/35, 18/35] * a;
    % P(4, 4) = [-16/35, 4/35, -2/35] * a;
    % P(5, 5) = [4/35, -16/35, -2/35] * a;

    %--------------------------------------------------------------------------
    % Define the matrix V which will be used to represent the coordinate of Q_4
    %--------------------------------------------------------------------------
    V = zeros(5, 5);
    V(1, 1) = n1(1) ^ 2 -1/3;
    V(1, 2) = n1(2) ^ 2 - n1(3) ^ 2;
    V(1, 3) = n1(1) * n1(2);
    V(1, 4) = n1(1) * n1(3);
    V(1, 5) = n1(2) * n1(3);

    V(2, 1) = n2(1) ^ 2 - n3(1) ^ 2;
    V(2, 2) = n2(2) ^ 2 - n2(3) ^ 2 - n3(2) ^ 2 + n3(3) ^ 2;
    V(2, 3) = n2(1) * n2(2) - n3(1) * n3(2);
    V(2, 4) = n2(1) * n2(3) - n3(1) * n3(3);
    V(2, 5) = n2(2) * n2(3) - n3(2) * n3(3);

    V(3, 1) = n1(1) * n2(1);
    V(3, 2) = n1(2) * n2(2) - n1(3) * n2(3);
    V(3, 3) = 1/2 * (n1(1) * n2(2) + n1(2) * n2(1));
    V(3, 4) = 1/2 * (n1(1) * n2(3) + n1(3) * n2(1));
    V(3, 5) = 1/2 * (n1(2) * n2(3) + n1(3) * n2(2));

    V(4, 1) = n1(1) * n3(1);
    V(4, 2) = n1(2) * n3(2) - n1(3) * n3(3);
    V(4, 3) = 1/2 * (n1(1) * n3(2) + n1(2) * n3(1));
    V(4, 4) = 1/2 * (n1(1) * n3(3) + n1(3) * n3(1));
    V(4, 5) = 1/2 * (n1(2) * n3(3) + n1(3) * n3(2));

    V(5, 1) = n2(1) * n3(1);
    V(5, 2) = n2(2) * n3(2) - n2(3) * n3(3);
    V(5, 3) = 1/2 * (n2(1) * n3(2) + n2(2) * n3(1));
    V(5, 4) = 1/2 * (n2(1) * n3(3) + n2(3) * n3(1));
    V(5, 5) = 1/2 * (n2(2) * n3(3) + n2(3) * n3(2));

    V(:, 1) = V(:, 1) * 3/2;
    V(:, 2) = V(:, 2) * 1/2;
    V(:, 3) = V(:, 3) * 2;
    V(:, 4) = V(:, 4) * 2;
    V(:, 5) = V(:, 5) * 2;

    [X1, X2, X3, X4, X5, X6] = BE_closure_basis_matrices();

    Q4 = V' * (a(1) * X4 + a(2) * X5 + a(3) * X6) * V;

    %--------------------------------------------------------------------------
    % Represent the coordinate matrix M of M_Q.
    % Represent the coordinate matrix M_inv.
    %--------------------------------------------------------------------------
    m4P = 1/15 * X1 + 2 * Q4;
    M = V' * (-2/15 * X1 -4/7 * (s * X2 + b * X3)) * V - 4 * Q4;

    M_inv = inv(M);

    a_now = a;

end
