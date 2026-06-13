function [x, w] = gauss_radau(N)
%GAUSS_RADAU_RIGHT_01  Gauss-Radau quadrature on [0,1] including x = 1
%
%   [x, w] = gauss_radau_right_01(N)
%
%   computes N-point Gauss-Radau nodes and weights on [0,1],
%   with the right endpoint x = 1 included.
%
%   Integral approximation:
%       int_0^1 f(x) dx ≈ sum_i w(i) * f(x(i))
%
%   Degree of exactness: 2N - 2

    if N < 1
        error('N must be at least 1.');
    end

    if N == 1
        x = 1;
        w = 1;
        return;
    end

    % ------------------------------------------------------------
    % First compute nodes on [-1,1] including t = 1.
    %
    % Interior nodes are roots of
    %       P_N(t) - P_{N-1}(t)
    % excluding t = 1.
    % ------------------------------------------------------------

    % Use Jacobi matrix for Gauss-Radau with endpoint t = 1.
    % Interior nodes are roots of Jacobi polynomial P_{N-1}^{(0,1)}.
    alpha = zeros(N-1, 1);
    beta = zeros(N-2, 1);

    for k = 0:N-2
        alpha(k+1) = -1 / ((2*k + 1) * (2*k + 3));
    end

    for k = 1:N-2
        beta(k) = sqrt(k * (k + 1) / ((2*k + 1)^2));
    end

    J = diag(alpha) + diag(beta, 1) + diag(beta, -1);

    t_interior = sort(eig(J));
    t = [t_interior; 1];

    % ------------------------------------------------------------
    % Compute weights on [-1,1]
    % ------------------------------------------------------------
    w_t = zeros(N, 1);

    for i = 1:N-1
        ti = t(i);
        PNminus1 = legendreP_eval(N-1, ti);
        w_t(i) = (1 + ti) / (N^2 * PNminus1^2);
    end

    w_t(N) = 2 / N^2;

    % ------------------------------------------------------------
    % Transform from [-1,1] to [0,1]
    %       x = (t + 1) / 2
    %       dx = dt / 2
    % ------------------------------------------------------------
    x = (t + 1) / 2;
    w = w_t / 2;

end


function Pn = legendreP_eval(n, x)
% Evaluate Legendre polynomial P_n(x)

    if n == 0
        Pn = 1;
        return;
    elseif n == 1
        Pn = x;
        return;
    end

    Pnm2 = 1;
    Pnm1 = x;

    for k = 2:n
        Pn = ((2*k - 1) * x * Pnm1 - (k - 1) * Pnm2) / k;
        Pnm2 = Pnm1;
        Pnm1 = Pn;
    end
end