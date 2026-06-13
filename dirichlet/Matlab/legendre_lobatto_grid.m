function [x, w, D, D2, xi] = legendre_lobatto_grid(n, Length)
%LEGENDRE_LOBATTO_GRID Legendre-Gauss-Lobatto grid on [-Length/2, Length/2].
%
% n is the number of collocation nodes in one direction, including the two
% endpoints where homogeneous Dirichlet data are imposed.

    if nargin < 2 || isempty(Length)
        Length = 2;
    end

    persistent cache_n cache_Length cache_x cache_w cache_D cache_D2 cache_xi

    if ~isempty(cache_n) && cache_n == n && isequal(cache_Length, Length)
        x = cache_x;
        w = cache_w;
        D = cache_D;
        D2 = cache_D2;
        xi = cache_xi;
        return
    end

    if n < 2
        error('legendre_lobatto_grid requires at least two nodes.');
    end

    N = n - 1;

    if N == 1
        xi = [-1; 1];
        w_ref = [1; 1];
    else
        xi = cos(pi * (0:N)' / N);
        xi_old = 2 * ones(size(xi));
        P = zeros(n, n);

        while max(abs(xi - xi_old)) > 10 * eps
            xi_old = xi;
            P(:, 1) = 1;
            P(:, 2) = xi;

            for k = 2:N
                P(:, k + 1) = ((2 * k - 1) * xi .* P(:, k) - (k - 1) * P(:, k - 1)) / k;
            end

            xi = xi_old - (xi .* P(:, N + 1) - P(:, N)) ./ (N * P(:, N + 1));
        end

        xi = flipud(xi);
        PN = flipud(P(:, N + 1));
        w_ref = 2 ./ (N * (N + 1) * PN .^ 2);
    end

    x = 0.5 * Length * xi;
    w = 0.5 * Length * w_ref;
    D = barycentric_diff_matrix(x);
    D2 = D * D;

    cache_n = n;
    cache_Length = Length;
    cache_x = x;
    cache_w = w;
    cache_D = D;
    cache_D2 = D2;
    cache_xi = xi;
end

function D = barycentric_diff_matrix(x)
    n = numel(x);
    lambda = ones(n, 1);

    for j = 1:n
        lambda(j) = 1 / prod(x(j) - x([1:j-1, j+1:n]));
    end

    D = zeros(n, n);

    for i = 1:n
        for j = 1:n
            if i ~= j
                D(i, j) = lambda(j) / (lambda(i) * (x(i) - x(j)));
            end
        end

        D(i, i) = -sum(D(i, [1:i-1, i+1:n]));
    end
end
