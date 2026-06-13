function phi = legendre_poisson_dirichlet(rhs, n, Length)
%LEGENDRE_POISSON_DIRICHLET Solve Delta phi = rhs with phi = 0 on boundary.

    if nargin < 3 || isempty(Length)
        Length = 2;
    end

    if ~isequal(size(rhs), [n, n])
        rhs = reshape(rhs, n, n);
    end

    phi = zeros(n, n);

    if n <= 2
        return
    end

    persistent cache_n cache_Length cache_L

    if isempty(cache_n) || cache_n ~= n || ~isequal(cache_Length, Length)
        [~, ~, ~, D2] = legendre_lobatto_grid(n, Length);
        interior = 2:n-1;
        D2ii = D2(interior, interior);
        I = eye(n - 2);
        cache_L = kron(I, D2ii) + kron(D2ii, I);
        cache_n = n;
        cache_Length = Length;
    end

    interior_rhs = rhs(2:n-1, 2:n-1);
    phi_int = cache_L \ interior_rhs(:);
    phi(2:n-1, 2:n-1) = reshape(phi_int, n - 2, n - 2);
end
