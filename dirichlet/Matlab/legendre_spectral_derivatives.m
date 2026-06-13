function [Fx, Fy, Fxx, Fxy, Fyy] = legendre_spectral_derivatives(F, n, Length)
%LEGENDRE_SPECTRAL_DERIVATIVES Tensor-product Legendre collocation derivatives.
%
% F is n-by-n or n-by-n-by-m. Rows are y nodes and columns are x nodes.

    if nargin < 2 || isempty(n)
        n = size(F, 1);
    end

    if nargin < 3 || isempty(Length)
        Length = 2;
    end

    if size(F, 1) ~= n || size(F, 2) ~= n
        error('F must be n-by-n or n-by-n-by-m.');
    end

    [~, ~, D, D2] = legendre_lobatto_grid(n, Length);
    trailing_shape = size(F);

    if numel(trailing_shape) < 3
        component_count = 1;
    else
        component_count = prod(trailing_shape(3:end));
    end

    F_work = reshape(F, n, n, component_count);
    Fx_work = zeros(size(F_work));
    Fy_work = zeros(size(F_work));

    if nargout > 2
        Fxx_work = zeros(size(F_work));
        Fxy_work = zeros(size(F_work));
        Fyy_work = zeros(size(F_work));
    end

    for comp = 1:component_count
        A = F_work(:, :, comp);
        Ax = A * D.';
        Ay = D * A;
        Fx_work(:, :, comp) = Ax;
        Fy_work(:, :, comp) = Ay;

        if nargout > 2
            Fxx_work(:, :, comp) = A * D2.';
            Fxy_work(:, :, comp) = D * Ax;
            Fyy_work(:, :, comp) = D2 * A;
        end
    end

    Fx = reshape(Fx_work, trailing_shape);
    Fy = reshape(Fy_work, trailing_shape);

    if nargout > 2
        Fxx = reshape(Fxx_work, trailing_shape);
        Fxy = reshape(Fxy_work, trailing_shape);
        Fyy = reshape(Fyy_work, trailing_shape);
    end
end
