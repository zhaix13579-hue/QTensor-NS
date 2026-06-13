function [point_mask, state_mask] = dirichlet_boundary_mask(n, component_count)
%DIRICHLET_BOUNDARY_MASK Boundary masks for an n-by-n tensor-product grid.

    if nargin < 2 || isempty(component_count)
        component_count = 8;
    end

    point_mask_mat = false(n, n);
    point_mask_mat(1, :) = true;
    point_mask_mat(end, :) = true;
    point_mask_mat(:, 1) = true;
    point_mask_mat(:, end) = true;
    point_mask = point_mask_mat(:);

    state_mask = false(component_count * n * n, 1);

    for comp = 1:component_count
        state_mask(comp:component_count:end) = point_mask;
    end
end
