function q = enforce_homogeneous_dirichlet_state(q, n)
%ENFORCE_HOMOGENEOUS_DIRICHLET_STATE Set all state components to zero on boundary.

    [~, mask] = dirichlet_boundary_mask(n, 8);
    q(mask) = 0;
end
