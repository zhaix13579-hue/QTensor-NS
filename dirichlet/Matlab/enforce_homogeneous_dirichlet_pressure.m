function p = enforce_homogeneous_dirichlet_pressure(p, n)
%ENFORCE_HOMOGENEOUS_DIRICHLET_PRESSURE Set scalar pressure/correction boundary to zero.

    [point_mask, ~] = dirichlet_boundary_mask(n, 1);
    p = p(:);
    p(point_mask) = 0;
end
