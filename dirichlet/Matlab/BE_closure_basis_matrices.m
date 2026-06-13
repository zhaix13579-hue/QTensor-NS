function [X1, X2, X3, X4, X5, X6] = BE_closure_basis_matrices()
    % Fixed 5-by-5 matrices used by the fourth-order closure formulas.

    persistent PX1 PX2 PX3 PX4 PX5 PX6

    if isempty(PX1)
        PX1 = diag([-9, -3, -12, -12, -12]);
        PX2 = diag([-3/2, 1/2, -1, -1, 2]);
        PX3 = blkdiag([0, 3/2; 3/2, 0], diag([-3, 3, 0]));
        PX4 = diag([18/35, 1/35, -16/35, -16/35, 4/35]);
        PX5 = blkdiag([27/140, -3/28; -3/28, 19/140], -16/35, 4/35, -16/35);
        PX6 = blkdiag([-9/35, 3/28; 3/28, -1/70], 18/35, -2/35, -2/35);
    end

    X1 = PX1;
    X2 = PX2;
    X3 = PX3;
    X4 = PX4;
    X5 = PX5;
    X6 = PX6;
end
