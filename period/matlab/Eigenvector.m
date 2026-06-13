%**************************************************************************
function [Q2tensor, mesh_eigenvalue, mesh_eigenvector] = Eigenvector(qn, n)
    %**************************************************************************
    % This function can calculate the eigenvalues and eigenvectors in grid
    % point
    % Input: qn is a cell which contains the coordinate vector of Qtensor.
    %        Q = sum(qn*bar_sn).
    %        J1 is the grid point about x.
    %        J2 is the grid point about y.
    %        n is the number of grid point
    % Output: mesh_eigenvalue store the grid eigenvalues.
    %         mesh_eigenvector store the grid eigenvector.
    %**************************************************************************

    %==========================================================================
    % Initialize variables and assign values.
    %==========================================================================

    mesh_eigenvalue = cell(n, n);
    mesh_eigenvector = cell(n, n);
    Q2tensor = cell(n, n);
    bar_s = cell(1, 5);
    bar_s{1} = [2/3, 0, 0; 0, -1/3, 0; 0, 0, -1/3];
    bar_s{2} = [0, 0, 0; 0, 1, 0; 0, 0, -1];
    bar_s{3} = [0, 1/2, 0; 1/2, 0, 0; 0, 0, 0];
    bar_s{4} = [0, 0, 1/2; 0, 0, 0; 1/2, 0, 0];
    bar_s{5} = [0, 0, 0; 0, 0, 1/2; 0, 1/2, 0];

    for i = 1:1:n

        for j = 1:1:n
            % j = floor((k - 1) / n) + 1;
            % i = k - j * n + n;
            k = i + j * n - n;
            Q2tensor{i, j} = qn(8 * k - 7) * bar_s{1} + qn(8 * k - 6) * bar_s{2} ...
                + qn(8 * k - 5) * bar_s{3} + qn(8 * k - 4) * bar_s{4} ...
                + qn(8 * k - 3) * bar_s{5};
            % Calculate the eigenvalues and eigenvectors. The closure formula
            % uses lambda_1 as the principal eigenvalue.
            [eig_vec, eig_val] = eig(Q2tensor{i, j});
            [eig_diag, order] = sort(diag(eig_val), 'descend');
            mesh_eigenvector{i, j} = eig_vec(:, order);
            mesh_eigenvalue{i, j} = diag(eig_diag);
        end

    end

end
