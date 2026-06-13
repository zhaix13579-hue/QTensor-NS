function Label_PD = Quasi_entropy2_Flag_fast(q, n)
    %QUASI_ENTROPY2_FLAG_FAST  Vectorized admissibility check.
    %
    % Accepts the original Q-only ordering
    %   [q1,q2,q3,q4,q5,q1,...]^T
    % and the full state ordering
    %   [q1,q2,q3,q4,q5,v1,v2,v3,q1,...]^T.
    %
    % The test is algebraically equivalent to checking that both
    % Q + I/3 and I/3 - Q/2 are positive definite at every grid point.

    N = n * n;

    q = q(:);

    if numel(q) == 8 * N
        q1 = q(1:8:end); q2 = q(2:8:end);
        q3 = q(3:8:end); q4 = q(4:8:end);
        q5 = q(5:8:end);
    elseif numel(q) == 5 * N
        q1 = q(1:5:end); q2 = q(2:5:end);
        q3 = q(3:5:end); q4 = q(4:5:end);
        q5 = q(5:5:end);
    else
        error('q must have length 5*n*n or 8*n*n.');
    end

    a11 = 2/3 * q1 + 1/3;
    a12 = 1/2 * q3;
    a13 = 1/2 * q4;
    a22 = -1/3 * q1 + q2 + 1/3;
    a23 = 1/2 * q5;
    a33 = -1/3 * q1 - q2 + 1/3;

    b11 = 1/3 - 1/3 * q1;
    b12 = -1/4 * q3;
    b13 = -1/4 * q4;
    b22 = 1/3 + 1/6 * q1 - 1/2 * q2;
    b23 = -1/4 * q5;
    b33 = 1/3 + 1/6 * q1 + 1/2 * q2;

    a_minor2 = a11 .* a22 - a12 .* a12;
    b_minor2 = b11 .* b22 - b12 .* b12;

    a_det = a11 .* a22 .* a33 ...
        + 2 * a12 .* a13 .* a23 ...
        - a11 .* a23 .* a23 ...
        - a22 .* a13 .* a13 ...
        - a33 .* a12 .* a12;

    b_det = b11 .* b22 .* b33 ...
        + 2 * b12 .* b13 .* b23 ...
        - b11 .* b23 .* b23 ...
        - b22 .* b13 .* b13 ...
        - b33 .* b12 .* b12;

    ok = all(a11 > 0 & a_minor2 > 0 & a_det > 0 ...
        & b11 > 0 & b_minor2 > 0 & b_det > 0);

    Label_PD = double(ok);
end
