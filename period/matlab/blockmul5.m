function y = blockmul5(A_blk, x)
    %BLOCKMUL5  Apply a 5-by-5-by-N block-diagonal matrix to a Q-only vector.
    %
    % A_blk(:, :, k) is the 5-by-5 block for grid point k.
    % x uses Q-only ordering [q1,q2,q3,q4,q5,q1,...]^T.

    if ndims(A_blk) ~= 3 || size(A_blk, 1) ~= 5 || size(A_blk, 2) ~= 5
        error('A_blk must have size 5-by-5-by-N.');
    end

    N = size(A_blk, 3);

    if numel(x) ~= 5 * N
        error('x must have length 5*N for A_blk of size 5-by-5-by-N.');
    end

    X = reshape(x, 5, N);
    Y = zeros(5, N);

    for col = 1:5
        Y = Y + reshape(A_blk(:, col, :), 5, N) .* X(col, :);
    end

    y = reshape(Y, [], 1);
end
