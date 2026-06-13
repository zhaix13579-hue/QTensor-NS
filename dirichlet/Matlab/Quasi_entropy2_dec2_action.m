function xiw = Quasi_entropy2_dec2_action(q, w)
%==========================================================================
% Hessian-vector product for Quasi_entropy2_dec2.
%
% Main optimization:
%   Use the same 5-by-5 block entries as Quasi_entropy2_dec2, but apply them
%   directly to w instead of constructing the 5N-by-5N sparse Hessian.
%
% Inputs q and w use Q-only ordering:
%   [q1, q2, q3, q4, q5, q1, q2, ...]^T.
%==========================================================================

    nq = length(q);

    if mod(nq, 5) ~= 0 || numel(w) ~= nq
        error('q and w must have the same length 5*n*n.');
    end

    q = q(:);
    w = w(:);

    % components
    q1 = q(1:5:end); 
    q2 = q(2:5:end);
    q3 = q(3:5:end); 
    q4 = q(4:5:end);
    q5 = q(5:5:end);

    % ---------------------------------------------------------------------
    % Q+I/3 related terms
    % ---------------------------------------------------------------------
    Q1_11 = 2/3 * q1 + 1/3;
    Q1_22 = -1/3 * q1 + q2 + 1/3;
    Q1_33 = -1/3 * q1 - q2 + 1/3;

    % ---------------------------------------------------------------------
    % I/3-Q/2 related terms
    % ---------------------------------------------------------------------
    Q2_11 = 1/3 - 1/3 * q1;
    Q2_22 = 1/3 + 1/6 * q1 - 1/2 * q2;
    Q2_33 = 1/3 + 1/6 * q1 + 1/2 * q2;

    det_Q_1 = Q1_11 .* Q1_22 .* Q1_33 ...
        + 1/4 * q3 .* q4 .* q5 ...
        - 1/4 * q4.^2 .* Q1_22 ...
        - 1/4 * q3.^2 .* Q1_33 ...
        - 1/4 * q5.^2 .* Q1_11;

    det_Q_2 = Q2_11 .* Q2_22 .* Q2_33 ...
        - 1/32 * q3 .* q4 .* q5 ...
        - 1/16 * q4.^2 .* Q2_22 ...
        - 1/16 * q3.^2 .* Q2_33 ...
        - 1/16 * q5.^2 .* Q2_11;

    det_Q_1_inv = 1 ./ det_Q_1;
    det_Q_2_inv = 1 ./ det_Q_2;

    % ---------------------------------------------------------------------
    % first derivatives
    % ---------------------------------------------------------------------
    xi_dec1_l_1 = (2/3 * Q1_22 .* Q1_33 - 1/3 * Q1_11 .* Q1_33 - 1/3 * Q1_11 .* Q1_22 ...
        + 1/12 * q4.^2 + 1/12 * q3.^2 - 1/6 * q5.^2) ./ det_Q_1;
    xi_dec1_l_2 = (Q1_11 .* Q1_33 - Q1_11 .* Q1_22 - 1/4 * q4.^2 + 1/4 * q3.^2) ./ det_Q_1;
    xi_dec1_l_3 = (1/4 * q4 .* q5 - 1/2 * q3 .* Q1_33) ./ det_Q_1;
    xi_dec1_l_4 = (1/4 * q3 .* q5 - 1/2 * q4 .* Q1_22) ./ det_Q_1;
    xi_dec1_l_5 = (1/4 * q3 .* q4 - 1/2 * q5 .* Q1_11) ./ det_Q_1;

    xi_dec1_r_1 = (-1/3 * Q2_22 .* Q2_33 + 1/6 * Q2_11 .* Q2_22 + 1/6 * Q2_11 .* Q2_33 ...
        + 1/48 * q5.^2 - 1/96 * q4.^2 - 1/96 * q3.^2) ./ det_Q_2;
    xi_dec1_r_2 = (-1/2 * Q2_11 .* Q2_33 + 1/2 * Q2_11 .* Q2_22 + 1/32 * q4.^2 - 1/32 * q3.^2) ./ det_Q_2;
    xi_dec1_r_3 = (-1/32 * q4 .* q5 - 1/8 * q3 .* Q2_33) ./ det_Q_2;
    xi_dec1_r_4 = (-1/32 * q3 .* q5 - 1/8 * q4 .* Q2_22) ./ det_Q_2;
    xi_dec1_r_5 = (-1/32 * q3 .* q4 - 1/8 * q5 .* Q2_11) ./ det_Q_2;

    % ---------------------------------------------------------------------
    % build 5x5 block entries for each grid point
    % final block = -L - 2R
    % ---------------------------------------------------------------------
    b11 = -(-xi_dec1_l_1.^2 + (4/9 * q1 - 2/9) .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_1.^2 - 1/18 * (q1 + 1) .* det_Q_2_inv);

    b12 = -(-xi_dec1_l_1 .* xi_dec1_l_2 - 4/3 * q2 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_1 .* xi_dec1_r_2 + 1/6 * q2 .* det_Q_2_inv);

    b13 = -(-xi_dec1_l_1 .* xi_dec1_l_3 + 1/6 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_1 .* xi_dec1_r_3 - 1/48 * q3 .* det_Q_2_inv);

    b14 = -(-xi_dec1_l_1 .* xi_dec1_l_4 + 1/6 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_1 .* xi_dec1_r_4 - 1/48 * q4 .* det_Q_2_inv);

    b15 = -(-xi_dec1_l_1 .* xi_dec1_l_5 - 1/3 * q5 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_1 .* xi_dec1_r_5 + 1/24 * q5 .* det_Q_2_inv);

    b21 = -(-xi_dec1_l_2 .* xi_dec1_l_1 - 4/3 * q2 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_2 .* xi_dec1_r_1 + 1/6 * q2 .* det_Q_2_inv);

    b22 = -(-xi_dec1_l_2.^2 - 2 * Q1_11 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_2.^2 - 1/2 * Q2_11 .* det_Q_2_inv);

    b23 = -(-xi_dec1_l_2 .* xi_dec1_l_3 + 1/2 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_2 .* xi_dec1_r_3 - 1/16 * q3 .* det_Q_2_inv);

    b24 = -(-xi_dec1_l_2 .* xi_dec1_l_4 - 1/2 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_2 .* xi_dec1_r_4 + 1/16 * q4 .* det_Q_2_inv);

    b25 = -(-xi_dec1_l_2 .* xi_dec1_l_5) ...
          - 2 * (-xi_dec1_r_2 .* xi_dec1_r_5);

    b31 = -(-xi_dec1_l_3 .* xi_dec1_l_1 + 1/6 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_3 .* xi_dec1_r_1 - 1/48 * q3 .* det_Q_2_inv);

    b32 = -(-xi_dec1_l_3 .* xi_dec1_l_2 + 1/2 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_3 .* xi_dec1_r_2 - 1/16 * q3 .* det_Q_2_inv);

    b33 = -(-xi_dec1_l_3.^2 - 1/2 * Q1_33 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_3.^2 - 1/8 * Q2_33 .* det_Q_2_inv);

    b34 = -(-xi_dec1_l_3 .* xi_dec1_l_4 + 1/4 * q5 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_3 .* xi_dec1_r_4 - 1/32 * q5 .* det_Q_2_inv);

    b35 = -(-xi_dec1_l_3 .* xi_dec1_l_5 + 1/4 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_3 .* xi_dec1_r_5 - 1/32 * q4 .* det_Q_2_inv);

    b41 = -(-xi_dec1_l_4 .* xi_dec1_l_1 + 1/6 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_4 .* xi_dec1_r_1 - 1/48 * q4 .* det_Q_2_inv);

    b42 = -(-xi_dec1_l_4 .* xi_dec1_l_2 - 1/2 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_4 .* xi_dec1_r_2 + 1/16 * q4 .* det_Q_2_inv);

    b43 = -(-xi_dec1_l_4 .* xi_dec1_l_3 + 1/4 * q5 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_4 .* xi_dec1_r_3 - 1/32 * q5 .* det_Q_2_inv);

    b44 = -(-xi_dec1_l_4.^2 - 1/2 * Q1_22 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_4.^2 - 1/8 * Q2_22 .* det_Q_2_inv);

    b45 = -(-xi_dec1_l_4 .* xi_dec1_l_5 + 1/4 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_4 .* xi_dec1_r_5 - 1/32 * q3 .* det_Q_2_inv);

    b51 = -(-xi_dec1_l_5 .* xi_dec1_l_1 - 1/3 * q5 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_5 .* xi_dec1_r_1 + 1/24 * q5 .* det_Q_2_inv);

    b52 = -(-xi_dec1_l_5 .* xi_dec1_l_2) ...
          - 2 * (-xi_dec1_r_5 .* xi_dec1_r_2);

    b53 = -(-xi_dec1_l_5 .* xi_dec1_l_3 + 1/4 * q4 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_5 .* xi_dec1_r_3 - 1/32 * q4 .* det_Q_2_inv);

    b54 = -(-xi_dec1_l_5 .* xi_dec1_l_4 + 1/4 * q3 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_5 .* xi_dec1_r_4 - 1/32 * q3 .* det_Q_2_inv);

    b55 = -(-xi_dec1_l_5.^2 - 1/2 * Q1_11 .* det_Q_1_inv) ...
          - 2 * (-xi_dec1_r_5.^2 - 1/8 * Q2_11 .* det_Q_2_inv);

    w1 = w(1:5:end); w2 = w(2:5:end); w3 = w(3:5:end);
    w4 = w(4:5:end); w5 = w(5:5:end);

    xiw = zeros(nq, 1);
    xiw(1:5:end) = b11 .* w1 + b12 .* w2 + b13 .* w3 + b14 .* w4 + b15 .* w5;
    xiw(2:5:end) = b21 .* w1 + b22 .* w2 + b23 .* w3 + b24 .* w4 + b25 .* w5;
    xiw(3:5:end) = b31 .* w1 + b32 .* w2 + b33 .* w3 + b34 .* w4 + b35 .* w5;
    xiw(4:5:end) = b41 .* w1 + b42 .* w2 + b43 .* w3 + b44 .* w4 + b45 .* w5;
    xiw(5:5:end) = b51 .* w1 + b52 .* w2 + b53 .* w3 + b54 .* w4 + b55 .* w5;

end
