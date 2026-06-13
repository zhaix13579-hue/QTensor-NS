%**************************************************************************
function [Xi_4, Gradient_Xi_4, label_PD] = quasi_entropy4(a, s, b)
    % Compute the quasi-entropy Xi_4 and its gradient.
    % a:     a=(a1, a2, a3) and a(i)(i=1,2,3) are functions of s and b.
    % s, b:  Given order parameters.
    % label_PD:  Labelling positive definiteness of quasi-entropy Xi_4
    %       If label_PD == 0, the quasi-entropy xi_4 is not positive definiteness.
    %       If label_PD == 1, teh quasi-entropy xi_4 is positive definiteness.
    %**************************************************************************

    a1 = a(1); a2 = a(2); a3 = a(3);
    W1 = [1/3 * (2 * s + 1), 1/3 * (1 - s + 3 * b), 1/3 * (1 - s - 3 * b)];
    W2 = [1/3 * (1 - s), 1/6 * (2 + s - 3 * b), 1/6 * (2 + s + 3 * b)];
    T = [-b, 1/2 * (s + b), 1/2 * (b - s)];
    % W1_1 = 1/3 * (2 * s + 1);
    % W1_2 = 1/3 * (1 - s) + b;
    % W1_3 = 1/3 * (1 - s) - b;

    % W2_1 = 1/3 * (1 - s);
    % W2_2 = 1/6 * (2 + s) -1/2 * b;
    % W2_3 = 1/6 * (2 + s) +1/2 * b;

    % t1 =- b;
    % t2 = 1/2 * (s + b);
    % t3 = 1/2 * (b - s);

    [X1, X2, X3, X4, X5, X6] = BE_closure_basis_matrices();

    PR = a1 * X4 + a2 * X5 + a3 * X6;
    R1 = -1/45 * X1 -4/21 * (s * X2 + b * X3) +PR;
    R3 = -1/15 * X1 +4/7 * (s * X2 + b * X3) +1/2 * PR;
    R4 = -1/60 * X1 -1/14 * (s * X2 + b * X3) -1/2 * PR;

    % PR(1, 1) = 18/35 * a1 +27/140 * a2 -9/35 * a3;
    % PR(1, 2) = 3/28 * (a3 - a2);
    % PR(2, 2) = 1/35 * a1 +19/140 * a2 -1/70 * a3;
    % PR(3, 3) = -16/35 * (a1 + a2) +18/35 * a3;
    % PR(4, 4) = -16/35 * a1 +4/35 * a2 -2/35 * a3;
    % PR(5, 5) = 4/35 * a1 -16/35 * a2 -2/35 * a3;

    % R1(1, 1) = 1/5 +2/7 * s + PR(1, 1);
    % R1(1, 2) = -2/7 * b + PR(1, 2);
    % R1(2, 2) = 1/15 -2/21 * s + PR(2, 2);
    % R1(3, 3) = 4/15 +4/21 * (s + 3 * b) + PR(3, 3);
    % R1(4, 4) = 4/15 +4/21 * (s - 3 * b) + PR(4, 4);
    % R1(5, 5) = 4/15 -8/21 * s + PR(5, 5);

    % R3(1, 1) = 3/5 -6/7 * s +1/2 * PR(1, 1);
    % R3(1, 2) = 6/7 * b +1/2 * PR(1, 2);
    % R3(2, 2) = 1/5 +2/7 * s +1/2 * PR(2, 2);
    % R3(3, 3) = 4/5 -4/7 * (s + 3 * b) +1/2 * PR(3, 3);
    % R3(4, 4) = 4/5 -4/7 * (s - 3 * b) +1/2 * PR(4, 4);
    % R3(5, 5) = 4/5 +8/7 * s +1/2 * PR(5, 5);

    % R4(1, 1) = 3/20 +3/28 * s -1/2 * PR(1, 1);
    % R4(1, 2) = -3/28 * b -1/2 * PR(1, 2);
    % R4(2, 2) = 1/20 -1/28 * s -1/2 * PR(2, 2);
    % R4(3, 3) = 1/5 +1/14 * (s + 3 * b) -1/2 * PR(3, 3);
    % R4(4, 4) = 1/5 +1/14 * (s - 3 * b) -1/2 * PR(4, 4);
    % R4(5, 5) = 1/5 -1/7 * s -1/2 * PR(5, 5);

    Block_R22 = R1(2, 2) - b ^ 2;
    Block_R12 = R1(1, 2) - s * b;

    Block_1 = R1(1, 1) - s .^ 2;
    Block_2 = (R1(1, 1) - s .^ 2) .* (R1(2, 2) - b .^ 2) - (R1(1, 2) - s .* b) .^ 2;
    Block_3 = R3(1, 1) .* R3(2, 2) - R3(1, 2) .^ 2;
    Block_4 = W2(1) .* R4(5, 5) - T(1) .^ 2;
    Block_5 = W2(3) .* R4(3, 3) - T(3) .^ 2;
    Block_6 = R4(1, 1) .* R4(2, 2) - R4(1, 2) .^ 2;
    Block_7 = W2(2) .* R4(4, 4) - T(2) .^ 2;
    %--------------------------------------------------------------------------
    % Positive definiteness of quasi-entropy

    % -----------------------------------
    if all([Block_1, Block_2, R1(3, 3), R1(4, 4), R1(5, 5), R3(1, 1), Block_3, R3(3, 3), R3(4, 4), R3(5, 5), W1(1), W1(2), W1(3), W2(1), Block_4, W2(3), Block_5, W2(2), Block_6, Block_7] > 0)

        label_PD = 1; % Label that quasi-entropy4 is positive definite

        DP_1 = 1 ./ Block_2;
        DP_2 = 1 ./ Block_3;
        DP_3 = 1 ./ Block_6;
        DP_4 = 1 ./ R1(3, 3) + 1 ./ R3(3, 3);
        DP_5 = 1 ./ R1(4, 4) + 1 ./ R3(4, 4);
        DP_6 = 1 ./ R1(5, 5) + 1 ./ R3(5, 5);
        DP_7 = W2(1) ./ Block_4;
        DP_8 = W2(2) ./ Block_7;
        DP_9 = W2(3) ./ Block_5;
        % Compute the values and derivatives of quasi-entropy with four order
        Xi_4 =- log(Block_2) - 2 * log(Block_3) - 2 * log(Block_6) ...
            - (log(R1(3, 3)) + log(R1(4, 4)) + log(R1(5, 5)) + 2 * (log(R3(3, 3)) + log(R3(4, 4)) + log(R3(5, 5)))) ...
            - 2 * log(Block_4) - 2 * log(Block_7) - 2 * log(Block_5) ...
            - log(W1(1)) - log(W1(2)) - log(W1(3)) + 10 * log(6) + log(1024);

        Gradient_Xi_4(1) =- DP_1 .* (18/35 * Block_R22 +1/35 * Block_1) ...
            - 2 * DP_2 .* (1/70 * R3(1, 1) +9/35 * R3(2, 2)) + 2 * DP_3 .* (1/70 * R4(1, 1) +9/35 * R4(2, 2)) ...
            +16/35 * (DP_4 + DP_5) -4/35 * DP_6 ...
            +4/35 * DP_7 -16/35 * DP_8 -16/35 * DP_9;

        Gradient_Xi_4(2) = -DP_1 .* (27/140 * Block_R22 +19/140 * Block_1 +3/14 * Block_R12) ...
            - 2 * DP_2 .* (19/280 * R3(1, 1) +27/280 * R3(2, 2) +3/28 * R3(1, 2)) ...
            + 2 * DP_3 .* (19/280 * R4(1, 1) +27/280 * R4(2, 2) +3/28 * R4(1, 2)) ...
            +16/35 * (DP_4 + DP_6) -4/35 * DP_5 ...
            -16/35 * DP_7 +4/35 * DP_8 -16/35 * DP_9;

        Gradient_Xi_4(3) = DP_1 .* (9/35 * Block_R22 +1/70 * Block_1 +3/14 * Block_R12) ...
            + 2 * DP_2 .* (1/140 * R3(1, 1) +9/70 * R3(2, 2) +3/28 * R3(1, 2)) ...
            - 2 * DP_3 .* (1/140 * R4(1, 1) +9/70 * R4(2, 2) +3/28 * R4(1, 2)) ...
            +2/35 * (DP_5 + DP_6) -18/35 * DP_4 ...
            -2/35 * DP_7 -2/35 * DP_8 +18/35 * DP_9;

    else
        label_PD = 0; % Label that quasi-entropy4 is not positive definite
        Xi_4 = 0;
        Gradient_Xi_4(1) = 0;
        Gradient_Xi_4(2) = 0;
        Gradient_Xi_4(3) = 0;
    end

    Gradient_Xi_4 = Gradient_Xi_4';
end
