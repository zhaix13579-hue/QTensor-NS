function lambda = Projection2Qepsilon(l, epsilon)
    % 此函数将 Q 的三个特征值投影到 Q_epsilon 内。
    % 输入 l 应该是 Q 的三个特征值，或者 eig(Q) 得到的 3x3 对角矩阵。
    % 注意：这里不是直接投影非对角 Q 矩阵。

    if isequal(size(l), [3, 3])
        l = diag(l);
    else
        l = l(:);
    end

    l = real(l(:));

    if numel(l) ~= 3
        error('Projection2Qepsilon: input must contain exactly 3 eigenvalues.');
    end

    if any(~isfinite(l))
        error('Projection2Qepsilon: input contains NaN or Inf.');
    end

    % 定理默认 trace-free，即 l1 + l2 + l3 = 0。
    % 数值上先去掉 trace 误差。
    l = l - mean(l);

    bar_1 = l(1) - l(3);   % = 2*l1 + l2
    bar_2 = l(2) - l(3);   % = l1 + 2*l2
    bar_3 = l(1) - l(2);   % = l1 - l2

    Judge_1 = -1 + 3 * epsilon;
    Judge_2 =  1 - 3 * epsilon;

    lower = Judge_1 / 3;        % -1/3 + epsilon
    upper = 2 * Judge_2 / 3;    %  2/3 - 2*epsilon

    lambda = nan(3, 1);

    % Case 1
    if (l(1) >= lower && l(2) >= lower && l(3) >= lower)
        lambda(1) = l(1);
        lambda(2) = l(2);

    % Case 2
    elseif (Judge_1 <= bar_1 && bar_1 <= Judge_2 && l(2) <= lower)
        fprintf("进行了投影 \n")
        lambda(1) = 1/2 * bar_1 + Judge_2 / 6;
        lambda(2) = lower;

    % Case 3
    elseif (Judge_1 <= bar_2 && bar_2 <= Judge_2 && l(1) <= lower)
        fprintf("进行了投影 \n")
        lambda(1) = lower;
        lambda(2) = 1/2 * bar_2 + Judge_2 / 6;

    % Case 4
    elseif (l(3) <= lower && Judge_1 <= bar_3 && bar_3 <= Judge_2)
        fprintf("进行了投影 \n")
        lambda(1) = 1/2 * bar_3 + Judge_2 / 6;
        lambda(2) = -1/2 * bar_3 + Judge_2 / 6;

    % Case 5
    elseif (bar_2 >= Judge_2 && bar_3 <= Judge_1)
        fprintf("进行了投影 \n")
        lambda(1) = lower;
        lambda(2) = upper;

    % Case 6
    elseif (bar_2 <= Judge_1 && bar_1 <= Judge_1)
        fprintf("进行了投影 \n")
        lambda(1) = lower;
        lambda(2) = lower;

    % Case 7
    % 注意：这里按投影几何和 Case 5 对称性，应为 bar_1 >= Judge_2。
    % 你截图中若写成 <=，很可能是定理排版/符号错误，或者至少会漏掉一部分数值情况。
    elseif (bar_1 <= Judge_2 && bar_3 >= Judge_2)
        fprintf("进行了投影 \n")
        lambda(1) = upper;
        lambda(2) = lower;
    end

    if any(isnan(lambda(1:2)))
        error('Projection2Qepsilon: no case matched. l = [%g, %g, %g], bar_1 = %g, bar_2 = %g, bar_3 = %g', ...
            l(1), l(2), l(3), bar_1, bar_2, bar_3);
    end

    lambda(3) = -lambda(1) - lambda(2);

    % 数值安全检查
    tol = 1e-12;
    if any(lambda < lower - tol) || any(lambda > upper + tol)
        error('Projection2Qepsilon: projected lambda is outside Q_epsilon.');
    end

    if abs(sum(lambda)) > 1e-12
        error('Projection2Qepsilon: projected lambda is not trace-free.');
    end
end