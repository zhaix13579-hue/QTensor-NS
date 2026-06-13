function a = LineSearch(phi, dif, mark)
    % 函数phi(alpha) = f(x + alpha * dir)
    % diff = df/d(alpha)
    % 函数mark用于输出是否在定义域内，1表示在定义域内，0表示不在
    % 写到一个函数里面，更新情况的函数不分开写

    ruo = 0.05;
    sigma = 0.9;
    % 初始化
    a0 = 0;
    a2 = 2;

    % 判断是否正定
    while mark(a2) == 0
        if a2 < 1e-6
            a = (a0 + a2) / 2;
            return
        end
        a2 = a2 / 2;
    end

    a1 = (a0 + a2) / 2;
    a = a1;

    phi0 = phi(a0); phi1 = phi(a1); phi2 = phi(a2);
    dif0 = dif(a0); dif1 = dif(a1); dif2 = dif(a2);

    Flag_wolfe = Wolfe(a1, ruo, sigma, phi1, phi0, dif1, dif0, mark, a0);

    if Flag_wolfe == 1
        % fprintf('在初始化之后找到满足wolfe准则的点, 为%.4f \n', a1);
        a = a1;
        return;
    end

    num = 0;

    % 现在开始进入循环。

    % 先判断三个点是哪种情况
    % Flag = 0表示已经找到了解，直接输出就可以

    if a0 < a1 && a1 < a2 && phi0 > phi1 && phi2 > phi1
        Flag = 1;
    elseif a0 < a2 && phi0 < phi2 && dif0 < 0
        Flag = 2;
    elseif a0 < a2 && phi0 > phi2 && dif0 < 0 && dif2 > 0
        Flag = 3;
    elseif a0 < a2 && phi0 > phi2 && dif0 < 0 && dif2 < 0
        Flag = 4;
    end

    while num < 100 && abs(dif(a)) > 1e-12

        switch Flag
            case 0
                break;
            case 1
                Epsilon = 1e-3;
                a = Min_Interp_3_ThreePoints(a0, a1, a2, phi0, phi1, phi2, dif0, dif1, 0);

                if abs(a - a1) < Epsilon
                    a = Min_Interp_3_ThreePoints(a0, a1, a2, phi0, phi1, phi2, dif0, dif1, 1);
                end

                phia = phi(a); difa = dif(a);

                if Wolfe(a, ruo, sigma, phia, phi0, difa, dif0, mark, a0) == 1
                    % fprintf('Case 1 to case 0 !!! \n');
                    Flag = 0;
                else
                    Flag = 1;
                    % fprintf('Case 1 to case 1 !!! \n');

                    if a < a1

                        if phia > phi1
                            a0 = a; phi0 = phia; dif0 = difa;
                        else
                            a2 = a1; phi2 = phi1; dif2 = dif1;
                            a1 = a; phi1 = phia; dif1 = difa;
                        end

                    else

                        if phia > phi1
                            a2 = a; phi2 = phia; dif2 = difa;
                        else
                            a0 = a1; phi0 = phi1; dif0 = dif1;
                            a1 = a; phi1 = phia; dif1 = difa;
                        end

                    end

                end

            case 2
                a1 = Min_Interp_3_TwoPoints(a0, a2, phi0, phi2, dif0, dif2);
                phi1 = phi(a1); dif1 = dif(a1);

                if Wolfe(a1, ruo, sigma, phi1, phi0, dif1, dif0, mark, a0) == 1
                    % fprintf('Case 2 to case 0 !!! \n');
                    Flag = 0;
                else

                    if phi1 < phi0 && phi1 < phi2
                        % fprintf('Case 2 to case 1 !!! \n');
                        Flag = 1;
                    elseif phi1 > phi0
                        % fprintf('Case 2 to case 2 !!! \n');
                        % a2 = a1; phi2 = phi1; dif2 = dif1;
                    end

                end

            case 3
                a1 = Min_Interp_3_TwoPoints(a0, a2, phi0, phi2, dif0, dif2);
                phi1 = phi(a1); dif1 = dif(a1);

                if Wolfe(a1, ruo, sigma, phi1, phi0, dif1, dif0, mark, a0) == 1
                    % fprintf('Case 3 to case 0 !!! \n');
                    Flag = 0;
                else

                    if phi1 < phi0 && phi1 < phi2
                        % fprintf('Case 3 to case 1 !!! \n');
                        Flag = 1;
                    else

                        if dif1 > 0
                            % fprintf('Case 3 to case 3 !!! \n');
                            Flag = 3;
                            a2 = a1; phi2 = phi1; dif2 = dif1;
                        else
                            % fprintf('Case 3 to case 2 !!! \n');
                            Flag = 2;
                            a0 = a1; phi0 = phi1; dif0 = dif1;
                        end

                    end

                end

            case 4
                % 相当于步子较为小，适当的增大步长
                a1 = a2; phi1 = phi2; dif1 = dif2;
                a_max_npd = -1;

                if a_max_npd == -1
                    a2 = a2 * 2;
                end

                while mark(a2) == 0
                    a_max_npd = a2;
                    a2 = (a1 + a_max_npd) / 2;
                end

                phi2 = phi(a2); dif2 = dif(a2);

                if Wolfe(a2, ruo, sigma, phi2, phi0, dif2, dif0, mark, a0) == 1
                    % fprintf('Case 4 to case 0 !!! \n');
                    Flag = 0;
                else

                    if phi1 < phi2 && phi1 < phi0
                        % fprintf('Case 4 to case 1 !!! \n');
                        Flag = 1;
                    else

                        if dif2 > 0
                            % fprintf('Case 4 to case 2 !!! \n');
                            Flag = 2;
                        else
                            fprintf('Case 4 to case 4 !!! \n');
                            Flag = 4;
                        end

                    end

                end

        end

        num = num + 1;
    end

end

function Flag = Wolfe(a, ruo, sigma, phia, phi0, difa, dif0, mark, a0)
    % 判断wolfe准则，这里是判断是否满足wolfe准则。
    % 满足时，定义Flag为1，不满足，则为0.
    if phia - phi0 <= ruo * (a-a0) * dif0 && difa >= sigma * dif0 
        Flag = 1;
    else
        Flag = 0;
    end

end

function alpha_min = Min_Interp_3_ThreePoints(alpha_0, alpha_1, alpha_2, varphi_0, ...
        varphi_1, varphi_2, diff_0, diff_1, Tab)
    % Find the minima of a 3-order interplation polynomial at three points
    % varphi_0 = varphi(alpha_0), varphi_1 = varphi(alpha_1), varphi_2 =
    %    varphi(alpha_2), diff_0 = diffvarphi(alpha_0).
    % Tab = 1 represent that we need diff_1 to calculate the interpolation polynomial.
    % p(x) = ax^3 + bx^2 + cx + d.

    if Tab == 0
        A = [alpha_0 ^ 3, alpha_0 ^ 2, alpha_0, 1; ...
                 alpha_1 ^ 3, alpha_1 ^ 2, alpha_1, 1; ...
                 alpha_2 ^ 3, alpha_2 ^ 2, alpha_2, 1; ...
                 3 * alpha_0 ^ 2, 2 * alpha_0, 1, 0];

        vec_par = A \ [varphi_0; varphi_1; varphi_2; diff_0];
    elseif Tab == 1
        A = [alpha_0 ^ 3, alpha_0 ^ 2, alpha_0, 1; ...
                 alpha_1 ^ 3, alpha_1 ^ 2, alpha_1, 1; ...
                 alpha_2 ^ 3, alpha_2 ^ 2, alpha_2, 1; ...
                 3 * alpha_1 ^ 2, 2 * alpha_1, 1, 0];

        vec_par = A \ [varphi_0; varphi_1; varphi_2; diff_1];
    end

    a = vec_par(1);
    b = vec_par(2);
    c = vec_par(3);

    if a ~= 0
        alpha_min = (-b + sqrt(b ^ 2 - 3 * a * c)) / (3 * a);
    else
        fprintf('It is not cubic interpolation!!!!!');
    end

end

function alpha_min = Min_Interp_3_TwoPoints(alpha_0, alpha_2, varphi_0, ...
        varphi_2, diff_0, diff_2)
    % This function can find the minima of a 3-order interp polynomial at
    % three points.
    % varphi_0 = varphi(alpha_0), varphi_2 = varphi(alpha_2),
    % diff_0 = diff(alpha_0), diff_2 = diff(alpha_2)
    % See P90-92:Theory and Methods of Optimization by Yaxiang Yuan & Wenyu Sun.
    % p(x) = ax^3 + bx^2 + cx + d.

    A = [alpha_0 ^ 3, alpha_0 ^ 2, alpha_0, 1; ...
             alpha_2 ^ 3, alpha_2 ^ 2, alpha_2, 1; ...
             3 * alpha_0 ^ 2, 2 * alpha_0, 1, 0; ...
             3 * alpha_2 ^ 2, 2 * alpha_2, 1, 0];
    vec_par = A \ [varphi_0; varphi_2; diff_0; diff_2];

    a = vec_par(1);
    b = vec_par(2);
    c = vec_par(3);

    if a ~= 0
        alpha_min = (-b + sqrt(b ^ 2 - 3 * a * c)) / (3 * a);
    else
        fprintf('It is not cubic interpolation!!!!!');

    end

end
