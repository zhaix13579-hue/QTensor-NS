%**************************************************************************
function [a, iter] = bfgs(Hessian, a0, max_iteration, TOL, s, b)
    % Performs the quasi-Newton BFGS method
    % Line search termination criteria are the Wolfe conditons
    %**************************************************************************
    % Hessian:        Initial inverse Hessian estimate (must be symmetric positive definite,
    %                 recommended initial value: eye(n) == identity matrix).
    % x0:             Starting point.
    % max_iteration:  Maximum number of iterations.
    % TOL:            Tolerance for the gradient.
    % s, b:           Order parameters.
    %==========================================================================
    k = 0;
    % fprintf('\n  a0 = ');
    % fprintf('  %10.6f', a0);
    % fprintf('\n');
    a = a0; % positive definitenes
    % max_iter_number = 1000; % The times to iterate.
    [~, grad_qe, marks] = quasi_entropy4(a, s, b);
    if marks == 0
        error("a0 is nor definitive!!! \n")
    end

    while (norm(grad_qe) > TOL) && (k < max_iteration)
        % norm(grad_qe)
        dir = -Hessian * grad_qe; % Compute the search direction
        % alpha is computed from a line search procedure to satisfy the Wolfe condition
        phi = @(alpha) phi_fun(alpha, a, s, b, dir);
        phi_diff = @(alpha) phi_diff_fun(alpha, a, s, b, dir);
        mark = @(alpha) mark_fun(alpha, a, s, b, dir);

        alpha = LineSearch(phi, phi_diff, mark);
        % mark(0)
        % alpha = LinearSearch_2(phi,phi_diff, mark);
        % 看一下是否正定

        s_dir = alpha * dir;
        a = a + s_dir; % Modify solution
        % fprintf('\n  a%2d= ', k + 1);
        % fprintf('    %.9f  ', a);
        % fprintf('\n');
        [~, grad_new, ~] = quasi_entropy4(a, s, b);
        y = grad_new - grad_qe;
        ys = y' * s_dir;
        if norm(y) < 1e-10 || ys <= 1e-10
            Hessian = eye(3);
            % 123
        else
            Hessian = Hessian + (1 + (y' * Hessian * y) ./ (y' * s_dir)) * (s_dir * s_dir') / (y' * s_dir) ...
                - (s_dir * y' * Hessian + Hessian * y * s_dir') / (y' * s_dir); % Correcting Hessian approximation under Rank-1
            Hessian = (Hessian + Hessian') / 2;
        end
        % isnan(Hessian)
        grad_qe = grad_new;
        % norm(grad_qe)
        k = k + 1;
        % a
    end

    if norm(grad_qe) <= TOL
        % fprintf('\n  BFGS Algorithm finds a solution!  \n');
    elseif k > max_iteration
        fprintf('\n  Number of iteration exceeds max_iter.  \n');
    end

    iter = k;

end

function phi = phi_fun(alpha, a, s, b, dir)
    [phi, ~, ~] = quasi_entropy4(a + alpha * dir, s, b);
end

function phi_diff = phi_diff_fun(alpha, a, s, b, dir)
    [~, grad_diff, ~] = quasi_entropy4(a + alpha * dir, s, b);
    phi_diff = grad_diff' * dir;
end

function mark = mark_fun(alpha, a, s, b, dir)
    [~, ~, mark] = quasi_entropy4(a + alpha * dir, s, b);
end
