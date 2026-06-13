function [q_old, p_old, info] = initial_BE_dirichlet(n, Length, profile, opts)
%INITIAL_BE_DIRICHLET Smooth homogeneous-Dirichlet data on a Legendre grid.
%
% The state layout matches initial_BE_periodic.m, but the grid is the
% Legendre-Gauss-Lobatto tensor grid on [-Length/2, Length/2]^2 and every component is
% zero on the boundary.

    if nargin < 2 || isempty(Length)
        Length = 2;
    end
    if nargin < 3 || isempty(profile)
        profile = 'normal';
    end
    if nargin < 4 || isempty(opts)
        opts = struct();
    end

    profile = lower(to_char(profile));
    [x, ~] = legendre_lobatto_grid(n, Length);
    [X, Y] = meshgrid(x, x);
    k0 = 2 * pi / Length;
    x_left = -0.5 * Length;
    y_left = -0.5 * Length;
    sx = (X - x_left) / Length;
    sy = (Y - y_left) / Length;

    theta0 = get_opt(opts, 'theta0', pi / 6);
    s0 = get_opt(opts, 's0', 0.45);
    flowAmp = get_opt(opts, 'flowAmp', 0.03);
    core = get_opt(opts, 'core', 0.05 * Length);

    envelope = sin(pi * sx) .* sin(pi * sy);
    envelope(abs(envelope) < 10 * eps) = 0;
    envelope2 = envelope .^ 2;

    switch profile
        case {'stable', 'normal'}
            S = s0 * envelope2 .* (1 + 0.08 * cos(k0 * X) .* cos(k0 * Y));
            theta = theta0 + 0.25 * sin(k0 * X) .* sin(k0 * Y);

        case 'annihilation_pair'
            centers = fraction_to_domain([0.46 0.50; 0.54 0.50], Length);
            charges = [0.5, -0.5];
            phi = defect_phase_nonperiodic(X, Y, centers, charges);
            coreFactor = defect_core_factor_nonperiodic(X, Y, centers, core);
            S = s0 * envelope2 .* coreFactor;
            [q1, q2, q3, q4, q5] = q_from_planar_phase(S, phi);
            [v1, v2, v3] = no_slip_taylor_flow(X, Y, Length, flowAmp * envelope2);
            [q_old, p_old, info] = pack_and_report(q1, q2, q3, q4, q5, v1, v2, v3, n, Length, profile);
            return

        case 'taylor_green'
            S = s0 * envelope2 .* (1 + 0.05 * cos(k0 * X) .* cos(k0 * Y));
            theta = theta0 + 0.20 * sin(k0 * X) .* sin(k0 * Y);
            flowAmp = get_opt(opts, 'flowAmp', 0.05);

        case {'uniform_x', 'uniform_y'}
            S = s0 * envelope2;
            if strcmp(profile, 'uniform_y')
                theta = 0.5 * pi * ones(n, n);
            else
                theta = zeros(n, n);
            end
            flowAmp = 0;

        otherwise
            S = s0 * envelope2 .* (1 + 0.04 * cos(k0 * X) .* cos(k0 * Y));
            theta = theta0 + 0.20 * sin(k0 * X) .* sin(k0 * Y);
    end

    S = min(max(S, 0), 0.65);
    [q1, q2, q3, q4, q5] = q_from_uniaxial(S, theta);
    [v1, v2, v3] = no_slip_taylor_flow(X, Y, Length, flowAmp * envelope2);
    [q_old, p_old, info] = pack_and_report(q1, q2, q3, q4, q5, v1, v2, v3, n, Length, profile);
end

function [q_old, p_old, info] = pack_and_report(q1, q2, q3, q4, q5, v1, v2, v3, n, Length, profile)
    q_old = zeros(8 * n * n, 1);
    q_old(1:8:end) = q1(:);
    q_old(2:8:end) = q2(:);
    q_old(3:8:end) = q3(:);
    q_old(4:8:end) = q4(:);
    q_old(5:8:end) = q5(:);
    q_old(6:8:end) = v1(:);
    q_old(7:8:end) = v2(:);
    q_old(8:8:end) = v3(:);
    q_old = enforce_homogeneous_dirichlet_state(q_old, n);

    p_old = zeros(n * n, 1);

    if nargout >= 3
        [v1_x, ~] = legendre_spectral_derivatives(v1, n, Length);
        [~, v2_y] = legendre_spectral_derivatives(v2, n, Length);
        info = struct();
        info.profile = profile;
        info.boundary = 'homogeneous_dirichlet';
        info.grid = 'legendre_lobatto';
        info.max_abs_boundary_state = max(abs(q_old(dirichlet_state_indices(n))));
        info.max_speed = max(sqrt(v1(:) .^ 2 + v2(:) .^ 2));
        info.divergence_Linf = max(abs(v1_x(:) + v2_y(:)));
    end
end

function idx = dirichlet_state_indices(n)
    [~, mask] = dirichlet_boundary_mask(n, 8);
    idx = find(mask);
end

function [q1, q2, q3, q4, q5] = q_from_uniaxial(S, theta)
    n1 = cos(theta);
    n2 = sin(theta);

    Q11 = S .* (n1 .^ 2 - 1 / 3);
    Q22 = S .* (n2 .^ 2 - 1 / 3);
    Q12 = S .* (n1 .* n2);
    Q13 = zeros(size(S));
    Q23 = zeros(size(S));
    [q1, q2, q3, q4, q5] = Qentries_to_q(Q11, Q12, Q13, Q22, Q23);
end

function [q1, q2, q3, q4, q5] = q_from_planar_phase(S, phi)
    c = cos(phi);
    s = sin(phi);
    Q11 = S .* (1 / 6 + 0.5 * c);
    Q22 = S .* (1 / 6 - 0.5 * c);
    Q12 = 0.5 * S .* s;
    Q13 = zeros(size(S));
    Q23 = zeros(size(S));
    [q1, q2, q3, q4, q5] = Qentries_to_q(Q11, Q12, Q13, Q22, Q23);
end

function [q1, q2, q3, q4, q5] = Qentries_to_q(Q11, Q12, Q13, Q22, Q23)
    q1 = 1.5 * Q11;
    q2 = Q22 + (1 / 3) * q1;
    q3 = 2 * Q12;
    q4 = 2 * Q13;
    q5 = 2 * Q23;
end

function [v1, v2, v3] = no_slip_taylor_flow(X, Y, Length, A)
    k0 = 2 * pi / Length;
    v1 = A .* sin(k0 * X) .* sin(k0 * Y);
    v2 = -A .* sin(k0 * X) .* sin(k0 * Y);
    v3 = zeros(size(X));
end

function centers = fraction_to_domain(frac, Length)
    centers = -0.5 * Length + frac * Length;
end

function phi = defect_phase_nonperiodic(X, Y, centers, charges)
    phi = zeros(size(X));

    for r = 1:numel(charges)
        phi = phi + 2 * charges(r) * atan2(Y - centers(r, 2), X - centers(r, 1));
    end
end

function coreFactor = defect_core_factor_nonperiodic(X, Y, centers, core)
    coreFactor = ones(size(X));

    for r = 1:size(centers, 1)
        rr = hypot(X - centers(r, 1), Y - centers(r, 2));
        coreFactor = coreFactor .* tanh(rr / core);
    end

    coreFactor = min(max(coreFactor, 0), 1);
end

function val = get_opt(opts, name, default)
    if isstruct(opts) && isfield(opts, name) && ~isempty(opts.(name))
        val = opts.(name);
    else
        val = default;
    end
end

function s = to_char(x)
    if ischar(x)
        s = x;
    else
        s = char(x);
    end
end
