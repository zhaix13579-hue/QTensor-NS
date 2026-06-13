function [q_old, p_old, info] = initial_BE_periodic(n, Length, profile, opts)
%INITIAL_BE_PERIODIC  Rich periodic initial data for 2D Beris--Edwards flow.
%
%   [q0,p0] = initial_BE_periodic(n, Length, profile)
%   [q0,p0,info] = initial_BE_periodic(n, Length, profile, opts)
%
% State layout used by the current code:
%   q_old(1:8:end) = q1, ..., q_old(5:8:end) = q5,
%   q_old(6:8:end) = v1, q_old(7:8:end) = v2, q_old(8:8:end) = v3.
%
% Q basis convention:
%   Q = q1*(e1e1-I/3) + q2*(e2e2-e3e3)
%     + q3*(e1e2) + q4*(e1e3) + q5*(e2e3),
% where eiej means the symmetric tensor with 1/2 in the off-diagonal entries.
%
% Available profiles:
%   "stable", "normal"          : original smooth low-frequency tests
%   "uniform_x", "uniform_y"    : spatially homogeneous nematic states
%   "planar_wave"               : smooth director wave + Taylor vortex
%   "bend_splay"                : mixed bend/splay director texture
%   "shear_band"                : stripe director field + periodic shear flow
%   "taylor_green"              : Taylor--Green vortex coupled to Q waves
%   "escaped_3d"                : out-of-plane director escape, q4/q5 nonzero
%   "biaxial_patch"             : localized biaxial perturbation
%   "defect_pair"               : one +1/2 and one -1/2 defect on the torus
%   "defect_quartet"            : two +1/2 and two -1/2 defects
%   "annihilation_pair"         : close +1/2/-1/2 pair, good for annihilation tests
%   "isotropic_droplet"         : nematic background with isotropic droplets
%   "random_smooth"             : reproducible low-mode random texture and flow
%   "active_like"               : defect-rich active-nematic-like initial state
%
% Useful opts fields:
%   opts.s0, opts.flowAmp, opts.theta0, opts.seed, opts.core, opts.noiseAmp
%   opts.flow = "default" | "none" | "taylor" | "shear" | "multiroll" | "random"
%
% The construction is periodic on [0,Length)^2.  The planar velocity components
% are generated divergence-free whenever possible by a stream function.

    if nargin < 2 || isempty(Length)
        Length = 2*pi;
    end
    if nargin < 3 || isempty(profile)
        profile = 'normal';
    end
    if nargin < 4 || isempty(opts)
        opts = struct();
    end

    profile = lower(to_char(profile));
    x = (0:n-1) / n * Length;
    [X, Y] = meshgrid(x, x);
    k0 = 2*pi / Length;

    theta0 = get_opt(opts, 'theta0', pi/6);
    s0_user = get_opt(opts, 's0', []);
    flowAmp_user = get_opt(opts, 'flowAmp', []);
    seed = get_opt(opts, 'seed', 20260612);

    % Defaults, overwritten in each case.
    S = 0.50 * ones(n,n);
    theta = theta0 * ones(n,n);
    tilt = zeros(n,n);          % out-of-plane angle: n3 = sin(tilt)
    B = zeros(n,n);             % optional biaxial amplitude
    defaultFlow = 'none';
    flowAmp = 0.03;

    switch profile
        case 'stable'
            s0 = choose(s0_user, 0.45);
            S = s0 + 0.02*cos(2*k0*X).*cos(k0*Y);
            theta = theta0 + 0.05*(sin(k0*X) + 0.5*sin(k0*Y) + 0.25*sin(k0*(X+Y)));
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.01);

        case 'normal'
            s0 = choose(s0_user, 0.50);
            S = s0 + 0.05*cos(2*k0*X).*cos(k0*Y);
            theta = theta0 + 0.20*(sin(k0*X) + 0.5*sin(k0*Y) + 0.25*sin(k0*(X+Y)));
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.05);

        case 'uniform_x'
            S = choose(s0_user, 0.52) * ones(n,n);
            theta = zeros(n,n);
            defaultFlow = 'none'; flowAmp = choose(flowAmp_user, 0.0);

        case 'uniform_y'
            S = choose(s0_user, 0.52) * ones(n,n);
            theta = 0.5*pi * ones(n,n);
            defaultFlow = 'none'; flowAmp = choose(flowAmp_user, 0.0);

        case 'planar_wave'
            S = choose(s0_user, 0.50) + 0.06*cos(2*k0*X).*cos(k0*Y) + 0.03*sin(k0*(X-Y));
            theta = theta0 + 0.35*sin(k0*X).*cos(k0*Y) + 0.18*cos(2*k0*Y);
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.06);

        case 'bend_splay'
            S = choose(s0_user, 0.50) + 0.04*cos(k0*X).*cos(k0*Y);
            theta = theta0 + 0.55*sin(k0*X) + 0.35*sin(k0*Y) + 0.12*sin(k0*(2*X-Y));
            defaultFlow = 'multiroll'; flowAmp = choose(flowAmp_user, 0.04);

        case 'shear_band'
            S = choose(s0_user, 0.50) + 0.05*cos(2*k0*Y);
            theta = theta0 + 0.55*tanh(2.5*cos(k0*Y)) + 0.08*sin(k0*X);
            defaultFlow = 'shear'; flowAmp = choose(flowAmp_user, 0.08);

        case 'taylor_green'
            S = choose(s0_user, 0.48) + 0.04*cos(k0*X).*cos(k0*Y);
            theta = theta0 + 0.25*sin(k0*X).*sin(k0*Y);
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.10);

        case 'escaped_3d'
            S = choose(s0_user, 0.50) + 0.03*cos(k0*X).*cos(k0*Y);
            theta = theta0 + 0.30*sin(k0*X) + 0.15*cos(k0*Y);
            tilt = 0.45*sin(k0*X).*sin(k0*Y);      % activates q4, q5
            defaultFlow = 'multiroll'; flowAmp = choose(flowAmp_user, 0.04);

        case 'biaxial_patch'
            S = choose(s0_user, 0.48) + 0.02*cos(k0*X).*cos(k0*Y);
            theta = theta0 + 0.25*sin(k0*X + 0.4).*cos(k0*Y);
            g1 = periodic_gaussian(X,Y,0.35*Length,0.50*Length,0.12*Length,Length);
            g2 = periodic_gaussian(X,Y,0.70*Length,0.30*Length,0.10*Length,Length);
            B = 0.055*(g1 - 0.7*g2);               % small enough to stay admissible
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.03);

        case 'defect_pair'
            centers = [0.32 0.50; 0.68 0.50] * Length;
            charges = [0.5, -0.5];
            core = get_opt(opts, 'core', 0.055*Length);
            phi = defect_phase(X,Y,centers,charges,Length);
            coreFactor = defect_core_factor(X,Y,centers,core,Length);
            S = choose(s0_user, 0.55) * coreFactor;
            [q1,q2,q3,q4,q5] = q_from_planar_phase(S, phi);
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.025);
            [v1,v2,v3] = make_flow(X,Y,Length,defaultFlow,flowAmp,seed);
            [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile);
            return

        case 'annihilation_pair'
            centers = [0.46 0.50; 0.54 0.50] * Length;
            charges = [0.5, -0.5];
            core = get_opt(opts, 'core', 0.040*Length);
            phi = defect_phase(X,Y,centers,charges,Length);
            coreFactor = defect_core_factor(X,Y,centers,core,Length);
            S = choose(s0_user, 0.55) * coreFactor;
            [q1,q2,q3,q4,q5] = q_from_planar_phase(S, phi);
            defaultFlow = 'none'; flowAmp = choose(flowAmp_user, 0.0);
            [v1,v2,v3] = make_flow(X,Y,Length,defaultFlow,flowAmp,seed);
            [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile);
            return

        case 'defect_quartet'
            centers = [0.25 0.25; 0.75 0.25; 0.25 0.75; 0.75 0.75] * Length;
            charges = [0.5, -0.5, -0.5, 0.5];
            core = get_opt(opts, 'core', 0.055*Length);
            phi = defect_phase(X,Y,centers,charges,Length);
            coreFactor = defect_core_factor(X,Y,centers,core,Length);
            S = choose(s0_user, 0.53) * coreFactor;
            [q1,q2,q3,q4,q5] = q_from_planar_phase(S, phi);
            defaultFlow = 'multiroll'; flowAmp = choose(flowAmp_user, 0.035);
            [v1,v2,v3] = make_flow(X,Y,Length,defaultFlow,flowAmp,seed);
            [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile);
            return

        case 'isotropic_droplet'
            g1 = periodic_gaussian(X,Y,0.35*Length,0.50*Length,0.12*Length,Length);
            g2 = periodic_gaussian(X,Y,0.68*Length,0.42*Length,0.09*Length,Length);
            G = min(1, g1 + 0.8*g2);
            S = choose(s0_user, 0.54) * (1 - 0.92*G) + 0.015*G;
            theta = theta0 + 0.35*sin(k0*X).*cos(k0*Y);
            defaultFlow = 'taylor'; flowAmp = choose(flowAmp_user, 0.04);

        case 'random_smooth'
            noiseAmp = get_opt(opts, 'noiseAmp', 0.25);
            S = choose(s0_user, 0.48) + 0.06*smooth_random_scalar(X,Y,Length,3,seed+1);
            theta = theta0 + noiseAmp*smooth_random_scalar(X,Y,Length,4,seed+2);
            tilt = 0.12*smooth_random_scalar(X,Y,Length,2,seed+3);
            B = 0.025*smooth_random_scalar(X,Y,Length,3,seed+4);
            defaultFlow = 'random'; flowAmp = choose(flowAmp_user, 0.04);

        case 'active_like'
            centers = [0.20 0.25; 0.80 0.25; 0.35 0.72; 0.65 0.72] * Length;
            charges = [0.5, -0.5, 0.5, -0.5];
            core = get_opt(opts, 'core', 0.050*Length);
            phi = defect_phase(X,Y,centers,charges,Length) + 0.45*smooth_random_scalar(X,Y,Length,3,seed+5);
            coreFactor = defect_core_factor(X,Y,centers,core,Length);
            S = choose(s0_user, 0.52) * coreFactor .* (1 + 0.08*smooth_random_scalar(X,Y,Length,2,seed+6));
            [q1,q2,q3,q4,q5] = q_from_planar_phase(S, phi);
            defaultFlow = 'random'; flowAmp = choose(flowAmp_user, 0.06);
            [v1,v2,v3] = make_flow(X,Y,Length,defaultFlow,flowAmp,seed+7);
            [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile);
            return

        otherwise
            error('Unknown initial profile "%s".', profile);
    end

    S = min(max(S, 0.01), 0.74);  % keep uniaxial part safely physical

    if any(abs(B(:)) > 0)
        [q1,q2,q3,q4,q5] = q_from_biaxial(S, theta, tilt, B);
    else
        [q1,q2,q3,q4,q5] = q_from_uniaxial(S, theta, tilt);
    end

    requestedFlow = get_opt(opts, 'flow', 'default');
    if strcmpi(to_char(requestedFlow), 'default')
        flowType = defaultFlow;
    else
        flowType = to_char(requestedFlow);
    end
    [v1,v2,v3] = make_flow(X,Y,Length,flowType,flowAmp,seed);

    [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile);
end

% -------------------------------------------------------------------------
function [q_old,p_old,info] = pack_and_report(q1,q2,q3,q4,q5,v1,v2,v3,n,Length,profile)
    q_old = zeros(8*n*n, 1);
    q_old(1:8:end) = q1(:);
    q_old(2:8:end) = q2(:);
    q_old(3:8:end) = q3(:);
    q_old(4:8:end) = q4(:);
    q_old(5:8:end) = q5(:);
    q_old(6:8:end) = v1(:);
    q_old(7:8:end) = v2(:);
    q_old(8:8:end) = v3(:);

    p_old = zeros(n*n, 1);       % pressure is fixed by zero mean

    if nargout >= 3
        info = diagnostics(q1,q2,q3,q4,q5,v1,v2,n,Length,profile);
    else
        info = struct();
    end
end

% -------------------------------------------------------------------------
function [q1,q2,q3,q4,q5] = q_from_uniaxial(S, theta, tilt)
    n1 = cos(theta).*cos(tilt);
    n2 = sin(theta).*cos(tilt);
    n3 = sin(tilt);

    Q11 = S .* (n1.^2 - 1/3);
    Q12 = S .* (n1.*n2);
    Q13 = S .* (n1.*n3);
    Q22 = S .* (n2.^2 - 1/3);
    Q23 = S .* (n2.*n3);

    [q1,q2,q3,q4,q5] = Qentries_to_q(Q11,Q12,Q13,Q22,Q23);
end

% -------------------------------------------------------------------------
function [q1,q2,q3,q4,q5] = q_from_planar_phase(S, phi)
    % phi = 2*theta.  This avoids discontinuities of the director sign near
    % half-charge defects, because Q depends on cos(2theta), sin(2theta).
    c = cos(phi); s = sin(phi);
    Q11 = S .* (1/6 + 0.5*c);
    Q22 = S .* (1/6 - 0.5*c);
    Q12 = 0.5*S .* s;
    Q13 = zeros(size(S));
    Q23 = zeros(size(S));
    [q1,q2,q3,q4,q5] = Qentries_to_q(Q11,Q12,Q13,Q22,Q23);
end

% -------------------------------------------------------------------------
function [q1,q2,q3,q4,q5] = q_from_biaxial(S, theta, tilt, B)
    % Q = S(n n - I/3) + B(m m - l l), with {n,m,l} orthonormal.
    n1 = cos(theta).*cos(tilt);  n2 = sin(theta).*cos(tilt);  n3 = sin(tilt);
    m1 = -sin(theta);            m2 = cos(theta);             m3 = zeros(size(theta));
    l1 = -cos(theta).*sin(tilt); l2 = -sin(theta).*sin(tilt); l3 = cos(tilt);

    Q11 = S.*(n1.^2 - 1/3) + B.*(m1.^2 - l1.^2);
    Q22 = S.*(n2.^2 - 1/3) + B.*(m2.^2 - l2.^2);
    Q12 = S.*(n1.*n2)       + B.*(m1.*m2 - l1.*l2);
    Q13 = S.*(n1.*n3)       + B.*(m1.*m3 - l1.*l3);
    Q23 = S.*(n2.*n3)       + B.*(m2.*m3 - l2.*l3);

    [q1,q2,q3,q4,q5] = Qentries_to_q(Q11,Q12,Q13,Q22,Q23);
end

% -------------------------------------------------------------------------
function [q1,q2,q3,q4,q5] = Qentries_to_q(Q11,Q12,Q13,Q22,Q23)
    q1 = 1.5 * Q11;
    q2 = Q22 + (1/3)*q1;
    q3 = 2 * Q12;
    q4 = 2 * Q13;
    q5 = 2 * Q23;
end

% -------------------------------------------------------------------------
function [v1,v2,v3] = make_flow(X,Y,Length,flowType,A,seed)
    flowType = lower(to_char(flowType));
    k0 = 2*pi/Length;
    Z = zeros(size(X));

    switch flowType
        case {'none', 'zero'}
            v1 = Z; v2 = Z; v3 = Z;

        case 'taylor'
            % v = (A sin x cos y, -A cos x sin y) for Length=2*pi.
            v1 = A * sin(k0*X).*cos(k0*Y);
            v2 = -A * cos(k0*X).*sin(k0*Y);
            v3 = Z;

        case 'shear'
            % Periodic Kolmogorov shear.  div(v)=d_x v1+d_y v2=0.
            v1 = A * sin(k0*Y);
            v2 = Z;
            v3 = Z;

        case 'multiroll'
            v1 = A*( sin(k0*X).*cos(k0*Y) + 0.5*sin(2*k0*X).*cos(2*k0*Y) );
            v2 = -A*( cos(k0*X).*sin(k0*Y) + 0.5*cos(2*k0*X).*sin(2*k0*Y) );
            v3 = Z;

        case 'random'
            [v1,v2] = random_divfree_flow(X,Y,Length,A,seed);
            v3 = 0.25*A*sin(k0*X + 0.7).*sin(2*k0*Y + 0.2);

        otherwise
            error('Unknown flow type "%s".', flowType);
    end
end

% -------------------------------------------------------------------------
function F = smooth_random_scalar(X,Y,Length,kmax,seed)
    rng(seed);
    F = zeros(size(X));
    k0 = 2*pi/Length;
    for a = 1:kmax
        for b = 0:kmax
            if a == 0 && b == 0
                continue
            end
            amp = randn() / (a*a + b*b + 1);
            phase = 2*pi*rand();
            F = F + amp*cos(k0*(a*X + b*Y) + phase);
        end
    end
    F = F - mean(F(:));
    sd = std(F(:));
    if sd > 0
        F = F / sd;
    end
end

% -------------------------------------------------------------------------
function [v1,v2] = random_divfree_flow(X,Y,Length,A,seed)
    rng(seed);
    k0 = 2*pi/Length;
    v1 = zeros(size(X));
    v2 = zeros(size(X));
    kmax = 4;
    for a = 1:kmax
        for b = 1:kmax
            amp = randn() / (a*a + b*b);
            phx = 2*pi*rand();
            phy = 2*pi*rand();
            kx = a*k0; ky = b*k0;
            % psi = amp*cos(kx*x+phx)*cos(ky*y+phy)
            v1 = v1 - amp*ky*cos(kx*X + phx).*sin(ky*Y + phy); % d psi/dy
            v2 = v2 + amp*kx*sin(kx*X + phx).*cos(ky*Y + phy); % -d psi/dx
        end
    end
    speedMax = max(sqrt(v1(:).^2 + v2(:).^2));
    if speedMax > 0
        v1 = A * v1 / speedMax;
        v2 = A * v2 / speedMax;
    end
end

% -------------------------------------------------------------------------
function phi = defect_phase(X,Y,centers,charges,Length)
    phi = zeros(size(X));
    for r = 1:numel(charges)
        dx = periodic_diff(X, centers(r,1), Length);
        dy = periodic_diff(Y, centers(r,2), Length);
        arg = atan2(dy, dx);
        phi = phi + 2*charges(r)*arg;
    end
end

% -------------------------------------------------------------------------
function coreFactor = defect_core_factor(X,Y,centers,core,Length)
    coreFactor = ones(size(X));
    for r = 1:size(centers,1)
        dx = periodic_diff(X, centers(r,1), Length);
        dy = periodic_diff(Y, centers(r,2), Length);
        rr = sqrt(dx.^2 + dy.^2);
        coreFactor = coreFactor .* tanh(rr/core);
    end
    coreFactor = min(max(coreFactor, 0), 1);
end

% -------------------------------------------------------------------------
function G = periodic_gaussian(X,Y,cx,cy,sigma,Length)
    dx = periodic_diff(X,cx,Length);
    dy = periodic_diff(Y,cy,Length);
    G = exp(-(dx.^2 + dy.^2)/(2*sigma^2));
end

% -------------------------------------------------------------------------
function d = periodic_diff(A,a,Length)
    d = (Length/(2*pi))*atan2(sin(2*pi*(A-a)/Length), cos(2*pi*(A-a)/Length));
end

% -------------------------------------------------------------------------
function info = diagnostics(q1,q2,q3,q4,q5,v1,v2,n,Length,profile)
    lambdaMin = inf;
    lambdaMax = -inf;
    barMin = inf;
    hatMin = inf;
    for k = 1:numel(q1)
        Q = [ 2/3*q1(k),      0.5*q3(k),      0.5*q4(k); ...
              0.5*q3(k), -1/3*q1(k)+q2(k),  0.5*q5(k); ...
              0.5*q4(k),      0.5*q5(k), -1/3*q1(k)-q2(k) ];
        lam = eig(Q);
        lambdaMin = min(lambdaMin, min(lam));
        lambdaMax = max(lambdaMax, max(lam));
        barMin = min(barMin, min(eig(Q + eye(3)/3)));
        hatMin = min(hatMin, min(eig(eye(3)/3 - 0.5*Q)));
    end

    K = [0:(n/2), (-n/2+1):-1]' * (2*pi/Length);
    [J1,J2] = meshgrid(K,K);
    divv = real(ifft2(1i*J1.*fft2(v1) + 1i*J2.*fft2(v2)));

    info = struct();
    info.profile = profile;
    info.q_lambda_min = lambdaMin;
    info.q_lambda_max = lambdaMax;
    info.min_eig_Q_plus_I_over_3 = barMin;
    info.min_eig_I_over_3_minus_Q_over_2 = hatMin;
    info.admissible_for_quasi_entropy = (barMin > 1e-12) && (hatMin > 1e-12);
    info.max_speed = max(sqrt(v1(:).^2 + v2(:).^2));
    info.divergence_Linf = max(abs(divv(:)));
end

% -------------------------------------------------------------------------
function s = to_char(x)
    if ischar(x)
        s = x;
    else
        s = char(x);
    end
end

% -------------------------------------------------------------------------
function val = get_opt(opts, name, default)
    if isstruct(opts) && isfield(opts, name) && ~isempty(opts.(name))
        val = opts.(name);
    else
        val = default;
    end
end

% -------------------------------------------------------------------------
function y = choose(userValue, defaultValue)
    if isempty(userValue)
        y = defaultValue;
    else
        y = userValue;
    end
end
