%*************************************************************************
% Mainfile: Gradient flow of Q-tensor with high-order tensors. 2022.6.30
%*************************************************************************
clear all
clc
% set problem parameters.
% Given constant variables: the coefficient c_02>0, and the elastic
% coefficients c_21>0, c_21+c_22>0, c_24>0;
% Global c02 c21 c22 c24
% Global dt epsilon Length n time ntime
c02 = 20;
% % c02 = 15;
% c02 = 16;
c21 = 1.6;
c22 = 2.0;
c24 = 1.5;
Length = 2 * pi; n = 32; time = 50; ntime = 100000;

rhos = 1; eta = 1;
%==========================================================================
dt = time / ntime; % time step
save_dir = fullfile(fileparts(mfilename('fullpath')), 'qn_steps', ...
    ['run_' char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'))]);
if ~exist(save_dir, 'dir')
    mkdir(save_dir);
end
fprintf('Saving qn step files to %s\n', save_dir);

%Computational (square) domain
K = [0:(n / 2), (-n / 2 + 1):-1]' * (2 * pi / Length);
[J1, J2] = meshgrid(K, K);

%=========================================================================
% Initial values
%=========================================================================

opts = struct();
opts.s0 = 0.63;          % 你想设置的 s0
opts.flowAmp = 0.05;     % 可选：速度初值幅度
opts.theta0 = pi/6;      % 可选：整体初始取向角

[qn, p, info] = initial_BE_periodic(n, Length, "annihilation_pair", opts);
disp(info)

%==========================================================================
% First time step

a0 = cell(n, n);

qn_x = zeros(8 * n * n, 1);
qn_y = zeros(8 * n * n, 1);

qn1_mat = zeros(n, n);
qn2_mat = zeros(n, n);
qn3_mat = zeros(n, n);
qn4_mat = zeros(n, n);
qn5_mat = zeros(n, n);
vn1_mat = zeros(n, n);
vn2_mat = zeros(n, n);
vn3_mat = zeros(n, n);

Energy_system = zeros(ntime, 1);
nnewton = zeros(ntime, 1);
ngmres = zeros(ntime, 1);
qmax = zeros(ntime, 1);
qmin = zeros(ntime, 1);
Max_M_eig = zeros(ntime, 1);
Max_M_inv_eig = zeros(ntime, 1);
Min_M_eig = zeros(ntime, 1);
Min_M_inv_eig = zeros(ntime, 1);

time1 = tic;

last_saved_step = 0;
local_save_qn_step(save_dir, last_saved_step, qn, p, n, Length, dt, 'pressure_correction');
% tic;

% =====================================================================
% Give the matrix A^-1 to calculate the precondition matrix function.
% =====================================================================

% 初始化，将向量变为矩阵
qn1_mat(:) = qn(1:8:end);
qn2_mat(:) = qn(2:8:end);
qn3_mat(:) = qn(3:8:end);
qn4_mat(:) = qn(4:8:end);
qn5_mat(:) = qn(5:8:end);
vn1_mat(:) = qn(6:8:end);
vn2_mat(:) = qn(7:8:end);
vn3_mat(:) = qn(8:8:end);

%======================================================================
% Define the fft of qn.
%======================================================================

qn1_fft = fft2(qn1_mat);
qn2_fft = fft2(qn2_mat);
qn3_fft = fft2(qn3_mat);
qn4_fft = fft2(qn4_mat);
qn5_fft = fft2(qn5_mat);
vn1_fft = fft2(vn1_mat);
vn2_fft = fft2(vn2_mat);
vn3_fft = fft2(vn3_mat);

%======================================================================
% Define the partial derivative of qn with respect to x.
%======================================================================
qn1_x_m = real(ifft2(qn1_fft .* J1 * 1i));
qn2_x_m = real(ifft2(qn2_fft .* J1 * 1i));
qn3_x_m = real(ifft2(qn3_fft .* J1 * 1i));
qn4_x_m = real(ifft2(qn4_fft .* J1 * 1i));
qn5_x_m = real(ifft2(qn5_fft .* J1 * 1i));
vn1_x_m = real(ifft2(vn1_fft .* J1 * 1i));
vn2_x_m = real(ifft2(vn2_fft .* J1 * 1i));
vn3_x_m = real(ifft2(vn3_fft .* J1 * 1i));
qn_x(1:8:end) = qn1_x_m(:); qn_x(2:8:end) = qn2_x_m(:);
qn_x(3:8:end) = qn3_x_m(:); qn_x(4:8:end) = qn4_x_m(:);
qn_x(5:8:end) = qn5_x_m(:); qn_x(6:8:end) = vn1_x_m(:);
qn_x(7:8:end) = vn2_x_m(:); qn_x(8:8:end) = vn3_x_m(:);

%======================================================================
% Define the partial derivative of qn with respect to x.
%======================================================================
qn1_y_m = real(ifft2(qn1_fft .* J2 * 1i));
qn2_y_m = real(ifft2(qn2_fft .* J2 * 1i));
qn3_y_m = real(ifft2(qn3_fft .* J2 * 1i));
qn4_y_m = real(ifft2(qn4_fft .* J2 * 1i));
qn5_y_m = real(ifft2(qn5_fft .* J2 * 1i));
vn1_y_m = real(ifft2(vn1_fft .* J2 * 1i));
vn2_y_m = real(ifft2(vn2_fft .* J2 * 1i));
vn3_y_m = real(ifft2(vn3_fft .* J2 * 1i));
qn_y(1:8:end) = qn1_y_m(:); qn_y(2:8:end) = qn2_y_m(:);
qn_y(3:8:end) = qn3_y_m(:); qn_y(4:8:end) = qn4_y_m(:);
qn_y(5:8:end) = qn5_y_m(:); qn_y(6:8:end) = vn1_y_m(:);
qn_y(7:8:end) = vn2_y_m(:); qn_y(8:8:end) = vn3_y_m(:);

%======================================================================
% Initialize variables and assign values.
% Calculate the eigenvalues and eigenvector of Q2tensor, stored in
% mesh_eigenvalue and mesh_eigenvector.
%======================================================================
% Q2tensor = cell(n+1,n+1);
% mesh_eigenvalue = cell(n+1,n+1);
% mesh_eigenvector = cell(n+1,n+1);
[Q2tensor, mesh_eigenvalue, mesh_eigenvector] = Eigenvector(qn, n);

% ============================================W=========================
% 下面开始计算现在系统的总能量。
% =====================================================================

Energy_system(1) = TotalEnergy(qn, qn_x, qn_y, n, Length, c02, c21, c22, c24, rhos);
fprintf('Energy for %d iteration is: %.9f. \n', 1, Energy_system(1));

% =====================================================================
% 开始迭代
% =====================================================================
nmax = 100; %牛顿迭代法的最大迭代次数
startup_dt_max = 5e-3;

% [qnn, newton_iteration, gmres_iteration, a0] = Qtensor_flow2D_step_fd(qn, ...
%     mesh_eigenvalue, mesh_eigenvector, n, nmax, dt, Length, c02, c21, c22, c24, A_inv, a0, j);
[qnn, p, newton_iteration, gmres_iteration, a0, M_eig, M_inv_eig, startup_substeps] = ...
    local_first_order_startup(qn, p, mesh_eigenvalue, mesh_eigenvector, ...
    n, nmax, dt, Length, c02, c21, c22, c24, a0, rhos, eta, startup_dt_max);

nnewton(1) = newton_iteration;
ngmres(1) = gmres_iteration;
qmax(1) = max(qnn(:));
qmin(1) = min(qnn(:));

Max_M_eig(1) = max(M_eig);
Max_M_inv_eig(1) = max(M_inv_eig);
Min_M_eig(1) = min(M_eig);
Min_M_inv_eig(1) = min(M_inv_eig);

last_saved_step = 1;
q_final = qnn;
local_save_qn_step(save_dir, last_saved_step, qnn, p, n, Length, dt, 'pressure_correction');

for j = 2:ntime
    qnn_x = zeros(8 * n * n, 1);
qnn_y = zeros(8 * n * n, 1);

qnn1_mat = zeros(n, n);
qnn2_mat = zeros(n, n);
qnn3_mat = zeros(n, n);
qnn4_mat = zeros(n, n);
qnn5_mat = zeros(n, n);
vnn1_mat = zeros(n, n);
vnn2_mat = zeros(n, n);
vnn3_mat = zeros(n, n);
    % tic;

    % =====================================================================
    % Give the matrix A^-1 to calculate the precondition matrix function.
    % =====================================================================

    % 初始化，将向量变为矩阵
    qnn1_mat(:) = qnn(1:8:end);
    qnn2_mat(:) = qnn(2:8:end);
    qnn3_mat(:) = qnn(3:8:end);
    qnn4_mat(:) = qnn(4:8:end);
    qnn5_mat(:) = qnn(5:8:end);
    vnn1_mat(:) = qnn(6:8:end);
    vnn2_mat(:) = qnn(7:8:end);
    vnn3_mat(:) = qnn(8:8:end);

    %======================================================================
    % Define the fft of qn.
    %======================================================================

    qnn1_fft = fft2(qnn1_mat);
    qnn2_fft = fft2(qnn2_mat);
    qnn3_fft = fft2(qnn3_mat);
    qnn4_fft = fft2(qnn4_mat);
    qnn5_fft = fft2(qnn5_mat);
    vnn1_fft = fft2(vnn1_mat);
    vnn2_fft = fft2(vnn2_mat);
    vnn3_fft = fft2(vnn3_mat);

    %======================================================================
    % Define the partial derivative of qn with respect to x.
    %======================================================================
    qnn1_x_m = real(ifft2(qnn1_fft .* J1 * 1i));
    qnn2_x_m = real(ifft2(qnn2_fft .* J1 * 1i));
    qnn3_x_m = real(ifft2(qnn3_fft .* J1 * 1i));
    qnn4_x_m = real(ifft2(qnn4_fft .* J1 * 1i));
    qnn5_x_m = real(ifft2(qnn5_fft .* J1 * 1i));
    vnn1_x_m = real(ifft2(vnn1_fft .* J1 * 1i));
    vnn2_x_m = real(ifft2(vnn2_fft .* J1 * 1i));
    vnn3_x_m = real(ifft2(vnn3_fft .* J1 * 1i));
    qnn_x(1:8:end) = qnn1_x_m(:); qnn_x(2:8:end) = qnn2_x_m(:);
    qnn_x(3:8:end) = qnn3_x_m(:); qnn_x(4:8:end) = qnn4_x_m(:);
    qnn_x(5:8:end) = qnn5_x_m(:); qnn_x(6:8:end) = vnn1_x_m(:);
    qnn_x(7:8:end) = vnn2_x_m(:); qnn_x(8:8:end) = vnn3_x_m(:);

    %======================================================================
    % Define the partial derivative of qn with respect to x.
    %======================================================================
    qnn1_y_m = real(ifft2(qnn1_fft .* J2 * 1i));
    qnn2_y_m = real(ifft2(qnn2_fft .* J2 * 1i));
    qnn3_y_m = real(ifft2(qnn3_fft .* J2 * 1i));
    qnn4_y_m = real(ifft2(qnn4_fft .* J2 * 1i));
    qnn5_y_m = real(ifft2(qnn5_fft .* J2 * 1i));
    vnn1_y_m = real(ifft2(vnn1_fft .* J2 * 1i));
    vnn2_y_m = real(ifft2(vnn2_fft .* J2 * 1i));
    vnn3_y_m = real(ifft2(vnn3_fft .* J2 * 1i));
    qnn_y(1:8:end) = qnn1_y_m(:); qnn_y(2:8:end) = qnn2_y_m(:);
    qnn_y(3:8:end) = qnn3_y_m(:); qnn_y(4:8:end) = qnn4_y_m(:);
    qnn_y(5:8:end) = qnn5_y_m(:); qnn_y(6:8:end) = vnn1_y_m(:);
    qnn_y(7:8:end) = vnn2_y_m(:); qnn_y(8:8:end) = vnn3_y_m(:);

    %======================================================================
    % Initialize variables and assign values.
    % Calculate the eigenvalues and eigenvector of Q2tensor, stored in
    % mesh_eigenvalue and mesh_eigenvector.
    %======================================================================
    % Q2tensor = cell(n+1,n+1);
    % mesh_eigenvalue = cell(n+1,n+1);
    % mesh_eigenvector = cell(n+1,n+1);

    % ============================================W=========================
    % 下面开始计算现在系统的总能量。
    % =====================================================================

    Energy_system(j) = TotalEnergy(qnn, qnn_x, qnn_y, n, Length, c02, c21, c22, c24, rhos);
    fprintf('Energy for %d iteration is: %.9f. \n', j, Energy_system(j));

    % =====================================================================
    % 开始迭代
    % =====================================================================
    nmax = 100; %牛顿迭代法的最大迭代次数

    % [qnn, newton_iteration, gmres_iteration, a0] = Qtensor_flow2D_step_fd(qn, ...
    %     mesh_eigenvalue, mesh_eigenvector, n, nmax, dt, Length, c02, c21, c22, c24, A_inv, a0, j);
    [qnew, p, newton_iteration, gmres_iteration, a0, M_eig, M_inv_eig] = Qtensor_flow2D_2nd_step(qn, qnn, p, ...
        n, nmax, dt, Length, c02, c21, c22, c24, a0, j, rhos, eta);

    nnewton(j) = newton_iteration;
    ngmres(j) = gmres_iteration;
    qmax(j) = max(qnew(:));
    qmin(j) = min(qnew(:));

    Max_M_eig(j) = max(M_eig);
    Max_M_inv_eig(j) = max(M_inv_eig);
    Min_M_eig(j) = min(M_eig);
    Min_M_inv_eig(j) = min(M_inv_eig);

    last_saved_step = j;
    q_final = qnew;
    local_save_qn_step(save_dir, last_saved_step, qnew, p, n, Length, dt, 'pressure_correction');

    if norm(qnew - qnn) / norm(qnn) < 1e-6
        fprintf("系统已经稳定")
        break;
    end

    qn = qnn;
    qnn = qnew;

end

total_time = toc(time1);

% -------------------------------------------------------------------------
% Analysis output: expose metadata and final state. Full trajectories are
% stored on disk as qn_*.mat files instead of being accumulated in memory.
% -------------------------------------------------------------------------
result = struct();
result.q_final = q_final;
result.p_final = p;
result.energy_hist = Energy_system(1:min(numel(Energy_system), max(1, last_saved_step)));
result.newton_hist = nnewton(1:min(numel(nnewton), max(1,last_saved_step)));
result.gmres_hist = ngmres(1:min(numel(ngmres), max(1,last_saved_step)));
result.total_time = total_time;
result.save_dir = save_dir;
result.saved_step_count = last_saved_step + 1;
result.startup_substeps = startup_substeps;
result.config = struct('n', n, 'Length', Length, 'time', time, 'ntime', ntime, ...
    'dt', dt, 'c02', c02, 'c21', c21, 'c22', c22, 'c24', c24, ...
    'rhos', rhos, 'eta', eta, 'startup_dt_max', startup_dt_max);
save('qtflow_pressure_correction_result.mat', 'result', 'n', 'Length');

fprintf('\nAnalysis data saved to qtflow_pressure_correction_result.mat\n');
fprintf('Step qn files saved in %s\n', save_dir);

fprintf('\n================ MATLAB Timing ================\n');
fprintf('Total time = %.6f seconds\n', total_time);
fprintf('ntime      = %d\n', ntime);
fprintf('Average time per step = %.6f seconds\n', total_time / ntime);
fprintf('================================================\n');

function local_save_qn_step(save_dir, step, q_state, p, n, Length, dt, scheme)
    qn = q_state;
    time_value = step * dt;
    filename = fullfile(save_dir, sprintf('qn_%06d.mat', step));
    save(filename, 'qn', 'p', 'step', 'time_value', 'n', 'Length', 'dt', 'scheme');
end

function [q_out, p_out, total_newton, total_gmres, a_out, M_eig, M_inv_eig, substeps_used] = ...
        local_first_order_startup(q_initial, p_initial, mesh_eigenvalue, mesh_eigenvector, ...
        n, nmax, dt, Length, c02, c21, c22, c24, a_initial, rhos, eta, startup_dt_max)
    min_substeps = max(1, ceil(dt / startup_dt_max));
    substep_candidates = min_substeps * 2 .^ (0:6);
    last_error = [];

    for candidate_id = 1:numel(substep_candidates)
        substeps = substep_candidates(candidate_id);
        sub_dt = dt / substeps;
        q_sub = q_initial;
        p_sub = p_initial;
        a_sub = a_initial;
        total_newton = 0;
        total_gmres = 0;
        M_eig = [];
        M_inv_eig = [];

        fprintf('First-order startup: trying %d internal substep(s), sub_dt = %.16e.\n', ...
            substeps, sub_dt);

        try
            for substep = 1:substeps
                if substep == 1
                    step_mesh_eigenvalue = mesh_eigenvalue;
                    step_mesh_eigenvector = mesh_eigenvector;
                else
                    [~, step_mesh_eigenvalue, step_mesh_eigenvector] = Eigenvector(q_sub, n);
                end

                [q_sub, p_sub, newton_iteration, gmres_iteration, a_sub, M_eig, M_inv_eig] = ...
                    Qtensor_flow2D_step_fd(q_sub, p_sub, step_mesh_eigenvalue, ...
                    step_mesh_eigenvector, n, nmax, sub_dt, Length, c02, c21, c22, ...
                    c24, a_sub, substep, rhos, eta);

                total_newton = total_newton + newton_iteration;
                total_gmres = total_gmres + gmres_iteration;
            end

            q_out = q_sub;
            p_out = p_sub;
            a_out = a_sub;
            substeps_used = substeps;
            fprintf('First-order startup accepted %d internal substep(s).\n', substeps_used);
            return
        catch ME
            last_error = ME;
            fprintf('First-order startup failed with %d internal substep(s): %s\n', ...
                substeps, ME.message);
        end
    end

    rethrow(last_error);
end
