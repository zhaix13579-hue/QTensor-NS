#pragma once

#include <Eigen/Dense>

#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace qtflow {

using Vec = Eigen::VectorXd;
using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using Mat3 = Eigen::Matrix3d;
using Mat5 = Eigen::Matrix<double, 5, 5>;
using Vec3 = Eigen::Vector3d;
using Vec5 = Eigen::Matrix<double, 5, 1>;

struct Params {
    int n = 32;
    double length = 2.0;
    double dt = 5.0e-4;
    double c02 = 20.0;
    double c21 = 1.6;
    double c22 = 2.0;
    double c24 = 1.5;
    double rhos = 1.0;
    double eta = 1.0;
    int newton_max = 100;
    int gmres_max_cap = 5000;
};

struct InitialOptions {
    std::string profile = "annihilation_pair";
    double s0 = std::numeric_limits<double>::quiet_NaN();
    double flow_amp = std::numeric_limits<double>::quiet_NaN();
    double theta0 = 3.141592653589793238462643383279502884 / 6.0;
    double core = std::numeric_limits<double>::quiet_NaN();
    std::string flow = "default";
};

struct InitialInfo {
    std::string profile;
    double q_lambda_min = 0.0;
    double q_lambda_max = 0.0;
    double min_eig_q_plus_i_over_3 = 0.0;
    double min_eig_i_over_3_minus_q_over_2 = 0.0;
    bool admissible_for_quasi_entropy = false;
    double max_speed = 0.0;
    double divergence_linf = 0.0;
};

struct StatePressure {
    Vec q;
    Vec p;
    InitialInfo info;
};

struct BlockField {
    int n = 0;
    std::vector<Mat5> blocks;

    int size() const { return static_cast<int>(blocks.size()); }
    bool empty() const { return blocks.empty(); }
};

struct Closure {
    BlockField M;
    BlockField M_inv;
    BlockField m4P;
    BlockField Q4;
    std::vector<Vec3> a_now;
    Vec M_eig;
    Vec M_inv_eig;
};

struct StepResult {
    Vec q;
    Vec p;
    int newton_iterations = 0;
    int gmres_iterations = 0;
    Closure closure;
};

struct GmresResult {
    Vec x;
    int flag = 1;
    double relres = 0.0;
    int outer_iterations = 0;
    int inner_iterations = 0;
    std::vector<double> resvec;
};

struct SolverHistoryEntry {
    int step = 0;
    double energy = 0.0;
    double q_norm = 0.0;
    double p_norm = 0.0;
    int newton_iterations = 0;
    int gmres_iterations = 0;
};

struct SolverRunResult {
    Vec q;
    Vec p;
    InitialInfo initial_info;
    std::vector<SolverHistoryEntry> history;
};

StatePressure initial_be_dirichlet(int n, double length, const InitialOptions& opts = {});
StatePressure initial_be_periodic(int n, double length, const InitialOptions& opts = {});

Vec spectral_x_derivative_state(const Vec& q, int n, double length);
Vec spectral_y_derivative_state(const Vec& q, int n, double length);

double total_energy(const Vec& q, const Vec& q_x, const Vec& q_y, const Params& params);

Closure build_closure_matrices(const Vec& q_bar, const std::vector<Vec3>& a_initial, int iter_time, const Params& params);

StepResult first_order_step(const Vec& q_old,
                            const Vec& p_old,
                            const Closure& closure,
                            const std::vector<Vec3>& a_initial,
                            int iter_time,
                            const Params& params);

StepResult second_order_step(const Vec& q_prev,
                             const Vec& q_cur,
                             const Vec& p_old,
                             const std::vector<Vec3>& a_initial,
                             int iter_time,
                             const Params& params);

GmresResult matlab_compatible_gmres(const std::function<Vec(const Vec&)>& A,
                                    const Vec& b,
                                    double tol,
                                    int max_iterations,
                                    const std::function<Vec(const Vec&)>& preconditioner);

SolverRunResult run_dirichlet_solver(const Params& params,
                                     const InitialOptions& opts,
                                     int ntime,
                                     double steady_relative_tol = 1.0e-6);

SolverRunResult run_periodic_solver(const Params& params,
                                    const InitialOptions& opts,
                                    int ntime,
                                    double steady_relative_tol = 1.0e-6);

}  // namespace qtflow
