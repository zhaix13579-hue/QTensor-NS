#include "qtflow/qtflow.hpp"

#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    qtflow::Params params;
    params.n = argc > 1 ? std::stoi(argv[1]) : 4;
    params.length = 2.0 * 3.141592653589793238462643383279502884;
    params.dt = argc > 2 ? std::stod(argv[2]) : 1.0e-6;
    params.newton_max = argc > 3 ? std::stoi(argv[3]) : 3;

    qtflow::InitialOptions opts;
    opts.profile = argc > 4 ? argv[4] : "uniform_x";
    opts.s0 = 0.52;
    opts.flow_amp = 0.0;

    auto initial = qtflow::initial_be_periodic(params.n, params.length, opts);
    auto qx = qtflow::spectral_x_derivative_state(initial.q, params.n, params.length);
    auto qy = qtflow::spectral_y_derivative_state(initial.q, params.n, params.length);
    double energy0 = qtflow::total_energy(initial.q, qx, qy, params);

    std::vector<qtflow::Vec3> a0(params.n * params.n, qtflow::Vec3::Zero());
    auto closure = qtflow::build_closure_matrices(initial.q, a0, 1, params);
    auto step = qtflow::first_order_step(initial.q, initial.p, closure, a0, 1, params);
    auto step2 = qtflow::second_order_step(initial.q, step.q, step.p, step.closure.a_now, 2, params);

    std::cout << std::setprecision(16);
    std::cout << "profile " << initial.info.profile << "\n";
    std::cout << "n " << params.n << "\n";
    std::cout << "dt " << params.dt << "\n";
    std::cout << "energy0 " << energy0 << "\n";
    std::cout << "q_norm0 " << initial.q.norm() << "\n";
    std::cout << "q_norm1 " << step.q.norm() << "\n";
    std::cout << "p_norm1 " << step.p.norm() << "\n";
    std::cout << "q_norm2 " << step2.q.norm() << "\n";
    std::cout << "p_norm2 " << step2.p.norm() << "\n";
    std::cout << "startup_newton_iterations " << step.newton_iterations << "\n";
    std::cout << "startup_gmres_iterations " << step.gmres_iterations << "\n";
    std::cout << "second_newton_iterations " << step2.newton_iterations << "\n";
    std::cout << "second_gmres_iterations " << step2.gmres_iterations << "\n";
    std::cout << "admissible " << static_cast<int>(initial.info.admissible_for_quasi_entropy) << "\n";
    if (argc > 5) {
        int ntime = std::stoi(argv[5]);
        auto run = qtflow::run_periodic_solver(params, opts, ntime);
        const auto& last = run.history.back();
        std::cout << "run_history_size " << run.history.size() << "\n";
        std::cout << "run_final_step " << last.step << "\n";
        std::cout << "run_final_energy " << last.energy << "\n";
        std::cout << "run_final_q_norm " << run.q.norm() << "\n";
        std::cout << "run_final_p_norm " << run.p.norm() << "\n";
    }
    return 0;
}
