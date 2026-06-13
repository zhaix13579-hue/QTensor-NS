#include "qtflow/qtflow.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

void write_vector(const std::string& path, const qtflow::Vec& v) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open " + path);
    }
    out << std::setprecision(17);
    for (int i = 0; i < v.size(); ++i) {
        out << v[i] << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: qtflow_export_state n dt nmax profile ntime out_prefix\n";
        return 2;
    }

    qtflow::Params params;
    params.n = std::stoi(argv[1]);
    params.length = 2.0 * 3.141592653589793238462643383279502884;
    params.dt = std::stod(argv[2]);
    params.newton_max = std::stoi(argv[3]);

    qtflow::InitialOptions opts;
    opts.profile = argv[4];
    opts.s0 = 0.52;
    opts.flow_amp = 0.0;
    opts.theta0 = 3.141592653589793238462643383279502884 / 6.0;

    int ntime = std::stoi(argv[5]);
    std::string prefix = argv[6];

    auto start = std::chrono::steady_clock::now();
    auto run = qtflow::run_periodic_solver(params, opts, ntime, 0.0);
    auto end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();

    write_vector(prefix + "_q.txt", run.q);
    write_vector(prefix + "_p.txt", run.p);

    std::ofstream meta(prefix + "_meta.txt");
    if (!meta) {
        throw std::runtime_error("failed to open " + prefix + "_meta.txt");
    }
    meta << std::setprecision(17);
    meta << "profile " << opts.profile << "\n";
    meta << "n " << params.n << "\n";
    meta << "dt " << params.dt << "\n";
    meta << "ntime " << ntime << "\n";
    meta << "elapsed_seconds " << elapsed << "\n";
    meta << "q_norm " << run.q.norm() << "\n";
    meta << "p_norm " << run.p.norm() << "\n";
    meta << "history_size " << run.history.size() << "\n";
    for (const auto& entry : run.history) {
        meta << "history "
             << entry.step << " "
             << entry.energy << " "
             << entry.q_norm << " "
             << entry.p_norm << " "
             << entry.newton_iterations << " "
             << entry.gmres_iterations << "\n";
    }

    std::cout << std::setprecision(17)
              << "elapsed_seconds " << elapsed << "\n"
              << "q_norm " << run.q.norm() << "\n"
              << "p_norm " << run.p.norm() << "\n";
    return 0;
}
