#include "qtflow/qtflow.hpp"

#include <fftw3.h>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace qtflow {
namespace {

using C = std::complex<double>;
using CMat = Eigen::Matrix<C, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using Arr = Eigen::ArrayXd;

constexpr double pi = 3.141592653589793238462643383279502884;

int state_index(int point, int comp) { return 8 * point + comp; }
int q_index(int point, int comp) { return 5 * point + comp; }
int v_index(int point, int comp) { return 3 * point + comp; }

std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

double choose_value(double user, double fallback) {
    return std::isnan(user) ? fallback : user;
}

std::vector<double> fourier_k(int n, double length) {
    if (n % 2 != 0) {
        throw std::runtime_error("spectral_grid assumes n is even.");
    }
    std::vector<double> k(n);
    for (int i = 0; i <= n / 2; ++i) {
        k[i] = static_cast<double>(i) * (2.0 * pi / length);
    }
    for (int i = n / 2 + 1; i < n; ++i) {
        k[i] = static_cast<double>(i - n) * (2.0 * pi / length);
    }
    return k;
}

struct Grid {
    Mat J1;
    Mat J2;
    Mat K2;
};

Grid spectral_grid_cpp(int n, double length) {
    auto k = fourier_k(n, length);
    Grid g{Mat(n, n), Mat(n, n), Mat(n, n)};
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            g.J1(row, col) = k[col];
            g.J2(row, col) = k[row];
            g.K2(row, col) = g.J1(row, col) * g.J1(row, col) + g.J2(row, col) * g.J2(row, col);
        }
    }
    return g;
}

struct LegendreGrid {
    Vec x;
    Vec w;
    Mat D;
    Mat D2;
};

Mat barycentric_diff_matrix(const Vec& x) {
    const int n = static_cast<int>(x.size());
    Vec lambda = Vec::Ones(n);
    for (int j = 0; j < n; ++j) {
        double prod = 1.0;
        for (int k = 0; k < n; ++k) {
            if (k != j) prod *= x[j] - x[k];
        }
        lambda[j] = 1.0 / prod;
    }

    Mat D = Mat::Zero(n, n);
    for (int i = 0; i < n; ++i) {
        double row_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            D(i, j) = lambda[j] / (lambda[i] * (x[i] - x[j]));
            row_sum += D(i, j);
        }
        D(i, i) = -row_sum;
    }
    return D;
}

LegendreGrid legendre_lobatto_grid_cpp(int n, double length) {
    if (n < 2) {
        throw std::runtime_error("legendre_lobatto_grid requires at least two nodes.");
    }
    const int N = n - 1;
    Vec xi(n);
    Vec w_ref(n);
    if (N == 1) {
        xi << -1.0, 1.0;
        w_ref << 1.0, 1.0;
    } else {
        for (int i = 0; i < n; ++i) {
            xi[i] = std::cos(pi * static_cast<double>(i) / static_cast<double>(N));
        }
        Vec xi_old = Vec::Constant(n, 2.0);
        Mat P = Mat::Zero(n, n);
        while ((xi - xi_old).cwiseAbs().maxCoeff() > 10.0 * std::numeric_limits<double>::epsilon()) {
            xi_old = xi;
            P.col(0).setOnes();
            P.col(1) = xi;
            for (int k = 2; k <= N; ++k) {
                P.col(k) = (((2 * k - 1) * xi.array() * P.col(k - 1).array())
                            - (k - 1) * P.col(k - 2).array()).matrix() / static_cast<double>(k);
            }
            xi = xi_old - ((xi.array() * P.col(N).array() - P.col(N - 1).array())
                           / (static_cast<double>(N) * P.col(N).array())).matrix();
        }
        Vec xi_flip(n);
        Vec PN(n);
        for (int i = 0; i < n; ++i) {
            xi_flip[i] = xi[n - 1 - i];
            PN[i] = P(n - 1 - i, N);
        }
        xi = xi_flip;
        w_ref = (2.0 / (static_cast<double>(N) * static_cast<double>(N + 1)) *
                 PN.array().square().inverse()).matrix();
    }

    LegendreGrid grid;
    grid.x = 0.5 * length * xi;
    grid.w = 0.5 * length * w_ref;
    grid.D = barycentric_diff_matrix(grid.x);
    grid.D2 = grid.D * grid.D;
    return grid;
}

const LegendreGrid& cached_legendre_grid(int n, double length) {
    static int cached_n = -1;
    static double cached_length = std::numeric_limits<double>::quiet_NaN();
    static LegendreGrid cached;
    if (cached_n != n || cached_length != length) {
        cached = legendre_lobatto_grid_cpp(n, length);
        cached_n = n;
        cached_length = length;
    }
    return cached;
}

bool is_boundary_point(int k, int n) {
    const int row = k % n;
    const int col = k / n;
    return row == 0 || row == n - 1 || col == 0 || col == n - 1;
}

void enforce_homogeneous_dirichlet_state_inplace(Vec& q, int n) {
    const int N = n * n;
    for (int k = 0; k < N; ++k) {
        if (!is_boundary_point(k, n)) continue;
        for (int c = 0; c < 8; ++c) q[state_index(k, c)] = 0.0;
    }
}

void enforce_homogeneous_dirichlet_pressure_inplace(Vec& p, int n) {
    const int N = n * n;
    for (int k = 0; k < N; ++k) {
        if (is_boundary_point(k, n)) p[k] = 0.0;
    }
}

void set_state_boundary_from(Vec& target, const Vec& source, int n) {
    const int N = n * n;
    for (int k = 0; k < N; ++k) {
        if (!is_boundary_point(k, n)) continue;
        for (int c = 0; c < 8; ++c) target[state_index(k, c)] = source[state_index(k, c)];
    }
}

void fft2_inplace(CMat& data, int sign) {
    const int n = static_cast<int>(data.rows());
    if (data.cols() != n) {
        throw std::runtime_error("fft2_inplace expects a square matrix.");
    }

    fftw_complex* in = fftw_alloc_complex(n);
    fftw_complex* out = fftw_alloc_complex(n);
    if (!in || !out) {
        fftw_free(in);
        fftw_free(out);
        throw std::runtime_error("fftw_alloc_complex failed.");
    }
    fftw_plan plan = fftw_plan_dft_1d(
        n,
        in,
        out,
        sign,
        FFTW_ESTIMATE);
    if (!plan) {
        fftw_free(in);
        fftw_free(out);
        throw std::runtime_error("fftw_plan_dft_1d failed.");
    }

    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            in[row][0] = data(row, col).real();
            in[row][1] = data(row, col).imag();
        }
        fftw_execute(plan);
        for (int row = 0; row < n; ++row) data(row, col) = C(out[row][0], out[row][1]);
    }
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            in[col][0] = data(row, col).real();
            in[col][1] = data(row, col).imag();
        }
        fftw_execute(plan);
        for (int col = 0; col < n; ++col) data(row, col) = C(out[col][0], out[col][1]);
    }

    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);

    if (sign == FFTW_BACKWARD) {
        data.array() /= static_cast<double>(n * n);
    }
}

CMat fft2_real(const Mat& f) {
    CMat data = f.cast<C>();
    fft2_inplace(data, FFTW_FORWARD);
    return data;
}

Mat ifft2_real(CMat data) {
    fft2_inplace(data, FFTW_BACKWARD);
    return data.real();
}

CMat multiply_i_real(const CMat& fhat, const Mat& factor) {
    const int n = static_cast<int>(factor.rows());
    CMat out(n, n);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            out(row, col) = C(0.0, factor(row, col)) * fhat(row, col);
        }
    }
    return out;
}

CMat multiply_real(const CMat& fhat, const Mat& factor) {
    const int n = static_cast<int>(factor.rows());
    CMat out(n, n);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            out(row, col) = factor(row, col) * fhat(row, col);
        }
    }
    return out;
}

Vec mat_to_vec(const Mat& m) {
    return Eigen::Map<const Vec>(m.data(), m.size());
}

Mat vec_to_mat(const Vec& v, int n) {
    if (v.size() != n * n) {
        throw std::runtime_error("vec_to_mat length mismatch.");
    }
    return Eigen::Map<const Mat>(v.data(), n, n);
}

std::vector<Mat> state_to_fields(const Vec& q, int n, int components) {
    const int N = n * n;
    const int stride = components == 8 ? 8 : 5;
    if (q.size() != stride * N) {
        throw std::runtime_error("state_to_fields length mismatch.");
    }
    std::vector<Mat> fields(components, Mat::Zero(n, n));
    for (int k = 0; k < N; ++k) {
        const int row = k % n;
        const int col = k / n;
        for (int c = 0; c < components; ++c) {
            fields[c](row, col) = q[stride * k + c];
        }
    }
    return fields;
}

Vec fields_to_interleaved(const std::vector<Mat>& fields) {
    if (fields.empty()) return Vec();
    const int n = static_cast<int>(fields[0].rows());
    const int N = n * n;
    const int components = static_cast<int>(fields.size());
    Vec out(components * N);
    for (int k = 0; k < N; ++k) {
        const int row = k % n;
        const int col = k / n;
        for (int c = 0; c < components; ++c) {
            out[components * k + c] = fields[c](row, col);
        }
    }
    return out;
}

Vec q_only_from_state(const Vec& state, int n) {
    const int N = n * n;
    Vec q(5 * N);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) q[q_index(k, c)] = state[state_index(k, c)];
    }
    return q;
}

Vec velocity_from_state(const Vec& state, int n) {
    const int N = n * n;
    Vec v(3 * N);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 3; ++c) v[v_index(k, c)] = state[state_index(k, 5 + c)];
    }
    return v;
}

struct DerivSet {
    std::vector<Vec> val;
    std::vector<Vec> x;
    std::vector<Vec> y;
    std::vector<Vec> xx;
    std::vector<Vec> xy;
    std::vector<Vec> yy;
};

DerivSet derivatives_for_fields(const std::vector<Mat>& fields, int n, double length, bool second) {
    const LegendreGrid& g = cached_legendre_grid(n, length);
    DerivSet d;
    const int cnum = static_cast<int>(fields.size());
    d.val.resize(cnum);
    d.x.resize(cnum);
    d.y.resize(cnum);
    if (second) {
        d.xx.resize(cnum);
        d.xy.resize(cnum);
        d.yy.resize(cnum);
    }
    for (int c = 0; c < cnum; ++c) {
        if (fields[c].rows() != n || fields[c].cols() != n) {
            throw std::runtime_error("derivatives_for_fields expects n-by-n fields.");
        }
        const Mat& A = fields[c];
        d.val[c] = mat_to_vec(fields[c]);
        d.x[c] = mat_to_vec(A * g.D.transpose());
        d.y[c] = mat_to_vec(g.D * A);
        if (second) {
            d.xx[c] = mat_to_vec(A * g.D2.transpose());
            d.xy[c] = mat_to_vec(g.D * A * g.D.transpose());
            d.yy[c] = mat_to_vec(g.D2 * A);
        }
    }
    return d;
}

DerivSet derivatives_for_interleaved(const Vec& q, int n, double length, int components, bool second) {
    return derivatives_for_fields(state_to_fields(q, n, components), n, length, second);
}

Vec blockmul5(const BlockField& A, const Vec& x) {
    const int N = A.size();
    if (x.size() != 5 * N) {
        throw std::runtime_error("blockmul5 vector length mismatch.");
    }
    Vec y = Vec::Zero(5 * N);
    for (int k = 0; k < N; ++k) {
        Eigen::Map<const Vec5> xk(x.data() + 5 * k);
        Eigen::Map<Vec5> yk(y.data() + 5 * k);
        yk = A.blocks[k] * xk;
    }
    return y;
}

Vec block_preconditioner(const Vec& be, const BlockField& M_inv, double rhos) {
    const int N = M_inv.size();
    Vec z = be;
    Vec qpart(5 * N);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) qpart[q_index(k, c)] = be[state_index(k, c)];
    }
    Vec qz = blockmul5(M_inv, qpart);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) z[state_index(k, c)] = qz[q_index(k, c)];
        for (int c = 0; c < 3; ++c) z[state_index(k, 5 + c)] = be[state_index(k, 5 + c)] / rhos;
    }
    return z;
}

std::vector<Vec> block_entries_as_fields(const BlockField& B, int row_count = 5, int col_count = 5) {
    const int N = B.size();
    std::vector<Vec> out(row_count * col_count, Vec(N));
    for (int k = 0; k < N; ++k) {
        for (int r = 0; r < row_count; ++r) {
            for (int c = 0; c < col_count; ++c) {
                out[r * col_count + c][k] = B.blocks[k](r, c);
            }
        }
    }
    return out;
}

std::vector<Mat> vec_fields_to_mats(const std::vector<Vec>& vecs, int n) {
    std::vector<Mat> mats(vecs.size());
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        mats[i] = vec_to_mat(vecs[i], n);
    }
    return mats;
}

std::vector<Mat5> basis_matrices() {
    std::vector<Mat5> X(6, Mat5::Zero());
    X[0].diagonal() << -9.0, -3.0, -12.0, -12.0, -12.0;
    X[1].diagonal() << -1.5, 0.5, -1.0, -1.0, 2.0;
    X[2](0, 1) = 1.5; X[2](1, 0) = 1.5; X[2](2, 2) = -3.0; X[2](3, 3) = 3.0;
    X[3].diagonal() << 18.0 / 35.0, 1.0 / 35.0, -16.0 / 35.0, -16.0 / 35.0, 4.0 / 35.0;
    X[4](0, 0) = 27.0 / 140.0; X[4](0, 1) = -3.0 / 28.0; X[4](1, 0) = -3.0 / 28.0;
    X[4](1, 1) = 19.0 / 140.0; X[4](2, 2) = -16.0 / 35.0; X[4](3, 3) = 4.0 / 35.0; X[4](4, 4) = -16.0 / 35.0;
    X[5](0, 0) = -9.0 / 35.0; X[5](0, 1) = 3.0 / 28.0; X[5](1, 0) = 3.0 / 28.0;
    X[5](1, 1) = -1.0 / 70.0; X[5](2, 2) = 18.0 / 35.0; X[5](3, 3) = -2.0 / 35.0; X[5](4, 4) = -2.0 / 35.0;
    return X;
}

struct Entropy4Result {
    double value = 0.0;
    Vec3 grad = Vec3::Zero();
    bool positive = false;
};

Entropy4Result quasi_entropy4(const Vec3& a, double s, double b) {
    const auto X = basis_matrices();
    const double a1 = a[0], a2 = a[1], a3 = a[2];
    const double W1[3] = {(2.0 * s + 1.0) / 3.0, (1.0 - s + 3.0 * b) / 3.0, (1.0 - s - 3.0 * b) / 3.0};
    const double W2[3] = {(1.0 - s) / 3.0, (2.0 + s - 3.0 * b) / 6.0, (2.0 + s + 3.0 * b) / 6.0};
    const double T[3] = {-b, 0.5 * (s + b), 0.5 * (b - s)};

    Mat5 PR = a1 * X[3] + a2 * X[4] + a3 * X[5];
    Mat5 R1 = -1.0 / 45.0 * X[0] - 4.0 / 21.0 * (s * X[1] + b * X[2]) + PR;
    Mat5 R3 = -1.0 / 15.0 * X[0] + 4.0 / 7.0 * (s * X[1] + b * X[2]) + 0.5 * PR;
    Mat5 R4 = -1.0 / 60.0 * X[0] - 1.0 / 14.0 * (s * X[1] + b * X[2]) - 0.5 * PR;

    double Block_R22 = R1(1, 1) - b * b;
    double Block_R12 = R1(0, 1) - s * b;
    double Block_1 = R1(0, 0) - s * s;
    double Block_2 = (R1(0, 0) - s * s) * (R1(1, 1) - b * b) - std::pow(R1(0, 1) - s * b, 2);
    double Block_3 = R3(0, 0) * R3(1, 1) - R3(0, 1) * R3(0, 1);
    double Block_4 = W2[0] * R4(4, 4) - T[0] * T[0];
    double Block_5 = W2[2] * R4(2, 2) - T[2] * T[2];
    double Block_6 = R4(0, 0) * R4(1, 1) - R4(0, 1) * R4(0, 1);
    double Block_7 = W2[1] * R4(3, 3) - T[1] * T[1];

    const double tests[] = {
        Block_1, Block_2, R1(2, 2), R1(3, 3), R1(4, 4), R3(0, 0), Block_3,
        R3(2, 2), R3(3, 3), R3(4, 4), W1[0], W1[1], W1[2], W2[0], Block_4,
        W2[2], Block_5, W2[1], Block_6, Block_7
    };
    for (double v : tests) {
        if (!(v > 0.0)) {
            return {};
        }
    }

    Entropy4Result out;
    out.positive = true;
    const double DP_1 = 1.0 / Block_2;
    const double DP_2 = 1.0 / Block_3;
    const double DP_3 = 1.0 / Block_6;
    const double DP_4 = 1.0 / R1(2, 2) + 1.0 / R3(2, 2);
    const double DP_5 = 1.0 / R1(3, 3) + 1.0 / R3(3, 3);
    const double DP_6 = 1.0 / R1(4, 4) + 1.0 / R3(4, 4);
    const double DP_7 = W2[0] / Block_4;
    const double DP_8 = W2[1] / Block_7;
    const double DP_9 = W2[2] / Block_5;

    out.value = -std::log(Block_2) - 2.0 * std::log(Block_3) - 2.0 * std::log(Block_6)
        - (std::log(R1(2, 2)) + std::log(R1(3, 3)) + std::log(R1(4, 4))
           + 2.0 * (std::log(R3(2, 2)) + std::log(R3(3, 3)) + std::log(R3(4, 4))))
        - 2.0 * std::log(Block_4) - 2.0 * std::log(Block_7) - 2.0 * std::log(Block_5)
        - std::log(W1[0]) - std::log(W1[1]) - std::log(W1[2])
        + 10.0 * std::log(6.0) + std::log(1024.0);

    out.grad[0] = -DP_1 * (18.0 / 35.0 * Block_R22 + 1.0 / 35.0 * Block_1)
        - 2.0 * DP_2 * (1.0 / 70.0 * R3(0, 0) + 9.0 / 35.0 * R3(1, 1))
        + 2.0 * DP_3 * (1.0 / 70.0 * R4(0, 0) + 9.0 / 35.0 * R4(1, 1))
        + 16.0 / 35.0 * (DP_4 + DP_5) - 4.0 / 35.0 * DP_6
        + 4.0 / 35.0 * DP_7 - 16.0 / 35.0 * DP_8 - 16.0 / 35.0 * DP_9;

    out.grad[1] = -DP_1 * (27.0 / 140.0 * Block_R22 + 19.0 / 140.0 * Block_1 + 3.0 / 14.0 * Block_R12)
        - 2.0 * DP_2 * (19.0 / 280.0 * R3(0, 0) + 27.0 / 280.0 * R3(1, 1) + 3.0 / 28.0 * R3(0, 1))
        + 2.0 * DP_3 * (19.0 / 280.0 * R4(0, 0) + 27.0 / 280.0 * R4(1, 1) + 3.0 / 28.0 * R4(0, 1))
        + 16.0 / 35.0 * (DP_4 + DP_6) - 4.0 / 35.0 * DP_5
        - 16.0 / 35.0 * DP_7 + 4.0 / 35.0 * DP_8 - 16.0 / 35.0 * DP_9;

    out.grad[2] = DP_1 * (9.0 / 35.0 * Block_R22 + 1.0 / 70.0 * Block_1 + 3.0 / 14.0 * Block_R12)
        + 2.0 * DP_2 * (1.0 / 140.0 * R3(0, 0) + 9.0 / 70.0 * R3(1, 1) + 3.0 / 28.0 * R3(0, 1))
        - 2.0 * DP_3 * (1.0 / 140.0 * R4(0, 0) + 9.0 / 70.0 * R4(1, 1) + 3.0 / 28.0 * R4(0, 1))
        + 2.0 / 35.0 * (DP_5 + DP_6) - 18.0 / 35.0 * DP_4
        - 2.0 / 35.0 * DP_7 - 2.0 / 35.0 * DP_8 + 18.0 / 35.0 * DP_9;

    return out;
}

double line_search(const std::function<double(double)>& phi,
                   const std::function<double(double)>& dif,
                   const std::function<bool(double)>& mark);

Vec3 bfgs(Vec3 a0, int max_iteration, double tol, double s, double b) {
    int k = 0;
    Vec3 a = a0;
    Mat3 Hessian = Mat3::Identity();
    auto qe = quasi_entropy4(a, s, b);
    if (!qe.positive) {
        throw std::runtime_error("bfgs initial point is not positive definite.");
    }
    Vec3 grad = qe.grad;

    while (grad.norm() > tol && k < max_iteration) {
        Vec3 dir = -Hessian * grad;
        auto phi = [&](double alpha) { return quasi_entropy4(a + alpha * dir, s, b).value; };
        auto diff = [&](double alpha) { return quasi_entropy4(a + alpha * dir, s, b).grad.dot(dir); };
        auto mark = [&](double alpha) { return quasi_entropy4(a + alpha * dir, s, b).positive; };
        double alpha = line_search(phi, diff, mark);
        Vec3 s_dir = alpha * dir;
        a += s_dir;
        Vec3 grad_new = quasi_entropy4(a, s, b).grad;
        Vec3 y = grad_new - grad;
        double ys = y.dot(s_dir);
        if (y.norm() < 1e-10 || ys <= 1e-10) {
            Hessian = Mat3::Identity();
        } else {
            Hessian = Hessian
                + (1.0 + (y.transpose() * Hessian * y)(0, 0) / ys) * (s_dir * s_dir.transpose()) / ys
                - (s_dir * y.transpose() * Hessian + Hessian * y * s_dir.transpose()) / ys;
            Hessian = 0.5 * (Hessian + Hessian.transpose()).eval();
        }
        grad = grad_new;
        ++k;
    }
    return a;
}

bool wolfe(double a, double rho, double sigma, double phia, double phi0, double difa, double dif0, double a0) {
    return phia - phi0 <= rho * (a - a0) * dif0 && difa >= sigma * dif0;
}

double min_interp_three(double a0, double a1, double a2, double p0, double p1, double p2, double d0, double d1, int tab) {
    Eigen::Matrix4d A;
    A << std::pow(a0, 3), a0 * a0, a0, 1.0,
         std::pow(a1, 3), a1 * a1, a1, 1.0,
         std::pow(a2, 3), a2 * a2, a2, 1.0,
         3.0 * (tab == 0 ? a0 * a0 : a1 * a1), 2.0 * (tab == 0 ? a0 : a1), 1.0, 0.0;
    Eigen::Vector4d rhs(p0, p1, p2, tab == 0 ? d0 : d1);
    Eigen::Vector4d coeff = A.fullPivLu().solve(rhs);
    double aa = coeff[0], bb = coeff[1], cc = coeff[2];
    return (-bb + std::sqrt(bb * bb - 3.0 * aa * cc)) / (3.0 * aa);
}

double min_interp_two(double a0, double a2, double p0, double p2, double d0, double d2) {
    Eigen::Matrix4d A;
    A << std::pow(a0, 3), a0 * a0, a0, 1.0,
         std::pow(a2, 3), a2 * a2, a2, 1.0,
         3.0 * a0 * a0, 2.0 * a0, 1.0, 0.0,
         3.0 * a2 * a2, 2.0 * a2, 1.0, 0.0;
    Eigen::Vector4d rhs(p0, p2, d0, d2);
    Eigen::Vector4d coeff = A.fullPivLu().solve(rhs);
    double aa = coeff[0], bb = coeff[1], cc = coeff[2];
    return (-bb + std::sqrt(bb * bb - 3.0 * aa * cc)) / (3.0 * aa);
}

double line_search(const std::function<double(double)>& phi,
                   const std::function<double(double)>& dif,
                   const std::function<bool(double)>& mark) {
    const double rho = 0.05;
    const double sigma = 0.9;
    double a0 = 0.0;
    double a2 = 2.0;
    while (!mark(a2)) {
        if (a2 < 1e-6) return 0.5 * (a0 + a2);
        a2 *= 0.5;
    }
    double a1 = 0.5 * (a0 + a2);
    double a = a1;
    double phi0 = phi(a0), phi1 = phi(a1), phi2 = phi(a2);
    double dif0 = dif(a0), dif1 = dif(a1), dif2 = dif(a2);
    if (wolfe(a1, rho, sigma, phi1, phi0, dif1, dif0, a0)) return a1;

    int flag = 4;
    if (a0 < a1 && a1 < a2 && phi0 > phi1 && phi2 > phi1) flag = 1;
    else if (a0 < a2 && phi0 < phi2 && dif0 < 0.0) flag = 2;
    else if (a0 < a2 && phi0 > phi2 && dif0 < 0.0 && dif2 > 0.0) flag = 3;
    else if (a0 < a2 && phi0 > phi2 && dif0 < 0.0 && dif2 < 0.0) flag = 4;

    int num = 0;
    while (num < 100 && std::abs(dif(a)) > 1e-12) {
        switch (flag) {
            case 0:
                return a;
            case 1: {
                const double eps = 1e-3;
                a = min_interp_three(a0, a1, a2, phi0, phi1, phi2, dif0, dif1, 0);
                if (std::abs(a - a1) < eps) {
                    a = min_interp_three(a0, a1, a2, phi0, phi1, phi2, dif0, dif1, 1);
                }
                double phia = phi(a), difa = dif(a);
                if (wolfe(a, rho, sigma, phia, phi0, difa, dif0, a0)) {
                    flag = 0;
                } else if (a < a1) {
                    if (phia > phi1) {
                        a0 = a; phi0 = phia; dif0 = difa;
                    } else {
                        a2 = a1; phi2 = phi1; dif2 = dif1;
                        a1 = a; phi1 = phia; dif1 = difa;
                    }
                } else {
                    if (phia > phi1) {
                        a2 = a; phi2 = phia; dif2 = difa;
                    } else {
                        a0 = a1; phi0 = phi1; dif0 = dif1;
                        a1 = a; phi1 = phia; dif1 = difa;
                    }
                }
                break;
            }
            case 2: {
                a1 = min_interp_two(a0, a2, phi0, phi2, dif0, dif2);
                phi1 = phi(a1); dif1 = dif(a1);
                if (wolfe(a1, rho, sigma, phi1, phi0, dif1, dif0, a0)) flag = 0;
                else if (phi1 < phi0 && phi1 < phi2) flag = 1;
                break;
            }
            case 3: {
                a1 = min_interp_two(a0, a2, phi0, phi2, dif0, dif2);
                phi1 = phi(a1); dif1 = dif(a1);
                if (wolfe(a1, rho, sigma, phi1, phi0, dif1, dif0, a0)) {
                    flag = 0;
                } else if (phi1 < phi0 && phi1 < phi2) {
                    flag = 1;
                } else if (dif1 > 0.0) {
                    flag = 3; a2 = a1; phi2 = phi1; dif2 = dif1;
                } else {
                    flag = 2; a0 = a1; phi0 = phi1; dif0 = dif1;
                }
                break;
            }
            case 4: {
                a1 = a2; phi1 = phi2; dif1 = dif2;
                double a_max_npd = -1.0;
                if (a_max_npd == -1.0) a2 *= 2.0;
                while (!mark(a2)) {
                    a_max_npd = a2;
                    a2 = 0.5 * (a1 + a_max_npd);
                }
                phi2 = phi(a2); dif2 = dif(a2);
                if (wolfe(a2, rho, sigma, phi2, phi0, dif2, dif0, a0)) flag = 0;
                else if (phi1 < phi2 && phi1 < phi0) flag = 1;
                else if (dif2 > 0.0) flag = 2;
                else flag = 4;
                a = a2;
                break;
            }
        }
        ++num;
    }
    return a;
}

Vec projection2qepsilon(Vec3 l, double epsilon) {
    l.array() -= l.mean();
    double bar1 = l[0] - l[2];
    double bar2 = l[1] - l[2];
    double bar3 = l[0] - l[1];
    double judge1 = -1.0 + 3.0 * epsilon;
    double judge2 = 1.0 - 3.0 * epsilon;
    double lower = judge1 / 3.0;
    double upper = 2.0 * judge2 / 3.0;
    Vec lambda = Vec::Constant(3, std::numeric_limits<double>::quiet_NaN());
    if (l[0] >= lower && l[1] >= lower && l[2] >= lower) {
        lambda[0] = l[0]; lambda[1] = l[1];
    } else if (judge1 <= bar1 && bar1 <= judge2 && l[1] <= lower) {
        lambda[0] = 0.5 * bar1 + judge2 / 6.0; lambda[1] = lower;
    } else if (judge1 <= bar2 && bar2 <= judge2 && l[0] <= lower) {
        lambda[0] = lower; lambda[1] = 0.5 * bar2 + judge2 / 6.0;
    } else if (l[2] <= lower && judge1 <= bar3 && bar3 <= judge2) {
        lambda[0] = 0.5 * bar3 + judge2 / 6.0; lambda[1] = -0.5 * bar3 + judge2 / 6.0;
    } else if (bar2 >= judge2 && bar3 <= judge1) {
        lambda[0] = lower; lambda[1] = upper;
    } else if (bar2 <= judge1 && bar1 <= judge1) {
        lambda[0] = lower; lambda[1] = lower;
    } else if (bar1 <= judge2 && bar3 >= judge2) {
        lambda[0] = upper; lambda[1] = lower;
    }
    if (!std::isfinite(lambda[0]) || !std::isfinite(lambda[1])) {
        throw std::runtime_error("Projection2Qepsilon: no case matched.");
    }
    lambda[2] = -lambda[0] - lambda[1];
    return lambda;
}

struct EigenData {
    std::vector<Mat3> eigenvectors;
    std::vector<Vec3> eigenvalues;
};

EigenData eigenvector_mesh(const Vec& qn, int n) {
    const int N = n * n;
    EigenData data;
    data.eigenvectors.resize(N);
    data.eigenvalues.resize(N);
    for (int k = 0; k < N; ++k) {
        double q1 = qn[state_index(k, 0)], q2 = qn[state_index(k, 1)], q3 = qn[state_index(k, 2)];
        double q4 = qn[state_index(k, 3)], q5 = qn[state_index(k, 4)];
        Mat3 Q;
        Q << 2.0 / 3.0 * q1, 0.5 * q3, 0.5 * q4,
             0.5 * q3, -1.0 / 3.0 * q1 + q2, 0.5 * q5,
             0.5 * q4, 0.5 * q5, -1.0 / 3.0 * q1 - q2;
        Eigen::SelfAdjointEigenSolver<Mat3> solver(Q);
        if (solver.info() != Eigen::Success) throw std::runtime_error("eigen decomposition failed.");
        Vec3 vals = solver.eigenvalues();
        Mat3 vecs = solver.eigenvectors();
        std::array<int, 3> order{0, 1, 2};
        std::sort(order.begin(), order.end(), [&](int a, int b) { return vals[a] > vals[b]; });
        Vec3 sorted_vals;
        Mat3 sorted_vecs;
        for (int j = 0; j < 3; ++j) {
            sorted_vals[j] = vals[order[j]];
            sorted_vecs.col(j) = vecs.col(order[j]);
        }
        data.eigenvalues[k] = sorted_vals;
        data.eigenvectors[k] = sorted_vecs;
    }
    return data;
}

struct M4Result {
    Mat5 M = Mat5::Identity();
    Mat5 M_inv = Mat5::Identity();
    Mat5 m4P = Mat5::Zero();
    Mat5 Q4 = Mat5::Zero();
    Vec3 a_now = Vec3::Zero();
};

M4Result m4tensor_q(const Vec3& eigenvalues, const Mat3& eigenvector, const Vec3& a_i, int iter_time) {
    Vec3 n1 = eigenvector.col(0);
    Vec3 n2 = eigenvector.col(1);
    Vec3 n3 = eigenvector.col(2);
    double lambda1 = eigenvalues[0], lambda2 = eigenvalues[1], lambda3 = eigenvalues[2];
    M4Result out;
    out.a_now = a_i;
    if (!(lambda1 > -1.0 / 3.0 && lambda1 < 2.0 / 3.0 &&
          lambda2 > -1.0 / 3.0 && lambda2 < 2.0 / 3.0 &&
          lambda3 > -1.0 / 3.0 && lambda3 < 2.0 / 3.0)) {
        return out;
    }

    double s = 1.5 * lambda1;
    double b = 0.5 * (lambda2 - lambda3);
    Vec3 a0;
    bool use_ai = false;
    if (iter_time != 1) {
        use_ai = quasi_entropy4(a_i, s, b).positive;
    }
    if (use_ai) {
        a0 = a_i;
    } else {
        double theta1 = 1.0 / 3.0 + lambda1;
        double theta2 = 1.0 / 3.0 + lambda2;
        double theta3 = 1.0 / 3.0 + lambda3;
        double min_theta = std::min({theta1, theta2, theta3});
        a0 << theta1 + theta3 - min_theta, theta2 + theta3 - min_theta, 2.0 * theta3 - min_theta;
    }

    Vec3 a = bfgs(a0, 100, 1.0e-6, s, b);

    Mat5 V = Mat5::Zero();
    V(0, 0) = n1(0) * n1(0) - 1.0 / 3.0;
    V(0, 1) = n1(1) * n1(1) - n1(2) * n1(2);
    V(0, 2) = n1(0) * n1(1);
    V(0, 3) = n1(0) * n1(2);
    V(0, 4) = n1(1) * n1(2);
    V(1, 0) = n2(0) * n2(0) - n3(0) * n3(0);
    V(1, 1) = n2(1) * n2(1) - n2(2) * n2(2) - n3(1) * n3(1) + n3(2) * n3(2);
    V(1, 2) = n2(0) * n2(1) - n3(0) * n3(1);
    V(1, 3) = n2(0) * n2(2) - n3(0) * n3(2);
    V(1, 4) = n2(1) * n2(2) - n3(1) * n3(2);
    V(2, 0) = n1(0) * n2(0);
    V(2, 1) = n1(1) * n2(1) - n1(2) * n2(2);
    V(2, 2) = 0.5 * (n1(0) * n2(1) + n1(1) * n2(0));
    V(2, 3) = 0.5 * (n1(0) * n2(2) + n1(2) * n2(0));
    V(2, 4) = 0.5 * (n1(1) * n2(2) + n1(2) * n2(1));
    V(3, 0) = n1(0) * n3(0);
    V(3, 1) = n1(1) * n3(1) - n1(2) * n3(2);
    V(3, 2) = 0.5 * (n1(0) * n3(1) + n1(1) * n3(0));
    V(3, 3) = 0.5 * (n1(0) * n3(2) + n1(2) * n3(0));
    V(3, 4) = 0.5 * (n1(1) * n3(2) + n1(2) * n3(1));
    V(4, 0) = n2(0) * n3(0);
    V(4, 1) = n2(1) * n3(1) - n2(2) * n3(2);
    V(4, 2) = 0.5 * (n2(0) * n3(1) + n2(1) * n3(0));
    V(4, 3) = 0.5 * (n2(0) * n3(2) + n2(2) * n3(0));
    V(4, 4) = 0.5 * (n2(1) * n3(2) + n2(2) * n3(1));
    V.col(0) *= 1.5;
    V.col(1) *= 0.5;
    V.col(2) *= 2.0;
    V.col(3) *= 2.0;
    V.col(4) *= 2.0;

    const auto X = basis_matrices();
    out.Q4 = V.transpose() * (a[0] * X[3] + a[1] * X[4] + a[2] * X[5]) * V;
    out.m4P = 1.0 / 15.0 * X[0] + 2.0 * out.Q4;
    out.M = V.transpose() * (-2.0 / 15.0 * X[0] - 4.0 / 7.0 * (s * X[1] + b * X[2])) * V - 4.0 * out.Q4;
    out.M_inv = out.M.inverse();
    out.a_now = a;
    return out;
}

}  // namespace

StatePressure initial_be_dirichlet(int n, double length, const InitialOptions& opts) {
    const int N = n * n;
    const std::string profile = lower_copy(opts.profile.empty() ? "normal" : opts.profile);
    const LegendreGrid& grid = cached_legendre_grid(n, length);
    const double k0 = 2.0 * pi / length;
    const double x_left = -0.5 * length;
    const double y_left = -0.5 * length;
    const double theta0 = opts.theta0;
    const double s0 = choose_value(opts.s0, 0.45);
    double flow_amp = choose_value(opts.flow_amp, 0.03);
    const double core = choose_value(opts.core, 0.05 * length);

    Mat X(n, n), Y(n, n), sx(n, n), sy(n, n);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            X(row, col) = grid.x[col];
            Y(row, col) = grid.x[row];
            sx(row, col) = (X(row, col) - x_left) / length;
            sy(row, col) = (Y(row, col) - y_left) / length;
        }
    }

    Mat envelope = (pi * sx.array()).sin().matrix().cwiseProduct((pi * sy.array()).sin().matrix());
    for (int i = 0; i < envelope.size(); ++i) {
        if (std::abs(envelope.data()[i]) < 10.0 * std::numeric_limits<double>::epsilon()) {
            envelope.data()[i] = 0.0;
        }
    }
    Mat envelope2 = envelope.array().square().matrix();
    Mat S = Mat::Zero(n, n);
    Mat theta = Mat::Constant(n, n, theta0);
    Mat q1 = Mat::Zero(n, n), q2 = Mat::Zero(n, n), q3 = Mat::Zero(n, n);
    Mat q4 = Mat::Zero(n, n), q5 = Mat::Zero(n, n);
    bool direct_q = false;

    auto q_from_uniaxial = [&](const Mat& Sin, const Mat& theta_in) {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                const double c = std::cos(theta_in(row, col));
                const double s = std::sin(theta_in(row, col));
                const double Q11 = Sin(row, col) * (c * c - 1.0 / 3.0);
                const double Q22 = Sin(row, col) * (s * s - 1.0 / 3.0);
                const double Q12 = Sin(row, col) * c * s;
                q1(row, col) = 1.5 * Q11;
                q2(row, col) = Q22 + (1.0 / 3.0) * q1(row, col);
                q3(row, col) = 2.0 * Q12;
                q4(row, col) = 0.0;
                q5(row, col) = 0.0;
            }
        }
    };

    auto q_from_planar_phase = [&](const Mat& Sin, const Mat& phi) {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                const double c = std::cos(phi(row, col));
                const double s = std::sin(phi(row, col));
                const double Q11 = Sin(row, col) * (1.0 / 6.0 + 0.5 * c);
                const double Q22 = Sin(row, col) * (1.0 / 6.0 - 0.5 * c);
                const double Q12 = 0.5 * Sin(row, col) * s;
                q1(row, col) = 1.5 * Q11;
                q2(row, col) = Q22 + (1.0 / 3.0) * q1(row, col);
                q3(row, col) = 2.0 * Q12;
                q4(row, col) = 0.0;
                q5(row, col) = 0.0;
            }
        }
        direct_q = true;
    };

    auto fraction_to_domain = [&](double fx, double fy) {
        return std::pair<double, double>{-0.5 * length + fx * length,
                                         -0.5 * length + fy * length};
    };

    auto defect_phase_nonperiodic = [&](const std::vector<std::pair<double, double>>& centers,
                                        const std::vector<double>& charges) {
        Mat phi = Mat::Zero(n, n);
        for (std::size_t r = 0; r < charges.size(); ++r) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < n; ++row) {
                    phi(row, col) += 2.0 * charges[r] *
                        std::atan2(Y(row, col) - centers[r].second,
                                   X(row, col) - centers[r].first);
                }
            }
        }
        return phi;
    };

    auto defect_core_factor_nonperiodic = [&](const std::vector<std::pair<double, double>>& centers) {
        Mat factor = Mat::Ones(n, n);
        for (const auto& c : centers) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < n; ++row) {
                    const double dx = X(row, col) - c.first;
                    const double dy = Y(row, col) - c.second;
                    factor(row, col) *= std::tanh(std::hypot(dx, dy) / core);
                }
            }
        }
        for (int i = 0; i < factor.size(); ++i) {
            factor.data()[i] = std::min(1.0, std::max(0.0, factor.data()[i]));
        }
        return factor;
    };

    if (profile == "stable" || profile == "normal") {
        S = s0 * envelope2.array() *
            (1.0 + 0.08 * (k0 * X.array()).cos() * (k0 * Y.array()).cos());
        theta = (theta0 + 0.25 * (k0 * X.array()).sin() * (k0 * Y.array()).sin()).matrix();
    } else if (profile == "annihilation_pair") {
        std::vector<std::pair<double, double>> centers{
            fraction_to_domain(0.46, 0.50), fraction_to_domain(0.54, 0.50)};
        std::vector<double> charges{0.5, -0.5};
        Mat phi = defect_phase_nonperiodic(centers, charges);
        Mat core_factor = defect_core_factor_nonperiodic(centers);
        S = s0 * envelope2.cwiseProduct(core_factor);
        q_from_planar_phase(S, phi);
    } else if (profile == "taylor_green") {
        S = s0 * envelope2.array() *
            (1.0 + 0.05 * (k0 * X.array()).cos() * (k0 * Y.array()).cos());
        theta = (theta0 + 0.20 * (k0 * X.array()).sin() * (k0 * Y.array()).sin()).matrix();
        flow_amp = choose_value(opts.flow_amp, 0.05);
    } else if (profile == "uniform_x" || profile == "uniform_y") {
        S = s0 * envelope2;
        if (profile == "uniform_y") {
            theta = Mat::Constant(n, n, 0.5 * pi);
        } else {
            theta = Mat::Zero(n, n);
        }
        flow_amp = 0.0;
    } else {
        S = s0 * envelope2.array() *
            (1.0 + 0.04 * (k0 * X.array()).cos() * (k0 * Y.array()).cos());
        theta = (theta0 + 0.20 * (k0 * X.array()).sin() * (k0 * Y.array()).sin()).matrix();
    }

    if (!direct_q) {
        for (int i = 0; i < S.size(); ++i) {
            S.data()[i] = std::min(0.65, std::max(0.0, S.data()[i]));
        }
        q_from_uniaxial(S, theta);
    }

    Mat A = flow_amp * envelope2;
    Mat sinx = (k0 * X.array()).sin().matrix();
    Mat siny = (k0 * Y.array()).sin().matrix();
    Mat v1 = A.cwiseProduct(sinx).cwiseProduct(siny);
    Mat v2 = -v1;
    Mat v3 = Mat::Zero(n, n);

    StatePressure out;
    out.q = Vec::Zero(8 * N);
    out.p = Vec::Zero(N);
    for (int k = 0; k < N; ++k) {
        int row = k % n, col = k / n;
        out.q[state_index(k, 0)] = q1(row, col);
        out.q[state_index(k, 1)] = q2(row, col);
        out.q[state_index(k, 2)] = q3(row, col);
        out.q[state_index(k, 3)] = q4(row, col);
        out.q[state_index(k, 4)] = q5(row, col);
        out.q[state_index(k, 5)] = v1(row, col);
        out.q[state_index(k, 6)] = v2(row, col);
        out.q[state_index(k, 7)] = v3(row, col);
    }
    enforce_homogeneous_dirichlet_state_inplace(out.q, n);

    out.info.profile = profile;
    out.info.q_lambda_min = std::numeric_limits<double>::infinity();
    out.info.q_lambda_max = -std::numeric_limits<double>::infinity();
    out.info.min_eig_q_plus_i_over_3 = std::numeric_limits<double>::infinity();
    out.info.min_eig_i_over_3_minus_q_over_2 = std::numeric_limits<double>::infinity();
    for (int k = 0; k < N; ++k) {
        Mat3 Q;
        Q << 2.0 / 3.0 * out.q[state_index(k, 0)], 0.5 * out.q[state_index(k, 2)], 0.5 * out.q[state_index(k, 3)],
             0.5 * out.q[state_index(k, 2)], -1.0 / 3.0 * out.q[state_index(k, 0)] + out.q[state_index(k, 1)], 0.5 * out.q[state_index(k, 4)],
             0.5 * out.q[state_index(k, 3)], 0.5 * out.q[state_index(k, 4)], -1.0 / 3.0 * out.q[state_index(k, 0)] - out.q[state_index(k, 1)];
        Eigen::SelfAdjointEigenSolver<Mat3> es(Q);
        out.info.q_lambda_min = std::min(out.info.q_lambda_min, es.eigenvalues().minCoeff());
        out.info.q_lambda_max = std::max(out.info.q_lambda_max, es.eigenvalues().maxCoeff());
        Eigen::SelfAdjointEigenSolver<Mat3> es1(Q + Mat3::Identity() / 3.0);
        Eigen::SelfAdjointEigenSolver<Mat3> es2(Mat3::Identity() / 3.0 - 0.5 * Q);
        out.info.min_eig_q_plus_i_over_3 = std::min(out.info.min_eig_q_plus_i_over_3, es1.eigenvalues().minCoeff());
        out.info.min_eig_i_over_3_minus_q_over_2 = std::min(out.info.min_eig_i_over_3_minus_q_over_2, es2.eigenvalues().minCoeff());
        const double speed = std::hypot(out.q[state_index(k, 5)], out.q[state_index(k, 6)]);
        out.info.max_speed = std::max(out.info.max_speed, speed);
    }
    out.info.admissible_for_quasi_entropy =
        out.info.min_eig_q_plus_i_over_3 > 1e-12 &&
        out.info.min_eig_i_over_3_minus_q_over_2 > 1e-12;
    std::vector<Mat> vf{v1, v2};
    DerivSet vd = derivatives_for_fields(vf, n, length, false);
    out.info.divergence_linf = (vd.x[0] + vd.y[1]).cwiseAbs().maxCoeff();
    return out;
}

StatePressure initial_be_periodic(int n, double length, const InitialOptions& opts) {
    const int N = n * n;
    const std::string profile = lower_copy(opts.profile.empty() ? "normal" : opts.profile);
    const double k0 = 2.0 * pi / length;
    const double theta0 = opts.theta0;

    Mat X(n, n), Y(n, n);
    for (int col = 0; col < n; ++col) {
        double x = static_cast<double>(col) / static_cast<double>(n) * length;
        for (int row = 0; row < n; ++row) {
            X(row, col) = x;
            Y(row, col) = static_cast<double>(row) / static_cast<double>(n) * length;
        }
    }

    Mat S = Mat::Constant(n, n, 0.50);
    Mat theta = Mat::Constant(n, n, theta0);
    Mat tilt = Mat::Zero(n, n);
    Mat B = Mat::Zero(n, n);
    std::string default_flow = "none";
    double flow_amp = 0.03;
    bool direct_q = false;
    Mat q1(n, n), q2(n, n), q3(n, n), q4(n, n), q5(n, n);

    auto periodic_diff = [&](double A, double a) {
        return (length / (2.0 * pi)) * std::atan2(std::sin(2.0 * pi * (A - a) / length),
                                                  std::cos(2.0 * pi * (A - a) / length));
    };
    auto periodic_gaussian = [&](double x, double y, double cx, double cy, double sigma) {
        double dx = periodic_diff(x, cx);
        double dy = periodic_diff(y, cy);
        return std::exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
    };
    auto fill_planar_phase = [&](const Mat& Sin, const Mat& phi) {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                double c = std::cos(phi(row, col));
                double s = std::sin(phi(row, col));
                double Q11 = Sin(row, col) * (1.0 / 6.0 + 0.5 * c);
                double Q22 = Sin(row, col) * (1.0 / 6.0 - 0.5 * c);
                double Q12 = 0.5 * Sin(row, col) * s;
                q1(row, col) = 1.5 * Q11;
                q2(row, col) = Q22 + (1.0 / 3.0) * q1(row, col);
                q3(row, col) = 2.0 * Q12;
                q4(row, col) = 0.0;
                q5(row, col) = 0.0;
            }
        }
        direct_q = true;
    };
    auto defect_phase = [&](const std::vector<std::pair<double, double>>& centers, const std::vector<double>& charges) {
        Mat phi = Mat::Zero(n, n);
        for (std::size_t r = 0; r < charges.size(); ++r) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < n; ++row) {
                    double dx = periodic_diff(X(row, col), centers[r].first);
                    double dy = periodic_diff(Y(row, col), centers[r].second);
                    phi(row, col) += 2.0 * charges[r] * std::atan2(dy, dx);
                }
            }
        }
        return phi;
    };
    auto defect_core = [&](const std::vector<std::pair<double, double>>& centers, double core) {
        Mat cf = Mat::Ones(n, n);
        for (const auto& c : centers) {
            for (int col = 0; col < n; ++col) {
                for (int row = 0; row < n; ++row) {
                    double dx = periodic_diff(X(row, col), c.first);
                    double dy = periodic_diff(Y(row, col), c.second);
                    double rr = std::sqrt(dx * dx + dy * dy);
                    cf(row, col) *= std::tanh(rr / core);
                }
            }
        }
        for (int i = 0; i < cf.size(); ++i) cf.data()[i] = std::min(1.0, std::max(0.0, cf.data()[i]));
        return cf;
    };

    if (profile == "stable") {
        double s0 = choose_value(opts.s0, 0.45);
        S = (s0 + 0.02 * ((2.0 * k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.05 * ((k0 * X.array()).sin() + 0.5 * (k0 * Y.array()).sin() + 0.25 * (k0 * (X + Y).array()).sin())).matrix();
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.01);
    } else if (profile == "normal") {
        double s0 = choose_value(opts.s0, 0.50);
        S = (s0 + 0.05 * ((2.0 * k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.20 * ((k0 * X.array()).sin() + 0.5 * (k0 * Y.array()).sin() + 0.25 * (k0 * (X + Y).array()).sin())).matrix();
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.05);
    } else if (profile == "uniform_x") {
        S = Mat::Constant(n, n, choose_value(opts.s0, 0.52));
        theta.setZero();
        default_flow = "none"; flow_amp = choose_value(opts.flow_amp, 0.0);
    } else if (profile == "uniform_y") {
        S = Mat::Constant(n, n, choose_value(opts.s0, 0.52));
        theta = Mat::Constant(n, n, 0.5 * pi);
        default_flow = "none"; flow_amp = choose_value(opts.flow_amp, 0.0);
    } else if (profile == "planar_wave") {
        S = (choose_value(opts.s0, 0.50)
            + 0.06 * ((2.0 * k0 * X.array()).cos() * (k0 * Y.array()).cos())
            + 0.03 * (k0 * (X - Y).array()).sin()).matrix();
        theta = (theta0 + 0.35 * ((k0 * X.array()).sin() * (k0 * Y.array()).cos())
            + 0.18 * (2.0 * k0 * Y.array()).cos()).matrix();
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.06);
    } else if (profile == "bend_splay") {
        S = (choose_value(opts.s0, 0.50) + 0.04 * ((k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.55 * (k0 * X.array()).sin() + 0.35 * (k0 * Y.array()).sin()
            + 0.12 * (k0 * (2.0 * X - Y).array()).sin()).matrix();
        default_flow = "multiroll"; flow_amp = choose_value(opts.flow_amp, 0.04);
    } else if (profile == "shear_band") {
        S = (choose_value(opts.s0, 0.50) + 0.05 * (2.0 * k0 * Y.array()).cos()).matrix();
        theta = (theta0 + 0.55 * (2.5 * (k0 * Y.array()).cos()).tanh() + 0.08 * (k0 * X.array()).sin()).matrix();
        default_flow = "shear"; flow_amp = choose_value(opts.flow_amp, 0.08);
    } else if (profile == "taylor_green") {
        S = (choose_value(opts.s0, 0.48) + 0.04 * ((k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.25 * ((k0 * X.array()).sin() * (k0 * Y.array()).sin())).matrix();
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.10);
    } else if (profile == "escaped_3d") {
        S = (choose_value(opts.s0, 0.50) + 0.03 * ((k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.30 * (k0 * X.array()).sin() + 0.15 * (k0 * Y.array()).cos()).matrix();
        tilt = (0.45 * ((k0 * X.array()).sin() * (k0 * Y.array()).sin())).matrix();
        default_flow = "multiroll"; flow_amp = choose_value(opts.flow_amp, 0.04);
    } else if (profile == "biaxial_patch") {
        S = (choose_value(opts.s0, 0.48) + 0.02 * ((k0 * X.array()).cos() * (k0 * Y.array()).cos())).matrix();
        theta = (theta0 + 0.25 * ((k0 * X.array() + 0.4).sin() * (k0 * Y.array()).cos())).matrix();
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                double g1 = periodic_gaussian(X(row, col), Y(row, col), 0.35 * length, 0.50 * length, 0.12 * length);
                double g2 = periodic_gaussian(X(row, col), Y(row, col), 0.70 * length, 0.30 * length, 0.10 * length);
                B(row, col) = 0.055 * (g1 - 0.7 * g2);
            }
        }
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.03);
    } else if (profile == "defect_pair" || profile == "annihilation_pair" || profile == "defect_quartet") {
        std::vector<std::pair<double, double>> centers;
        std::vector<double> charges;
        double core_default = 0.055 * length;
        if (profile == "defect_pair") {
            centers = {{0.32 * length, 0.50 * length}, {0.68 * length, 0.50 * length}};
            charges = {0.5, -0.5};
            default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.025);
        } else if (profile == "annihilation_pair") {
            centers = {{0.46 * length, 0.50 * length}, {0.54 * length, 0.50 * length}};
            charges = {0.5, -0.5};
            core_default = 0.040 * length;
            default_flow = "none"; flow_amp = choose_value(opts.flow_amp, 0.0);
        } else {
            centers = {{0.25 * length, 0.25 * length}, {0.75 * length, 0.25 * length},
                       {0.25 * length, 0.75 * length}, {0.75 * length, 0.75 * length}};
            charges = {0.5, -0.5, -0.5, 0.5};
            default_flow = "multiroll"; flow_amp = choose_value(opts.flow_amp, 0.035);
        }
        Mat phi = defect_phase(centers, charges);
        Mat core_factor = defect_core(centers, choose_value(opts.core, core_default));
        fill_planar_phase(choose_value(opts.s0, profile == "defect_quartet" ? 0.53 : 0.55) * core_factor, phi);
    } else if (profile == "isotropic_droplet") {
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                double g1 = periodic_gaussian(X(row, col), Y(row, col), 0.35 * length, 0.50 * length, 0.12 * length);
                double g2 = periodic_gaussian(X(row, col), Y(row, col), 0.68 * length, 0.42 * length, 0.09 * length);
                double G = std::min(1.0, g1 + 0.8 * g2);
                S(row, col) = choose_value(opts.s0, 0.54) * (1.0 - 0.92 * G) + 0.015 * G;
            }
        }
        theta = (theta0 + 0.35 * ((k0 * X.array()).sin() * (k0 * Y.array()).cos())).matrix();
        default_flow = "taylor"; flow_amp = choose_value(opts.flow_amp, 0.04);
    } else {
        throw std::runtime_error("initial_be_periodic: profile not implemented in C++ port: " + profile);
    }

    if (!direct_q) {
        for (int i = 0; i < S.size(); ++i) S.data()[i] = std::min(0.74, std::max(0.01, S.data()[i]));
        q1.resize(n, n); q2.resize(n, n); q3.resize(n, n); q4.resize(n, n); q5.resize(n, n);
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < n; ++row) {
                double th = theta(row, col), ti = tilt(row, col), s0 = S(row, col), b0 = B(row, col);
                double n1 = std::cos(th) * std::cos(ti);
                double n2 = std::sin(th) * std::cos(ti);
                double n3 = std::sin(ti);
                double Q11, Q12, Q13, Q22, Q23;
                if (std::abs(b0) > 0.0) {
                    double m1 = -std::sin(th), m2 = std::cos(th), m3 = 0.0;
                    double l1 = -std::cos(th) * std::sin(ti), l2 = -std::sin(th) * std::sin(ti), l3 = std::cos(ti);
                    Q11 = s0 * (n1 * n1 - 1.0 / 3.0) + b0 * (m1 * m1 - l1 * l1);
                    Q22 = s0 * (n2 * n2 - 1.0 / 3.0) + b0 * (m2 * m2 - l2 * l2);
                    Q12 = s0 * (n1 * n2) + b0 * (m1 * m2 - l1 * l2);
                    Q13 = s0 * (n1 * n3) + b0 * (m1 * m3 - l1 * l3);
                    Q23 = s0 * (n2 * n3) + b0 * (m2 * m3 - l2 * l3);
                } else {
                    Q11 = s0 * (n1 * n1 - 1.0 / 3.0);
                    Q22 = s0 * (n2 * n2 - 1.0 / 3.0);
                    Q12 = s0 * (n1 * n2);
                    Q13 = s0 * (n1 * n3);
                    Q23 = s0 * (n2 * n3);
                }
                q1(row, col) = 1.5 * Q11;
                q2(row, col) = Q22 + (1.0 / 3.0) * q1(row, col);
                q3(row, col) = 2.0 * Q12;
                q4(row, col) = 2.0 * Q13;
                q5(row, col) = 2.0 * Q23;
            }
        }
    }

    std::string flow_type = lower_copy(opts.flow == "default" ? default_flow : opts.flow);
    Mat v1 = Mat::Zero(n, n), v2 = Mat::Zero(n, n), v3 = Mat::Zero(n, n);
    if (flow_type == "none" || flow_type == "zero") {
    } else if (flow_type == "taylor") {
        v1 = (flow_amp * ((k0 * X.array()).sin() * (k0 * Y.array()).cos())).matrix();
        v2 = (-flow_amp * ((k0 * X.array()).cos() * (k0 * Y.array()).sin())).matrix();
    } else if (flow_type == "shear") {
        v1 = (flow_amp * (k0 * Y.array()).sin()).matrix();
    } else if (flow_type == "multiroll") {
        v1 = (flow_amp * ((k0 * X.array()).sin() * (k0 * Y.array()).cos()
            + 0.5 * (2.0 * k0 * X.array()).sin() * (2.0 * k0 * Y.array()).cos())).matrix();
        v2 = (-flow_amp * ((k0 * X.array()).cos() * (k0 * Y.array()).sin()
            + 0.5 * (2.0 * k0 * X.array()).cos() * (2.0 * k0 * Y.array()).sin())).matrix();
    } else {
        throw std::runtime_error("initial_be_periodic: random flow is intentionally not approximated.");
    }

    StatePressure out;
    out.q = Vec::Zero(8 * N);
    out.p = Vec::Zero(N);
    for (int k = 0; k < N; ++k) {
        int row = k % n, col = k / n;
        out.q[state_index(k, 0)] = q1(row, col);
        out.q[state_index(k, 1)] = q2(row, col);
        out.q[state_index(k, 2)] = q3(row, col);
        out.q[state_index(k, 3)] = q4(row, col);
        out.q[state_index(k, 4)] = q5(row, col);
        out.q[state_index(k, 5)] = v1(row, col);
        out.q[state_index(k, 6)] = v2(row, col);
        out.q[state_index(k, 7)] = v3(row, col);
    }

    out.info.profile = profile;
    out.info.q_lambda_min = std::numeric_limits<double>::infinity();
    out.info.q_lambda_max = -std::numeric_limits<double>::infinity();
    out.info.min_eig_q_plus_i_over_3 = std::numeric_limits<double>::infinity();
    out.info.min_eig_i_over_3_minus_q_over_2 = std::numeric_limits<double>::infinity();
    for (int k = 0; k < N; ++k) {
        Mat3 Q;
        Q << 2.0 / 3.0 * out.q[state_index(k, 0)], 0.5 * out.q[state_index(k, 2)], 0.5 * out.q[state_index(k, 3)],
             0.5 * out.q[state_index(k, 2)], -1.0 / 3.0 * out.q[state_index(k, 0)] + out.q[state_index(k, 1)], 0.5 * out.q[state_index(k, 4)],
             0.5 * out.q[state_index(k, 3)], 0.5 * out.q[state_index(k, 4)], -1.0 / 3.0 * out.q[state_index(k, 0)] - out.q[state_index(k, 1)];
        Eigen::SelfAdjointEigenSolver<Mat3> es(Q);
        out.info.q_lambda_min = std::min(out.info.q_lambda_min, es.eigenvalues().minCoeff());
        out.info.q_lambda_max = std::max(out.info.q_lambda_max, es.eigenvalues().maxCoeff());
        Eigen::SelfAdjointEigenSolver<Mat3> es1(Q + Mat3::Identity() / 3.0);
        Eigen::SelfAdjointEigenSolver<Mat3> es2(Mat3::Identity() / 3.0 - 0.5 * Q);
        out.info.min_eig_q_plus_i_over_3 = std::min(out.info.min_eig_q_plus_i_over_3, es1.eigenvalues().minCoeff());
        out.info.min_eig_i_over_3_minus_q_over_2 = std::min(out.info.min_eig_i_over_3_minus_q_over_2, es2.eigenvalues().minCoeff());
        double speed = std::sqrt(out.q[state_index(k, 5)] * out.q[state_index(k, 5)] + out.q[state_index(k, 6)] * out.q[state_index(k, 6)]);
        out.info.max_speed = std::max(out.info.max_speed, speed);
    }
    out.info.admissible_for_quasi_entropy = out.info.min_eig_q_plus_i_over_3 > 1e-12 && out.info.min_eig_i_over_3_minus_q_over_2 > 1e-12;
    Grid g = spectral_grid_cpp(n, length);
    CMat div_hat = multiply_i_real(fft2_real(v1), g.J1) + multiply_i_real(fft2_real(v2), g.J2);
    out.info.divergence_linf = ifft2_real(div_hat).cwiseAbs().maxCoeff();
    return out;
}

Vec spectral_x_derivative_state(const Vec& q, int n, double length) {
    auto d = derivatives_for_interleaved(q, n, length, 8, false);
    Vec out(q.size());
    const int N = n * n;
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 8; ++c) out[state_index(k, c)] = d.x[c][k];
    }
    return out;
}

Vec spectral_y_derivative_state(const Vec& q, int n, double length) {
    auto d = derivatives_for_interleaved(q, n, length, 8, false);
    Vec out(q.size());
    const int N = n * n;
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 8; ++c) out[state_index(k, c)] = d.y[c][k];
    }
    return out;
}

double total_energy(const Vec& qn, const Vec& qn_x, const Vec& qn_y, const Params& params) {
    const int n = params.n;
    const int N = n * n;
    Arr q1(N), q2(N), q3(N), q4(N), q5(N), v1(N), v2(N), v3(N);
    Arr q1x(N), q2x(N), q3x(N), q4x(N), q5x(N), q1y(N), q2y(N), q3y(N), q4y(N), q5y(N);
    for (int k = 0; k < N; ++k) {
        q1[k] = qn[state_index(k, 0)]; q2[k] = qn[state_index(k, 1)]; q3[k] = qn[state_index(k, 2)];
        q4[k] = qn[state_index(k, 3)]; q5[k] = qn[state_index(k, 4)];
        v1[k] = qn[state_index(k, 5)]; v2[k] = qn[state_index(k, 6)]; v3[k] = qn[state_index(k, 7)];
        q1x[k] = qn_x[state_index(k, 0)]; q2x[k] = qn_x[state_index(k, 1)]; q3x[k] = qn_x[state_index(k, 2)];
        q4x[k] = qn_x[state_index(k, 3)]; q5x[k] = qn_x[state_index(k, 4)];
        q1y[k] = qn_y[state_index(k, 0)]; q2y[k] = qn_y[state_index(k, 1)]; q3y[k] = qn_y[state_index(k, 2)];
        q4y[k] = qn_y[state_index(k, 3)]; q5y[k] = qn_y[state_index(k, 4)];
    }
    Arr Q1_11 = 2.0 / 3.0 * q1 + 1.0 / 3.0;
    Arr Q1_22 = -1.0 / 3.0 * q1 + q2 + 1.0 / 3.0;
    Arr Q1_33 = -1.0 / 3.0 * q1 - q2 + 1.0 / 3.0;
    Arr Q2_11 = 1.0 / 3.0 - 1.0 / 3.0 * q1;
    Arr Q2_22 = 1.0 / 3.0 + 1.0 / 6.0 * q1 - 0.5 * q2;
    Arr Q2_33 = 1.0 / 3.0 + 1.0 / 6.0 * q1 + 0.5 * q2;
    Arr det1 = Q1_11 * Q1_22 * Q1_33 + 0.25 * q3 * q4 * q5 - 0.25 * q4.square() * Q1_22 - 0.25 * q3.square() * Q1_33 - 0.25 * q5.square() * Q1_11;
    Arr det2 = Q2_11 * Q2_22 * Q2_33 - 1.0 / 32.0 * q3 * q4 * q5 - 1.0 / 16.0 * q4.square() * Q2_22 - 1.0 / 16.0 * q3.square() * Q2_33 - 1.0 / 16.0 * q5.square() * Q2_11;
    Arr Xi2 = -det1.log() - 2.0 * det2.log();
    Arr Gradient_xx = 2.0 / 3.0 * q1x.square() + 2.0 * q2x.square() + 0.5 * q3x.square() + 0.5 * q4x.square() + 0.5 * q5x.square();
    Arr Gradient_yy = 2.0 / 3.0 * q1y.square() + 2.0 * q2y.square() + 0.5 * q3y.square() + 0.5 * q4y.square() + 0.5 * q5y.square();
    Arr Gradient_xy = 2.0 / 3.0 * q1x * q1y + 2.0 * q2x * q2y + 0.5 * q3x * q3y + 0.5 * q4x * q4y + 0.5 * q5x * q5y;
    Arr norm_Q = 2.0 / 3.0 * q1.square() + 2.0 * q2.square() + 0.5 * q3.square() + 0.5 * q4.square() + 0.5 * q5.square();
    Arr en = 0.5 * params.rhos * (v1.square() + v2.square() + v3.square()) + Xi2 - 0.5 * params.c02 * norm_Q
        + 0.5 * params.c21 * (Gradient_xx + Gradient_yy)
        + 0.5 * params.c22 * (4.0 / 9.0 * q1x.square() + 0.25 * q3x.square() + 0.25 * q4x.square()
            + 2.0 / 3.0 * q1x * q3y - 1.0 / 3.0 * q3x * q1y + q3x * q2y
            + 0.5 * q4x * q5y + 0.25 * q3y.square() + 1.0 / 9.0 * q1y.square()
            - 2.0 / 3.0 * q1y * q2y + q2y.square() + 0.25 * q5y.square())
        + 0.5 * params.c24 * (2.0 / 3.0 * q1 * Gradient_xx - 1.0 / 3.0 * q1 * Gradient_yy + q2 * Gradient_yy + q3 * Gradient_xy);
    const LegendreGrid& grid = cached_legendre_grid(n, params.length);
    double energy = 0.0;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            const int k = row + n * col;
            energy += grid.w[row] * en[k] * grid.w[col];
        }
    }
    return energy;
}

Closure build_closure_matrices(const Vec& q_bar, const std::vector<Vec3>& a_initial, int iter_time, const Params& params) {
    const int n = params.n;
    const int N = n * n;
    if (q_bar.size() != 8 * N) throw std::runtime_error("build_closure_matrices expects full state vector.");
    EigenData eig = eigenvector_mesh(q_bar, n);
    Closure c;
    c.M.n = c.M_inv.n = c.m4P.n = c.Q4.n = n;
    c.M.blocks.resize(N);
    c.M_inv.blocks.resize(N);
    c.m4P.blocks.resize(N);
    c.Q4.blocks.resize(N);
    c.a_now.resize(N);
    c.M_eig.resize(5 * N);
    c.M_inv_eig.resize(5 * N);
    for (int k = 0; k < N; ++k) {
        Vec projected = projection2qepsilon(eig.eigenvalues[k], 1e-6);
        Vec3 evals(projected[0], projected[1], projected[2]);
        Vec3 ai = k < static_cast<int>(a_initial.size()) ? a_initial[k] : Vec3::Zero();
        M4Result r = m4tensor_q(evals, eig.eigenvectors[k], ai, iter_time);
        c.M.blocks[k] = r.M;
        c.M_inv.blocks[k] = r.M_inv;
        c.m4P.blocks[k] = r.m4P;
        c.Q4.blocks[k] = r.Q4;
        c.a_now[k] = r.a_now;
        Eigen::SelfAdjointEigenSolver<Mat5> em(r.M);
        Eigen::SelfAdjointEigenSolver<Mat5> ei(r.M_inv);
        for (int j = 0; j < 5; ++j) {
            c.M_eig[5 * k + j] = em.eigenvalues()[j];
            c.M_inv_eig[5 * k + j] = ei.eigenvalues()[j];
        }
    }
    return c;
}

GmresResult matlab_compatible_gmres(const std::function<Vec(const Vec&)>& A,
                                    const Vec& b,
                                    double tol,
                                    int max_iterations,
                                    const std::function<Vec(const Vec&)>& preconditioner) {
    const int n = static_cast<int>(b.size());
    GmresResult result;
    result.x = Vec::Zero(n);
    if (b.norm() == 0.0) {
        result.flag = 0;
        result.relres = 0.0;
        result.resvec.push_back(0.0);
        return result;
    }

    Vec mb = preconditioner(b);
    double norm_mb = mb.norm();
    if (norm_mb == 0.0) norm_mb = b.norm();
    const double tolb = tol * norm_mb;
    Vec r = mb;
    double beta = r.norm();
    result.resvec.push_back(beta);
    if (beta <= tolb) {
        result.flag = 0;
        result.relres = beta / norm_mb;
        return result;
    }

    const int m = std::min(max_iterations, n);
    Eigen::MatrixXd V = Eigen::MatrixXd::Zero(n, m + 1);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m + 1, m);
    V.col(0) = r / beta;
    Vec g = Vec::Zero(m + 1);
    g[0] = beta;

    Vec best_x = result.x;
    double best_res = beta;
    int best_iter = 0;

    for (int j = 0; j < m; ++j) {
        Vec w = preconditioner(A(V.col(j)));
        for (int i = 0; i <= j; ++i) {
            H(i, j) = V.col(i).dot(w);
            w -= H(i, j) * V.col(i);
        }
        H(j + 1, j) = w.norm();
        if (H(j + 1, j) > 0.0 && j + 1 < m + 1) {
            V.col(j + 1) = w / H(j + 1, j);
        }

        Eigen::MatrixXd Hj = H.block(0, 0, j + 2, j + 1);
        Vec gj = g.head(j + 2);
        Vec y = Hj.colPivHouseholderQr().solve(gj);
        Vec xj = V.leftCols(j + 1) * y;
        double actual = preconditioner(b - A(xj)).norm();
        result.resvec.push_back(actual);
        if (actual <= best_res) {
            best_res = actual;
            best_x = xj;
            best_iter = j + 1;
        }
        if (actual <= tolb) {
            result.x = xj;
            result.flag = 0;
            result.relres = actual / norm_mb;
            result.outer_iterations = 1;
            result.inner_iterations = j + 1;
            return result;
        }
        if (H(j + 1, j) == 0.0) break;
    }

    result.x = best_x;
    result.flag = 1;
    result.relres = best_res / norm_mb;
    result.outer_iterations = best_iter > 0 ? 1 : 0;
    result.inner_iterations = best_iter;
    return result;
}

namespace {

Vec quasi_entropy2_dec1_qonly(const Vec& q) {
    const int nq = static_cast<int>(q.size());
    if (nq % 5 != 0) throw std::runtime_error("Quasi_entropy2_dec1 input length must be divisible by 5.");
    const int N = nq / 5;
    Arr q1(N), q2(N), q3(N), q4(N), q5(N);
    for (int k = 0; k < N; ++k) {
        q1[k] = q[q_index(k, 0)]; q2[k] = q[q_index(k, 1)]; q3[k] = q[q_index(k, 2)];
        q4[k] = q[q_index(k, 3)]; q5[k] = q[q_index(k, 4)];
    }
    Arr Q1_11 = 2.0 / 3.0 * q1 + 1.0 / 3.0;
    Arr Q1_22 = -1.0 / 3.0 * q1 + q2 + 1.0 / 3.0;
    Arr Q1_33 = -1.0 / 3.0 * q1 - q2 + 1.0 / 3.0;
    Arr Q2_11 = 1.0 / 3.0 - 1.0 / 3.0 * q1;
    Arr Q2_22 = 1.0 / 3.0 + 1.0 / 6.0 * q1 - 0.5 * q2;
    Arr Q2_33 = 1.0 / 3.0 + 1.0 / 6.0 * q1 + 0.5 * q2;
    Arr det1 = Q1_11 * Q1_22 * Q1_33 + 0.25 * q3 * q4 * q5 - 0.25 * q4.square() * Q1_22 - 0.25 * q3.square() * Q1_33 - 0.25 * q5.square() * Q1_11;
    Arr det2 = Q2_11 * Q2_22 * Q2_33 - 1.0 / 32.0 * q3 * q4 * q5 - 1.0 / 16.0 * q4.square() * Q2_22 - 1.0 / 16.0 * q3.square() * Q2_33 - 1.0 / 16.0 * q5.square() * Q2_11;
    Arr inv1 = det1.inverse();
    Arr inv2 = det2.inverse();
    Vec xi = Vec::Zero(nq);
    Arr xi_l1 = (2.0 / 3.0 * Q1_22 * Q1_33 - 1.0 / 3.0 * Q1_11 * Q1_33 - 1.0 / 3.0 * Q1_11 * Q1_22
        + 1.0 / 12.0 * q4.square() + 1.0 / 12.0 * q3.square() - 1.0 / 6.0 * q5.square()) * inv1;
    Arr xi_r1 = (-1.0 / 3.0 * Q2_22 * Q2_33 + 1.0 / 6.0 * Q2_11 * Q2_22 + 1.0 / 6.0 * Q2_11 * Q2_33
        + 1.0 / 48.0 * q5.square() - 1.0 / 96.0 * q4.square() - 1.0 / 96.0 * q3.square()) * inv2;
    Arr xi_l2 = (Q1_11 * Q1_33 - Q1_11 * Q1_22 - 0.25 * q4.square() + 0.25 * q3.square()) * inv1;
    Arr xi_r2 = (-0.5 * Q2_11 * Q2_33 + 0.5 * Q2_11 * Q2_22 + 1.0 / 32.0 * q4.square() - 1.0 / 32.0 * q3.square()) * inv2;
    Arr xi_l3 = (0.25 * q4 * q5 - 0.5 * q3 * Q1_33) * inv1;
    Arr xi_r3 = (-1.0 / 32.0 * q4 * q5 - 0.125 * q3 * Q2_33) * inv2;
    Arr xi_l4 = (0.25 * q3 * q5 - 0.5 * q4 * Q1_22) * inv1;
    Arr xi_r4 = (-1.0 / 32.0 * q3 * q5 - 0.125 * q4 * Q2_22) * inv2;
    Arr xi_l5 = (0.25 * q3 * q4 - 0.5 * q5 * Q1_11) * inv1;
    Arr xi_r5 = (-1.0 / 32.0 * q3 * q4 - 0.125 * q5 * Q2_11) * inv2;
    for (int k = 0; k < N; ++k) {
        xi[q_index(k, 0)] = -xi_l1[k] - 2.0 * xi_r1[k];
        xi[q_index(k, 1)] = -xi_l2[k] - 2.0 * xi_r2[k];
        xi[q_index(k, 2)] = -xi_l3[k] - 2.0 * xi_r3[k];
        xi[q_index(k, 3)] = -xi_l4[k] - 2.0 * xi_r4[k];
        xi[q_index(k, 4)] = -xi_l5[k] - 2.0 * xi_r5[k];
    }
    return xi;
}

struct EntropyHessianBlocks {
    std::array<Arr, 25> b;
};

EntropyHessianBlocks quasi_entropy2_hessian_blocks(const Vec& q) {
    const int N = static_cast<int>(q.size()) / 5;
    Arr q1(N), q2(N), q3(N), q4(N), q5(N);
    for (int k = 0; k < N; ++k) {
        q1[k] = q[q_index(k, 0)]; q2[k] = q[q_index(k, 1)]; q3[k] = q[q_index(k, 2)];
        q4[k] = q[q_index(k, 3)]; q5[k] = q[q_index(k, 4)];
    }
    Arr Q1_11 = 2.0 / 3.0 * q1 + 1.0 / 3.0;
    Arr Q1_22 = -1.0 / 3.0 * q1 + q2 + 1.0 / 3.0;
    Arr Q1_33 = -1.0 / 3.0 * q1 - q2 + 1.0 / 3.0;
    Arr Q2_11 = 1.0 / 3.0 - 1.0 / 3.0 * q1;
    Arr Q2_22 = 1.0 / 3.0 + 1.0 / 6.0 * q1 - 0.5 * q2;
    Arr Q2_33 = 1.0 / 3.0 + 1.0 / 6.0 * q1 + 0.5 * q2;
    Arr det1 = Q1_11 * Q1_22 * Q1_33 + 0.25 * q3 * q4 * q5 - 0.25 * q4.square() * Q1_22 - 0.25 * q3.square() * Q1_33 - 0.25 * q5.square() * Q1_11;
    Arr det2 = Q2_11 * Q2_22 * Q2_33 - 1.0 / 32.0 * q3 * q4 * q5 - 1.0 / 16.0 * q4.square() * Q2_22 - 1.0 / 16.0 * q3.square() * Q2_33 - 1.0 / 16.0 * q5.square() * Q2_11;
    Arr inv1 = det1.inverse();
    Arr inv2 = det2.inverse();
    Arr l1 = (2.0 / 3.0 * Q1_22 * Q1_33 - 1.0 / 3.0 * Q1_11 * Q1_33 - 1.0 / 3.0 * Q1_11 * Q1_22 + 1.0 / 12.0 * q4.square() + 1.0 / 12.0 * q3.square() - 1.0 / 6.0 * q5.square()) * inv1;
    Arr l2 = (Q1_11 * Q1_33 - Q1_11 * Q1_22 - 0.25 * q4.square() + 0.25 * q3.square()) * inv1;
    Arr l3 = (0.25 * q4 * q5 - 0.5 * q3 * Q1_33) * inv1;
    Arr l4 = (0.25 * q3 * q5 - 0.5 * q4 * Q1_22) * inv1;
    Arr l5 = (0.25 * q3 * q4 - 0.5 * q5 * Q1_11) * inv1;
    Arr r1 = (-1.0 / 3.0 * Q2_22 * Q2_33 + 1.0 / 6.0 * Q2_11 * Q2_22 + 1.0 / 6.0 * Q2_11 * Q2_33 + 1.0 / 48.0 * q5.square() - 1.0 / 96.0 * q4.square() - 1.0 / 96.0 * q3.square()) * inv2;
    Arr r2 = (-0.5 * Q2_11 * Q2_33 + 0.5 * Q2_11 * Q2_22 + 1.0 / 32.0 * q4.square() - 1.0 / 32.0 * q3.square()) * inv2;
    Arr r3 = (-1.0 / 32.0 * q4 * q5 - 0.125 * q3 * Q2_33) * inv2;
    Arr r4 = (-1.0 / 32.0 * q3 * q5 - 0.125 * q4 * Q2_22) * inv2;
    Arr r5 = (-1.0 / 32.0 * q3 * q4 - 0.125 * q5 * Q2_11) * inv2;

    EntropyHessianBlocks h;
    auto& b = h.b;
    b[0] = -(-l1.square() + (4.0 / 9.0 * q1 - 2.0 / 9.0) * inv1) - 2.0 * (-r1.square() - 1.0 / 18.0 * (q1 + 1.0) * inv2);
    b[1] = -(-l1 * l2 - 4.0 / 3.0 * q2 * inv1) - 2.0 * (-r1 * r2 + 1.0 / 6.0 * q2 * inv2);
    b[2] = -(-l1 * l3 + 1.0 / 6.0 * q3 * inv1) - 2.0 * (-r1 * r3 - 1.0 / 48.0 * q3 * inv2);
    b[3] = -(-l1 * l4 + 1.0 / 6.0 * q4 * inv1) - 2.0 * (-r1 * r4 - 1.0 / 48.0 * q4 * inv2);
    b[4] = -(-l1 * l5 - 1.0 / 3.0 * q5 * inv1) - 2.0 * (-r1 * r5 + 1.0 / 24.0 * q5 * inv2);
    b[5] = -(-l2 * l1 - 4.0 / 3.0 * q2 * inv1) - 2.0 * (-r2 * r1 + 1.0 / 6.0 * q2 * inv2);
    b[6] = -(-l2.square() - 2.0 * Q1_11 * inv1) - 2.0 * (-r2.square() - 0.5 * Q2_11 * inv2);
    b[7] = -(-l2 * l3 + 0.5 * q3 * inv1) - 2.0 * (-r2 * r3 - 1.0 / 16.0 * q3 * inv2);
    b[8] = -(-l2 * l4 - 0.5 * q4 * inv1) - 2.0 * (-r2 * r4 + 1.0 / 16.0 * q4 * inv2);
    b[9] = -(-l2 * l5) - 2.0 * (-r2 * r5);
    b[10] = -(-l3 * l1 + 1.0 / 6.0 * q3 * inv1) - 2.0 * (-r3 * r1 - 1.0 / 48.0 * q3 * inv2);
    b[11] = -(-l3 * l2 + 0.5 * q3 * inv1) - 2.0 * (-r3 * r2 - 1.0 / 16.0 * q3 * inv2);
    b[12] = -(-l3.square() - 0.5 * Q1_33 * inv1) - 2.0 * (-r3.square() - 0.125 * Q2_33 * inv2);
    b[13] = -(-l3 * l4 + 0.25 * q5 * inv1) - 2.0 * (-r3 * r4 - 1.0 / 32.0 * q5 * inv2);
    b[14] = -(-l3 * l5 + 0.25 * q4 * inv1) - 2.0 * (-r3 * r5 - 1.0 / 32.0 * q4 * inv2);
    b[15] = -(-l4 * l1 + 1.0 / 6.0 * q4 * inv1) - 2.0 * (-r4 * r1 - 1.0 / 48.0 * q4 * inv2);
    b[16] = -(-l4 * l2 - 0.5 * q4 * inv1) - 2.0 * (-r4 * r2 + 1.0 / 16.0 * q4 * inv2);
    b[17] = -(-l4 * l3 + 0.25 * q5 * inv1) - 2.0 * (-r4 * r3 - 1.0 / 32.0 * q5 * inv2);
    b[18] = -(-l4.square() - 0.5 * Q1_22 * inv1) - 2.0 * (-r4.square() - 0.125 * Q2_22 * inv2);
    b[19] = -(-l4 * l5 + 0.25 * q3 * inv1) - 2.0 * (-r4 * r5 - 1.0 / 32.0 * q3 * inv2);
    b[20] = -(-l5 * l1 - 1.0 / 3.0 * q5 * inv1) - 2.0 * (-r5 * r1 + 1.0 / 24.0 * q5 * inv2);
    b[21] = -(-l5 * l2) - 2.0 * (-r5 * r2);
    b[22] = -(-l5 * l3 + 0.25 * q4 * inv1) - 2.0 * (-r5 * r3 - 1.0 / 32.0 * q4 * inv2);
    b[23] = -(-l5 * l4 + 0.25 * q3 * inv1) - 2.0 * (-r5 * r4 - 1.0 / 32.0 * q3 * inv2);
    b[24] = -(-l5.square() - 0.5 * Q1_11 * inv1) - 2.0 * (-r5.square() - 0.125 * Q2_11 * inv2);
    return h;
}

Vec quasi_entropy2_dec2_action_qonly(const Vec& q, const Vec& w) {
    const int N = static_cast<int>(q.size()) / 5;
    auto h = quasi_entropy2_hessian_blocks(q);
    Vec out = Vec::Zero(q.size());
    for (int k = 0; k < N; ++k) {
        double ww[5] = {w[q_index(k, 0)], w[q_index(k, 1)], w[q_index(k, 2)], w[q_index(k, 3)], w[q_index(k, 4)]};
        for (int r = 0; r < 5; ++r) {
            double sum = 0.0;
            for (int c = 0; c < 5; ++c) sum += h.b[r * 5 + c][k] * ww[c];
            out[q_index(k, r)] = sum;
        }
    }
    return out;
}

bool quasi_entropy2_flag(const Vec& q, int n) {
    const int N = n * n;
    const int stride = static_cast<int>(q.size()) == 8 * N ? 8 : 5;
    if (q.size() != stride * N) throw std::runtime_error("quasi_entropy2_flag length mismatch.");
    for (int k = 0; k < N; ++k) {
        double q1 = q[stride * k], q2 = q[stride * k + 1], q3 = q[stride * k + 2], q4 = q[stride * k + 3], q5 = q[stride * k + 4];
        double a11 = 2.0 / 3.0 * q1 + 1.0 / 3.0, a12 = 0.5 * q3, a13 = 0.5 * q4;
        double a22 = -1.0 / 3.0 * q1 + q2 + 1.0 / 3.0, a23 = 0.5 * q5, a33 = -1.0 / 3.0 * q1 - q2 + 1.0 / 3.0;
        double b11 = 1.0 / 3.0 - 1.0 / 3.0 * q1, b12 = -0.25 * q3, b13 = -0.25 * q4;
        double b22 = 1.0 / 3.0 + 1.0 / 6.0 * q1 - 0.5 * q2, b23 = -0.25 * q5, b33 = 1.0 / 3.0 + 1.0 / 6.0 * q1 + 0.5 * q2;
        double adet = a11 * a22 * a33 + 2 * a12 * a13 * a23 - a11 * a23 * a23 - a22 * a13 * a13 - a33 * a12 * a12;
        double bdet = b11 * b22 * b33 + 2 * b12 * b13 * b23 - b11 * b23 * b23 - b22 * b13 * b13 - b33 * b12 * b12;
        if (!(a11 > 0 && a11 * a22 - a12 * a12 > 0 && adet > 0 &&
              b11 > 0 && b11 * b22 - b12 * b12 > 0 && bdet > 0)) return false;
    }
    return true;
}

DerivSet qonly_derivatives_from_state(const Vec& state, int n, double length, bool second) {
    auto all = state_to_fields(state, n, 8);
    std::vector<Mat> qfields(all.begin(), all.begin() + 5);
    return derivatives_for_fields(qfields, n, length, second);
}

Vec nu_plus_qonly(const Vec& q, int n, double length, double c21, double c22, double c24) {
    const int N = n * n;
    DerivSet d = derivatives_for_interleaved(q, n, length, 5, true);
    const Arr q1 = d.val[0].array(), q2 = d.val[1].array(), q3 = d.val[2].array(), q4 = d.val[3].array(), q5 = d.val[4].array();
    const Arr q1x = d.x[0].array(), q2x = d.x[1].array(), q3x = d.x[2].array(), q4x = d.x[3].array(), q5x = d.x[4].array();
    const Arr q1y = d.y[0].array(), q2y = d.y[1].array(), q3y = d.y[2].array(), q4y = d.y[3].array(), q5y = d.y[4].array();
    const Arr q1xx = d.xx[0].array(), q2xx = d.xx[1].array(), q3xx = d.xx[2].array(), q4xx = d.xx[3].array(), q5xx = d.xx[4].array();
    const Arr q1xy = d.xy[0].array(), q2xy = d.xy[1].array(), q3xy = d.xy[2].array(), q4xy = d.xy[3].array(), q5xy = d.xy[4].array();
    const Arr q1yy = d.yy[0].array(), q2yy = d.yy[1].array(), q3yy = d.yy[2].array(), q4yy = d.yy[3].array(), q5yy = d.yy[4].array();
    Vec xi = quasi_entropy2_dec1_qonly(q);
    Arr sgxx = 2.0 / 3.0 * q1x.square() + 2.0 * q2x.square() + 0.5 * q3x.square() + 0.5 * q4x.square() + 0.5 * q5x.square();
    Arr sgyy = 2.0 / 3.0 * q1y.square() + 2.0 * q2y.square() + 0.5 * q3y.square() + 0.5 * q4y.square() + 0.5 * q5y.square();
    Arr sgxy = 2.0 / 3.0 * q1x * q1y + 2.0 * q2x * q2y + 0.5 * q3x * q3y + 0.5 * q4x * q4y + 0.5 * q5x * q5y;
    Arr sg = sgxx + sgyy;
    Vec nu = Vec::Zero(5 * N);
    auto assign = [&](int comp, const Arr& expr) {
        for (int k = 0; k < N; ++k) nu[q_index(k, comp)] = expr[k];
    };
    Arr xi1(N), xi2(N), xi3(N), xi4(N), xi5(N);
    for (int k = 0; k < N; ++k) {
        xi1[k] = xi[q_index(k, 0)]; xi2[k] = xi[q_index(k, 1)]; xi3[k] = xi[q_index(k, 2)];
        xi4[k] = xi[q_index(k, 3)]; xi5[k] = xi[q_index(k, 4)];
    }
    assign(0, xi1
        - 2.0 / 3.0 * (c21 + c24 / 3.0) * (q1xx + q1yy)
        - c22 * (4.0 / 9.0 * q1xx + 1.0 / 9.0 * q1yy - 1.0 / 3.0 * q2yy + 1.0 / 6.0 * q3xy)
        - 2.0 / 3.0 * c24 * (2.0 / 3.0 * q1x.square() - 1.0 / 3.0 * q1y.square() + 2.0 / 3.0 * q1 * q1xx - 1.0 / 3.0 * q1 * q1yy + 0.5 * q3x * q1y + 0.5 * q3y * q1x + q2y * q1y + q2 * q1yy + q3 * q1xy)
        + 1.0 / 3.0 * c24 * (sgxx - 0.5 * sgyy) + 2.0 / 3.0 * c24 * q1
        - 2.0 / 3.0 * c24 * (q1xx + q1yy) * sg
        - 4.0 / 3.0 * c24 * (2.0 / 3.0 * (q1x.square() * q1xx + 2.0 * q1x * q1y * q1xy + q1y.square() * q1yy)
            + 2.0 * (q1x * q2x * q2xx + q1x * q2y * q2xy + q1y * q2x * q2xy + q1y * q2y * q2yy)
            + 0.5 * (q1x * q3x * q3xx + q1x * q3y * q3xy + q1y * q3x * q3xy + q1y * q3y * q3yy)
            + 0.5 * (q1x * q4x * q4xx + q1x * q4y * q4xy + q1y * q4x * q4xy + q1y * q4y * q4yy)
            + 0.5 * (q1x * q5x * q5xx + q1x * q5y * q5xy + q1y * q5x * q5xy + q1y * q5y * q5yy)));
    assign(1, xi2
        - 2.0 * (c21 + c24 / 3.0) * (q2xx + q2yy)
        - c22 * (-1.0 / 3.0 * q1yy + q2yy + 0.5 * q3xy)
        - 2.0 * c24 * (2.0 / 3.0 * q1x * q2x - 1.0 / 3.0 * q1y * q2y + 2.0 / 3.0 * q1 * q2xx - 1.0 / 3.0 * q1 * q2yy + 0.5 * q3x * q2y + 0.5 * q3y * q2x + q2y.square() + q2 * q2yy + q3 * q2xy)
        + 0.5 * c24 * sgyy + 2.0 * c24 * q2
        - 2.0 * c24 * (q2xx + q2yy) * sg
        - 4.0 * c24 * (2.0 * (q2x.square() * q2xx + 2.0 * q2x * q2y * q2xy + q2y.square() * q2yy)
            + 2.0 / 3.0 * (q2x * q1x * q1xx + q2x * q1y * q1xy + q2y * q1x * q1xy + q2y * q1y * q1yy)
            + 0.5 * (q2x * q3x * q3xx + q2x * q3y * q3xy + q2y * q3x * q3xy + q2y * q3y * q3yy)
            + 0.5 * (q2x * q4x * q4xx + q2x * q4y * q4xy + q2y * q4x * q4xy + q2y * q4y * q4yy)
            + 0.5 * (q2x * q5x * q5xx + q2x * q5y * q5xy + q2y * q5x * q5xy + q2y * q5y * q5yy)));
    assign(2, xi3
        - 0.5 * (c21 + c24 / 3.0) * (q3xx + q3yy)
        - 0.5 * c22 * (1.0 / 3.0 * q1xy + q2xy + 0.5 * q3xx + 0.5 * q3yy)
        - 0.5 * c24 * (2.0 / 3.0 * q1x * q3x - 1.0 / 3.0 * q1y * q3y + 2.0 / 3.0 * q1 * q3xx - 1.0 / 3.0 * q1 * q3yy + q3x * q3y + q2y * q3y + q2 * q3yy + q3 * q3xy)
        + 0.5 * c24 * sgxy + 0.5 * c24 * q3
        - 0.5 * c24 * (q3xx + q3yy) * sg
        - c24 * (0.5 * (q3x.square() * q3xx + 2.0 * q3x * q3y * q3xy + q3y.square() * q3yy)
            + 2.0 * (q3x * q2x * q2xx + q3x * q2y * q2xy + q3y * q2x * q2xy + q3y * q2y * q2yy)
            + 2.0 / 3.0 * (q3x * q1x * q1xx + q3x * q1y * q1xy + q3y * q1x * q1xy + q3y * q1y * q1yy)
            + 0.5 * (q3x * q4x * q4xx + q3x * q4y * q4xy + q3y * q4x * q4xy + q3y * q4y * q4yy)
            + 0.5 * (q3x * q5x * q5xx + q3x * q5y * q5xy + q3y * q5x * q5xy + q3y * q5y * q5yy)));
    assign(3, xi4
        - 0.5 * (c21 + c24 / 3.0) * (q4xx + q4yy)
        - 0.5 * c22 * (0.5 * q4xx + 0.5 * q5xy)
        - 0.5 * c24 * (2.0 / 3.0 * q1x * q4x - 1.0 / 3.0 * q1y * q4y + 2.0 / 3.0 * q1 * q4xx - 1.0 / 3.0 * q1 * q4yy + 0.5 * q3x * q4y + 0.5 * q3y * q4x + q2y * q4y + q2 * q4yy + q3 * q4xy)
        + 0.5 * c24 * q4
        - 0.5 * c24 * (q4xx + q4yy) * sg
        - c24 * (0.5 * (q4x.square() * q4xx + 2.0 * q4x * q4y * q4xy + q4y.square() * q4yy)
            + 2.0 * (q4x * q2x * q2xx + q4x * q2y * q2xy + q4y * q2x * q2xy + q4y * q2y * q2yy)
            + 2.0 / 3.0 * (q4x * q1x * q1xx + q4x * q1y * q1xy + q4y * q1x * q1xy + q4y * q1y * q1yy)
            + 0.5 * (q4x * q3x * q3xx + q4x * q3y * q3xy + q4y * q3x * q3xy + q4y * q3y * q3yy)
            + 0.5 * (q4x * q5x * q5xx + q4x * q5y * q5xy + q4y * q5x * q5xy + q4y * q5y * q5yy)));
    assign(4, xi5
        - 0.5 * (c21 + c24 / 3.0) * (q5xx + q5yy)
        - 0.5 * c22 * (0.5 * q4xy + 0.5 * q5yy)
        - 0.5 * c24 * (2.0 / 3.0 * q1x * q5x - 1.0 / 3.0 * q1y * q5y + 2.0 / 3.0 * q1 * q5xx - 1.0 / 3.0 * q1 * q5yy + 0.5 * q3x * q5y + 0.5 * q3y * q5x + q2y * q5y + q2 * q5yy + q3 * q5xy)
        + 0.5 * c24 * q5
        - 0.5 * c24 * (q5xx + q5yy) * sg
        - c24 * (0.5 * (q5x.square() * q5xx + 2.0 * q5x * q5y * q5xy + q5y.square() * q5yy)
            + 2.0 * (q5x * q2x * q2xx + q5x * q2y * q2xy + q5y * q2x * q2xy + q5y * q2y * q2yy)
            + 2.0 / 3.0 * (q5x * q1x * q1xx + q5x * q1y * q1xy + q5y * q1x * q1xy + q5y * q1y * q1yy)
            + 0.5 * (q5x * q3x * q3xx + q5x * q3y * q3xy + q5y * q3x * q3xy + q5y * q3y * q3yy)
            + 0.5 * (q5x * q4x * q4xx + q5x * q4y * q4xy + q5y * q4x * q4xy + q5y * q4y * q4yy)));
    return nu;
}

Vec nu_minus_state(const Vec& state, int n, double length, double c02, double c24) {
    const int N = n * n;
    DerivSet d = qonly_derivatives_from_state(state, n, length, true);
    const Arr q1 = d.val[0].array(), q2 = d.val[1].array(), q3 = d.val[2].array(), q4 = d.val[3].array(), q5 = d.val[4].array();
    const Arr q1x = d.x[0].array(), q2x = d.x[1].array(), q3x = d.x[2].array(), q4x = d.x[3].array(), q5x = d.x[4].array();
    const Arr q1y = d.y[0].array(), q2y = d.y[1].array(), q3y = d.y[2].array(), q4y = d.y[3].array(), q5y = d.y[4].array();
    const Arr q1xx = d.xx[0].array(), q2xx = d.xx[1].array(), q3xx = d.xx[2].array(), q4xx = d.xx[3].array(), q5xx = d.xx[4].array();
    const Arr q1xy = d.xy[0].array(), q2xy = d.xy[1].array(), q3xy = d.xy[2].array(), q4xy = d.xy[3].array(), q5xy = d.xy[4].array();
    const Arr q1yy = d.yy[0].array(), q2yy = d.yy[1].array(), q3yy = d.yy[2].array(), q4yy = d.yy[3].array(), q5yy = d.yy[4].array();
    Arr sg = 2.0 / 3.0 * (q1x.square() + q1y.square()) + 2.0 * (q2x.square() + q2y.square()) + 0.5 * (q3x.square() + q3y.square()) + 0.5 * (q4x.square() + q4y.square()) + 0.5 * (q5x.square() + q5y.square());
    Vec nu = Vec::Zero(5 * N);
    auto assign = [&](int comp, const Arr& expr) { for (int k = 0; k < N; ++k) nu[q_index(k, comp)] = expr[k]; };
    assign(0, 2.0 / 3.0 * (c02 + c24) * q1 - 2.0 / 9.0 * c24 * (q1xx + q1yy) - 2.0 / 3.0 * c24 * (q1xx + q1yy) * sg
        - 4.0 / 3.0 * c24 * (2.0 / 3.0 * (q1x.square() * q1xx + q1y.square() * q1yy + 2.0 * q1x * q1y * q1xy)
            + 2.0 * (q1x * q2x * q2xx + q1y * q2x * q2xy + q1x * q2y * q2xy + q1y * q2y * q2yy)
            + 0.5 * (q1x * q3x * q3xx + q1y * q3x * q3xy + q1x * q3y * q3xy + q1y * q3y * q3yy)
            + 0.5 * (q1x * q4x * q4xx + q1y * q4x * q4xy + q1x * q4y * q4xy + q1y * q4y * q4yy)
            + 0.5 * (q1x * q5x * q5xx + q1y * q5x * q5xy + q1x * q5y * q5xy + q1y * q5y * q5yy)));
    assign(1, 2.0 * (c02 + c24) * q2 - 2.0 / 3.0 * c24 * (q2xx + q2yy) - 2.0 * c24 * (q2xx + q2yy) * sg
        - 4.0 * c24 * (2.0 * (q2x.square() * q2xx + q2y.square() * q2yy + 2.0 * q2x * q2y * q2xy)
            + 2.0 / 3.0 * (q2x * q1x * q1xx + q2y * q1x * q1xy + q2x * q1y * q1xy + q2y * q1y * q1yy)
            + 0.5 * (q2x * q3x * q3xx + q2y * q3x * q3xy + q2x * q3y * q3xy + q2y * q3y * q3yy)
            + 0.5 * (q2x * q4x * q4xx + q2y * q4x * q4xy + q2x * q4y * q4xy + q2y * q4y * q4yy)
            + 0.5 * (q2x * q5x * q5xx + q2y * q5x * q5xy + q2x * q5y * q5xy + q2y * q5y * q5yy)));
    assign(2, 0.5 * (c02 + c24) * q3 - 1.0 / 6.0 * c24 * (q3xx + q3yy) - 0.5 * c24 * (q3xx + q3yy) * sg
        - c24 * (0.5 * (q3x.square() * q3xx + q3y.square() * q3yy + 2.0 * q3x * q3y * q3xy)
            + 2.0 * (q3x * q2x * q2xx + q3y * q2x * q2xy + q3x * q2y * q2xy + q3y * q2y * q2yy)
            + 2.0 / 3.0 * (q3x * q1x * q1xx + q3y * q1x * q1xy + q3x * q1y * q1xy + q3y * q1y * q1yy)
            + 0.5 * (q3x * q4x * q4xx + q3y * q4x * q4xy + q3x * q4y * q4xy + q3y * q4y * q4yy)
            + 0.5 * (q3x * q5x * q5xx + q3y * q5x * q5xy + q3x * q5y * q5xy + q3y * q5y * q5yy)));
    assign(3, 0.5 * (c02 + c24) * q4 - 1.0 / 6.0 * c24 * (q4xx + q4yy) - 0.5 * c24 * (q4xx + q4yy) * sg
        - c24 * (0.5 * (q4x.square() * q4xx + q4y.square() * q4yy + 2.0 * q4x * q4y * q4xy)
            + 2.0 * (q4x * q2x * q2xx + q4y * q2x * q2xy + q4x * q2y * q2xy + q4y * q2y * q2yy)
            + 2.0 / 3.0 * (q4x * q1x * q1xx + q4y * q1x * q1xy + q4x * q1y * q1xy + q4y * q1y * q1yy)
            + 0.5 * (q4x * q3x * q3xx + q4y * q3x * q3xy + q4x * q3y * q3xy + q4y * q3y * q3yy)
            + 0.5 * (q4x * q5x * q5xx + q4y * q5x * q5xy + q4x * q5y * q5xy + q4y * q5y * q5yy)));
    assign(4, 0.5 * (c02 + c24) * q5 - 1.0 / 6.0 * c24 * (q5xx + q5yy) - 0.5 * c24 * (q5xx + q5yy) * sg
        - c24 * (0.5 * (q5x.square() * q5xx + q5y.square() * q5yy + 2.0 * q5x * q5y * q5xy)
            + 2.0 * (q5x * q2x * q2xx + q5y * q2x * q2xy + q5x * q2y * q2xy + q5y * q2y * q2yy)
            + 2.0 / 3.0 * (q5x * q1x * q1xx + q5y * q1x * q1xy + q5x * q1y * q1xy + q5y * q1y * q1yy)
            + 0.5 * (q5x * q3x * q3xx + q5y * q3x * q3xy + q5x * q3y * q3xy + q5y * q3y * q3yy)
            + 0.5 * (q5x * q4x * q4xx + q5y * q4x * q4xy + q5x * q4y * q4xy + q5y * q4y * q4yy)));
    return nu;
}

std::array<Arr, 5> q_arrays_from_state(const Vec& state, int n) {
    const int N = n * n;
    std::array<Arr, 5> q{Arr(N), Arr(N), Arr(N), Arr(N), Arr(N)};
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) q[c][k] = state[state_index(k, c)];
    }
    return q;
}

std::array<Arr, 3> velocity_derivative_arrays(const Vec& state, int n, double length, int derivative) {
    auto fields = state_to_fields(state, n, 8);
    std::vector<Mat> vf{fields[5], fields[6], fields[7]};
    DerivSet d = derivatives_for_fields(vf, n, length, derivative >= 2);
    if (derivative == 0) return {d.val[0].array(), d.val[1].array(), d.val[2].array()};
    if (derivative == 1) return {d.x[0].array(), d.x[1].array(), d.x[2].array()};
    return {d.y[0].array(), d.y[1].array(), d.y[2].array()};
}

struct VelocityDerivs {
    std::array<Arr, 3> v;
    std::array<Arr, 3> x;
    std::array<Arr, 3> y;
    std::array<Arr, 3> xx;
    std::array<Arr, 3> xy;
    std::array<Arr, 3> yy;
};

VelocityDerivs velocity_derivs(const Vec& state, int n, double length, bool second) {
    auto fields = state_to_fields(state, n, 8);
    std::vector<Mat> vf{fields[5], fields[6], fields[7]};
    DerivSet d = derivatives_for_fields(vf, n, length, second);
    VelocityDerivs vd;
    for (int c = 0; c < 3; ++c) {
        vd.v[c] = d.val[c].array();
        vd.x[c] = d.x[c].array();
        vd.y[c] = d.y[c].array();
        if (second) {
            vd.xx[c] = d.xx[c].array();
            vd.xy[c] = d.xy[c].array();
            vd.yy[c] = d.yy[c].array();
        }
    }
    return vd;
}

struct BlockDerivArrays {
    std::array<Arr, 25> v;
    std::array<Arr, 25> x;
    std::array<Arr, 25> y;
};

BlockDerivArrays block_deriv_arrays(const BlockField& B, int n, double length, bool derivatives) {
    std::vector<Vec> entries = block_entries_as_fields(B);
    BlockDerivArrays out;
    if (derivatives) {
        DerivSet d = derivatives_for_fields(vec_fields_to_mats(entries, n), n, length, false);
        for (int i = 0; i < 25; ++i) {
            out.v[i] = d.val[i].array();
            out.x[i] = d.x[i].array();
            out.y[i] = d.y[i].array();
        }
    } else {
        for (int i = 0; i < 25; ++i) out.v[i] = entries[i].array();
    }
    return out;
}

const Arr& pick1(int d, const Arr& x, const Arr& y) {
    return d == 1 ? x : y;
}

const Arr& pick2(int outer, int inner, const Arr& xx, const Arr& xy, const Arr& yy) {
    if (outer == 1 && inner == 1) return xx;
    if ((outer == 1 && inner == 2) || (outer == 2 && inner == 1)) return xy;
    return yy;
}

Vec computeKappaTNProjection_cpp(const Vec& q_new, const Vec& q_old, const BlockField& B, int n, double length) {
    const int N = n * n;
    auto qv = q_arrays_from_state(q_old, n);
    auto vd = velocity_derivs(q_new, n, length, false);
    auto Bv = block_deriv_arrays(B, n, length, false).v;
    auto Jq = [&](int a, int inner, int comp) -> Arr { return qv[a - 1] * pick1(inner, vd.x[comp - 1], vd.y[comp - 1]); };
    auto JB = [&](int beta, int alpha, int inner, int comp) -> Arr { return Bv[(beta - 1) * 5 + (alpha - 1)] * pick1(inner, vd.x[comp - 1], vd.y[comp - 1]); };
    Arr J1 =  2.0 / 9.0 * JB(1,1,2,2) - 4.0 / 9.0 * JB(1,1,1,1) - 2.0 / 3.0 * JB(2,1,2,2)
        - 1.0 / 3.0 * JB(3,1,1,2) - 1.0 / 3.0 * JB(3,1,2,1) - 1.0 / 3.0 * JB(4,1,1,3) - 1.0 / 3.0 * JB(5,1,2,3)
        + 4.0 / 21.0 * Jq(1,1,1) - 2.0 / 21.0 * Jq(1,2,2) - 3.0 / 7.0 * Jq(3,1,2) - 2.0 / 7.0 * Jq(2,2,2)
        + 4.0 / 7.0 * Jq(3,2,1) - 3.0 / 7.0 * Jq(4,1,3) - 1.0 / 7.0 * Jq(5,2,3);
    Arr J2 =  2.0 / 3.0 * JB(1,2,2,2) - 4.0 / 3.0 * JB(1,2,1,1) - 2.0 * JB(2,2,2,2)
        - JB(3,2,1,2) - JB(3,2,2,1) - JB(4,2,1,3) - JB(5,2,2,3)
        - 4.0 / 7.0 * Jq(2,1,1) - 2.0 / 7.0 * Jq(1,2,2) + 5.0 / 7.0 * Jq(3,1,2)
        + 2.0 / 7.0 * Jq(2,2,2) - 2.0 / 7.0 * Jq(3,2,1) - 5.0 / 7.0 * Jq(4,1,3) - Jq(5,2,3);
    Arr J3 =  1.0 / 6.0 * JB(1,3,2,2) - 1.0 / 3.0 * JB(1,3,1,1) - 0.5 * JB(2,3,2,2)
        - 0.25 * JB(3,3,1,2) - 0.25 * JB(3,3,2,1) - 0.25 * JB(4,3,1,3) - 0.25 * JB(5,3,2,3)
        + 4.0 / 7.0 * Jq(1,1,2) - 3.0 / 7.0 * Jq(1,2,1) - 2.0 / 7.0 * Jq(2,1,2)
        + 1.0 / 14.0 * Jq(3,1,1) + 5.0 / 7.0 * Jq(2,2,1) + 1.0 / 14.0 * Jq(3,2,2)
        - 1.0 / 7.0 * Jq(5,1,3) - 1.0 / 7.0 * Jq(4,2,3);
    Arr J4 =  1.0 / 6.0 * JB(1,4,2,2) - 1.0 / 3.0 * JB(1,4,1,1) - 0.5 * JB(2,4,2,2)
        - 0.25 * JB(3,4,1,2) - 0.25 * JB(3,4,2,1) - 0.25 * JB(4,4,1,3) - 0.25 * JB(5,4,2,3)
        + 4.0 / 7.0 * Jq(1,1,3) + 2.0 / 7.0 * Jq(2,1,3) + 1.0 / 14.0 * Jq(4,1,1)
        - 1.0 / 7.0 * Jq(5,1,2) + 5.0 / 14.0 * Jq(3,2,3) - 1.0 / 7.0 * Jq(4,2,2) + 5.0 / 14.0 * Jq(5,2,1);
    Arr J5 =  1.0 / 6.0 * JB(1,5,2,2) - 1.0 / 3.0 * JB(1,5,1,1) - 0.5 * JB(2,5,2,2)
        - 0.25 * JB(3,5,1,2) - 0.25 * JB(3,5,2,1) - 0.25 * JB(4,5,1,3) - 0.25 * JB(5,5,2,3)
        - 1.0 / 7.0 * Jq(1,2,3) + 5.0 / 14.0 * Jq(3,1,3) + 5.0 / 14.0 * Jq(4,1,2)
        - 1.0 / 7.0 * Jq(5,1,1) + Jq(2,2,3) - 1.0 / 7.0 * Jq(4,2,1) + 1.0 / 14.0 * Jq(5,2,2);
    Vec J = Vec::Zero(5 * N);
    for (int k = 0; k < N; ++k) {
        J[q_index(k, 0)] = 1.5 * J1[k];
        J[q_index(k, 1)] = 0.5 * J2[k];
        J[q_index(k, 2)] = 2.0 * J3[k];
        J[q_index(k, 3)] = 2.0 * J4[k];
        J[q_index(k, 4)] = 2.0 * J5[k];
    }
    return J;
}

Vec computeDivNMuS_cpp(const Vec& q_old, const Vec& mu, const BlockField& B, int n, double length) {
    const int N = n * n;
    DerivSet qd = qonly_derivatives_from_state(q_old, n, length, false);
    DerivSet md = derivatives_for_interleaved(mu, n, length, 5, false);
    BlockDerivArrays bd = block_deriv_arrays(B, n, length, true);
    std::array<Arr, 5> qv, qx, qy, muv, mux, muy;
    for (int i = 0; i < 5; ++i) {
        qv[i] = qd.val[i].array(); qx[i] = qd.x[i].array(); qy[i] = qd.y[i].array();
        muv[i] = md.val[i].array(); mux[i] = md.x[i].array(); muy[i] = md.y[i].array();
    }
    auto D = [](const Arr& A, const Arr& dA, const Arr& M, const Arr& dM) -> Arr { return A * dM + M * dA; };
    auto Hq = [&](int a, int d, int b) -> Arr { return D(qv[a-1], pick1(d, qx[a-1], qy[a-1]), muv[b-1], pick1(d, mux[b-1], muy[b-1])); };
    auto HB = [&](int beta, int alpha, int d) -> Arr {
        int idx = (beta - 1) * 5 + (alpha - 1);
        return D(bd.v[idx], pick1(d, bd.x[idx], bd.y[idx]), muv[alpha-1], pick1(d, mux[alpha-1], muy[alpha-1]));
    };
    Arr h1 =
        2.0/7.0*Hq(1,1,1) -2.0/7.0*Hq(2,1,2) +6.0/7.0*Hq(3,2,1) -6.0/7.0*Hq(1,2,3)
        -1.0/7.0*Hq(3,2,2) +1.0/7.0*Hq(3,1,3) +10.0/7.0*Hq(2,2,3) +1.0/7.0*Hq(4,1,4)
        +5.0/7.0*Hq(5,2,4) -2.0/7.0*Hq(5,1,5) -2.0/7.0*Hq(4,2,5)
        -2.0/3.0*HB(1,1,1) -2.0/3.0*HB(1,2,1) -2.0/3.0*HB(1,3,1) -2.0/3.0*HB(1,4,1) -2.0/3.0*HB(1,5,1)
        -0.5*HB(3,1,2) -0.5*HB(3,2,2) -0.5*HB(3,3,2) -0.5*HB(3,4,2) -0.5*HB(3,5,2);
    Arr h2 =
        -1.0/7.0*Hq(1,2,1) -9.0/14.0*Hq(3,1,1) -3.0/7.0*Hq(2,2,1) -1.0/7.0*Hq(1,2,2)
        +8.0/7.0*Hq(1,1,3) +5.0/14.0*Hq(3,1,2) +1.0/7.0*Hq(2,2,2) -4.0/7.0*Hq(2,1,3)
        +1.0/7.0*Hq(3,2,3) -2.0/7.0*Hq(5,1,4) -2.0/7.0*Hq(4,2,4) +5.0/7.0*Hq(4,1,5)
        +1.0/7.0*Hq(5,2,5)
        +1.0/3.0*HB(1,1,2) +1.0/3.0*HB(1,2,2) +1.0/3.0*HB(1,3,2) +1.0/3.0*HB(1,4,2) +1.0/3.0*HB(1,5,2)
        -HB(2,1,2) -HB(2,2,2) -HB(2,3,2) -HB(2,4,2) -HB(2,5,2)
        -0.5*HB(3,1,1) -0.5*HB(3,2,1) -0.5*HB(3,3,1) -0.5*HB(3,4,1) -0.5*HB(3,5,1);
    Arr h3 =
        8.0/7.0*Hq(1,1,4) -9.0/14.0*Hq(4,1,1) -5.0/14.0*Hq(4,1,2) +4.0/7.0*Hq(2,1,4)
        -3.0/14.0*Hq(5,2,1) -2.0/7.0*Hq(1,2,5) -0.5*Hq(5,2,2) -2.0/7.0*Hq(5,1,3)
        -2.0/7.0*Hq(4,2,3) +5.0/7.0*Hq(3,2,4) +5.0/7.0*Hq(3,1,5) +2.0*Hq(2,2,5)
        -0.5*HB(4,1,1) -0.5*HB(4,2,1) -0.5*HB(4,3,1) -0.5*HB(4,4,1) -0.5*HB(4,5,1)
        -0.5*HB(5,1,2) -0.5*HB(5,2,2) -0.5*HB(5,3,2) -0.5*HB(5,4,2) -0.5*HB(5,5,2);
    Vec h = Vec::Zero(3 * N);
    for (int k = 0; k < N; ++k) {
        h[v_index(k,0)] = h1[k]; h[v_index(k,1)] = h2[k]; h[v_index(k,2)] = h3[k];
    }
    return h;
}

Vec computeDivKappaM4_cpp(const Vec& q_new, const Vec& q_old, const BlockField& B, int n, double length) {
    const int N = n * n;
    DerivSet qd = qonly_derivatives_from_state(q_old, n, length, false);
    VelocityDerivs vd = velocity_derivs(q_new, n, length, true);
    BlockDerivArrays bd = block_deriv_arrays(B, n, length, true);
    std::array<Arr, 5> qv, qx, qy;
    for (int i = 0; i < 5; ++i) { qv[i] = qd.val[i].array(); qx[i] = qd.x[i].array(); qy[i] = qd.y[i].array(); }
    auto Gq = [&](int a, int outer, int inner, int comp) -> Arr {
        return qv[a-1] * pick2(outer, inner, vd.xx[comp-1], vd.xy[comp-1], vd.yy[comp-1])
            + pick1(outer, qx[a-1], qy[a-1]) * pick1(inner, vd.x[comp-1], vd.y[comp-1]);
    };
    auto GB = [&](int alpha, int beta, int outer, int inner, int comp) -> Arr {
        int idx = (alpha - 1) * 5 + (beta - 1);
        return bd.v[idx] * pick2(outer, inner, vd.xx[comp-1], vd.xy[comp-1], vd.yy[comp-1])
            + pick1(outer, bd.x[idx], bd.y[idx]) * pick1(inner, vd.x[comp-1], vd.y[comp-1]);
    };
    auto GV = [&](int outer, int inner, int comp) -> Arr { return pick2(outer, inner, vd.xx[comp-1], vd.xy[comp-1], vd.yy[comp-1]); };
    Arr g1 =
        1.0/5.0*GV(1,1,1) +1.0/15.0*GV(2,1,2) +1.0/15.0*GV(1,2,2) +1.0/15.0*GV(2,2,1)
        +4.0/7.0*Gq(1,1,1,1) +1.0/21.0*Gq(1,2,1,2) +1.0/21.0*Gq(1,1,2,2) +1.0/21.0*Gq(1,2,2,1)
        +3.0/14.0*Gq(3,1,1,2) +1.0/7.0*Gq(2,2,1,2) +3.0/14.0*Gq(3,2,1,1) +1.0/7.0*Gq(2,1,2,2)
        +3.0/14.0*Gq(3,1,2,1) +1.0/7.0*Gq(2,2,2,1) +3.0/14.0*Gq(4,1,1,3) +3.0/14.0*Gq(3,2,2,2)
        +1.0/14.0*Gq(5,2,1,3) +1.0/14.0*Gq(5,1,2,3) +1.0/14.0*Gq(4,2,2,3)
        +4.0/9.0*GB(1,1,1,1,1) -2.0/9.0*GB(1,1,1,2,2) +1.0/3.0*GB(1,3,2,1,1) -1.0/6.0*GB(1,3,2,2,2)
        +2.0/3.0*GB(2,1,1,2,2) +0.5*GB(2,3,2,2,2) +1.0/3.0*GB(3,1,1,1,2) +1.0/3.0*GB(3,1,1,2,1)
        +0.25*GB(3,3,2,1,2) +0.25*GB(3,3,2,2,1) +1.0/3.0*GB(4,1,1,1,3) +0.25*GB(4,3,2,1,3)
        +1.0/3.0*GB(5,1,1,2,3) +0.25*GB(5,3,2,2,3);
    Arr g2 =
        1.0/15.0*GV(1,1,2) +1.0/15.0*GV(2,1,1) +1.0/15.0*GV(1,2,1) +1.0/5.0*GV(2,2,2)
        +1.0/21.0*Gq(1,1,1,2) +1.0/21.0*Gq(1,2,1,1) +1.0/21.0*Gq(1,1,2,1)
        +1.0/7.0*Gq(2,1,1,2) +3.0/14.0*Gq(3,1,1,1) +1.0/7.0*Gq(2,2,1,1) +1.0/7.0*Gq(2,1,2,1)
        -2.0/7.0*Gq(1,2,2,2) +3.0/14.0*Gq(3,2,1,2) +3.0/14.0*Gq(3,1,2,2) +6.0/7.0*Gq(2,2,2,2)
        +3.0/14.0*Gq(3,2,2,1) +1.0/14.0*Gq(5,1,1,3) +1.0/14.0*Gq(4,2,1,3) +1.0/14.0*Gq(4,1,2,3)
        +3.0/14.0*Gq(5,2,2,3)
        -2.0/9.0*GB(1,1,2,1,1) +2.0/3.0*GB(1,2,2,1,1) +1.0/3.0*GB(1,3,1,1,1)
        +1.0/9.0*GB(1,1,2,2,2) -1.0/3.0*GB(1,2,2,2,2) -1.0/6.0*GB(1,3,1,2,2)
        -1.0/3.0*GB(2,1,2,2,2) +GB(2,2,2,2,2) +0.5*GB(2,3,1,2,2)
        -1.0/6.0*GB(3,1,2,1,2) -1.0/6.0*GB(3,1,2,2,1) +0.5*GB(3,2,2,1,2) +0.5*GB(3,2,2,2,1)
        +0.25*GB(3,3,1,1,2) +0.25*GB(3,3,1,2,1) -1.0/6.0*GB(4,1,2,1,3) +0.5*GB(4,2,2,1,3)
        +0.25*GB(4,3,1,1,3) -1.0/6.0*GB(5,1,2,2,3) +0.5*GB(5,2,2,2,3) +0.25*GB(5,3,1,2,3);
    Arr g3 =
        1.0/15.0*GV(1,1,3) +1.0/15.0*GV(2,2,3) +1.0/21.0*Gq(1,1,1,3) -1.0/7.0*Gq(2,1,1,3)
        +3.0/14.0*Gq(4,1,1,1) -2.0/21.0*Gq(1,2,2,3) +1.0/14.0*Gq(5,1,1,2) +1.0/14.0*Gq(3,2,1,3)
        +1.0/14.0*Gq(4,2,1,2) +1.0/14.0*Gq(5,2,1,1) +1.0/14.0*Gq(3,1,2,3) +1.0/14.0*Gq(4,1,2,2)
        +1.0/14.0*Gq(5,1,2,1) +1.0/14.0*Gq(4,2,2,1) +3.0/14.0*Gq(5,2,2,2)
        +1.0/3.0*GB(1,4,1,1,1) -1.0/6.0*GB(1,4,1,2,2) +1.0/3.0*GB(1,5,2,1,1) -1.0/6.0*GB(1,5,2,2,2)
        +0.5*GB(2,4,1,2,2) +0.5*GB(2,5,2,2,2) +0.25*GB(3,4,1,1,2) +0.25*GB(3,4,1,2,1)
        +0.25*GB(3,5,2,1,2) +0.25*GB(3,5,2,2,1) +0.25*GB(4,4,1,1,3) +0.25*GB(4,5,2,1,3)
        +0.25*GB(5,4,1,2,3) +0.25*GB(5,5,2,2,3);
    Vec g = Vec::Zero(3 * N);
    for (int k = 0; k < N; ++k) {
        g[v_index(k,0)] = g1[k]; g[v_index(k,1)] = g2[k]; g[v_index(k,2)] = g3[k];
    }
    return g;
}

Vec dmu_plus_action_qonly(const Vec& w, const Vec& q_new, double length, double c21, double c22, double c24, int n) {
    const int N = n * n;
    DerivSet qd = derivatives_for_interleaved(q_new, n, length, 5, true);
    DerivSet wd = derivatives_for_interleaved(w, n, length, 5, true);
    std::array<Arr,5> qv, qx, qy, qxx, qxy, qyy, wv, wx, wy, wxx, wxy, wyy;
    for (int i = 0; i < 5; ++i) {
        qv[i] = qd.val[i].array(); qx[i] = qd.x[i].array(); qy[i] = qd.y[i].array();
        qxx[i] = qd.xx[i].array(); qxy[i] = qd.xy[i].array(); qyy[i] = qd.yy[i].array();
        wv[i] = wd.val[i].array(); wx[i] = wd.x[i].array(); wy[i] = wd.y[i].array();
        wxx[i] = wd.xx[i].array(); wxy[i] = wd.xy[i].array(); wyy[i] = wd.yy[i].array();
    }

    Arr sgx = 2.0/3.0*qx[0].square() + 2.0*qx[1].square() + 0.5*qx[2].square() + 0.5*qx[3].square() + 0.5*qx[4].square();
    Arr sgy = 2.0/3.0*qy[0].square() + 2.0*qy[1].square() + 0.5*qy[2].square() + 0.5*qy[3].square() + 0.5*qy[4].square();
    Arr sg = sgx + sgy;
    Arr Hgx = 4.0/3.0*qx[0]*wx[0] + 4.0*qx[1]*wx[1] + qx[2]*wx[2] + qx[3]*wx[3] + qx[4]*wx[4];
    Arr Hgy = 4.0/3.0*qy[0]*wy[0] + 4.0*qy[1]*wy[1] + qy[2]*wy[2] + qy[3]*wy[3] + qy[4]*wy[4];
    Arr Hg = Hgx + Hgy;
    std::array<Arr,5> lapw, lapq;
    for (int i = 0; i < 5; ++i) {
        lapw[i] = wxx[i] + wyy[i];
        lapq[i] = qxx[i] + qyy[i];
    }
    Vec xiwv = quasi_entropy2_dec2_action_qonly(q_new, w);
    std::array<Arr,5> xiw;
    for (int c = 0; c < 5; ++c) {
        xiw[c] = Arr(N);
        for (int k = 0; k < N; ++k) xiw[c][k] = xiwv[q_index(k, c)];
    }
    Vec out = Vec::Zero(5 * N);
    auto assign = [&](int comp, const Arr& expr) {
        for (int k = 0; k < N; ++k) out[q_index(k, comp)] = expr[k];
    };

    assign(0, xiw[0]
        - 2.0/3.0*(c21 + c24/3.0)*lapw[0]
        - c22*(4.0/9.0*wxx[0] + 1.0/9.0*wyy[0] - 1.0/3.0*wyy[1] + 1.0/6.0*wxy[2])
        + c24*(1.0/3.0*Hgx - 1.0/6.0*Hgy)
        - c24*(8.0/9.0*wx[0]*qx[0] + 4.0/9.0*wv[0]*qxx[0] + 4.0/9.0*qv[0]*wxx[0]
            -4.0/9.0*wy[0]*qy[0] -2.0/9.0*wv[0]*qyy[0] -2.0/9.0*qv[0]*wyy[0]
            +1.0/3.0*wx[2]*qy[0] +1.0/3.0*qx[2]*wy[0] +1.0/3.0*wy[2]*qx[0] +1.0/3.0*qy[2]*wx[0]
            +2.0/3.0*wy[1]*qy[0] +2.0/3.0*qy[1]*wy[0] +2.0/3.0*wv[1]*qyy[0] +2.0/3.0*qv[1]*wyy[0]
            +2.0/3.0*wv[2]*qxy[0] +2.0/3.0*qv[2]*wxy[0])
        + 2.0/3.0*c24*wv[0]
        - 2.0/3.0*c24*lapw[0]*sg
        - 2.0/3.0*c24*lapq[0]*Hg
        - 4.0/3.0*c24*(
            2.0/3.0*(wx[0]*qx[0]*qxx[0] + 2.0*wx[0]*qy[0]*qxy[0] + wy[0]*qy[0]*qyy[0])
            +2.0/3.0*(qx[0]*wx[0]*qxx[0] + 2.0*qx[0]*wy[0]*qxy[0] + qy[0]*wy[0]*qyy[0])
            +2.0/3.0*(qx[0]*qx[0]*wxx[0] + 2.0*qx[0]*qy[0]*wxy[0] + qy[0]*qy[0]*wyy[0])
            +2.0*(wx[0]*qx[1]*qxx[1] + wx[0]*qy[1]*qxy[1] + wy[0]*qx[1]*qxy[1] + wy[0]*qy[1]*qyy[1])
            +2.0*(qx[0]*wx[1]*qxx[1] + qx[0]*wy[1]*qxy[1] + qy[0]*wx[1]*qxy[1] + qy[0]*wy[1]*qyy[1])
            +2.0*(qx[0]*qx[1]*wxx[1] + qx[0]*qy[1]*wxy[1] + qy[0]*qx[1]*wxy[1] + qy[0]*qy[1]*wyy[1])
            +0.5*(wx[0]*qx[2]*qxx[2] + wx[0]*qy[2]*qxy[2] + wy[0]*qx[2]*qxy[2] + wy[0]*qy[2]*qyy[2])
            +0.5*(qx[0]*wx[2]*qxx[2] + qx[0]*wy[2]*qxy[2] + qy[0]*wx[2]*qxy[2] + qy[0]*wy[2]*qyy[2])
            +0.5*(qx[0]*qx[2]*wxx[2] + qx[0]*qy[2]*wxy[2] + qy[0]*qx[2]*wxy[2] + qy[0]*qy[2]*wyy[2])
            +0.5*(wx[0]*qx[3]*qxx[3] + wx[0]*qy[3]*qxy[3] + wy[0]*qx[3]*qxy[3] + wy[0]*qy[3]*qyy[3])
            +0.5*(qx[0]*wx[3]*qxx[3] + qx[0]*wy[3]*qxy[3] + qy[0]*wx[3]*qxy[3] + qy[0]*wy[3]*qyy[3])
            +0.5*(qx[0]*qx[3]*wxx[3] + qx[0]*qy[3]*wxy[3] + qy[0]*qx[3]*wxy[3] + qy[0]*qy[3]*wyy[3])
            +0.5*(wx[0]*qx[4]*qxx[4] + wx[0]*qy[4]*qxy[4] + wy[0]*qx[4]*qxy[4] + wy[0]*qy[4]*qyy[4])
            +0.5*(qx[0]*wx[4]*qxx[4] + qx[0]*wy[4]*qxy[4] + qy[0]*wx[4]*qxy[4] + qy[0]*wy[4]*qyy[4])
            +0.5*(qx[0]*qx[4]*wxx[4] + qx[0]*qy[4]*wxy[4] + qy[0]*qx[4]*wxy[4] + qy[0]*qy[4]*wyy[4])));

    assign(1, xiw[1]
        - 2.0*(c21 + c24/3.0)*lapw[1]
        - c22*(-1.0/3.0*wyy[0] + 0.5*wxy[2] + wyy[1])
        + 0.5*c24*Hgy
        - c24*(4.0/3.0*wx[0]*qx[1] +4.0/3.0*qx[0]*wx[1] +4.0/3.0*wv[0]*qxx[1] +4.0/3.0*qv[0]*wxx[1]
            -2.0/3.0*wy[0]*qy[1] -2.0/3.0*qy[0]*wy[1] -2.0/3.0*wv[0]*qyy[1] -2.0/3.0*qv[0]*wyy[1]
            +4.0*wy[1]*qy[1] +2.0*wv[1]*qyy[1] +2.0*qv[1]*wyy[1]
            +wx[2]*qy[1] + qx[2]*wy[1] + wy[2]*qx[1] + qy[2]*wx[1]
            +2.0*wv[2]*qxy[1] +2.0*qv[2]*wxy[1])
        + 2.0*c24*wv[1]
        - 2.0*c24*lapw[1]*sg
        - 2.0*c24*lapq[1]*Hg
        - 4.0*c24*(
            2.0*(wx[1]*qx[1]*qxx[1] + 2.0*wx[1]*qy[1]*qxy[1] + wy[1]*qy[1]*qyy[1])
            +2.0*(qx[1]*wx[1]*qxx[1] + 2.0*qx[1]*wy[1]*qxy[1] + qy[1]*wy[1]*qyy[1])
            +2.0*(qx[1]*qx[1]*wxx[1] + 2.0*qx[1]*qy[1]*wxy[1] + qy[1]*qy[1]*wyy[1])
            +2.0/3.0*(wx[1]*qx[0]*qxx[0] + wx[1]*qy[0]*qxy[0] + wy[1]*qx[0]*qxy[0] + wy[1]*qy[0]*qyy[0])
            +2.0/3.0*(qx[1]*wx[0]*qxx[0] + qx[1]*wy[0]*qxy[0] + qy[1]*wx[0]*qxy[0] + qy[1]*wy[0]*qyy[0])
            +2.0/3.0*(qx[1]*qx[0]*wxx[0] + qx[1]*qy[0]*wxy[0] + qy[1]*qx[0]*wxy[0] + qy[1]*qy[0]*wyy[0])
            +0.5*(wx[1]*qx[2]*qxx[2] + wx[1]*qy[2]*qxy[2] + wy[1]*qx[2]*qxy[2] + wy[1]*qy[2]*qyy[2])
            +0.5*(qx[1]*wx[2]*qxx[2] + qx[1]*wy[2]*qxy[2] + qy[1]*wx[2]*qxy[2] + qy[1]*wy[2]*qyy[2])
            +0.5*(qx[1]*qx[2]*wxx[2] + qx[1]*qy[2]*wxy[2] + qy[1]*qx[2]*wxy[2] + qy[1]*qy[2]*wyy[2])
            +0.5*(wx[1]*qx[3]*qxx[3] + wx[1]*qy[3]*qxy[3] + wy[1]*qx[3]*qxy[3] + wy[1]*qy[3]*qyy[3])
            +0.5*(qx[1]*wx[3]*qxx[3] + qx[1]*wy[3]*qxy[3] + qy[1]*wx[3]*qxy[3] + qy[1]*wy[3]*qyy[3])
            +0.5*(qx[1]*qx[3]*wxx[3] + qx[1]*qy[3]*wxy[3] + qy[1]*qx[3]*wxy[3] + qy[1]*qy[3]*wyy[3])
            +0.5*(wx[1]*qx[4]*qxx[4] + wx[1]*qy[4]*qxy[4] + wy[1]*qx[4]*qxy[4] + wy[1]*qy[4]*qyy[4])
            +0.5*(qx[1]*wx[4]*qxx[4] + qx[1]*wy[4]*qxy[4] + qy[1]*wx[4]*qxy[4] + qy[1]*wy[4]*qyy[4])
            +0.5*(qx[1]*qx[4]*wxx[4] + qx[1]*qy[4]*wxy[4] + qy[1]*qx[4]*wxy[4] + qy[1]*qy[4]*wyy[4])));

    assign(2, xiw[2]
        -0.5*(c21 + c24/3.0)*lapw[2]
        -c22*(1.0/6.0*wxy[0] +0.5*wxy[1] +0.25*wxx[2] +0.25*wyy[2])
        +0.5*c24*(2.0/3.0*wx[0]*qy[0] +2.0*wx[1]*qy[1] +0.5*wx[2]*qy[2] +0.5*wx[3]*qy[3] +0.5*wx[4]*qy[4]
            +2.0/3.0*qx[0]*wy[0] +2.0*qx[1]*wy[1] +0.5*qx[2]*wy[2] +0.5*qx[3]*wy[3] +0.5*qx[4]*wy[4])
        -0.25*c24*(4.0/3.0*wx[0]*qx[2] +4.0/3.0*qx[0]*wx[2] +4.0/3.0*wv[0]*qxx[2] +4.0/3.0*qv[0]*wxx[2]
            -2.0/3.0*wy[0]*qy[2] -2.0/3.0*qy[0]*wy[2] -2.0/3.0*wv[0]*qyy[2] -2.0/3.0*qv[0]*wyy[2]
            +2.0*wy[1]*qy[2] +2.0*qy[1]*wy[2] +2.0*wv[1]*qyy[2] +2.0*qv[1]*wyy[2]
            +2.0*wx[2]*qy[2] +2.0*qx[2]*wy[2] +2.0*wv[2]*qxy[2] +2.0*qv[2]*wxy[2])
        +0.5*c24*wv[2]
        -0.5*c24*lapw[2]*sg
        -0.5*c24*lapq[2]*Hg
        -c24*(
            0.5*(wx[2]*qx[2]*qxx[2] + 2.0*wx[2]*qy[2]*qxy[2] + wy[2]*qy[2]*qyy[2])
            +0.5*(qx[2]*wx[2]*qxx[2] + 2.0*qx[2]*wy[2]*qxy[2] + qy[2]*wy[2]*qyy[2])
            +0.5*(qx[2]*qx[2]*wxx[2] + 2.0*qx[2]*qy[2]*wxy[2] + qy[2]*qy[2]*wyy[2])
            +2.0/3.0*(wx[2]*qx[0]*qxx[0] + wx[2]*qy[0]*qxy[0] + wy[2]*qx[0]*qxy[0] + wy[2]*qy[0]*qyy[0])
            +2.0/3.0*(qx[2]*wx[0]*qxx[0] + qx[2]*wy[0]*qxy[0] + qy[2]*wx[0]*qxy[0] + qy[2]*wy[0]*qyy[0])
            +2.0/3.0*(qx[2]*qx[0]*wxx[0] + qx[2]*qy[0]*wxy[0] + qy[2]*qx[0]*wxy[0] + qy[2]*qy[0]*wyy[0])
            +2.0*(wx[2]*qx[1]*qxx[1] + wx[2]*qy[1]*qxy[1] + wy[2]*qx[1]*qxy[1] + wy[2]*qy[1]*qyy[1])
            +2.0*(qx[2]*wx[1]*qxx[1] + qx[2]*wy[1]*qxy[1] + qy[2]*wx[1]*qxy[1] + qy[2]*wy[1]*qyy[1])
            +2.0*(qx[2]*qx[1]*wxx[1] + qx[2]*qy[1]*wxy[1] + qy[2]*qx[1]*wxy[1] + qy[2]*qy[1]*wyy[1])
            +0.5*(wx[2]*qx[3]*qxx[3] + wx[2]*qy[3]*qxy[3] + wy[2]*qx[3]*qxy[3] + wy[2]*qy[3]*qyy[3])
            +0.5*(qx[2]*wx[3]*qxx[3] + qx[2]*wy[3]*qxy[3] + qy[2]*wx[3]*qxy[3] + qy[2]*wy[3]*qyy[3])
            +0.5*(qx[2]*qx[3]*wxx[3] + qx[2]*qy[3]*wxy[3] + qy[2]*qx[3]*wxy[3] + qy[2]*qy[3]*wyy[3])
            +0.5*(wx[2]*qx[4]*qxx[4] + wx[2]*qy[4]*qxy[4] + wy[2]*qx[4]*qxy[4] + wy[2]*qy[4]*qyy[4])
            +0.5*(qx[2]*wx[4]*qxx[4] + qx[2]*wy[4]*qxy[4] + qy[2]*wx[4]*qxy[4] + qy[2]*wy[4]*qyy[4])
            +0.5*(qx[2]*qx[4]*wxx[4] + qx[2]*qy[4]*wxy[4] + qy[2]*qx[4]*wxy[4] + qy[2]*qy[4]*wyy[4])));

    for (int comp = 3; comp <= 4; ++comp) {
        const int other = comp == 3 ? 4 : 3;
        Arr c22term = comp == 3 ? (wxx[3] + wxy[4]) : (wxy[3] + wyy[4]);
        assign(comp, xiw[comp]
            -0.5*(c21 + c24/3.0)*lapw[comp]
            -0.25*c22*c22term
            -0.25*c24*(4.0/3.0*wx[0]*qx[comp] +4.0/3.0*qx[0]*wx[comp] +4.0/3.0*wv[0]*qxx[comp] +4.0/3.0*qv[0]*wxx[comp]
                -2.0/3.0*wy[0]*qy[comp] -2.0/3.0*qy[0]*wy[comp] -2.0/3.0*wv[0]*qyy[comp] -2.0/3.0*qv[0]*wyy[comp]
                +2.0*wy[1]*qy[comp] +2.0*qy[1]*wy[comp] +2.0*wv[1]*qyy[comp] +2.0*qv[1]*wyy[comp]
                +wx[2]*qy[comp] +qx[2]*wy[comp] +wy[2]*qx[comp] +qy[2]*wx[comp] +2.0*wv[2]*qxy[comp] +2.0*qv[2]*wxy[comp])
            +0.5*c24*wv[comp]
            -0.5*c24*lapw[comp]*sg
            -0.5*c24*lapq[comp]*Hg
            -c24*(
                0.5*(wx[comp]*qx[comp]*qxx[comp] +2.0*wx[comp]*qy[comp]*qxy[comp] +wy[comp]*qy[comp]*qyy[comp])
                +0.5*(qx[comp]*wx[comp]*qxx[comp] +2.0*qx[comp]*wy[comp]*qxy[comp] +qy[comp]*wy[comp]*qyy[comp])
                +0.5*(qx[comp]*qx[comp]*wxx[comp] +2.0*qx[comp]*qy[comp]*wxy[comp] +qy[comp]*qy[comp]*wyy[comp])
                +2.0/3.0*(wx[comp]*qx[0]*qxx[0] +wx[comp]*qy[0]*qxy[0] +wy[comp]*qx[0]*qxy[0] +wy[comp]*qy[0]*qyy[0])
                +2.0/3.0*(qx[comp]*wx[0]*qxx[0] +qx[comp]*wy[0]*qxy[0] +qy[comp]*wx[0]*qxy[0] +qy[comp]*wy[0]*qyy[0])
                +2.0/3.0*(qx[comp]*qx[0]*wxx[0] +qx[comp]*qy[0]*wxy[0] +qy[comp]*qx[0]*wxy[0] +qy[comp]*qy[0]*wyy[0])
                +2.0*(wx[comp]*qx[1]*qxx[1] +wx[comp]*qy[1]*qxy[1] +wy[comp]*qx[1]*qxy[1] +wy[comp]*qy[1]*qyy[1])
                +2.0*(qx[comp]*wx[1]*qxx[1] +qx[comp]*wy[1]*qxy[1] +qy[comp]*wx[1]*qxy[1] +qy[comp]*wy[1]*qyy[1])
                +2.0*(qx[comp]*qx[1]*wxx[1] +qx[comp]*qy[1]*wxy[1] +qy[comp]*qx[1]*wxy[1] +qy[comp]*qy[1]*wyy[1])
                +0.5*(wx[comp]*qx[2]*qxx[2] +wx[comp]*qy[2]*qxy[2] +wy[comp]*qx[2]*qxy[2] +wy[comp]*qy[2]*qyy[2])
                +0.5*(qx[comp]*wx[2]*qxx[2] +qx[comp]*wy[2]*qxy[2] +qy[comp]*wx[2]*qxy[2] +qy[comp]*wy[2]*qyy[2])
                +0.5*(qx[comp]*qx[2]*wxx[2] +qx[comp]*qy[2]*wxy[2] +qy[comp]*qx[2]*wxy[2] +qy[comp]*qy[2]*wyy[2])
                +0.5*(wx[comp]*qx[other]*qxx[other] +wx[comp]*qy[other]*qxy[other] +wy[comp]*qx[other]*qxy[other] +wy[comp]*qy[other]*qyy[other])
                +0.5*(qx[comp]*wx[other]*qxx[other] +qx[comp]*wy[other]*qxy[other] +qy[comp]*wx[other]*qxy[other] +qy[comp]*wy[other]*qyy[other])
                +0.5*(qx[comp]*qx[other]*wxx[other] +qx[comp]*qy[other]*wxy[other] +qy[comp]*qx[other]*wxy[other] +qy[comp]*qy[other]*wyy[other])));
    }
    return out;
}

std::pair<Vec, Vec> gauss_radau(int N) {
    if (N == 1) return {Vec::Ones(1), Vec::Ones(1)};
    Vec alpha(N - 1);
    Vec beta(std::max(0, N - 2));
    for (int k = 0; k <= N - 2; ++k) alpha[k] = -1.0 / ((2.0 * k + 1.0) * (2.0 * k + 3.0));
    for (int k = 1; k <= N - 2; ++k) beta[k - 1] = std::sqrt(static_cast<double>(k * (k + 1)) / std::pow(2.0 * k + 1.0, 2));
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(N - 1, N - 1);
    J.diagonal() = alpha;
    for (int k = 0; k < N - 2; ++k) {
        J(k, k + 1) = beta[k];
        J(k + 1, k) = beta[k];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(J);
    Vec t(N);
    t.head(N - 1) = es.eigenvalues();
    t[N - 1] = 1.0;
    auto legendre = [](int n, double x) {
        if (n == 0) return 1.0;
        if (n == 1) return x;
        double pm2 = 1.0, pm1 = x, p = x;
        for (int k = 2; k <= n; ++k) {
            p = ((2.0 * k - 1.0) * x * pm1 - (k - 1.0) * pm2) / k;
            pm2 = pm1; pm1 = p;
        }
        return p;
    };
    Vec wt(N);
    for (int i = 0; i < N - 1; ++i) {
        double p = legendre(N - 1, t[i]);
        wt[i] = (1.0 + t[i]) / (static_cast<double>(N * N) * p * p);
    }
    wt[N - 1] = 2.0 / static_cast<double>(N * N);
    return {0.5 * (t.array() + 1.0).matrix(), 0.5 * wt};
}

Vec pressure_derivative(const Vec& p, int n, double length, int direction) {
    std::vector<Mat> pf{vec_to_mat(p, n)};
    DerivSet d = derivatives_for_fields(pf, n, length, false);
    return direction == 1 ? d.x[0] : d.y[0];
}

Mat legendre_poisson_dirichlet_cpp(const Mat& rhs, int n, double length) {
    Mat phi = Mat::Zero(n, n);
    if (n <= 2) return phi;

    const LegendreGrid& grid = cached_legendre_grid(n, length);
    const int m = n - 2;
    Mat D2ii = grid.D2.block(1, 1, m, m);
    Mat L = Mat::Zero(m * m, m * m);
    for (int col = 0; col < m; ++col) {
        for (int row = 0; row < m; ++row) {
            const int dst = row + m * col;
            for (int rr = 0; rr < m; ++rr) {
                L(dst, rr + m * col) += D2ii(row, rr);
            }
            for (int cc = 0; cc < m; ++cc) {
                L(dst, row + m * cc) += D2ii(col, cc);
            }
        }
    }

    Vec rhs_int(m * m);
    for (int col = 0; col < m; ++col) {
        for (int row = 0; row < m; ++row) {
            rhs_int[row + m * col] = rhs(row + 1, col + 1);
        }
    }
    Vec phi_int = L.colPivHouseholderQr().solve(rhs_int);
    for (int col = 0; col < m; ++col) {
        for (int row = 0; row < m; ++row) {
            phi(row + 1, col + 1) = phi_int[row + m * col];
        }
    }
    return phi;
}

Vec b_right_vec_cpp(const Vec& q_old, const Vec& p, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec b = Vec::Zero(8 * N);
    DerivSet qd = qonly_derivatives_from_state(q_old, n, params.length, false);
    Vec px = pressure_derivative(p, n, params.length, 1);
    Vec py = pressure_derivative(p, n, params.length, 2);
    Vec nu_min = nu_minus_state(q_old, n, params.length, params.c02, params.c24);
    Vec num = params.dt * blockmul5(closure.M, nu_min);
    Vec divN = computeDivNMuS_cpp(q_old, nu_min, closure.m4P, n, params.length);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) b[state_index(k, c)] = q_old[state_index(k, c)] + num[q_index(k, c)];
        double dotx = 0.0, doty = 0.0;
        for (int c = 0; c < 5; ++c) {
            dotx += qd.x[c][k] * nu_min[q_index(k, c)];
            doty += qd.y[c][k] * nu_min[q_index(k, c)];
        }
        b[state_index(k, 5)] = params.rhos * q_old[state_index(k, 5)] - params.dt * px[k] - params.dt * divN[v_index(k, 0)] - params.dt * dotx;
        b[state_index(k, 6)] = params.rhos * q_old[state_index(k, 6)] - params.dt * py[k] - params.dt * divN[v_index(k, 1)] - params.dt * doty;
        b[state_index(k, 7)] = params.rhos * q_old[state_index(k, 7)] - params.dt * divN[v_index(k, 2)];
    }
    for (int k = 0; k < N; ++k) {
        if (!is_boundary_point(k, n)) continue;
        for (int c = 0; c < 8; ++c) b[state_index(k, c)] = 0.0;
    }
    return b;
}

Vec b_left_vec_cpp(const Vec& q_new, const Vec& q_old, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec b = Vec::Zero(8 * N);
    Vec qnew_q = q_only_from_state(q_new, n);
    Vec nu_p = nu_plus_qonly(qnew_q, n, params.length, params.c21, params.c22, params.c24);
    DerivSet oldd = qonly_derivatives_from_state(q_old, n, params.length, false);
    VelocityDerivs vnew = velocity_derivs(q_new, n, params.length, true);
    Vec compQ = computeKappaTNProjection_cpp(q_new, q_old, closure.m4P, n, params.length);
    Vec Mnu = blockmul5(closure.M, nu_p);
    Vec divN = computeDivNMuS_cpp(q_old, nu_p, closure.m4P, n, params.length);
    Vec divK = computeDivKappaM4_cpp(q_new, q_old, closure.Q4, n, params.length);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) {
            b[state_index(k, c)] = q_new[state_index(k, c)] + params.dt * Mnu[q_index(k, c)] - params.dt * compQ[q_index(k, c)]
                + params.dt * (q_new[state_index(k, 5)] * oldd.x[c][k] + q_new[state_index(k, 6)] * oldd.y[c][k]);
        }
        double force_x = 0.0, force_y = 0.0;
        for (int c = 0; c < 5; ++c) {
            force_x += oldd.x[c][k] * nu_p[q_index(k, c)];
            force_y += oldd.y[c][k] * nu_p[q_index(k, c)];
        }
        b[state_index(k, 5)] = params.rhos * q_new[state_index(k, 5)]
            - params.dt * (divN[v_index(k, 0)] + divK[v_index(k, 0)])
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * vnew.x[0][k] + q_old[state_index(k, 6)] * vnew.y[0][k])
            - 2.0 * params.dt * params.eta * (2.0 * vnew.xx[0][k] + vnew.yy[0][k] + vnew.xy[1][k])
            - params.dt * force_x;
        b[state_index(k, 6)] = params.rhos * q_new[state_index(k, 6)]
            - params.dt * (divN[v_index(k, 1)] + divK[v_index(k, 1)])
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * vnew.x[1][k] + q_old[state_index(k, 6)] * vnew.y[1][k])
            - 2.0 * params.dt * params.eta * (vnew.xx[1][k] + 2.0 * vnew.yy[1][k] + vnew.xy[0][k])
            - params.dt * force_y;
        b[state_index(k, 7)] = params.rhos * q_new[state_index(k, 7)]
            - params.dt * (divN[v_index(k, 2)] + divK[v_index(k, 2)])
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * vnew.x[2][k] + q_old[state_index(k, 6)] * vnew.y[2][k])
            - 2.0 * params.dt * params.eta * (vnew.xx[2][k] + vnew.yy[2][k]);
    }
    set_state_boundary_from(b, q_new, n);
    return b;
}

Vec jacobi_G_action(const Vec& w, const Vec& q_new, const Vec& q_old, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec JG = Vec::Zero(8 * N);
    Vec wq = q_only_from_state(w, n);
    Vec qnew_q = q_only_from_state(q_new, n);
    Vec pmu = dmu_plus_action_qonly(wq, qnew_q, params.length, params.c21, params.c22, params.c24, n);
    DerivSet oldd = qonly_derivatives_from_state(q_old, n, params.length, false);
    VelocityDerivs wd = velocity_derivs(w, n, params.length, true);
    Vec kappa = computeKappaTNProjection_cpp(w, q_old, closure.m4P, n, params.length);
    Vec Mpmu = blockmul5(closure.M, pmu);
    Vec divN = computeDivNMuS_cpp(q_old, pmu, closure.m4P, n, params.length);
    Vec divK = computeDivKappaM4_cpp(w, q_old, closure.Q4, n, params.length);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) {
            JG[state_index(k, c)] = w[state_index(k, c)] + params.dt * Mpmu[q_index(k, c)] - params.dt * kappa[q_index(k, c)]
                + params.dt * (w[state_index(k, 5)] * oldd.x[c][k] + w[state_index(k, 6)] * oldd.y[c][k]);
        }
        double gradx = 0.0, grady = 0.0;
        for (int c = 0; c < 5; ++c) {
            gradx += oldd.x[c][k] * pmu[q_index(k, c)];
            grady += oldd.y[c][k] * pmu[q_index(k, c)];
        }
        JG[state_index(k, 5)] = params.rhos * w[state_index(k, 5)]
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * wd.x[0][k] + q_old[state_index(k, 6)] * wd.y[0][k])
            - params.dt * divN[v_index(k, 0)]
            - 2.0 * params.dt * params.eta * (2.0 * wd.xx[0][k] + wd.xy[1][k] + wd.yy[0][k])
            - params.dt * divK[v_index(k, 0)] - params.dt * gradx;
        JG[state_index(k, 6)] = params.rhos * w[state_index(k, 6)]
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * wd.x[1][k] + q_old[state_index(k, 6)] * wd.y[1][k])
            - params.dt * divN[v_index(k, 1)]
            - 2.0 * params.dt * params.eta * (wd.xx[1][k] + wd.xy[0][k] + 2.0 * wd.yy[1][k])
            - params.dt * divK[v_index(k, 1)] - params.dt * grady;
        JG[state_index(k, 7)] = params.rhos * w[state_index(k, 7)]
            + params.dt * params.rhos * (q_old[state_index(k, 5)] * wd.x[2][k] + q_old[state_index(k, 6)] * wd.y[2][k])
            - params.dt * divN[v_index(k, 2)]
            - 2.0 * params.dt * params.eta * (wd.xx[2][k] + wd.yy[2][k])
            - params.dt * divK[v_index(k, 2)];
    }
    set_state_boundary_from(JG, w, n);
    return JG;
}

std::pair<Vec, Vec> pressure_correct_pair(Vec q_new, const Vec& p_old, const Params& params, double factor) {
    const int n = params.n, N = n * n;
    Mat v1 = Mat::Zero(n, n), v2 = Mat::Zero(n, n);
    for (int k = 0; k < N; ++k) {
        int row = k % n, col = k / n;
        v1(row, col) = q_new[state_index(k, 5)];
        v2(row, col) = q_new[state_index(k, 6)];
    }
    std::vector<Mat> vf{v1, v2};
    DerivSet vd = derivatives_for_fields(vf, n, params.length, false);
    Mat div = vec_to_mat(vd.x[0] + vd.y[1], n);
    Mat phi = legendre_poisson_dirichlet_cpp((factor * params.rhos / params.dt) * div, n, params.length);
    Vec p_new = p_old + mat_to_vec(phi);
    enforce_homogeneous_dirichlet_pressure_inplace(p_new, n);
    std::vector<Mat> phif{phi};
    DerivSet pd = derivatives_for_fields(phif, n, params.length, false);
    Vec gradx = pd.x[0];
    Vec grady = pd.y[0];
    double denom = factor * params.rhos;
    for (int k = 0; k < N; ++k) {
        q_new[state_index(k, 5)] -= params.dt / denom * gradx[k];
        q_new[state_index(k, 6)] -= params.dt / denom * grady[k];
    }
    enforce_homogeneous_dirichlet_state_inplace(q_new, n);
    return {q_new, p_new};
}

Vec b_left_vec_2nd_cpp(const Vec& q_new, const Vec& qn, const Vec& qnn, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec b = Vec::Zero(8 * N);
    VelocityDerivs vnew = velocity_derivs(q_new, n, params.length, true);
    DerivSet dn = qonly_derivatives_from_state(qn, n, params.length, false);
    DerivSet dnn = qonly_derivatives_from_state(qnn, n, params.length, false);
    Vec q_bar = 1.5 * qn - 0.5 * qnn;
    std::array<Arr,5> qbarx, qbary;
    for (int c = 0; c < 5; ++c) {
        qbarx[c] = 1.5 * dn.x[c].array() - 0.5 * dnn.x[c].array();
        qbary[c] = 1.5 * dn.y[c].array() - 0.5 * dnn.y[c].array();
    }
    auto [xg, wg] = gauss_radau(5);
    Vec nu = Vec::Zero(5 * N);
    Vec qnew_q = q_only_from_state(q_new, n);
    Vec qn_q = q_only_from_state(qn, n);
    for (int i = 0; i < xg.size(); ++i) {
        Vec qt = xg[i] * qnew_q + (1.0 - xg[i]) * qn_q;
        nu += wg[i] * nu_plus_qonly(qt, n, params.length, params.c21, params.c22, params.c24);
    }
    Vec Mnu = blockmul5(closure.M, nu);
    Vec KappaN = computeKappaTNProjection_cpp(q_new, q_bar, closure.m4P, n, params.length);
    Vec Nmu = computeDivNMuS_cpp(q_bar, nu, closure.m4P, n, params.length);
    Vec NM4 = computeDivKappaM4_cpp(q_new, q_bar, closure.Q4, n, params.length);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) {
            b[state_index(k, c)] = q_new[state_index(k, c)]
                + 0.5 * params.dt * (q_new[state_index(k, 5)] * qbarx[c][k] + q_new[state_index(k, 6)] * qbary[c][k])
                + params.dt * Mnu[q_index(k, c)] - 0.5 * params.dt * KappaN[q_index(k, c)];
        }
        double force_x = 0.0, force_y = 0.0;
        for (int c = 0; c < 5; ++c) {
            force_x += qbarx[c][k] * nu[q_index(k, c)];
            force_y += qbary[c][k] * nu[q_index(k, c)];
        }
        b[state_index(k, 5)] = params.rhos * q_new[state_index(k, 5)]
            + 0.5 * params.dt * params.rhos * (q_bar[state_index(k, 5)] * vnew.x[0][k] + q_bar[state_index(k, 6)] * vnew.y[0][k])
            - params.dt * Nmu[v_index(k, 0)]
            - params.eta * params.dt * (2.0 * vnew.xx[0][k] + vnew.yy[0][k] + vnew.xy[1][k])
            - 0.5 * params.dt * NM4[v_index(k, 0)]
            - params.dt * force_x;
        b[state_index(k, 6)] = params.rhos * q_new[state_index(k, 6)]
            + 0.5 * params.dt * params.rhos * (q_bar[state_index(k, 5)] * vnew.x[1][k] + q_bar[state_index(k, 6)] * vnew.y[1][k])
            - params.dt * Nmu[v_index(k, 1)]
            - params.eta * params.dt * (vnew.xy[0][k] + 2.0 * vnew.yy[1][k] + vnew.xx[1][k])
            - 0.5 * params.dt * NM4[v_index(k, 1)]
            - params.dt * force_y;
        b[state_index(k, 7)] = params.rhos * q_new[state_index(k, 7)]
            + 0.5 * params.dt * params.rhos * (q_bar[state_index(k, 5)] * vnew.x[2][k] + q_bar[state_index(k, 6)] * vnew.y[2][k])
            - params.dt * Nmu[v_index(k, 2)]
            - params.eta * params.dt * (vnew.xx[2][k] + vnew.yy[2][k])
            - 0.5 * params.dt * NM4[v_index(k, 2)];
    }
    set_state_boundary_from(b, q_new, n);
    return b;
}

Vec b_right_vec_2nd_cpp(const Vec& qn, const Vec& qnn, const Vec& p, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec rhs = Vec::Zero(8 * N);
    DerivSet dn_full = derivatives_for_interleaved(qn, n, params.length, 8, true);
    DerivSet dnn_full = derivatives_for_interleaved(qnn, n, params.length, 8, true);
    Vec q_bar = 1.5 * qn - 0.5 * qnn;
    Vec nu_min = nu_minus_state(q_bar, n, params.length, params.c02, params.c24);
    Vec KappaN = computeKappaTNProjection_cpp(qn, q_bar, closure.m4P, n, params.length);
    Vec DivN = computeDivNMuS_cpp(q_bar, nu_min, closure.m4P, n, params.length);
    Vec DivK = computeDivKappaM4_cpp(qn, q_bar, closure.Q4, n, params.length);
    Vec num = params.dt * blockmul5(closure.M, nu_min);
    Vec px = pressure_derivative(p, n, params.length, 1);
    Vec py = pressure_derivative(p, n, params.length, 2);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) {
            double qbarx = 1.5 * dn_full.x[c][k] - 0.5 * dnn_full.x[c][k];
            double qbary = 1.5 * dn_full.y[c][k] - 0.5 * dnn_full.y[c][k];
            double convQ = qn[state_index(k, 5)] * qbarx + qn[state_index(k, 6)] * qbary;
            rhs[state_index(k, c)] = qn[state_index(k, c)] - 0.5 * params.dt * convQ
                + num[q_index(k, c)] + 0.5 * params.dt * KappaN[q_index(k, c)];
        }
        double vbar1 = q_bar[state_index(k, 5)], vbar2 = q_bar[state_index(k, 6)];
        for (int c = 0; c < 3; ++c) {
            double convv = vbar1 * dn_full.x[5 + c][k] + vbar2 * dn_full.y[5 + c][k];
            rhs[state_index(k, 5 + c)] = params.rhos * qn[state_index(k, 5 + c)] - 0.5 * params.rhos * params.dt * convv;
        }
        double force_x = 0.0, force_y = 0.0;
        for (int c = 0; c < 5; ++c) {
            double qbarx = 1.5 * dn_full.x[c][k] - 0.5 * dnn_full.x[c][k];
            double qbary = 1.5 * dn_full.y[c][k] - 0.5 * dnn_full.y[c][k];
            force_x += qbarx * nu_min[q_index(k, c)];
            force_y += qbary * nu_min[q_index(k, c)];
        }
        double visc_x = 2.0 * dn_full.xx[5][k] + dn_full.yy[5][k] + dn_full.xy[6][k];
        double visc_y = dn_full.xx[6][k] + 2.0 * dn_full.yy[6][k] + dn_full.xy[5][k];
        double visc_z = dn_full.xx[7][k] + dn_full.yy[7][k];
        rhs[state_index(k, 5)] += -params.dt * px[k] - params.dt * DivN[v_index(k, 0)]
            + params.dt * params.eta * visc_x + 0.5 * params.dt * DivK[v_index(k, 0)] - params.dt * force_x;
        rhs[state_index(k, 6)] += -params.dt * py[k] - params.dt * DivN[v_index(k, 1)]
            + params.dt * params.eta * visc_y + 0.5 * params.dt * DivK[v_index(k, 1)] - params.dt * force_y;
        rhs[state_index(k, 7)] += -params.dt * DivN[v_index(k, 2)]
            + params.dt * params.eta * visc_z + 0.5 * params.dt * DivK[v_index(k, 2)];
    }
    for (int k = 0; k < N; ++k) {
        if (!is_boundary_point(k, n)) continue;
        for (int c = 0; c < 8; ++c) rhs[state_index(k, c)] = 0.0;
    }
    return rhs;
}

Vec jacobi_2nd_action(const Vec& w, const Vec& q_new, const Vec& qn, const Vec& qnn, const Closure& closure, const Params& params) {
    const int n = params.n, N = n * n;
    Vec qbar = 1.5 * qn - 0.5 * qnn;
    DerivSet qbard = derivatives_for_interleaved(qbar, n, params.length, 8, false);
    DerivSet wd = derivatives_for_interleaved(w, n, params.length, 8, true);
    auto [s, wg] = gauss_radau(5);
    Vec dI = Vec::Zero(5 * N);
    Vec wq = q_only_from_state(w, n);
    Vec Qnew = q_only_from_state(q_new, n);
    Vec Qold = q_only_from_state(qn, n);
    for (int i = 0; i < s.size(); ++i) {
        Vec Qs = s[i] * Qnew + (1.0 - s[i]) * Qold;
        dI += s[i] * wg[i] * dmu_plus_action_qonly(wq, Qs, params.length, params.c21, params.c22, params.c24, n);
    }
    Vec dKappa = computeKappaTNProjection_cpp(w, qbar, closure.m4P, n, params.length);
    Vec MdI = blockmul5(closure.M, dI);
    Vec dDivN = computeDivNMuS_cpp(qbar, dI, closure.m4P, n, params.length);
    Vec dDivK = computeDivKappaM4_cpp(w, qbar, closure.Q4, n, params.length);
    Vec JG = Vec::Zero(8 * N);
    for (int k = 0; k < N; ++k) {
        for (int c = 0; c < 5; ++c) {
            double convQ = w[state_index(k, 5)] * qbard.x[c][k] + w[state_index(k, 6)] * qbard.y[c][k];
            JG[state_index(k, c)] = w[state_index(k, c)] + params.dt * MdI[q_index(k, c)]
                - 0.5 * params.dt * dKappa[q_index(k, c)] + 0.5 * params.dt * convQ;
        }
        double conv0 = qbar[state_index(k, 5)] * wd.x[5][k] + qbar[state_index(k, 6)] * wd.y[5][k];
        double conv1 = qbar[state_index(k, 5)] * wd.x[6][k] + qbar[state_index(k, 6)] * wd.y[6][k];
        double conv2 = qbar[state_index(k, 5)] * wd.x[7][k] + qbar[state_index(k, 6)] * wd.y[7][k];
        double visc0 = 2.0 * wd.xx[5][k] + wd.yy[5][k] + wd.xy[6][k];
        double visc1 = wd.xx[6][k] + 2.0 * wd.yy[6][k] + wd.xy[5][k];
        double visc2 = wd.xx[7][k] + wd.yy[7][k];
        double gradx = 0.0, grady = 0.0;
        for (int c = 0; c < 5; ++c) {
            gradx += qbard.x[c][k] * dI[q_index(k, c)];
            grady += qbard.y[c][k] * dI[q_index(k, c)];
        }
        JG[state_index(k, 5)] = params.rhos * w[state_index(k, 5)] + 0.5 * params.dt * params.rhos * conv0
            - params.dt * dDivN[v_index(k, 0)] - params.eta * params.dt * visc0
            - 0.5 * params.dt * dDivK[v_index(k, 0)] - params.dt * gradx;
        JG[state_index(k, 6)] = params.rhos * w[state_index(k, 6)] + 0.5 * params.dt * params.rhos * conv1
            - params.dt * dDivN[v_index(k, 1)] - params.eta * params.dt * visc1
            - 0.5 * params.dt * dDivK[v_index(k, 1)] - params.dt * grady;
        JG[state_index(k, 7)] = params.rhos * w[state_index(k, 7)] + 0.5 * params.dt * params.rhos * conv2
            - params.dt * dDivN[v_index(k, 2)] - params.eta * params.dt * visc2
            - 0.5 * params.dt * dDivK[v_index(k, 2)];
    }
    set_state_boundary_from(JG, w, n);
    return JG;
}

}  // namespace

StepResult first_order_step(const Vec& q_old,
                            const Vec& p_old,
                            const Closure& closure,
                            const std::vector<Vec3>& a_initial,
                            int iter_time,
                            const Params& params) {
    (void)a_initial;
    (void)iter_time;
    const int N = params.n * params.n;
    const int maxiter_number = std::min(params.gmres_max_cap, 8 * N);
    const double tol = 1e-6;
    Vec q_new = q_old;
    enforce_homogeneous_dirichlet_state_inplace(q_new, params.n);
    Vec b_right = b_right_vec_cpp(q_old, p_old, closure, params);
    auto residual = [&](const Vec& q) -> Vec {
        return (b_left_vec_cpp(q, q_old, closure, params) - b_right).eval();
    };
    Vec r0 = residual(q_new);
    double n0 = r0.norm();
    double nr = n0;
    int total_gmres = 0;
    int newton_iter = 0;
    if (n0 >= tol) {
        for (int iter = 1; iter <= params.newton_max; ++iter) {
            newton_iter = iter;
            Vec b_fun = residual(q_new);
            auto A = [&](const Vec& x) { return jacobi_G_action(x, q_new, q_old, closure, params); };
            auto P = [&](const Vec& x) { return block_preconditioner(x, closure.M_inv, params.rhos); };
            GmresResult gm = matlab_compatible_gmres(A, b_fun, tol, maxiter_number, P);
            total_gmres = gm.inner_iterations;
            Vec w = gm.x;
            double alpha = 1.0;
            const double alpha_min = 1e-10;
            bool accepted = false;
            Vec q_trial = q_new;
            double nr_trial = nr;
            double best_candidate_residual = std::numeric_limits<double>::infinity();
            double best_candidate_alpha = 0.0;
            int admissible_candidates = 0;
            while (alpha >= alpha_min) {
                Vec candidate = q_new - alpha * w;
                enforce_homogeneous_dirichlet_state_inplace(candidate, params.n);
                if (quasi_entropy2_flag(candidate, params.n)) {
                    ++admissible_candidates;
                    double cand_res = residual(candidate).norm();
                    if (cand_res < best_candidate_residual) {
                        best_candidate_residual = cand_res;
                        best_candidate_alpha = alpha;
                    }
                    if (cand_res < nr) {
                        accepted = true;
                        q_trial = candidate;
                        nr_trial = cand_res;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                std::ostringstream oss;
                oss << "First-order line search failed: current_residual=" << nr
                    << ", gmres_flag=" << gm.flag
                    << ", gmres_relres=" << gm.relres
                    << ", gmres_inner=" << gm.inner_iterations
                    << ", step_norm=" << w.norm()
                    << ", admissible_candidates=" << admissible_candidates
                    << ", best_alpha=" << best_candidate_alpha
                    << ", best_candidate_residual=" << best_candidate_residual;
                throw std::runtime_error(oss.str());
            }
            q_new = q_trial;
            enforce_homogeneous_dirichlet_state_inplace(q_new, params.n);
            nr = nr_trial;
            if (nr / n0 < tol) break;
        }
    }
    auto corrected = pressure_correct_pair(q_new, p_old, params, 1.0);
    StepResult out;
    out.q = std::move(corrected.first);
    out.p = std::move(corrected.second);
    out.newton_iterations = newton_iter;
    out.gmres_iterations = total_gmres;
    out.closure = closure;
    return out;
}

StepResult second_order_step(const Vec& q_prev,
                             const Vec& q_cur,
                             const Vec& p_old,
                             const std::vector<Vec3>& a_initial,
                             int iter_time,
                             const Params& params) {
    const int N = params.n * params.n;
    const int maxiter_number = std::min(params.gmres_max_cap, 8 * N);
    const double tol = 1e-6;
    Vec q_new = q_cur;
    enforce_homogeneous_dirichlet_state_inplace(q_new, params.n);
    Vec q_bar_for_closure = 1.5 * q_cur - 0.5 * q_prev;
    Closure closure = build_closure_matrices(q_bar_for_closure, a_initial, iter_time, params);
    Vec b_right = b_right_vec_2nd_cpp(q_cur, q_prev, p_old, closure, params);
    auto residual = [&](const Vec& q) -> Vec {
        return (b_left_vec_2nd_cpp(q, q_cur, q_prev, closure, params) - b_right).eval();
    };
    Vec r0 = residual(q_new);
    double n0 = r0.norm();
    double nr = n0;
    int total_gmres = 0;
    int newton_iter = 0;
    if (n0 >= tol) {
        for (int iter = 1; iter <= params.newton_max; ++iter) {
            newton_iter = iter;
            Vec b_fun = residual(q_new);
            auto A = [&](const Vec& x) { return jacobi_2nd_action(x, q_new, q_cur, q_prev, closure, params); };
            auto P = [&](const Vec& x) { return block_preconditioner(x, closure.M_inv, params.rhos); };
            GmresResult gm = matlab_compatible_gmres(A, b_fun, tol, maxiter_number, P);
            total_gmres = gm.inner_iterations;
            Vec w = gm.x;
            double alpha = 1.0;
            const double alpha_min = 1e-10;
            bool accepted = false;
            Vec q_trial = q_new;
            double nr_trial = nr;
            double best_candidate_residual = std::numeric_limits<double>::infinity();
            double best_candidate_alpha = 0.0;
            int admissible_candidates = 0;
            while (alpha >= alpha_min) {
                Vec candidate = q_new - alpha * w;
                enforce_homogeneous_dirichlet_state_inplace(candidate, params.n);
                if (quasi_entropy2_flag(candidate, params.n)) {
                    ++admissible_candidates;
                    double cand_res = residual(candidate).norm();
                    if (cand_res < best_candidate_residual) {
                        best_candidate_residual = cand_res;
                        best_candidate_alpha = alpha;
                    }
                    if (cand_res < nr) {
                        accepted = true;
                        q_trial = candidate;
                        nr_trial = cand_res;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                std::ostringstream oss;
                oss << "Second-order line search failed: current_residual=" << nr
                    << ", gmres_flag=" << gm.flag
                    << ", gmres_relres=" << gm.relres
                    << ", gmres_inner=" << gm.inner_iterations
                    << ", step_norm=" << w.norm()
                    << ", admissible_candidates=" << admissible_candidates
                    << ", best_alpha=" << best_candidate_alpha
                    << ", best_candidate_residual=" << best_candidate_residual;
                throw std::runtime_error(oss.str());
            }
            q_new = q_trial;
            enforce_homogeneous_dirichlet_state_inplace(q_new, params.n);
            nr = nr_trial;
            if (nr / n0 < tol) break;
        }
    }
    auto corrected = pressure_correct_pair(q_new, p_old, params, 2.0);
    StepResult out;
    out.q = std::move(corrected.first);
    out.p = std::move(corrected.second);
    out.newton_iterations = newton_iter;
    out.gmres_iterations = total_gmres;
    out.closure = std::move(closure);
    return out;
}

SolverRunResult run_dirichlet_solver(const Params& params,
                                    const InitialOptions& opts,
                                    int ntime,
                                    double steady_relative_tol) {
    auto state = initial_be_dirichlet(params.n, params.length, opts);
    SolverRunResult result;
    result.q = state.q;
    result.p = state.p;
    result.initial_info = state.info;

    auto append_history = [&](int step, const Vec& q, const Vec& p, int newton, int gmres) {
        SolverHistoryEntry entry;
        entry.step = step;
        entry.q_norm = q.norm();
        entry.p_norm = p.norm();
        entry.newton_iterations = newton;
        entry.gmres_iterations = gmres;
        Vec qx = spectral_x_derivative_state(q, params.n, params.length);
        Vec qy = spectral_y_derivative_state(q, params.n, params.length);
        entry.energy = total_energy(q, qx, qy, params);
        result.history.push_back(entry);
    };

    append_history(0, state.q, state.p, 0, 0);
    if (ntime <= 0) {
        return result;
    }

    std::vector<Vec3> a0(params.n * params.n, Vec3::Zero());
    Closure closure = build_closure_matrices(state.q, a0, 1, params);
    StepResult first = first_order_step(state.q, state.p, closure, a0, 1, params);
    append_history(1, first.q, first.p, first.newton_iterations, first.gmres_iterations);

    Vec q_prev = state.q;
    Vec q_cur = first.q;
    Vec p_cur = first.p;
    std::vector<Vec3> a_cur = first.closure.a_now;

    for (int step = 2; step <= ntime; ++step) {
        StepResult next = second_order_step(q_prev, q_cur, p_cur, a_cur, step, params);
        append_history(step, next.q, next.p, next.newton_iterations, next.gmres_iterations);
        const double denom = std::max(q_cur.norm(), std::numeric_limits<double>::epsilon());
        const double rel_change = (next.q - q_cur).norm() / denom;
        q_prev = std::move(q_cur);
        q_cur = std::move(next.q);
        p_cur = std::move(next.p);
        a_cur = std::move(next.closure.a_now);
        if (rel_change < steady_relative_tol) {
            break;
        }
    }

    result.q = std::move(q_cur);
    result.p = std::move(p_cur);
    return result;
}

SolverRunResult run_periodic_solver(const Params& params,
                                    const InitialOptions& opts,
                                    int ntime,
                                    double steady_relative_tol) {
    return run_dirichlet_solver(params, opts, ntime, steady_relative_tol);
}

}  // namespace qtflow
