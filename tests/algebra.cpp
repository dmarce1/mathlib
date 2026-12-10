// Fixed-size real-matrix eigensystems, including complex and repeated eigenvalues.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <mathlib/eigen.hpp>
#include <mathlib/matrix.hpp>

namespace {

enum class Problem {
    Zero,
    Identity,
    SymmetricRepeated,
    NonsymmetricRepeated,
    ComplexPair,
    SmallSubdiagonal,
    MixedRepeated,
    NearRepeated,
    SmallScale,
    LargeScale,
    GradedSimilarity,
    DenseOracle,
    Jordan,
    NonFinite,
    NoConvergence,
    GeneralNoConvergence,
    InvalidOptions,
    InvalidTolerance
};

enum Failure : unsigned {
    Status = 1,
    Counts = 2,
    Spectrum = 4,
    Residual = 8,
    Normalization = 16,
    Rank = 32,
    Orthogonality = 64,
    Mutation = 128,
    Finite = 256
};

template <typename Real>
constexpr double tolerance() {
    return std::is_same_v<Real, float> ? 3.0e-4 : 3.0e-11;
}

double absolute(double value) {
    return value < 0.0 ? -value : value;
}

double maximum(double a, double b) {
    return a > b ? a : b;
}

bool finite(double value) {
    return value == value && absolute(value) <= std::numeric_limits<double>::max();
}

template <typename Real, int N>
mathlib::Matrix<Real, N> orthogonal() {
    // A Householder reflection Q=I−2wwᵀ/(wᵀw), wᵢ=i+1, gives dense known
    // similarity transforms without invoking an eigensolver or matrix inverse.
    // Symbol directory: Q → orthogonal matrix; w → reflection vector; I → identity.
    // Code names: w2 → wᵀw. This follows directly from QᵀQ=I.
    mathlib::Matrix<Real, N> Q;
    Real w2 = Real(0);
    for (int i = 0; i < N; ++i) {
        w2 += Real((i + 1) * (i + 1));
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            Q(i, j) = (i == j ? Real(1) : Real(0)) - Real(2 * (i + 1) * (j + 1)) / w2;
        }
    }
    return Q;
}

template <typename Real, int N>
mathlib::Matrix<Real, N> similarity(
    mathlib::Matrix<Real, N> const& B, bool symmetric) {
    auto const Q = orthogonal<Real, N>();
    auto A = Q * B * Q;
    if (symmetric) {
        // Exact symmetry keeps automatic dispatch independent of multiply-rounding order.
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < i; ++j) {
                A(i, j) = A(j, i);
            }
        }
    }
    return A;
}

template <typename Real, int N>
mathlib::Matrix<Real, N> shearSimilarity(mathlib::Matrix<Real, N> const& B) {
    // P=I+uvᵀ with disjoint even/odd support has vᵀu=0 and P⁻¹=I−uvᵀ.
    // Thus A=Q P B P⁻¹ Qᵀ preserves the known spectrum while losing symmetry.
    // Symbol directory: P → invertible shear; u,v → disjoint-support vectors;
    // B → prescribed real diagonal/block matrix; Q → orthogonal reflection.
    mathlib::Matrix<Real, N> P(mathlib::identityMatrix<Real, N>());
    auto inverseP = P;
    for (int i = 0; i < N; i += 2) {
        for (int j = 1; j < N; j += 2) {
            Real const value = Real((i + 1) * (j + 1)) / Real(8 * N);
            P(i, j) += value;
            inverseP(i, j) -= value;
        }
    }
    return similarity<Real, N>(P * B * inverseP, false);
}

template <typename Real, int N>
mathlib::Matrix<Real, N> makeProblem(Problem problem,
    mathlib::Vector<Real, N>& expectedReal, mathlib::Vector<Real, N>& expectedImag, bool& symmetric) {
    mathlib::Matrix<Real, N> B;
    symmetric = true;
    if (problem == Problem::Zero) {
        return B;
    }
    if (problem == Problem::SmallSubdiagonal) {
        // det(A−λI)=λ²−ε, so λ=±√ε even with an O(ε) subdiagonal.
        // A diagonal-only deflation test would incorrectly return two zeros.
        // Symbol directory: ε → scalar machine epsilon; λ → eigenvalue.
        symmetric = false;
        if constexpr (N >= 2) {
            Real const ε = std::numeric_limits<Real>::epsilon();
            B(0, 1) = Real(1);
            B(1, 0) = ε;
            expectedReal[0] = -mathlib::sqrt(ε);
            expectedReal[1] = mathlib::sqrt(ε);
        }
        return B;
    }
    for (int i = 0; i < N; ++i) {
        Real value = Real(1);
        if (problem == Problem::SymmetricRepeated || problem == Problem::SmallScale ||
            problem == Problem::LargeScale) {
            // For N=10 the repeated spectrum is {-3,-3,-1,0,0,2,2,2,4,7}.
            Real const values[10] = {Real(-3), Real(-3), Real(-1), Real(0), Real(0), Real(2),
                Real(2), Real(2), Real(4), Real(7)};
            value = values[i];
        } else if (problem == Problem::NonsymmetricRepeated) {
            value = i < 3 ? Real(1) : i < 5 ? Real(3) : Real(7);
        } else if (problem == Problem::NearRepeated) {
            Real const gap = std::is_same_v<Real, float> ? Real(2.0e-3) : Real(1.0e-8);
            value = i == 0 ? Real(1) : i == 1 ? Real(1) + gap : Real(i);
        } else if (problem == Problem::GradedSimilarity) {
            value = Real(i + 1);
        } else if (problem == Problem::Jordan) {
            value = Real(2);
        } else if (problem == Problem::NoConvergence || problem == Problem::GeneralNoConvergence) {
            value = Real(i + 1);
        }
        B(i, i) = value;
        expectedReal[i] = value;
    }
    if (problem == Problem::Identity || problem == Problem::InvalidOptions ||
        problem == Problem::InvalidTolerance || problem == Problem::NonFinite) {
        return B;
    }
    if (problem == Problem::Jordan) {
        symmetric = false;
        for (int i = 0; i < N - 1; ++i) {
            B(i, i + 1) = Real(1);
        }
        return B;
    }
    if (problem == Problem::ComplexPair || problem == Problem::MixedRepeated) {
        symmetric = false;
        int const pairs = problem == Problem::ComplexPair ? 1 : 2;
        for (int pair = 0; pair < pairs && 2 * pair + 1 < N; ++pair) {
            int const i = 2 * pair;
            Real const a = problem == Problem::ComplexPair ? Real(0) : Real(0.5);
            Real const b = problem == Problem::ComplexPair ? Real(1) : Real(1.5);
            B(i, i) = B(i + 1, i + 1) = a;
            B(i, i + 1) = -b;
            B(i + 1, i) = b;
            expectedReal[i] = expectedReal[i + 1] = a;
            expectedImag[i] = -b;
            expectedImag[i + 1] = b;
        }
        for (int i = 2 * pairs; i < N; ++i) {
            Real const values[6] = {Real(-2), Real(-2), Real(0), Real(3), Real(3), Real(5)};
            int const offset = i - 2 * pairs;
            B(i, i) = expectedReal[i] = offset < 6 ? values[offset] : Real(offset);
        }
        return problem == Problem::ComplexPair ? B : shearSimilarity<Real, N>(B);
    }
    if (problem == Problem::DenseOracle) {
        symmetric = false;
        // Independently evaluated offline with scipy.linalg.eig (SciPy 1.16.3/LAPACK).
        // The binary-rational input is identical in float and double. Maximum LAPACK
        // residual was 2.68e−15 and the eigenvector condition number was 5.33 or less.
        // These constants remove any runtime SciPy/LAPACK dependency from the test.
        double const real[10] = {-1.6526725331759937, -0.9241800900885917, -0.9241800900885917,
            -0.88630620207676514, -0.075203863740448768, -0.075203863740448768, 0.44556382731157096,
            0.44556382731157096, 0.94830949414384991, 0.94830949414384991};
        double const imag[10] = {0.0, -0.5547390379066357, 0.5547390379066357, 0.0,
            -0.37634586185668389, 0.37634586185668389, -0.64312275576160571, 0.64312275576160571,
            -0.43019511493503082, 0.43019511493503082};
        for (int i = 0; i < N; ++i) {
            expectedReal[i] = Real(real[i]);
            expectedImag[i] = Real(imag[i]);
            for (int j = 0; j < N; ++j) {
                B(i, j) = Real((i * 7 + j * 11 + i * j * 3 + 5) % 17 - 8) / Real(16) +
                          (i == j ? Real(i - 4) / Real(4) : Real(0));
            }
        }
        return B;
    }
    if (problem == Problem::NonsymmetricRepeated || problem == Problem::NearRepeated ||
        problem == Problem::GeneralNoConvergence) {
        symmetric = false;
        return shearSimilarity<Real, N>(B);
    }
    auto A = similarity<Real, N>(B, true);
    if (problem == Problem::GradedSimilarity) {
        symmetric = false;
        Real const scale[3] = {Real(1), Real(8), Real(0.125)};
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                A(i, j) *= scale[i % 3] / scale[j % 3];
            }
        }
    }
    if (problem == Problem::SmallScale || problem == Problem::LargeScale) {
        Real const large = std::is_same_v<Real, float> ? Real(1.0e25) : Real(1.0e200);
        Real const scale = problem == Problem::SmallScale ? Real(1) / large : large;
        A *= scale;
        expectedReal *= scale;
    }
    return A;
}

template <typename Real, int N>
mathlib::EigenResult<Real, N> sentinel() {
    mathlib::EigenResult<Real, N> result;
    result.eigenvalueCount = 71;
    result.eigenvectorCount = 72;
    result.iterations = 73;
    for (int i = 0; i < N; ++i) {
        result.valuesReal[i] = Real(i + 11);
        result.valuesImag[i] = Real(-i - 23);
        result.vectorValid[i] = i % 2 == 0;
        for (int j = 0; j < N; ++j) {
            result.vectorsReal(i, j) = Real(100 + i + 2 * j);
            result.vectorsImag(i, j) = Real(-200 - i - 3 * j);
        }
    }
    return result;
}

template <typename Real, int N>
bool unchanged(
    mathlib::EigenResult<Real, N> const& a, mathlib::EigenResult<Real, N> const& b) {
    if (a.eigenvalueCount != b.eigenvalueCount || a.eigenvectorCount != b.eigenvectorCount ||
        a.iterations != b.iterations) {
        return false;
    }
    for (int i = 0; i < N; ++i) {
        if (a.valuesReal[i] != b.valuesReal[i] || a.valuesImag[i] != b.valuesImag[i] ||
            a.vectorValid[i] != b.vectorValid[i]) {
            return false;
        }
        for (int j = 0; j < N; ++j) {
            if (a.vectorsReal(i, j) != b.vectorsReal(i, j) ||
                a.vectorsImag(i, j) != b.vectorsImag(i, j)) {
                return false;
            }
        }
    }
    return true;
}

template <typename Real, int N>
unsigned checkProblem(Problem problem, bool infinity = false) {
    mathlib::Vector<Real, N> expectedReal{};
    mathlib::Vector<Real, N> expectedImag{};
    bool symmetric;
    auto A = makeProblem<Real, N>(problem, expectedReal, expectedImag, symmetric);
    mathlib::EigenOptions<Real> options;
    mathlib::EigenStatus expectedStatus = mathlib::EigenStatus::Success;
    if (problem == Problem::NoConvergence || problem == Problem::GeneralNoConvergence) {
        options.maxIterations = 0;
        expectedStatus = mathlib::EigenStatus::NoConvergence;
    } else if (problem == Problem::InvalidOptions) {
        options.maxIterations = -1;
        expectedStatus = mathlib::EigenStatus::InvalidOptions;
    } else if (problem == Problem::InvalidTolerance) {
        options.relativeTolerance = infinity ? Real(1) : std::numeric_limits<Real>::quiet_NaN();
        expectedStatus = mathlib::EigenStatus::InvalidOptions;
    } else if (problem == Problem::NonFinite) {
        A(0, 0) = infinity ? std::numeric_limits<Real>::infinity()
                           : std::numeric_limits<Real>::quiet_NaN();
        expectedStatus = mathlib::EigenStatus::NonFinite;
    } else if (problem == Problem::Jordan) {
        expectedStatus = mathlib::EigenStatus::Defective;
    }
    auto result = sentinel<Real, N>();
    auto const original = result;
    auto const status = mathlib::tryEigen(A, result, options);
    unsigned failures = status == expectedStatus ? 0U : unsigned(Status);
    if (expectedStatus != mathlib::EigenStatus::Success &&
        expectedStatus != mathlib::EigenStatus::Defective) {
        return failures | (unchanged(result, original) ? 0U : unsigned(Mutation));
    }
    if (status != mathlib::EigenStatus::Success && status != mathlib::EigenStatus::Defective) {
        return failures;
    }
    if (result.eigenvalueCount != N || result.iterations < 0 ||
        result.eigenvectorCount != (problem == Problem::Jordan ? 1 : N)) {
        failures |= Counts;
    }
    double scale = 0.0;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            scale = maximum(scale, absolute(double(A(i, j))));
        }
    }
    scale = scale == 0.0 ? 1.0 : scale;
    double const tol = tolerance<Real>();
    bool matched[N]{};
    double qr[N][N]{};
    double qi[N][N]{};
    int rank = 0;
    int valid = 0;
    for (int column = 0; column < N; ++column) {
        double const wr = double(result.valuesReal[column]) / scale;
        double const wi = double(result.valuesImag[column]) / scale;
        if (!finite(wr) || !finite(wi)) {
            failures |= Finite;
            continue;
        }
        int nearest = -1;
        double best = std::numeric_limits<double>::max();
        for (int j = 0; j < N; ++j) {
            double const distance = absolute(wr - double(expectedReal[j]) / scale) +
                                    absolute(wi - double(expectedImag[j]) / scale);
            if (!matched[j] && distance < best) {
                nearest = j;
                best = distance;
            }
        }
        if (nearest < 0 || best > tol) {
            failures |= Spectrum;
        } else {
            matched[nearest] = true;
        }
        if (!result.vectorValid[column]) {
            continue;
        }
        ++valid;
        double norm2 = 0.0;
        double residual2 = 0.0;
        double vr[N]{};
        double vi[N]{};
        for (int i = 0; i < N; ++i) {
            vr[i] = double(result.vectorsReal(i, column));
            vi[i] = double(result.vectorsImag(i, column));
            if (!finite(vr[i]) || !finite(vi[i])) {
                failures |= Finite;
            }
            norm2 += vr[i] * vr[i] + vi[i] * vi[i];
            double rr = -wr * vr[i] + wi * vi[i];
            double ri = -wr * vi[i] - wi * vr[i];
            for (int j = 0; j < N; ++j) {
                double const a = double(A(i, j)) / scale;
                rr += a * double(result.vectorsReal(j, column));
                ri += a * double(result.vectorsImag(j, column));
            }
            residual2 += rr * rr + ri * ri;
        }
        if (!(absolute(norm2 - 1.0) <= tol)) {
            failures |= Normalization;
        }
        // Scaled residual avoids overflow for globally tiny/large matrices.
        if (!(::sqrt(residual2) <= tol * (N + absolute(wr) + absolute(wi)))) {
            failures |= Residual;
        }
        if (symmetric) {
            if (absolute(wi) > tol) {
                failures |= Spectrum;
            }
            for (int previous = 0; previous < column; ++previous) {
                double dotReal = 0.0;
                double dotImag = 0.0;
                for (int i = 0; i < N; ++i) {
                    double const pr = double(result.vectorsReal(i, previous));
                    double const pi = double(result.vectorsImag(i, previous));
                    dotReal += pr * vr[i] + pi * vi[i];
                    dotImag += pr * vi[i] - pi * vr[i];
                }
                if (absolute(dotReal) + absolute(dotImag) > tol) {
                    failures |= Orthogonality;
                }
            }
        }
        // Independent two-pass complex Gram-Schmidt tests geometric multiplicity.
        // A small Av−λv alone would also accept copies of one repeated eigenvector.
        for (int pass = 0; pass < 2; ++pass) {
            for (int previous = 0; previous < rank; ++previous) {
                double dotReal = 0.0;
                double dotImag = 0.0;
                for (int i = 0; i < N; ++i) {
                    dotReal += qr[i][previous] * vr[i] + qi[i][previous] * vi[i];
                    dotImag += qr[i][previous] * vi[i] - qi[i][previous] * vr[i];
                }
                for (int i = 0; i < N; ++i) {
                    vr[i] -= qr[i][previous] * dotReal - qi[i][previous] * dotImag;
                    vi[i] -= qr[i][previous] * dotImag + qi[i][previous] * dotReal;
                }
            }
        }
        double remainder2 = 0.0;
        for (int i = 0; i < N; ++i) {
            remainder2 += vr[i] * vr[i] + vi[i] * vi[i];
        }
        double const rankTolerance = std::is_same_v<Real, float> ? 2.0e-5 : 1.0e-10;
        if (!(remainder2 > rankTolerance * rankTolerance)) {
            failures |= Rank;
        } else {
            double const inverseNorm = 1.0 / ::sqrt(remainder2);
            for (int i = 0; i < N; ++i) {
                qr[i][rank] = vr[i] * inverseNorm;
                qi[i][rank] = vi[i] * inverseNorm;
            }
            ++rank;
        }
    }
    if (valid != result.eigenvectorCount || rank != valid) {
        failures |= Counts;
    }
    return failures;
}

template <typename Real, int N>
void check(bool, Problem problem, char const* name, bool infinity = false) {
    unsigned const failures = checkProblem<Real, N>(problem, infinity);
    if (failures != 0) {
        throw std::runtime_error(std::string("Host ") +
            (std::is_same_v<Real, float> ? "float " : "double ") + name +
            " N=" + std::to_string(N) + " failure mask=" + std::to_string(failures));
    }
}

template <typename Real>
void suite(bool device) {
    check<Real, 1>(device, Problem::Zero, "scalar zero");
    check<Real, 1>(device, Problem::Identity, "scalar identity");
    check<Real, 10>(device, Problem::Zero, "zero eigenspace");
    check<Real, 10>(device, Problem::Identity, "identity eigenspace");
    check<Real, 3>(device, Problem::SymmetricRepeated, "symmetric repeated");
    check<Real, 10>(device, Problem::SymmetricRepeated, "rotated repeated spectrum");
    check<Real, 6>(device, Problem::NonsymmetricRepeated, "diagonalizable repeat groups");
    check<Real, 2>(device, Problem::ComplexPair, "complex rotation");
    check<Real, 2>(device, Problem::SmallSubdiagonal, "resolved small-subdiagonal roots");
    check<Real, 10>(device, Problem::MixedRepeated, "mixed complex and real repeat groups");
    check<Real, 4>(device, Problem::NearRepeated, "near repeated eigenvalues");
    check<Real, 10>(device, Problem::SmallScale, "tiny matrix scale");
    check<Real, 10>(device, Problem::LargeScale, "large matrix scale");
    check<Real, 3>(device, Problem::GradedSimilarity, "graded similarity");
    check<Real, 10>(device, Problem::DenseOracle, "independent LAPACK spectrum");
    check<Real, 3>(device, Problem::Jordan, "defective Jordan chain");
    check<Real, 3>(device, Problem::NonFinite, "NaN input");
    check<Real, 3>(device, Problem::NonFinite, "infinite input", true);
    check<Real, 3>(device, Problem::NoConvergence, "exhausted iteration budget");
    check<Real, 3>(device, Problem::GeneralNoConvergence, "exhausted QR iteration budget");
    check<Real, 3>(device, Problem::InvalidOptions, "invalid iteration budget");
    check<Real, 3>(device, Problem::InvalidTolerance, "NaN tolerance");
    check<Real, 3>(device, Problem::InvalidTolerance, "out-of-range tolerance", true);
}

template <class T>
constexpr bool testLUDecomposition() {
    using mathlib::LUDecomposition;
    using mathlib::Matrix;
    using mathlib::MatrixStatus;
    using mathlib::Vector;
    constexpr Matrix<T, 3> a{{0, 2, 4}, {2, T(0.5), 0}, {4, 0, 2}};
    constexpr LUDecomposition lu(a);
    auto const rows = lu.permutation();
    if (lu.status() != MatrixStatus::Success || rows != Vector<int, 3>{2, 0, 1} || lu.parity() != 1) {
        return false;
    }
    auto const lower = lu.lower();
    auto const upper = lu.upper();
    auto const product = lower * upper;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (product(i, j) != a(rows[i], j) || lu.packed()(i, j) != (j < i ? lower(i, j) : upper(i, j)) ||
                (i == j && lower(i, j) != 1) || (i < j && lower(i, j) != 0) || (i > j && upper(i, j) != 0)) {
                return false;
            }
        }
    }
    constexpr Vector<T, 3> expected{1, 2, 3};
    auto x = a * expected;
    if (lu.trySolve(x, x) != MatrixStatus::Success || x != expected) {
        return false;
    }
    constexpr Matrix<T, 3, 2> expectedMatrix{{1, -1}, {2, 3}, {3, 4}};
    auto matrix = a * expectedMatrix;
    if (lu.trySolve(matrix, matrix) != MatrixStatus::Success) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (matrix[i] != expectedMatrix[i]) {
            return false;
        }
    }
    constexpr LUDecomposition odd(Matrix<T, 2>{{0, 1}, {1, 0}});
    constexpr LUDecomposition singular(Matrix<T, 3>{});
    constexpr LUDecomposition nonfinite{Matrix<T, 1>(std::numeric_limits<T>::infinity())};
    constexpr LUDecomposition strict(a, mathlib::MatrixOptions<T>{.absolutePivotTolerance = T(4)});
    auto invalidRhs = expected;
    invalidRhs[0] = std::numeric_limits<T>::quiet_NaN();
    return odd.status() == MatrixStatus::Success && odd.parity() == -1 &&
        singular.trySolve(expected, x) == MatrixStatus::Singular &&
        nonfinite.status() == MatrixStatus::NonFinite && strict.status() == MatrixStatus::Singular &&
        lu.trySolve(invalidRhs, x) == MatrixStatus::NonFinite && x == expected;
}

static_assert(testLUDecomposition<float>());
static_assert(testLUDecomposition<double>());
static_assert(testLUDecomposition<long double>());

void testAlgebra() {
    using mathlib::Matrix;
    using mathlib::MatrixStatus;
    using mathlib::Vector;
    auto require = [](bool condition, char const* message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    };
    Vector<double, 3> a{1.0, 2.0, 3.0};
    Vector<double, 3> const b{4.0, -2.0, 1.0};
    require(a.dot(b) == 3.0, "vector dot product");
    a *= a[1];
    require(a == Vector<double, 3>{2.0, 4.0, 6.0}, "aliased vector scaling");
    require(std::abs(a.norm() - std::sqrt(56.0)) < 1.0e-13, "vector norm");
    Matrix<double, 2, 3> const rectangle{{1, 2, 3}, {4, 5, 6}};
    auto const gram = rectangle * mathlib::transpose(rectangle);
    require(gram(0, 0) == 14 && gram(0, 1) == 32 && gram(1, 1) == 77,
        "rectangular product and transpose");
    constexpr Matrix<int, 2, 2> left{{1, -2}, {3, 4}};
    constexpr Matrix<double, 2, 3> right{{1.5, 2, 0}, {-1, 0.5, 3}};
    constexpr auto product = mathlib::kroneckerProduct(left, right);
    static_assert(std::is_same_v<decltype(product), Matrix<double, 4, 6> const>);
    constexpr Matrix<double, 4, 6> expectedProduct{
        {1.5, 2, 0, -3, -4, 0}, {-1, 0.5, 3, 2, -1, -6},
        {4.5, 6, 0, 6, 8, 0}, {-3, 1.5, 9, -4, 2, 12}};
    constexpr mathlib::DiagonalMatrix<int, 2> diagonalFactor{2};
    constexpr Matrix<int, 1, 2> tail{{3, -1}};
    constexpr auto largerProduct = mathlib::kroneckerProduct(left, right, diagonalFactor, tail);
    static_assert(std::is_same_v<decltype(largerProduct), Matrix<double, 8, 24> const>);
    for (int i = 0; i < product.rows(); ++i) {
        for (int j = 0; j < product.cols(); ++j) {
            require(product(i, j) == expectedProduct(i, j), "binary Kronecker product");
        }
    }
    for (int i = 0; i < largerProduct.rows(); ++i) {
        for (int j = 0; j < largerProduct.cols(); ++j) {
            auto const expectedEntry = expectedProduct(i / 2, j / 4)
                * diagonalFactor(i % 2, (j / 2) % 2) * tail(0, j % 2);
            require(largerProduct(i, j) == expectedEntry, "variadic Kronecker product");
        }
    }
    Matrix<double, 3> const matrix{{0, 2, 1}, {1, 1, 0}, {2, 0, 3}};
    Vector<double, 3> const expected{1, -2, 3};
    auto const rhs = matrix * expected;
    Vector<double, 3> solution{99};
    require(mathlib::trySolve(matrix, rhs, solution) == MatrixStatus::Success, "pivoted solve status");
    require((solution - expected).norm() < 1.0e-13, "pivoted solve solution");
    Matrix<double, 3> inverse;
    require(mathlib::tryInverse(matrix, inverse) == MatrixStatus::Success, "inverse status");
    auto const identity = matrix * inverse;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            require(std::abs(identity(i, j) - (i == j ? 1.0 : 0.0)) < 1.0e-13,
                "inverse residual");
        }
    }
    double determinant = 0;
    require(mathlib::tryDeterminant(matrix, determinant) == MatrixStatus::Success &&
        std::abs(determinant + 8.0) < 1.0e-13, "determinant");
    Matrix<double, 3> const singular{{1, 2, 3}, {2, 4, 6}, {0, 1, 2}};
    solution = Vector<double, 3>(99);
    require(mathlib::trySolve(singular, rhs, solution) == MatrixStatus::Singular &&
        solution == Vector<double, 3>(99), "singular output is unchanged");
    auto nonfinite = matrix;
    nonfinite(0, 0) = std::numeric_limits<double>::infinity();
    require(mathlib::trySolve(nonfinite, rhs, solution) == MatrixStatus::NonFinite &&
        solution == Vector<double, 3>(99), "nonfinite output is unchanged");
    Matrix<double, 5> large;
    Matrix<double, 5, 2> known;
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            large(i, j) = i == j ? 8.0 : 1.0 / (1.0 + i + j);
        }
        known(i, 0) = i - 2;
        known(i, 1) = 2 * i + 1;
    }
    Matrix<double, 5, 2> solved;
    require(mathlib::trySolve(large, large * known, solved) == MatrixStatus::Success,
        "LU multiple RHS status");
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 2; ++j) {
            require(std::abs(solved(i, j) - known(i, j)) < 1.0e-12, "LU multiple RHS solution");
        }
    }
    mathlib::SymmetricMatrix<double, 3> symmetric;
    mathlib::DiagonalMatrix<double, 3> diagonal;
    for (int i = 0; i < 3; ++i) {
        diagonal[i] = 2 + i;
        for (int j = 0; j <= i; ++j) {
            symmetric(i, j) = i == j ? 4 + i : 0.25;
        }
    }
    mathlib::SymmetricMatrix<double, 3> symmetricInverse;
    require(mathlib::tryInverse(symmetric, symmetricInverse) == MatrixStatus::Success,
        "packed symmetric inverse");
    require(mathlib::trySolve(diagonal, diagonal * expected, solution) == MatrixStatus::Success &&
        (solution - expected).norm() < 1.0e-13, "diagonal solve");
}

struct PivotInversePolicy : mathlib::DefaultMatrixPolicy {
    static constexpr int kGeneralInverseThreshold = 0;
    static constexpr int kSymmetricInverseThreshold = 0;
};

template <typename Real>
void testInverseValue() {
    auto const require = [](bool condition, char const* message) {
        if (!condition) {
            throw std::runtime_error(message);
        }
    };
    auto const near = [&](Real actual, Real expected) {
        require(std::isfinite(actual) && std::abs(actual - expected) <=
            Real(100) * std::numeric_limits<Real>::epsilon() * std::max(Real(1), std::abs(expected)),
            "value inverse matches independent analytic entries");
    };
    auto const allNaN = [&](auto const& matrix) {
        using M = std::remove_cvref_t<decltype(matrix)>;
        for (int row = 0; row < M::rows(); ++row) {
            for (int column = 0; column < M::cols(); ++column) {
                require(std::isnan(matrix(row, column)), "failed inverse returns NaN in every logical entry");
            }
        }
    };
    mathlib::Matrix<Real, 2> const input{{Real(4), Real(7)}, {Real(2), Real(6)}};
    auto const inverse = mathlib::inverse(input);
    auto const pivoted = mathlib::inverse<PivotInversePolicy>(input);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(inverse)>, mathlib::Matrix<Real, 2>>);
    Real const expected[2][2] = {{Real(0.6), Real(-0.7)}, {Real(-0.2), Real(0.4)}};
    Real const original[2][2] = {{Real(4), Real(7)}, {Real(2), Real(6)}};
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            near(inverse(row, column), expected[row][column]);
            near(pivoted(row, column), expected[row][column]);
            require(input(row, column) == original[row][column], "value inverse preserves input");
        }
    }
    mathlib::Matrix<Real, 7> permutation;
    for (int i = 0; i < 7; ++i) {
        permutation(i, (i + 1) % 7) = Real(i + 1);
    }
    auto const largeInverse = mathlib::inverse(permutation);
    for (int row = 0; row < 7; ++row) {
        for (int column = 0; column < 7; ++column) {
            near(largeInverse(row, column), row == (column + 1) % 7 ? Real(1) / Real(column + 1) : Real(0));
        }
    }
    mathlib::SymmetricMatrix<Real, 2> symmetric;
    symmetric(0, 0) = symmetric(1, 1) = Real(2);
    symmetric(1, 0) = Real(1);
    auto const symmetricInverse = mathlib::inverse(symmetric);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(symmetricInverse)>, mathlib::Matrix<Real, 2>>);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            near(symmetricInverse(row, column), row == column ? Real(2) / Real(3) : -Real(1) / Real(3));
        }
    }
    mathlib::DiagonalMatrix<Real, 3> diagonal;
    diagonal.diagonal(0) = Real(2);
    diagonal.diagonal(1) = Real(4);
    diagonal.diagonal(2) = Real(8);
    auto const diagonalInverse = mathlib::inverse(diagonal);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(diagonalInverse)>, mathlib::Matrix<Real, 3>>);
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            near(diagonalInverse(row, column), row == column ? Real(1) / diagonal.diagonal(row) : Real(0));
        }
    }
    near(mathlib::inverse(mathlib::Matrix<Real, 1>(Real(4)))(0, 0), Real(0.25));
    allNaN(mathlib::inverse(mathlib::Matrix<Real, 2>{{Real(1), Real(2)}, {Real(2), Real(4)}}));
    symmetric(0, 0) = symmetric(1, 1) = Real(1);
    allNaN(mathlib::inverse(symmetric));
    diagonal.diagonal(1) = Real(0);
    allNaN(mathlib::inverse(diagonal));
    auto nonfinite = input;
    nonfinite(1, 0) = std::numeric_limits<Real>::infinity();
    allNaN(mathlib::inverse(nonfinite));
    mathlib::MatrixOptions<Real> options;
    options.relativePivotTolerance = std::numeric_limits<Real>::quiet_NaN();
    allNaN(mathlib::inverse(input, options));
    options = {};
    options.absolutePivotTolerance = Real(100);
    allNaN(mathlib::inverse(input, options));
    allNaN(mathlib::inverse(mathlib::Matrix<Real, 1>(std::numeric_limits<Real>::denorm_min())));
}

} // namespace

int main() {
    try {
        testAlgebra();
        testInverseValue<float>();
        testInverseValue<double>();
        suite<float>(false);
        suite<double>(false);
        std::cout << "Host algebra/eigensystem validation passed for float/double, sizes through 10\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "Algebra validation failed: " << error.what() << '\n';
        return 1;
    }
}
