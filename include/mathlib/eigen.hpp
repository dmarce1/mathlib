// Allocation-free real-matrix eigensystems for small host and CUDA problems.
// Jacobi: Demmel, Applied Numerical Linear Algebra (1997), Algorithms 5.5–5.6.
// General QR: LAPACK ZLAHQR / LAWN 187 (2007), https://netlib.org/lapack/lawnspdf/lawn187.pdf.
// This is an independent fixed-size implementation, not a translated LAPACK source file.
#pragma once

#include <limits>
#include <type_traits>

#include <mathlib/matrix.hpp>

namespace mathlib {

enum class EigenStatus {
    Success,       // All eigenvalues and a complete numerical right-eigenvector basis.
    Defective,     // All eigenvalues, but fewer independent vectors at the selected tolerances.
    NoConvergence, // Iteration budget exhausted or a computed eigenvector failed its residual
                   // check.
    NonFinite,     // Input or an unrepresentable output contains a nonfinite scalar.
    InvalidOptions // Negative iteration budget or invalid tolerance.
};

template <class Real>
struct EigenOptions {
    int maxIterations =
        2048; // Total QR steps or Jacobi rotations; zero permits only already diagonal forms.
    Real relativeTolerance =
        Real(-1); // Negative selects 4 epsilon for convergence in the scaled problem.
    Real eigenvalueTolerance =
        Real(-1);                  // Negative selects 32 N epsilon for repeated-root grouping.
    Real rankTolerance = Real(-1); // Negative selects 64 N epsilon for numerical nullspaces.
};

template <class Real, int dimensions>
struct EigenResult {
    Vector<Real, dimensions> valuesReal{
        Real(0)}; // Real parts of all eigenvalues; no ordering guarantee.
    Vector<Real, dimensions> valuesImag{
        Real(0)}; // Imaginary parts; complex eigenvalues occur in conjugate pairs.
    Matrix<Real, dimensions>
        vectorsReal; // Real parts of normalized right eigenvectors, one per column.
    Matrix<Real, dimensions> vectorsImag; // Imaginary parts of the same right eigenvectors.
    bool vectorValid[dimensions]{}; // A true column contains a verified independent eigenvector.
    int eigenvalueCount = 0;        // Number of published eigenvalues; N on Success/Defective.
    int eigenvectorCount = 0;       // Number of true vectorValid entries.
    int iterations = 0;             // QR steps or Jacobi rotations used.
};

inline std::ostream& operator<<(std::ostream& out, EigenStatus status) {
    switch (status) {
    case EigenStatus::Success: return out << "Success";
    case EigenStatus::Defective: return out << "Defective";
    case EigenStatus::NoConvergence: return out << "NoConvergence";
    case EigenStatus::NonFinite: return out << "NonFinite";
    case EigenStatus::InvalidOptions: return out << "InvalidOptions";
    }
    return out << "EigenStatus(" << static_cast<int>(status) << ')';
}

template <class Real>
std::ostream& operator<<(std::ostream& out, EigenOptions<Real> const& options) {
    return out << "EigenOptions{maxIterations=" << options.maxIterations
        << ", relativeTolerance=" << options.relativeTolerance
        << ", eigenvalueTolerance=" << options.eigenvalueTolerance
        << ", rankTolerance=" << options.rankTolerance << '}';
}

template <class Real, int dimensions>
std::ostream& operator<<(std::ostream& out, EigenResult<Real, dimensions> const& result) {
    return out << "EigenResult{\nvaluesReal=" << result.valuesReal
        << ",\nvaluesImag=" << result.valuesImag << ",\nvectorsReal=" << result.vectorsReal
        << ",\nvectorsImag=" << result.vectorsImag << ",\nvectorValid=" << pretty(result.vectorValid)
        << ",\neigenvalueCount=" << result.eigenvalueCount
        << ", eigenvectorCount=" << result.eigenvectorCount << ", iterations=" << result.iterations
        << "\n}";
}

namespace detail {

    template <class Real>
    struct EigenComplex {
        Real real{}; // Real component.
        Real imag{}; // Imaginary component.
        MATHLIB_HD constexpr EigenComplex(Real r = Real(0), Real i = Real(0)) : real(r), imag(i) {}
        MATHLIB_HD constexpr EigenComplex operator-() const {
            return {-real, -imag};
        }
        MATHLIB_HD constexpr EigenComplex& operator+=(EigenComplex b) {
            real += b.real;
            imag += b.imag;
            return *this;
        }
        MATHLIB_HD constexpr EigenComplex& operator-=(EigenComplex b) {
            real -= b.real;
            imag -= b.imag;
            return *this;
        }
        friend MATHLIB_HD constexpr EigenComplex operator+(EigenComplex a, EigenComplex b) {
            return {a.real + b.real, a.imag + b.imag};
        }
        friend MATHLIB_HD constexpr EigenComplex operator-(EigenComplex a, EigenComplex b) {
            return {a.real - b.real, a.imag - b.imag};
        }
        friend MATHLIB_HD constexpr EigenComplex operator*(EigenComplex a, EigenComplex b) {
            return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
        }
        friend MATHLIB_HD EigenComplex operator/(EigenComplex a, EigenComplex b) {
            // Smith's scaled complex division avoids forming |b|².
            if (matrixAbs(b.real) >= matrixAbs(b.imag)) {
                Real const r = b.imag / b.real;
                Real const d = b.real + b.imag * r;
                return {(a.real + a.imag * r) / d, (a.imag - a.real * r) / d};
            }
            Real const r = b.real / b.imag;
            Real const d = b.imag + b.real * r;
            return {(a.real * r + a.imag) / d, (a.imag * r - a.real) / d};
        }
    };

    template <class Real>
    MATHLIB_HD Real eigenHypot(Real x, Real y) {
        x = matrixAbs(x);
        y = matrixAbs(y);
        Real const scale = matrixMax(x, y);
        if (scale == Real(0)) {
            return Real(0);
        }
        x /= scale;
        y /= scale;
        return scale * mathlib::sqrt(x * x + y * y);
    }
    template <class Real>
    MATHLIB_HD Real eigenAbs(EigenComplex<Real> z) {
        return eigenHypot(z.real, z.imag);
    }
    template <class Real>
    MATHLIB_HD EigenComplex<Real> eigenConj(EigenComplex<Real> z) {
        return {z.real, -z.imag};
    }
    template <class Real>
    MATHLIB_HD EigenComplex<Real> eigenSqrt(EigenComplex<Real> z) {
        Real const r = eigenAbs(z);
        if (r == Real(0)) {
            return {};
        }
        Real const t = mathlib::sqrt((r + matrixAbs(z.real)) / Real(2));
        if (z.real >= Real(0)) {
            return {t, z.imag / (Real(2) * t)};
        }
        return {matrixAbs(z.imag) / (Real(2) * t), z.imag < Real(0) ? -t : t};
    }

    // Householder similarity: H ← (I−2vvᵀ)H(I−2vvᵀ), ||v||₂=1.
    // See LAPACK DGEHRD's elementary-reflector definition:
    // https://www.netlib.org/lapack/lapack_routine/dgehrd.f
    // Symbol directory: H → scaled Hessenberg work matrix; v → reflector direction.
    template <class Real, int dimensions>
    MATHLIB_HD Matrix<EigenComplex<Real>, dimensions> eigenHessenberg(Matrix<Real, dimensions> H) {
        for (int k = 0; k < dimensions - 2; ++k) {
            Vector<Real, dimensions> v{Real(0)};
            Real norm = Real(0);
            for (int i = k + 1; i < dimensions; ++i) {
                v[i] = H(i, k);
                norm = eigenHypot(norm, v[i]);
            }
            if (norm == Real(0)) {
                continue;
            }
            v[k + 1] += v[k + 1] < Real(0) ? -norm : norm;
            Real vnorm = Real(0);
            for (int i = k + 1; i < dimensions; ++i) {
                vnorm = eigenHypot(vnorm, v[i]);
            }
            for (int i = k + 1; i < dimensions; ++i) {
                v[i] /= vnorm;
            }
            for (int j = k; j < dimensions; ++j) {
                Real dot = Real(0);
                for (int i = k + 1; i < dimensions; ++i) {
                    dot += v[i] * H(i, j);
                }
                for (int i = k + 1; i < dimensions; ++i) {
                    H(i, j) -= Real(2) * v[i] * dot;
                }
            }
            for (int i = 0; i < dimensions; ++i) {
                Real dot = Real(0);
                for (int j = k + 1; j < dimensions; ++j) {
                    dot += H(i, j) * v[j];
                }
                for (int j = k + 1; j < dimensions; ++j) {
                    H(i, j) -= Real(2) * dot * v[j];
                }
            }
            for (int i = k + 2; i < dimensions; ++i) {
                H(i, k) = Real(0);
            }
        }
        return Matrix<EigenComplex<Real>, dimensions>(H);
    }

    // Implicit shifted QR: H−μI=QR, H_new=RQ+μI=QᴴHQ.
    // Complex unitary plane rotations chase the single-shift bulge through H.
    // Wilkinson shifts use the trailing 2×2 roots; exceptional shifts break stalls.
    // LAPACK ZLAHQR algorithm family, LAWN 187, https://netlib.org/lapack/lawnspdf/lawn187.pdf.
    // Symbol directory: H → Hessenberg matrix; μ → shift; α,β → unitary rotation entries.
    template <class Real, int dimensions>
    MATHLIB_HD bool eigenQr(Matrix<EigenComplex<Real>, dimensions>& H,
        Vector<EigenComplex<Real>, dimensions>& values, Real tolerance, int budget,
        int& iterations) {
        using Complex = EigenComplex<Real>;
        int hi = dimensions - 1;
        int sinceDeflation = 0;
        while (hi >= 0) {
            for (int i = hi; i > 0; --i) {
                Real const sub = eigenAbs(H(i, i - 1));
                Real const scale = eigenAbs(H(i - 1, i - 1)) + eigenAbs(H(i, i));
                if (sub == Real(0)) {
                    continue;
                }
                // Ahues–Tisseur (1997), LAWN 122: a tiny subdiagonal alone does
                // not justify dropping its product with a large superdiagonal.
                // https://library.eecs.utk.edu/files/ut-cs-97-353.pdf
                Real const super = eigenAbs(H(i - 1, i));
                Real const ab = matrixMax(sub, super), ba = sub < super ? sub : super;
                Real const diagonal = eigenAbs(H(i, i));
                Real const difference = eigenAbs(H(i - 1, i - 1) - H(i, i));
                Real const aa = matrixMax(diagonal, difference);
                Real const bb = diagonal < difference ? diagonal : difference;
                Real const s = aa + ab;
                if (sub <= tolerance * scale && ba * (ab / s) <= tolerance * (bb * (aa / s))) {
                    H(i, i - 1) = Complex(0);
                }
            }
            int lo = hi;
            while (lo > 0 && eigenAbs(H(lo, lo - 1)) != Real(0)) {
                --lo;
            }
            if (lo == hi) {
                values[hi] = H(hi, hi);
                --hi;
                sinceDeflation = 0;
                continue;
            }
            if (iterations >= budget) {
                return false;
            }
            ++iterations;
            ++sinceDeflation;
            Complex const δ = (H(hi - 1, hi - 1) - H(hi, hi)) / Complex(2);
            Complex const product = H(hi - 1, hi) * H(hi, hi - 1);
            Complex root = eigenSqrt(δ * δ + product);
            if (eigenAbs(δ - root) > eigenAbs(δ + root)) {
                root = -root;
            }
            Complex const denominator = δ + root;
            Complex μ = H(hi, hi);
            if (eigenAbs(denominator) != Real(0)) {
                μ -= product / denominator;
            }
            constexpr int kExceptionalPeriod = 20;
            if (sinceDeflation % kExceptionalPeriod == 0) {
                Real const r = eigenAbs(H(hi, hi - 1));
                μ = H(hi, hi) + Complex(Real(0.75) * r, Real(0.25) * r);
            }
            for (int k = lo; k < hi; ++k) {
                Complex const x = k == lo ? H(k, k) - μ : H(k, k - 1);
                Complex const y = k == lo ? H(k + 1, k) : H(k + 1, k - 1);
                Real const r = eigenHypot(eigenAbs(x), eigenAbs(y));
                if (r == Real(0)) {
                    continue;
                }
                Complex const α = x / Complex(r);
                Complex const β = y / Complex(r);
                for (int j = lo; j <= hi; ++j) {
                    Complex const a = H(k, j), b = H(k + 1, j);
                    H(k, j) = eigenConj(α) * a + eigenConj(β) * b;
                    H(k + 1, j) = -β * a + α * b;
                }
                for (int i = lo; i <= hi; ++i) {
                    Complex const a = H(i, k), b = H(i, k + 1);
                    H(i, k) = a * α + b * β;
                    H(i, k + 1) = -a * eigenConj(β) + b * eigenConj(α);
                }
                if (k > lo) {
                    H(k + 1, k - 1) = Complex(0);
                }
            }
        }
        return true;
    }

    // Complete-pivot Gaussian elimination of A−λI exposes free variables.
    // LAPACK DGETC2 documents the factorization PAQ=LU:
    // https://www.netlib.org/lapack/lapack_routine/dgetc2.f
    // Unlike a linear solve, small pivots terminate rank detection instead of being replaced.
    // Derived nullspace construction solves Ux=0 for each free coordinate; two MGS
    // passes form an orthonormal basis within this eigenspace, including repeated roots.
    // Symbol directory: λ → eigenvalue; A → scaled matrix; U → echelon form;
    // x → right eigenvector; rank → numerical rank at the requested tolerance.
    template <class Real, int dimensions>
    MATHLIB_HD int eigenNullspace(Matrix<Real, dimensions> const& A, EigenComplex<Real> λ,
        Real tolerance, Matrix<EigenComplex<Real>, dimensions>& basis) {
        using Complex = EigenComplex<Real>;
        Matrix<Complex, dimensions> U(A);
        int permutation[dimensions];
        for (int i = 0; i < dimensions; ++i) {
            U(i, i) -= λ;
            permutation[i] = i;
        }
        int rank = 0;
        for (; rank < dimensions; ++rank) {
            int row = rank, col = rank;
            Real largest = Real(0);
            for (int i = rank; i < dimensions; ++i) {
                for (int j = rank; j < dimensions; ++j) {
                    Real const magnitude = eigenAbs(U(i, j));
                    if (magnitude > largest) {
                        largest = magnitude;
                        row = i;
                        col = j;
                    }
                }
            }
            if (largest <= tolerance) {
                break;
            }
            for (int j = 0; j < dimensions; ++j) {
                Complex const saved = U(rank, j);
                U(rank, j) = U(row, j);
                U(row, j) = saved;
            }
            for (int i = 0; i < dimensions; ++i) {
                Complex const saved = U(i, rank);
                U(i, rank) = U(i, col);
                U(i, col) = saved;
            }
            int const saved = permutation[rank];
            permutation[rank] = permutation[col];
            permutation[col] = saved;
            Complex const pivot = U(rank, rank);
            for (int j = rank + 1; j < dimensions; ++j) {
                U(rank, j) = U(rank, j) / pivot;
            }
            U(rank, rank) = Complex(1);
            for (int i = rank + 1; i < dimensions; ++i) {
                Complex const factor = U(i, rank);
                U(i, rank) = Complex(0);
                for (int j = rank + 1; j < dimensions; ++j) {
                    U(i, j) -= factor * U(rank, j);
                }
            }
        }
        int count = 0;
        for (int free = rank; free < dimensions; ++free) {
            Vector<Complex, dimensions> x{Complex(0)}, v{Complex(0)};
            x[free] = Complex(1);
            for (int i = rank - 1; i >= 0; --i) {
                for (int j = i + 1; j < dimensions; ++j) {
                    x[i] -= U(i, j) * x[j];
                }
            }
            for (int i = 0; i < dimensions; ++i) {
                v[permutation[i]] = x[i];
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < count; ++j) {
                    Complex dot{};
                    for (int i = 0; i < dimensions; ++i) {
                        dot += eigenConj(basis(i, j)) * v[i];
                    }
                    for (int i = 0; i < dimensions; ++i) {
                        v[i] -= basis(i, j) * dot;
                    }
                }
            }
            Real norm = Real(0);
            for (int i = 0; i < dimensions; ++i) {
                norm = eigenHypot(norm, eigenAbs(v[i]));
            }
            if (norm == Real(0)) {
                continue;
            }
            for (int i = 0; i < dimensions; ++i) {
                basis(i, count) = v[i] / Complex(norm);
            }
            ++count;
        }
        return count;
    }

    // Jacobi similarity A←JᵀAJ; V←VJ. Max-offdiagonal pivoting decreases the
    // offdiagonal Frobenius norm each rotation. Demmel (1997), Algorithms 5.5–5.6:
    // https://galton.uchicago.edu/~lekheng/courses/302/demmel/demmch5.pdf
    // Symbol directory: c,s → plane-rotation cosine/sine; t=s/c; V → accumulated basis.
    template <class Real, int dimensions>
    MATHLIB_HD bool eigenJacobi(Matrix<Real, dimensions> A, EigenResult<Real, dimensions>& result,
        Real tolerance, int budget) {
        for (int i = 0; i < dimensions; ++i) {
            result.vectorsReal(i, i) = Real(1);
        }
        while (true) {
            int p = 0, q = 0;
            Real largest = Real(0);
            for (int i = 0; i < dimensions; ++i) {
                for (int j = i + 1; j < dimensions; ++j) {
                    Real const magnitude = matrixAbs(A(i, j));
                    if (magnitude > largest) {
                        largest = magnitude;
                        p = i;
                        q = j;
                    }
                }
            }
            if (largest <= tolerance) {
                break;
            }
            if (result.iterations >= budget) {
                return false;
            }
            ++result.iterations;
            Real const b = A(p, q);
            Real const δ = (A(q, q) - A(p, p)) / Real(2);
            Real const denominator = matrixAbs(δ) + eigenHypot(δ, b);
            Real const t = (δ < Real(0) ? -b : b) / denominator;
            Real const c = Real(1) / mathlib::sqrt(Real(1) + t * t), s = t * c;
            A(p, p) -= t * b;
            A(q, q) += t * b;
            A(p, q) = A(q, p) = Real(0);
            for (int k = 0; k < dimensions; ++k) {
                if (k != p && k != q) {
                    Real const x = A(k, p), y = A(k, q);
                    A(k, p) = A(p, k) = c * x - s * y;
                    A(k, q) = A(q, k) = s * x + c * y;
                }
                Real const x = result.vectorsReal(k, p), y = result.vectorsReal(k, q);
                result.vectorsReal(k, p) = c * x - s * y;
                result.vectorsReal(k, q) = s * x + c * y;
            }
        }
        for (int i = 0; i < dimensions; ++i) {
            result.valuesReal[i] = A(i, i);
            result.vectorValid[i] = true;
        }
        result.eigenvalueCount = result.eigenvectorCount = dimensions;
        return true;
    }
} // namespace detail

/// Compute right eigensystems of real float/double square matrices (1 <= N <= 10).
/// Symmetric input receives an orthonormal real basis, including repeated eigenvalues.
/// General input receives complex vectors in split storage; repeated eigenspaces have
/// independent vectors. Defective means numerically incomplete at the chosen tolerances,
/// not an exact-arithmetic proof. Success and Defective publish; other statuses preserve out.
template <ScalarSquareMatrix A>
MATHLIB_HD EigenStatus tryEigen(A const& input, EigenResult<typename A::ValueType, A::rows()>& out,
    EigenOptions<typename A::ValueType> const& options = {}) {
    using Real = typename A::ValueType;
    using Complex = detail::EigenComplex<Real>;
    constexpr int kDimensions = A::rows();
    static_assert(kDimensions <= 10, "Small-matrix eigensystems support dimensions up to ten");
    static_assert(std::is_same_v<Real, float> || std::is_same_v<Real, double>);
    if (options.maxIterations < 0 || !detail::matrixFinite(options.relativeTolerance) ||
        !detail::matrixFinite(options.eigenvalueTolerance) ||
        !detail::matrixFinite(options.rankTolerance) || options.relativeTolerance >= Real(1) ||
        options.eigenvalueTolerance >= Real(1) || options.rankTolerance >= Real(1)) {
        return EigenStatus::InvalidOptions;
    }
    constexpr Real kEpsilon = std::numeric_limits<Real>::epsilon();
    Real const tolerance =
        options.relativeTolerance < 0 ? Real(4) * kEpsilon : options.relativeTolerance;
    Real const clusterTolerance = options.eigenvalueTolerance < 0
                                      ? Real(32 * kDimensions) * kEpsilon
                                      : options.eigenvalueTolerance;
    Real const rankTolerance =
        options.rankTolerance < 0 ? Real(64 * kDimensions) * kEpsilon : options.rankTolerance;
    Real scale = Real(0);
    bool symmetric = true;
    for (int i = 0; i < kDimensions; ++i) {
        for (int j = 0; j < kDimensions; ++j) {
            if (!detail::matrixFinite(input(i, j))) {
                return EigenStatus::NonFinite;
            }
            scale = detail::matrixMax(scale, detail::matrixAbs(input(i, j)));
            symmetric = symmetric && input(i, j) == input(j, i);
        }
    }
    Matrix<Real, kDimensions> Aₛ;
    if (scale != Real(0)) {
        for (int i = 0; i < kDimensions; ++i) {
            for (int j = 0; j < kDimensions; ++j) {
                Aₛ(i, j) = input(i, j) / scale;
            }
        }
    }
    EigenResult<Real, kDimensions> result;
    EigenStatus status = EigenStatus::Success;
    if (symmetric) {
        if (!detail::eigenJacobi(Aₛ, result, tolerance, options.maxIterations)) {
            return EigenStatus::NoConvergence;
        }
    } else {
        auto H = detail::eigenHessenberg(Aₛ);
        Vector<Complex, kDimensions> values{Complex(0)};
        if (!detail::eigenQr(H, values, tolerance, options.maxIterations, result.iterations)) {
            return EigenStatus::NoConvergence;
        }
        bool grouped[kDimensions]{};
        for (int first = 0; first < kDimensions; ++first) {
            if (grouped[first]) {
                continue;
            }
            int indices[kDimensions]{};
            int count = 0;
            Complex λ{};
            Real const groupScale = Real(1) + detail::eigenAbs(values[first]);
            for (int j = first; j < kDimensions; ++j) {
                if (!grouped[j] &&
                    detail::eigenAbs(values[j] - values[first]) <= clusterTolerance * groupScale) {
                    indices[count++] = j;
                    grouped[j] = true;
                    λ += values[j];
                }
            }
            λ = λ / Complex(Real(count));
            Real threshold = rankTolerance * (Real(1) + detail::eigenAbs(λ));
            // Resolve separate eigenvalues even when the general rank tolerance is looser.
            for (int j = 0; j < kDimensions; ++j) {
                bool member = false;
                for (int k = 0; k < count; ++k) {
                    member = member || indices[k] == j;
                }
                if (!member) {
                    Real const bound = detail::eigenAbs(values[j] - λ) / Real(8);
                    if (bound < threshold) {
                        threshold = bound;
                    }
                }
            }
            Matrix<Complex, kDimensions> basis;
            int const available = detail::eigenNullspace(Aₛ, λ, threshold, basis);
            for (int j = 0; j < count; ++j) {
                int const column = indices[j];
                result.valuesReal[column] = λ.real;
                result.valuesImag[column] = λ.imag;
                if (j >= available) {
                    status = EigenStatus::Defective;
                    continue;
                }
                Real residual = Real(0);
                for (int i = 0; i < kDimensions; ++i) {
                    Complex value = -λ * basis(i, j);
                    for (int k = 0; k < kDimensions; ++k) {
                        value += Complex(Aₛ(i, k)) * basis(k, j);
                    }
                    residual = detail::eigenHypot(residual, detail::eigenAbs(value));
                }
                Real const residualLimit = Real(8) * detail::matrixMax(rankTolerance, tolerance) *
                                           (Real(1) + detail::eigenAbs(λ));
                if (!(residual <= residualLimit)) {
                    return EigenStatus::NoConvergence;
                }
                for (int i = 0; i < kDimensions; ++i) {
                    result.vectorsReal(i, column) = basis(i, j).real;
                    result.vectorsImag(i, column) = basis(i, j).imag;
                }
                result.vectorValid[column] = true;
                ++result.eigenvectorCount;
            }
        }
        result.eigenvalueCount = kDimensions;
        // Audit independence across different eigenvalues without altering their
        // eigenvectors: Gram–Schmidt residuals are used only for rank decisions.
        Matrix<Complex, kDimensions> independent;
        int count = 0;
        for (int column = 0; column < kDimensions; ++column) {
            if (!result.vectorValid[column]) {
                continue;
            }
            Vector<Complex, kDimensions> v{Complex(0)};
            for (int i = 0; i < kDimensions; ++i) {
                v[i] = Complex(result.vectorsReal(i, column), result.vectorsImag(i, column));
            }
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < count; ++j) {
                    Complex dot{};
                    for (int i = 0; i < kDimensions; ++i) {
                        dot += detail::eigenConj(independent(i, j)) * v[i];
                    }
                    for (int i = 0; i < kDimensions; ++i) {
                        v[i] -= independent(i, j) * dot;
                    }
                }
            }
            Real norm = Real(0);
            for (int i = 0; i < kDimensions; ++i) {
                norm = detail::eigenHypot(norm, detail::eigenAbs(v[i]));
            }
            if (norm <= rankTolerance) {
                result.vectorValid[column] = false;
                --result.eigenvectorCount;
                status = EigenStatus::Defective;
                for (int i = 0; i < kDimensions; ++i) {
                    result.vectorsReal(i, column) = result.vectorsImag(i, column) = Real(0);
                }
                continue;
            }
            for (int i = 0; i < kDimensions; ++i) {
                independent(i, count) = v[i] / Complex(norm);
            }
            ++count;
        }
    }
    for (int i = 0; i < kDimensions; ++i) {
        result.valuesReal[i] *= scale;
        result.valuesImag[i] *= scale;
        if (!detail::matrixFinite(result.valuesReal[i]) ||
            !detail::matrixFinite(result.valuesImag[i])) {
            return EigenStatus::NonFinite;
        }
    }
    out = result;
    return status;
}

} // namespace mathlib
