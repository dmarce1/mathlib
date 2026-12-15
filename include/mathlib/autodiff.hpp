#pragma once

#include <cassert>
#include <limits>
#include <type_traits>
#include <utility>

#include <mathlib/auto_expand.hpp>
#include <mathlib/matrix.hpp>

namespace mathlib {

namespace detail {

    // D^alpha f(a) = D^(alpha-e_k) (f'(a) D^e_k a). The derivative
    // representation uses Leibniz weights directly, without dividing by alpha!.
    template <class D>
    MATHLIB_HD typename D::ValueType dualChainCoefficient(D const& a, D const& derivative,
        typename D::MultiIndex const& alpha) {
        using Real = typename D::ValueType;
        int axis = 0;
        while (alpha[axis] == 0) {
            ++axis;
        }
        auto reduced = alpha;
        --reduced[axis];
        typename D::MultiIndex beta{0};
        Real sum = Real(0);
        do {
            auto source = beta;
            ++source[axis];
            Real term = D::weightedProduct(reduced, beta, a.coefficient(source),
                derivative.coefficient(reduced - beta));
            if constexpr (D::kStorage == AutoExpandStorage::Taylor) {
                term *= Real(source[axis]) / Real(alpha[axis]);
            }
            sum += term;
        } while (dualNextSubindex(beta, reduced));
        return sum;
    }

    template <class D>
    MATHLIB_HD std::pair<D, D> dualSinCos(D const& a) {
        D sine(mathlib::sin(a.value));
        D cosine(mathlib::cos(a.value));
        for (int i = 1; i < D::size(); ++i) {
            auto const alpha = D::multiIndex(i);
            sine[i] = dualChainCoefficient(a, cosine, alpha);
            cosine[i] = -dualChainCoefficient(a, sine, alpha);
        }
        return {sine, cosine};
    }

} // namespace detail

template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD AutoExpand<Real, variables, order, degree, storage> exp(
    AutoExpand<Real, variables, order, degree, storage> const& a) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    D result(mathlib::exp(a.value));
    for (int i = 1; i < D::size(); ++i) {
        result[i] = detail::dualChainCoefficient(a, result, D::multiIndex(i));
    }
    return result;
}

// Analytic real derivatives require a.value > 0.
template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD AutoExpand<Real, variables, order, degree, storage> log(
    AutoExpand<Real, variables, order, degree, storage> const& a) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    D result(mathlib::log(a.value));
    if constexpr (order > 0) {
        D const inverse = Real(1) / a;
        for (int i = 1; i < D::size(); ++i) {
            result[i] = detail::dualChainCoefficient(a, inverse, D::multiIndex(i));
        }
    }
    return result;
}

template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD AutoExpand<Real, variables, order, degree, storage> sin(
    AutoExpand<Real, variables, order, degree, storage> const& a) {
    return detail::dualSinCos(a).first;
}

template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD AutoExpand<Real, variables, order, degree, storage> cos(
    AutoExpand<Real, variables, order, degree, storage> const& a) {
    return detail::dualSinCos(a).second;
}

// Invoke a scalar- or container-valued formula once with all input axes seeded.
template <int order = 1, AutoExpandDegree degree = AutoExpandDegree::Total,
    AutoExpandStorage storage = AutoExpandStorage::Derivatives, class Function, class Real, int variables,
    class Derived>
MATHLIB_HD auto differentiate(Function&& function, Vector<Real, variables, Derived> const& point) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    Vector<D, variables> arguments;
    for (int axis = 0; axis < variables; ++axis) {
        arguments[axis] = D::variable(point[axis], axis);
    }
    return std::forward<Function>(function)(arguments);
}

namespace detail {
    // A coordinate derivative consumes one order. Shift only the retained coefficients.
    template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
        requires(order > 0)
    MATHLIB_HD constexpr auto axisDerivative(
        AutoExpand<Real, variables, order, degree, storage> const &source, int axis) {
        using Entry = AutoExpand<Real, variables, order - 1, degree, storage>;
        assert(axis >= 0 && axis < variables);
        Entry result(source.gradient[axis]);
        for (int i = 1; i < Entry::size(); ++i) {
            auto alpha = Entry::multiIndex(i);
            ++alpha[axis];
            Real coefficient = source.coefficient(alpha);
            if constexpr (storage == AutoExpandStorage::Taylor) {
                coefficient *= Real(alpha[axis]);
            }
            result[i] = coefficient;
        }
        return result;
    }
} // namespace detail

// Rows are dependent outputs, columns are independent variables.
template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage,
    int outputs, class Derived>
    requires(order > 0)
MATHLIB_HD constexpr auto jacobian(
    Vector<AutoExpand<Real, variables, order, degree, storage>, outputs, Derived> const& values) {
    using Entry = AutoExpand<Real, variables, order - 1, degree, storage>;
    Matrix<Entry, outputs, variables> result;
    for (int row = 0; row < outputs; ++row) {
        for (int column = 0; column < variables; ++column) {
            result(row, column) = detail::axisDerivative(values[row], column);
        }
    }
    return result;
}

namespace detail {
    template <class A, class B, class X>
    concept ExplicitDualSystem = FixedMatrix<A> && IsAutoExpand<typename A::ValueType>::value &&
        IsAutoExpand<B>::value && IsAutoExpand<X>::value && (A::rows() == A::cols()) &&
        (Traits<A>::kDiagonal || A::rows() <= 6) &&
        std::is_floating_point_v<typename X::ValueType> &&
        std::is_same_v<X, decltype(std::declval<typename A::ValueType>() * std::declval<B>())>;
} // namespace detail

// Solve A x = b coefficient by coefficient; the value matrix controls singularity.
// The output order is max(A order, b order), matching mixed-order arithmetic.
template <FixedMatrix A, class B, class X, int rhsCount>
    requires detail::ExplicitDualSystem<A, B, X>
MATHLIB_HD MatrixStatus trySolveExplicit(A const& a, Matrix<B, A::rows(), rhsCount> const& rhs,
    Matrix<X, A::rows(), rhsCount>& out, MatrixOptions<typename X::ValueType> const& options = {}) {
    using Entry = typename A::ValueType;
    using Real = typename X::ValueType;
    constexpr int dimensions = A::rows();
    Matrix<Real, dimensions> denseValues;
    for (int row = 0; row < dimensions; ++row) {
        for (int column = 0; column < dimensions; ++column) {
            auto const& entry = a(row, column);
            for (int i = 0; i < Entry::size(); ++i) {
                if (!detail::matrixFinite(entry[i])) {
                    return MatrixStatus::NonFinite;
                }
            }
            denseValues(row, column) = entry.value;
        }
        for (int column = 0; column < rhsCount; ++column) {
            for (int i = 0; i < B::size(); ++i) {
                if (!detail::matrixFinite(rhs(row, column)[i])) {
                    return MatrixStatus::NonFinite;
                }
            }
        }
    }
    using ValueMatrix = std::conditional_t<detail::Traits<A>::kDiagonal,
        DiagonalMatrix<Real, dimensions>, std::conditional_t<detail::Traits<A>::kSymmetric,
            SymmetricMatrix<Real, dimensions>, Matrix<Real, dimensions>>>;
    ValueMatrix values;
    detail::assignMatrix(values, denseValues);
    Matrix<X, dimensions, rhsCount> result;
    for (int i = 0; i < X::size(); ++i) {
        auto const alpha = X::multiIndex(i);
        Matrix<Real, dimensions, rhsCount> residual;
        for (int row = 0; row < dimensions; ++row) {
            for (int column = 0; column < rhsCount; ++column) {
                residual(row, column) = B::contains(alpha) ? rhs(row, column).coefficient(alpha)
                                                         : Real(0);
            }
        }
        // A^0 x^alpha = b^alpha - sum_(0<beta<=alpha) w A^beta x^(alpha-beta).
        typename X::MultiIndex beta{0};
        while (detail::dualNextSubindex(beta, alpha)) {
            if (!Entry::contains(beta)) {
                continue;
            }
            auto const remainder = alpha - beta;
            for (int row = 0; row < dimensions; ++row) {
                for (int column = 0; column < rhsCount; ++column) {
                    for (int k = 0; k < dimensions; ++k) {
                        residual(row, column) -= X::weightedProduct(alpha, beta,
                            a(row, k).coefficient(beta), result(k, column).coefficient(remainder));
                    }
                }
            }
        }
        Matrix<Real, dimensions, rhsCount> coefficient;
        auto const status = trySolveExplicit(values, residual, coefficient, options);
        if (status != MatrixStatus::Success) {
            return status;
        }
        for (int row = 0; row < dimensions; ++row) {
            for (int column = 0; column < rhsCount; ++column) {
                result(row, column)[i] = coefficient(row, column);
            }
        }
    }
    out = result;
    return MatrixStatus::Success;
}

template <FixedMatrix A, class B, class X, class Derived, class OutDerived>
    requires detail::ExplicitDualSystem<A, B, X>
MATHLIB_HD MatrixStatus trySolveExplicit(A const& a, Vector<B, A::rows(), Derived> const& rhs,
    Vector<X, A::rows(), OutDerived>& out, MatrixOptions<typename X::ValueType> const& options = {}) {
    Matrix<B, A::rows(), 1> b;
    Matrix<X, A::rows(), 1> x;
    for (int i = 0; i < A::rows(); ++i) {
        b(i, 0) = rhs[i];
    }
    auto const status = trySolveExplicit(a, b, x, options);
    if (status == MatrixStatus::Success) {
        for (int i = 0; i < A::rows(); ++i) {
            out[i] = x(i, 0);
        }
    }
    return status;
}

// Invert the represented AutoExpand matrix; failures invalidate every retained coefficient.
template <FixedMatrix A>
    requires detail::ExplicitDualSystem<A, typename A::ValueType, typename A::ValueType>
MATHLIB_HD auto inverse(A const& a,
    MatrixOptions<typename A::ValueType::ValueType> const& options = {}) {
    using D = typename A::ValueType;
    using Real = typename D::ValueType;
    Matrix<D, A::rows()> identity;
    for (int i = 0; i < A::rows(); ++i) {
        identity(i, i) = D(Real(1));
    }
    Matrix<D, A::rows()> result;
    if (trySolveExplicit(a, identity, result, options) != MatrixStatus::Success) {
        D invalid;
        for (int i = 0; i < D::size(); ++i) {
            invalid[i] = std::numeric_limits<Real>::quiet_NaN();
        }
        result = Matrix<D, A::rows()>(invalid);
    }
    return result;
}

// Copy the intersection of coefficient sets. Absent source terms become zero;
// increasing an order extends the represented polynomial, not its true jet.
template <class To, class From>
    requires(IsAutoExpand<To>::value && IsAutoExpand<From>::value && To::kVariables == From::kVariables)
MATHLIB_HD constexpr To autoExpandCast(From const& source) {
    To result;
    for (int i = 0; i < To::size(); ++i) {
        auto const alpha = To::multiIndex(i);
        if (From::contains(alpha)) {
            if constexpr (To::kStorage == From::kStorage) {
                result[i] = typename To::ValueType(source.coefficient(alpha));
            } else {
                using Intermediate = std::common_type_t<typename From::ValueType, typename To::ValueType>;
                Intermediate coefficient = source.coefficient(alpha);
                for (int axis = 0; axis < To::kVariables; ++axis) {
                    for (int factor = 2; factor <= alpha[axis]; ++factor) {
                        if constexpr (From::kStorage == AutoExpandStorage::Taylor) {
                            coefficient *= Intermediate(factor);
                        } else {
                            coefficient /= Intermediate(factor);
                        }
                    }
                }
                result[i] = typename To::ValueType(coefficient);
            }
        }
    }
    return result;
}

template <class To, class From>
    requires(IsAutoExpand<To>::value && IsAutoExpand<From>::value && To::kVariables == From::kVariables)
MATHLIB_HD constexpr To dualCast(From const& source) {
    return autoExpandCast<To>(source);
}

template <int newOrder, class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
    requires(newOrder >= 0 && newOrder <= order)
MATHLIB_HD constexpr auto truncate(AutoExpand<Real, variables, order, degree, storage> const& source) {
    return autoExpandCast<AutoExpand<Real, variables, newOrder, degree, storage>>(source);
}

// Differentiate the finite represented polynomial and keep its original layout.
// Missing derivatives at the upper truncation boundary become zero.
template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD constexpr auto partial(AutoExpand<Real, variables, order, degree, storage> const& source,
    typename AutoExpand<Real, variables, order, degree, storage>::MultiIndex const& derivative) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    for (int axis = 0; axis < variables; ++axis) {
        assert(derivative[axis] >= 0);
    }
    D result;
    for (int i = 0; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        auto beta = alpha;
        bool present = true;
        for (int axis = 0; axis < variables; ++axis) {
            if (derivative[axis] > order - alpha[axis]) {
                present = false;
                break;
            }
            beta[axis] += derivative[axis];
        }
        if (present && D::contains(beta)) {
            Real value = source.coefficient(beta);
            if constexpr (storage == AutoExpandStorage::Taylor) {
                for (int axis = 0; axis < variables; ++axis) {
                    for (int j = alpha[axis] + 1; j <= beta[axis]; ++j) {
                        value *= Real(j);
                    }
                }
            }
            result[i] = value;
        }
    }
    return result;
}

// Evaluate the truncated Taylor polynomial at an offset from its expansion point.
template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD constexpr Real evaluate(AutoExpand<Real, variables, order, degree, storage> const& source,
    Vector<Real, variables> const& offset) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    Real result = Real(0);
    for (int i = 0; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        Real term = source.coefficient(alpha);
        for (int axis = 0; axis < variables; ++axis) {
            for (int j = 1; j <= alpha[axis]; ++j) {
                term *= offset[axis];
                if constexpr (storage == AutoExpandStorage::Derivatives) {
                    term /= Real(j);
                }
            }
        }
        result += term;
    }
    return result;
}

// Translate the finite polynomial: result(h) = source(h + offset).
// This does not recover the uncomputed higher derivatives of a nonpolynomial.
template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD constexpr auto translate(AutoExpand<Real, variables, order, degree, storage> const& source,
    Vector<Real, variables> const& offset) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    D result;
    for (int i = 0; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        for (int j = i; j < D::size(); ++j) {
            auto const beta = D::multiIndex(j);
            bool contains = true;
            for (int axis = 0; axis < variables; ++axis) {
                contains = contains && beta[axis] >= alpha[axis];
            }
            if (!contains) {
                continue;
            }
            Real term = source.coefficient(beta);
            for (int axis = 0; axis < variables; ++axis) {
                for (int k = 1; k <= beta[axis] - alpha[axis]; ++k) {
                    term *= offset[axis] / Real(k);
                    if constexpr (storage == AutoExpandStorage::Taylor) {
                        term *= Real(alpha[axis] + k);
                    }
                }
            }
            result[i] += term;
        }
    }
    return result;
}

} // namespace mathlib
