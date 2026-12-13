// Runtime types used by the generated Cartesian FMM kernels.
// Adapted from CosmicTiger, Copyright (C) 2026 Dominic C. Marcello.
// Distributed under the Boost Software License, Version 1.0.
#pragma once

#include <cassert>
#include <cmath>
#include <type_traits>

#include <mathlib/portability.hpp>
#include <mathlib/vector.hpp>

namespace mathlib::fmm::cartesian {

template <class Real>
using Vector3 = Vector<Real, 3>;

/// Potential followed by the three components of acceleration.
template <class Real>
using Field = Vector<Real, 4>;

namespace detail {

template <class Real, int degree, bool storeTrace>
struct Coefficients {
    static constexpr int kDegree_ = degree;
    static constexpr bool hasTrace = storeTrace && degree >= 2;
    static constexpr int kSize_ = (degree + 1) * (degree + 1) + hasTrace;

    Real coefficients[kSize_];

    MATHLIB_HD static constexpr int size() { return kSize_; }

    /// Compact index of a stored tensor component.
    MATHLIB_HD static constexpr int index(int nx, int ny, int nz) {
        int const rank = nx + ny + nz;
        assert(nx >= 0 && ny >= 0 && nz >= 0 && rank <= degree);
        if (hasTrace && rank == 2 && nz == 2) {
            return (degree + 1) * (degree + 1);
        }
        assert(nz <= 1);
        return rank * rank + (nz == 0 ? nx : rank + 1 + nx);
    }

    MATHLIB_HD constexpr Real &operator[](int i) { return coefficients[i]; }
    MATHLIB_HD constexpr Real const &operator[](int i) const { return coefficients[i]; }

    MATHLIB_HD constexpr Real &operator()(int nx, int ny, int nz) {
        return coefficients[index(nx, ny, nz)];
    }
    /// Reconstruct omitted tensor components from the vanishing trace.
    MATHLIB_HD constexpr Real operator()(int nx, int ny, int nz) const {
        if (nz <= 1 || (hasTrace && nx == 0 && ny == 0 && nz == 2)) {
            return coefficients[index(nx, ny, nz)];
        }
        return -(*this)(nx + 2, ny, nz - 2) - (*this)(nx, ny + 2, nz - 2);
    }

    MATHLIB_HD constexpr Coefficients &operator=(Real const &value) {
        for (auto &coefficient : coefficients) {
            coefficient = value;
        }
        return *this;
    }
};

// Broadcast constants through the lane type to preserve float and SIMD precision.
template <class Real, class = void>
struct ScalarType { using type = Real; };
template <class Real>
struct ScalarType<Real, std::void_t<typename Real::value_type>> {
    using type = typename Real::value_type;
};
template <class Real>
using Scalar = typename ScalarType<Real>::type;

template <class Real, class Value>
MATHLIB_HD inline Real broadcast(Value value) {
    return Real(static_cast<Scalar<Real>>(value));
}

template <class Mask, class Real>
MATHLIB_HD inline Real choose(Mask const &mask, Real const &yes, Real const &no) {
    if constexpr (std::is_same_v<Mask, bool>) {
        return mask ? yes : no;
    } else if constexpr (requires { select(mask, yes, no); }) {
        return select(mask, yes, no);
    } else {
        // Parallelism TS masks expose selection through the where expression.
        auto result = no;
        where(mask, result) = yes;
        return result;
    }
}

/// ADL selects the scalar or pack's own fused multiply-add and square root.
template <class Real>
MATHLIB_HD inline Real fused(Real const &x, Real const &y, Real const &z) {
    using std::fma;
    return fma(x, y, z);
}

template <class Real>
MATHLIB_HD inline Real squareRoot(Real const &x) {
    using std::sqrt;
    return sqrt(x);
}

template <class Real>
MATHLIB_HD inline Real maximum(Real const &x, Real const &y) {
    return choose(x > y, x, y);
}

} // namespace detail
} // namespace mathlib::fmm::cartesian
