// Scalar math adapters for the imported CosmicTiger vector and matrix headers.
#pragma once

#include <cmath>
#include <type_traits>

#include <mathlib/portability.hpp>

namespace mathlib {

// Scalar-only substitute for CosmicTiger's scalar/SIMD square-root adapter.
template <class Real>
    requires(std::is_arithmetic_v<Real>)
MATHLIB_HD inline Real sqrt(Real const& value) {
    if constexpr (std::is_same_v<Real, float>) {
        return ::sqrtf(value);
    } else {
#if defined(__CUDA_ARCH__)
        // CUDA device arithmetic has no extended-precision long-double operations.
        return ::sqrt(static_cast<double>(value));
#else
        if constexpr (std::is_same_v<Real, long double>) {
            return ::sqrtl(value);
        } else {
            return ::sqrt(static_cast<double>(value));
        }
#endif
    }
}

template <class Real>
    requires(std::is_arithmetic_v<Real>)
MATHLIB_HD inline Real exp(Real const& value) {
    if constexpr (std::is_same_v<Real, float>) {
        return ::expf(value);
    } else {
#if defined(__CUDA_ARCH__)
        return ::exp(static_cast<double>(value));
#else
        if constexpr (std::is_same_v<Real, long double>) {
            return ::expl(value);
        } else {
            return ::exp(static_cast<double>(value));
        }
#endif
    }
}

template <class Real>
    requires(std::is_arithmetic_v<Real>)
MATHLIB_HD inline Real log(Real const& value) {
    if constexpr (std::is_same_v<Real, float>) {
        return ::logf(value);
    } else {
#if defined(__CUDA_ARCH__)
        return ::log(static_cast<double>(value));
#else
        if constexpr (std::is_same_v<Real, long double>) {
            return ::logl(value);
        } else {
            return ::log(static_cast<double>(value));
        }
#endif
    }
}

template <class Real>
    requires(std::is_arithmetic_v<Real>)
MATHLIB_HD inline Real sin(Real const& value) {
    if constexpr (std::is_same_v<Real, float>) {
        return ::sinf(value);
    } else {
#if defined(__CUDA_ARCH__)
        return ::sin(static_cast<double>(value));
#else
        if constexpr (std::is_same_v<Real, long double>) {
            return ::sinl(value);
        } else {
            return ::sin(static_cast<double>(value));
        }
#endif
    }
}

template <class Real>
    requires(std::is_arithmetic_v<Real>)
MATHLIB_HD inline Real cos(Real const& value) {
    if constexpr (std::is_same_v<Real, float>) {
        return ::cosf(value);
    } else {
#if defined(__CUDA_ARCH__)
        return ::cos(static_cast<double>(value));
#else
        if constexpr (std::is_same_v<Real, long double>) {
            return ::cosl(value);
        } else {
            return ::cos(static_cast<double>(value));
        }
#endif
    }
}

// The imported vector selection API applies this scalar boolean to each component.
template <class Mask, class Real>
    requires(std::is_same_v<Mask, bool> && std::is_arithmetic_v<Real>)
MATHLIB_HD constexpr Real select(Mask const& mask, Real const& yes, Real const& no) {
    return mask ? yes : no;
}

} // namespace mathlib
