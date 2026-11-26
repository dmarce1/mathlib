#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <stddef.h>

#include "mathlib/dg/compiler.hpp"
#include "mathlib/dg/detail/simdAlgorithms.hpp"

namespace mathlib::dg {

// Output is [(derivative * modeCount + mode) * batchSize + lane].
// Differentiating the three-term recurrence also works at x = +/-1.
// Input and output buffers must not overlap; batchSize == 0 accesses neither.
template <std::floating_point Scalar, size_t modeCount, size_t derivativeCount, size_t batchSize = 1>
constexpr void legendreDerivatives(Scalar const *MATHLIB_DG_RESTRICT x, Scalar *MATHLIB_DG_RESTRICT values) {
    if constexpr (batchSize == 0) {
        return;
    }
    std::fill_n(values, (derivativeCount + 1) * modeCount * batchSize, Scalar(0));
    if constexpr (modeCount > 0) {
        std::fill_n(values, batchSize, Scalar(1));
    }
    if constexpr (modeCount > 1) {
        std::copy_n(x, batchSize, values + batchSize);
        if constexpr (derivativeCount > 0) {
            std::fill_n(values + (modeCount + 1) * batchSize, batchSize, Scalar(1));
        }
        for (size_t degree = 1; degree < modeCount - 1; ++degree) {
            auto const a = (Scalar(2) * Scalar(degree) + Scalar(1)) / Scalar(degree + 1);
            auto const b = Scalar(degree) / Scalar(degree + 1);
            detail::transformSimd<Scalar>(
                batchSize, values + (degree + 1) * batchSize,
                [=](auto point, auto current, auto previous) { return a * point * current - b * previous; }, x, values + degree * batchSize,
                values + (degree - 1) * batchSize);
            for (size_t derivative = 1; derivative <= derivativeCount && derivative <= degree + 1; ++derivative) {
                auto const row = derivative * modeCount + degree;
                auto const derivativeFactor = Scalar(derivative);
                detail::transformSimd<Scalar>(
                    batchSize, values + (row + 1) * batchSize,
                    [=](auto point, auto current, auto lower, auto previous) {
                        return a * (point * current + derivativeFactor * lower) - b * previous;
                    },
                    x, values + row * batchSize, values + (row - modeCount) * batchSize, values + (row - 1) * batchSize);
            }
        }
    }
}

template <std::floating_point Scalar, size_t modeCount, size_t batchSize = 1>
constexpr void legendreValues(Scalar const *MATHLIB_DG_RESTRICT x, Scalar *MATHLIB_DG_RESTRICT values) {
    legendreDerivatives<Scalar, modeCount, 0, batchSize>(x, values);
}

// Rows are derivative orders; columns are P_0 through P_(modeCount - 1).
template <std::floating_point Scalar, size_t modeCount, size_t derivativeCount> constexpr auto legendreDerivatives(Scalar x) {
    std::array<Scalar, (derivativeCount + 1) * modeCount> flatValues{};
    legendreDerivatives<Scalar, modeCount, derivativeCount, 1>(&x, flatValues.data());
    std::array<std::array<Scalar, modeCount>, derivativeCount + 1> values{};
    for (size_t derivative = 0; derivative <= derivativeCount; ++derivative) {
        for (size_t mode = 0; mode < modeCount; ++mode) {
            values[derivative][mode] = flatValues[derivative * modeCount + mode];
        }
    }
    return values;
}

template <std::floating_point Scalar, size_t modeCount> constexpr auto legendreValues(Scalar x) {
    std::array<Scalar, modeCount> values{};
    legendreValues<Scalar, modeCount, 1>(&x, values.data());
    return values;
}

} // namespace mathlib::dg
