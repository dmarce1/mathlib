#pragma once

#include <cmath>
#include <concepts>
#include <span>
#include <stdexcept>

#include "mathlib/combinatorics.hpp"

namespace mathlib::dg {

/// Fill a row-major modeCount-square matrix mapping unnormalized Legendre
/// modes on [-1,1] to Bernstein controls at degree modeCount - 1 on [0,1],
/// with t = (x + 1)/2. Row j gives the weights for control j.
template <std::floating_point Scalar>
constexpr void legendreToBernsteinMatrix(size_t modeCount, std::span<Scalar> matrix) {
    if (matrix.size() != mathlib::detail::checkedSizeProduct(modeCount, modeCount)) {
        throw std::invalid_argument("Legendre to Bernstein matrix extent mismatch");
    }
    if (modeCount == 0) {
        return;
    }
    auto entry = [&](size_t control, size_t mode) -> Scalar & { return matrix[control * modeCount + mode]; };

    // In its native degree k, P_k(2t-1) has controls (-1)^(k+j) binomial(k,j).
    // Signed Pascal addition forms all columns without an integer factorial or binomial limit.
    entry(0, 0) = Scalar(1);
    for (size_t k = 1; k < modeCount; ++k) {
        entry(0, k) = -entry(0, k - 1);
        for (size_t j = 1; j < k; ++j) {
            entry(j, k) = entry(j - 1, k - 1) - entry(j, k - 1);
        }
        entry(k, k) = Scalar(1);
    }
    size_t const degree = modeCount - 1;
    if (!std::isfinite(entry(degree / 2, degree))) {
        throw std::overflow_error("Bernstein control exceeds floating-point range");
    }

    // Elevate the degree of each column in place. Descending control indices
    // preserve both old entries until their last use.
    for (size_t k = 0; k + 1 < modeCount; ++k) {
        for (size_t n = k + 1; n < modeCount; ++n) {
            entry(n, k) = entry(n - 1, k);
            for (size_t j = n - 1; j > 0; --j) {
                entry(j, k) = std::lerp(entry(j, k), entry(j - 1, k), Scalar(j) / Scalar(n));
            }
        }
    }
}

} // namespace mathlib::dg
