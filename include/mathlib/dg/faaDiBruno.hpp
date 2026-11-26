#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <stddef.h>
#include <utility>

#include "mathlib/dg/compiler.hpp"
#include "mathlib/dg/detail/simdAlgorithms.hpp"

namespace mathlib::dg {

/// Number of Scalar elements needed by the caller-workspace overload.
template <int order, size_t batchSize = 1>
    requires(order >= 0)
constexpr size_t compositionWorkspaceSize() {
    return order == 0 ? 0 : 4 * (order + 1) * batchSize;
}

/// Batched raw derivatives of f(g(t)). Each derivative occupies batchSize
/// contiguous lanes: data[derivative * batchSize + lane]. outer[k] is evaluated
/// at g(t0); inner[0] is unused. Inputs, output, and workspace must not overlap.
/// Zero batches do not access the pointers. Workspace contains at least
/// compositionWorkspaceSize<order, batchSize>() Scalar elements.
template <std::floating_point Scalar, int order, size_t batchSize = 1>
    requires(order >= 0)
constexpr void composeDerivatives(Scalar const *MATHLIB_DG_RESTRICT outer, Scalar const *MATHLIB_DG_RESTRICT inner,
                                  Scalar *MATHLIB_DG_RESTRICT output, Scalar *MATHLIB_DG_RESTRICT workspace) {
    if constexpr (batchSize == 0) {
        return;
    }
    std::copy_n(outer, batchSize, output);
    if constexpr (order == 0) {
        return;
    }

    auto const extent = (order + 1) * batchSize;
    auto *innerTaylor = workspace;
    auto *outerTaylor = innerTaylor + extent;
    auto *previousPower = outerTaylor + extent;
    auto *nextPower = previousPower + extent;
    std::fill_n(workspace, compositionWorkspaceSize<order, batchSize>(), Scalar(0));
    std::fill_n(output + batchSize, order * batchSize, Scalar(0));
    Scalar factorial = Scalar(1);
    for (int degree = 1; degree <= order; ++degree) {
        factorial *= Scalar(degree);
        auto const base = degree * batchSize;
        detail::transformSimd<Scalar>(batchSize, innerTaylor + base, [=](auto value) { return value / factorial; }, inner + base);
        detail::transformSimd<Scalar>(batchSize, outerTaylor + base, [=](auto value) { return value / factorial; }, outer + base);
    }
    std::fill_n(previousPower, batchSize, Scalar(1));

    // Rolling columns of the normalized Bell recurrence. Coefficients and
    // derivative bounds are shared across lanes; the innermost loop is contiguous.
    for (int power = 1; power <= order; ++power) {
        std::fill_n(nextPower, extent, Scalar(0));
        for (int degree = power; degree <= order; ++degree) {
            auto const base = degree * batchSize;
            for (int innerOrder = 1; innerOrder <= degree - power + 1; ++innerOrder) {
                auto const innerBase = innerOrder * batchSize;
                auto const previousBase = (degree - innerOrder) * batchSize;
                detail::transformSimd<Scalar>(
                    batchSize, nextPower + base, [](auto sum, auto a, auto b) { return sum + a * b; }, nextPower + base, innerTaylor + innerBase,
                    previousPower + previousBase);
            }
            detail::transformSimd<Scalar>(
                batchSize, output + base, [](auto sum, auto a, auto b) { return sum + a * b; }, output + base, outerTaylor + power * batchSize,
                nextPower + base);
        }
        std::swap(previousPower, nextPower);
    }
    factorial = Scalar(1);
    for (int degree = 1; degree <= order; ++degree) {
        factorial *= Scalar(degree);
        detail::transformSimd<Scalar>(
            batchSize, output + degree * batchSize, [=](auto value) { return value * factorial; }, output + degree * batchSize);
    }
}

/// Convenience pointer overload using fixed-size stack scratch. Supply
/// workspace explicitly when repeated calls should reuse its storage.
template <std::floating_point Scalar, int order, size_t batchSize = 1>
    requires(order >= 0)
constexpr void composeDerivatives(Scalar const *MATHLIB_DG_RESTRICT outer, Scalar const *MATHLIB_DG_RESTRICT inner,
                                  Scalar *MATHLIB_DG_RESTRICT output) {
    std::array<Scalar, compositionWorkspaceSize<order, batchSize>()> workspace{};
    composeDerivatives<Scalar, order, batchSize>(outer, inner, output, workspace.data());
}

/// One-lane wrapper over the pointer kernel; returns ordinary derivatives.
template <std::floating_point Scalar, int order>
    requires(order >= 0)
constexpr auto composeDerivatives(std::array<Scalar, order + 1> const &outer, std::array<Scalar, order + 1> const &inner) {
    std::array<Scalar, order + 1> result{};
    composeDerivatives<Scalar, order, 1>(outer.data(), inner.data(), result.data());
    return result;
}

} // namespace mathlib::dg
