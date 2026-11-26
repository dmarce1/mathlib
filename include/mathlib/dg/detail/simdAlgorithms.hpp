#pragma once

#include <cmath>
#include <concepts>
#include <stddef.h>
#include <type_traits>

#include "mathlib/dg/compensatedSum.hpp"
#include "mathlib/dg/simdVector.hpp"

namespace mathlib::dg::detail {

/// Apply independent same-type arithmetic to contiguous arrays. Exact input/
/// output aliasing is supported; partially overlapping arrays are not. Preserve
/// constexpr and expression-valued callers through the scalar path.
template <typename Value, typename Backend = simd::Native, typename Function, typename... Inputs>
constexpr void transformSimd(size_t count, Value *output, Function const &function, Inputs... input) {
    size_t index = 0;
    if constexpr (std::same_as<Value, float> || std::same_as<Value, double>) {
        if (!std::is_constant_evaluated()) {
            using Vector = SimdVector<Value, Backend>;
            for (; count - index >= Vector::size; index += Vector::size) {
                function(Vector::load(input + index)...).store(output + index);
            }
        }
    }
    for (; index < count; ++index) {
        output[index] = function(input[index]...);
    }
}

/// Dot product with compensated accumulation within packs and across lanes.
/// Products use the supplied Scalar precision. Callers needing greater product
/// range must normalize inputs before calling, just as for a scalar dot product.
template <std::floating_point Scalar, typename Backend = simd::Native> Scalar compensatedDot(Scalar const *left, Scalar const *right, size_t count) {
    CompensatedSum<Scalar> sum;
    size_t index = 0;
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        using Vector = SimdVector<Scalar, Backend>;
        CompensatedSum<Vector> packed;
        for (; count - index >= Vector::size; index += Vector::size) {
            packed.add(Vector::load(left + index) * Vector::load(right + index));
        }
        for (auto const value : packed.mainSum().toArray()) {
            sum.add(value);
        }
        for (auto const value : packed.correction().toArray()) {
            sum.add(value);
        }
    }
    for (; index < count; ++index) {
        sum.add(left[index] * right[index]);
    }
    auto const result = sum.value();
    if (!std::isfinite(result)) {
        // Grouping terms by SIMD lane can overflow an intermediate lane sum
        // even when cancellation kept the original serial order finite.
        // Retry that order only for exceptional results.
        sum.reset();
        for (size_t entry = 0; entry < count; ++entry) {
            sum.add(left[entry] * right[entry]);
        }
    }
    return sum.value();
}

} // namespace mathlib::dg::detail
