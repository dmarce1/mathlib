#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

namespace mathlib::dg {

using std::size_t;

// Evaluate B_0^p through B_p^p in caller-owned storage at xi in [-1,1], p = values.size()-1.
// The degree recurrence uses the output as scratch. An empty span is permitted.
template <std::floating_point Scalar>
constexpr void bernsteinValues(Scalar xi, std::type_identity_t<std::span<Scalar>> values) {
    if (values.empty()) {
        return;
    }
    Scalar const t = (Scalar(1) + xi) / Scalar(2);
    Scalar const s = (Scalar(1) - xi) / Scalar(2);
    values[0] = Scalar(1);
    for (size_t degree = 1; degree < values.size(); ++degree) {
        values[degree] = t * values[degree - 1];
        for (size_t i = degree - 1; i > 0; --i) {
            values[i] = t * values[i - 1] + s * values[i];
        }
        values[0] *= s;
    }
}

// Fixed-order convenience overload, matching legendreValues<Scalar, modeCount>(xi).
template <std::floating_point Scalar, size_t modeCount>
constexpr auto bernsteinValues(Scalar xi) {
    std::array<Scalar, modeCount> values{};
    bernsteinValues(xi, values);
    return values;
}

} // namespace mathlib::dg
