#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <ostream>
#include <stddef.h>
#include <stdexcept>
#include <utility>

#include <mathlib/format.hpp>
#include "mathlib/combinatorics.hpp"

namespace mathlib::dg {

template <std::floating_point Scalar, size_t nodeCount>
struct QuadratureRule {
    static_assert(nodeCount > 0, "Gauss-Legendre quadrature needs at least one node");
    std::array<Scalar, nodeCount> points{};
    std::array<Scalar, nodeCount> weights{};
};

template <std::floating_point Scalar, size_t nodeCount>
std::ostream& operator<<(std::ostream& stream, QuadratureRule<Scalar, nodeCount> const& rule) {
    stream << "QuadratureRule{points=";
    mathlib::detail::writeSequence(stream, rule.points);
    stream << ", weights=";
    mathlib::detail::writeSequence(stream, rule.weights);
    return stream << '}';
}

namespace detail {

    // Keep only two consecutive polynomials and their derivatives during root
    // finding.
    inline auto quadraturePolynomial(size_t degree, long double x) {
        long double previous = 1;
        long double previousDerivative = 0;
        long double current = x;
        long double currentDerivative = 1;
        if (degree == 0) {
            return std::pair{previous, previousDerivative};
        }
        for (size_t mode = 1; mode < degree; ++mode) {
            auto const a =
                (2.0L * static_cast<long double>(mode) + 1.0L) / static_cast<long double>(mode + 1);
            auto const b = static_cast<long double>(mode) / static_cast<long double>(mode + 1);
            auto const next = a * x * current - b * previous;
            auto const nextDerivative =
                a * (current + x * currentDerivative) - b * previousDerivative;
            previous = current;
            previousDerivative = currentDerivative;
            current = next;
            currentDerivative = nextDerivative;
        }
        return std::pair{current, currentDerivative};
    }

    template <std::floating_point Scalar, size_t nodeCount>
    auto makeGaussLegendre() {
        QuadratureRule<Scalar, nodeCount> rule;
        constexpr auto nodeTotal = static_cast<long double>(nodeCount);
        constexpr auto epsilon = std::numeric_limits<long double>::epsilon();
        constexpr size_t maxIterations = 100;
        for (size_t node = 0; node < nodeCount / 2 + nodeCount % 2; ++node) {
            bool const isCenter = node == nodeCount / 2;
            long double root = 0;
            if (!isCenter) {
                root = std::cos(std::numbers::pi_v<long double> *
                    (static_cast<long double>(node) + 0.75L) / (nodeTotal + 0.5L));
                bool converged = false;
                for (size_t iteration = 0; iteration < maxIterations; ++iteration) {
                    auto const [polynomial, derivative] = quadraturePolynomial(nodeCount, root);
                    auto const correction = polynomial / derivative;
                    auto const next = root - correction;
                    if (!std::isfinite(next) || next <= 0 || next >= 1) {
                        throw std::runtime_error("Gauss-Legendre root iteration "
                                                 "left its valid interval");
                    }
                    auto const tolerance = 8 * epsilon * std::abs(root);
                    if (next == root || std::abs(correction) <= tolerance) {
                        root = next;
                        converged = true;
                        break;
                    }
                    root = next;
                }
                if (!converged) {
                    throw std::runtime_error("Gauss-Legendre root iteration did not converge");
                }
            }
            auto const [polynomial, derivative] = quadraturePolynomial(nodeCount, root);
            auto const weight = Scalar(2 / ((1 - root) * (1 + root) * derivative * derivative));
            auto const point = Scalar(root);
            if (!std::isfinite(weight) || weight <= Scalar(0) || point >= Scalar(1)) {
                throw std::runtime_error(
                    "Gauss-Legendre rule exceeds the precision of its value type");
            }
            // Mirroring gives exactly symmetric nodes and weights, including an
            // exact central zero.
            rule.points[node] = -point;
            rule.points[nodeCount - node - 1] = point;
            rule.weights[node] = weight;
            rule.weights[nodeCount - node - 1] = weight;
        }
        for (size_t node = 1; node < nodeCount; ++node) {
            if (!(rule.points[node - 1] < rule.points[node])) {
                throw std::runtime_error("Gauss-Legendre nodes are not distinct in "
                                         "the requested value type");
            }
        }
        return rule;
    }

    template <size_t nodeCount, size_t dimCount>
    consteval auto tensorQuadratureSize() {
        return mathlib::integerPower(nodeCount, dimCount);
    }

}    // namespace detail

// Initialized once per type/order. This is portable C++23: no constexpr cmath
// is required.
template <std::floating_point Scalar, size_t nodeCount>
auto gaussLegendre() -> QuadratureRule<Scalar, nodeCount> const& {
    static auto const rule = detail::makeGaussLegendre<Scalar, nodeCount>();
    return rule;
}

// Tensor product over [-1, 1]^dimCount, with the last coordinate varying
// fastest. The zero-dimensional rule has one empty point with weight one.
template <std::floating_point Scalar, size_t nodeCount, size_t dimCount>
struct Quadrature {
    static_assert(nodeCount > 0, "Gauss-Legendre quadrature needs at least one node");

    static constexpr auto size() -> size_t {
        return detail::tensorQuadratureSize<nodeCount, dimCount>();
    }

    auto point(size_t index) const -> std::array<Scalar, dimCount> {
        if (index >= size()) {
            throw std::out_of_range("Quadrature point index is out of range");
        }
        std::array<Scalar, dimCount> position{};
        if constexpr (dimCount > 0) {
            auto const& rule = gaussLegendre<Scalar, nodeCount>();
            for (size_t dimension = dimCount; dimension > 0; --dimension) {
                position[dimension - 1] = rule.points[index % nodeCount];
                index /= nodeCount;
            }
        }
        return position;
    }

    auto weight(size_t index) const -> Scalar {
        if (index >= size()) {
            throw std::out_of_range("Quadrature weight index is out of range");
        }
        Scalar result = 1;
        if constexpr (dimCount > 0) {
            auto const& rule = gaussLegendre<Scalar, nodeCount>();
            for (size_t dimension = 0; dimension < dimCount; ++dimension) {
                result *= rule.weights[index % nodeCount];
                index /= nodeCount;
            }
        }
        return result;
    }
};

template <std::floating_point Scalar, size_t nodeCount, size_t dimCount>
std::ostream& operator<<(
    std::ostream& stream, Quadrature<Scalar, nodeCount, dimCount> const& rule) {
    stream << "Quadrature{dimensions=" << dimCount << ", nodesPerAxis=" << nodeCount
           << ", points=[";
    for (size_t point = 0; point < rule.size(); ++point) {
        if (point != 0) {
            stream << ", ";
        }
        mathlib::detail::writeValue(stream, rule.point(point));
    }
    stream << "], weights=[";
    for (size_t point = 0; point < rule.size(); ++point) {
        if (point != 0) {
            stream << ", ";
        }
        mathlib::detail::writeValue(stream, rule.weight(point));
    }
    return stream << "]}";
}

}    // namespace mathlib::dg
