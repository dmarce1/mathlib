#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <stddef.h>
#include <stdexcept>

#include "mathlib/dg/compiler.hpp"
#include "mathlib/dg/modalIndex.hpp"
#include "mathlib/dg/quadrature.hpp"

namespace mathlib::dg {

namespace detail {

// Differentiate the cardinal product directly, without dividing by x - x_j.
// Extended intermediates preserve accuracy at the Scalar-rounded Gauss nodes.
template <std::floating_point Scalar, int nodeCount, size_t batchSize, bool derivative>
void nodalBasisFactors(Scalar const *MATHLIB_DG_RESTRICT position, Scalar *MATHLIB_DG_RESTRICT values) {
    auto const &rule = gaussLegendre<Scalar, nodeCount>();
    for (size_t lane = 0; lane < batchSize; ++lane) {
        long double const x = position[lane];
        for (int node = 0; node < nodeCount; ++node) {
            long double value = 1;
            long double gradient = 0;
            for (int other = 0; other < nodeCount; ++other) {
                if (other != node) {
                    long double const separation = static_cast<long double>(rule.points[node]) - rule.points[other];
                    long double const factor = (x - rule.points[other]) / separation;
                    if constexpr (derivative) {
                        gradient = gradient * factor + value / separation;
                    }
                    value *= factor;
                }
            }
            values[size_t(node) * batchSize + lane] = Scalar(derivative ? gradient : value);
        }
    }
}

} // namespace detail

/// Tensor-product Lagrange basis on the nodeCount-point Gauss-Legendre rule
/// in each coordinate. Pointer overloads use coordinate/node-major batches;
/// input and output buffers must not overlap. The last coordinate varies fastest.
template <std::floating_point Scalar, int nodeCount, int dimCount>
    requires(nodeCount > 0 && dimCount >= 0)
struct NodalBasis {
    static constexpr size_t size() { return nodalSize<nodeCount, dimCount>; }

    template <size_t batchSize = 1> void operator()(Scalar const *MATHLIB_DG_RESTRICT position, Scalar *MATHLIB_DG_RESTRICT values) const {
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<nodeCount, dimCount>();
        for (size_t node = 0; node < size(); ++node) {
            for (size_t lane = 0; lane < batchSize; ++lane) {
                values[node * batchSize + lane] = Scalar(1);
            }
        }
        if constexpr (dimCount > 0) {
            std::array<Scalar, nodeCount * batchSize> factors{};
            for (int dimension = 0; dimension < dimCount; ++dimension) {
                detail::nodalBasisFactors<Scalar, nodeCount, batchSize, false>(position + dimension * batchSize, factors.data());
                for (size_t node = 0; node < size(); ++node) {
                    for (size_t lane = 0; lane < batchSize; ++lane) {
                        values[node * batchSize + lane] *= factors[size_t(indices[node][dimension]) * batchSize + lane];
                    }
                }
            }
        }
    }

    auto operator()(std::array<Scalar, dimCount> const &position) const {
        std::array<Scalar, size()> values{};
        this->template operator()<1>(position.data(), values.data());
        return values;
    }

    template <size_t batchSize = 1>
    void gradient(int direction, Scalar const *MATHLIB_DG_RESTRICT position, Scalar *MATHLIB_DG_RESTRICT values) const {
        if (direction < 0 || direction >= dimCount) {
            throw std::out_of_range("DG gradient direction is outside the reference element");
        }
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<nodeCount, dimCount>();
        for (size_t node = 0; node < size(); ++node) {
            for (size_t lane = 0; lane < batchSize; ++lane) {
                values[node * batchSize + lane] = Scalar(1);
            }
        }
        std::array<Scalar, nodeCount * batchSize> factors{};
        for (int dimension = 0; dimension < dimCount; ++dimension) {
            if (dimension == direction) {
                detail::nodalBasisFactors<Scalar, nodeCount, batchSize, true>(position + dimension * batchSize, factors.data());
            } else {
                detail::nodalBasisFactors<Scalar, nodeCount, batchSize, false>(position + dimension * batchSize, factors.data());
            }
            for (size_t node = 0; node < size(); ++node) {
                for (size_t lane = 0; lane < batchSize; ++lane) {
                    values[node * batchSize + lane] *= factors[size_t(indices[node][dimension]) * batchSize + lane];
                }
            }
        }
    }

    auto gradient(int direction, std::array<Scalar, dimCount> const &position) const {
        std::array<Scalar, size()> values{};
        gradient<1>(direction, position.data(), values.data());
        return values;
    }

    template <size_t batchSize = 1> static void massDiagonal(Scalar *MATHLIB_DG_RESTRICT diagonal) {
        if constexpr (batchSize == 0) {
            return;
        }
        Quadrature<Scalar, nodeCount, dimCount> const quadrature;
        for (size_t node = 0; node < size(); ++node) {
            auto const mass = quadrature.weight(node);
            for (size_t lane = 0; lane < batchSize; ++lane) {
                diagonal[node * batchSize + lane] = mass;
            }
        }
    }

    static auto massDiagonal() {
        std::array<Scalar, size()> diagonal{};
        massDiagonal<1>(diagonal.data());
        return diagonal;
    }

    template <size_t batchSize = 1> static void inverseMassDiagonal(Scalar *MATHLIB_DG_RESTRICT diagonal) {
        if constexpr (batchSize == 0) {
            return;
        }
        Quadrature<Scalar, nodeCount, dimCount> const quadrature;
        for (size_t node = 0; node < size(); ++node) {
            auto const inverseMass = Scalar(1) / quadrature.weight(node);
            for (size_t lane = 0; lane < batchSize; ++lane) {
                diagonal[node * batchSize + lane] = inverseMass;
            }
        }
    }

    static auto inverseMassDiagonal() {
        std::array<Scalar, size()> diagonal{};
        inverseMassDiagonal<1>(diagonal.data());
        return diagonal;
    }
};

} // namespace mathlib::dg
