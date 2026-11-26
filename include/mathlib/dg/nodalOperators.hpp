#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <stddef.h>
#include <stdexcept>
#include <type_traits>

#include "mathlib/dg/detail/simdAlgorithms.hpp"
#include "mathlib/dg/nodalBasis.hpp"

namespace mathlib::dg {

namespace detail {

template <int dimCount> void checkNodalDirection(int direction) {
    if (direction < 0 || direction >= dimCount) {
        throw std::out_of_range("DG operator direction is outside the reference cell");
    }
}

inline void checkNodalSide(int side) {
    if (side != -1 && side != 1) {
        throw std::invalid_argument("DG face side must be -1 or +1");
    }
}

template <std::floating_point Scalar, int nodeCount> auto const &nodalOperatorTables() {
    struct Tables {
        std::array<std::array<Scalar, nodeCount>, nodeCount> derivative;
        std::array<std::array<Scalar, nodeCount>, nodeCount> weak;
        std::array<std::array<Scalar, nodeCount>, 2> trace;
        std::array<std::array<Scalar, nodeCount>, 2> lift;
    };
    static auto const tables = [] {
        Tables result{};
        NodalBasis<Scalar, nodeCount, 1> basis;
        auto const &rule = gaussLegendre<Scalar, nodeCount>();
        for (int row = 0; row < nodeCount; ++row) {
            result.derivative[row] = basis.gradient(0, std::array{rule.points[row]});
        }
        for (int row = 0; row < nodeCount; ++row) {
            for (int column = 0; column < nodeCount; ++column) {
                result.weak[row][column] = result.derivative[column][row] * rule.weights[column] / rule.weights[row];
            }
        }
        for (int face = 0; face < 2; ++face) {
            result.trace[face] = basis(std::array{Scalar(2 * face - 1)});
            for (int node = 0; node < nodeCount; ++node) {
                result.lift[face][node] = result.trace[face][node] / rule.weights[node];
            }
        }
        return result;
    }();
    return tables;
}

enum class NodalOperation { strong, weak, trace, lift };

template <NodalOperation operation, std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize, typename Value>
void applyNodalOperator(Value const *input, Value *output, int direction, int side = 1) {
    if constexpr (batchSize == 0) {
        return;
    } else {
        auto const &tables = nodalOperatorTables<Scalar, nodeCount>();
        size_t suffix = 1;
        for (int axis = direction + 1; axis < dimCount; ++axis) {
            suffix *= nodeCount;
        }
        auto const row = suffix * batchSize;
        auto const blocks = nodalSize<nodeCount, dimCount> / (nodeCount * suffix);
        auto const face = side == -1 ? 0 : 1;
        constexpr int targets = operation == NodalOperation::trace ? 1 : nodeCount;
        constexpr int sources = operation == NodalOperation::lift ? 1 : nodeCount;
        for (size_t block = 0; block < blocks; ++block) {
            for (int target = 0; target < targets; ++target) {
                auto *result = output + (block * targets + target) * row;
                std::fill_n(result, row, Value(0));
                for (int source = 0; source < sources; ++source) {
                    Scalar factor;
                    if constexpr (operation == NodalOperation::strong) {
                        factor = tables.derivative[target][source];
                    } else if constexpr (operation == NodalOperation::weak) {
                        factor = tables.weak[target][source];
                    } else if constexpr (operation == NodalOperation::trace) {
                        factor = tables.trace[face][source];
                    } else {
                        factor = tables.lift[face][target];
                    }
                    auto const *values = input + (block * sources + source) * row;
                    transformSimd<Value>(row, result, [=](auto sum, auto value) { return sum + factor * value; }, result, values);
                }
            }
        }
    }
}

template <bool inverse, std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize, typename Value>
void applyNodalMassDiagonal(Value const *input, Value *output) {
    if constexpr (batchSize != 0) {
        Quadrature<Scalar, nodeCount, dimCount> quadrature;
        for (size_t node = 0; node < quadrature.size(); ++node) {
            auto const weight = quadrature.weight(node);
            auto const factor = inverse ? Scalar(1) / weight : weight;
            transformSimd<Value>(batchSize, output + node * batchSize, [=](auto value) { return factor * value; }, input + node * batchSize);
        }
    }
}

} // namespace detail

/// Gauss-Legendre nodal mass on [-1,1]^dimCount for the tensor Q_(nodeCount-1) space.
/// Pointer operators use [node][lane] with disjoint input/output buffers.
/// Zero batches allow null buffers. Value can be an explicitly supplied arithmetic expression type.
template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount >= 0)
void applyNodalMass(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result) {
    detail::applyNodalMassDiagonal<false, Scalar, dimCount, nodeCount, batchSize>(values, result);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount >= 0)
auto applyNodalMass(std::array<Value, nodalSize<nodeCount, dimCount>> const &values) {
    std::array<Value, nodalSize<nodeCount, dimCount>> result{};
    applyNodalMass<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data());
    return result;
}

template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount >= 0)
void applyNodalInverseMass(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result) {
    detail::applyNodalMassDiagonal<true, Scalar, dimCount, nodeCount, batchSize>(values, result);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount >= 0)
auto applyNodalInverseMass(std::array<Value, nodalSize<nodeCount, dimCount>> const &values) {
    std::array<Value, nodalSize<nodeCount, dimCount>> result{};
    applyNodalInverseMass<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data());
    return result;
}

/// Strong derivative D_ij = l_j'(x_i), without a physical-cell scaling factor.
template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
void nodalDerivative(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result, int direction) {
    detail::checkNodalDirection<dimCount>(direction);
    detail::applyNodalOperator<detail::NodalOperation::strong, Scalar, dimCount, nodeCount, batchSize>(values, result, direction);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
auto nodalDerivative(std::array<Value, nodalSize<nodeCount, dimCount>> const &values, int direction) {
    std::array<Value, nodalSize<nodeCount, dimCount>> result{};
    nodalDerivative<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data(), direction);
    return result;
}

/// Mass-inverted weak derivative M^-1 D^T M, with no normal sign.
template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
void nodalWeakDerivative(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result, int direction) {
    detail::checkNodalDirection<dimCount>(direction);
    detail::applyNodalOperator<detail::NodalOperation::weak, Scalar, dimCount, nodeCount, batchSize>(values, result, direction);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
auto nodalWeakDerivative(std::array<Value, nodalSize<nodeCount, dimCount>> const &values, int direction) {
    std::array<Value, nodalSize<nodeCount, dimCount>> result{};
    nodalWeakDerivative<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data(), direction);
    return result;
}

/// Evaluate at side = -1 or +1; face nodes retain the other axes in their original order.
template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
void nodalTrace(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result, int direction, int side) {
    detail::checkNodalDirection<dimCount>(direction);
    detail::checkNodalSide(side);
    detail::applyNodalOperator<detail::NodalOperation::trace, Scalar, dimCount, nodeCount, batchSize>(values, result, direction, side);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
auto nodalTrace(std::array<Value, nodalSize<nodeCount, dimCount>> const &values, int direction, int side) {
    std::array<Value, nodalSize<nodeCount, dimCount - 1>> result{};
    nodalTrace<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data(), direction, side);
    return result;
}

/// Unsigned lift M^-1 T_side^T M_face of nodal face values.
template <std::floating_point Scalar, int dimCount, int nodeCount, size_t batchSize = 1, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
void nodalLiftFace(std::type_identity_t<Value> const *values, std::type_identity_t<Value> *result, int direction, int side) {
    detail::checkNodalDirection<dimCount>(direction);
    detail::checkNodalSide(side);
    detail::applyNodalOperator<detail::NodalOperation::lift, Scalar, dimCount, nodeCount, batchSize>(values, result, direction, side);
}

template <std::floating_point Scalar, int dimCount, int nodeCount, typename Value = Scalar>
    requires(nodeCount > 0 && dimCount > 0)
auto nodalLiftFace(std::array<Value, nodalSize<nodeCount, dimCount - 1>> const &values, int direction, int side) {
    std::array<Value, nodalSize<nodeCount, dimCount>> result{};
    nodalLiftFace<Scalar, dimCount, nodeCount, 1, Value>(values.data(), result.data(), direction, side);
    return result;
}

} // namespace mathlib::dg
