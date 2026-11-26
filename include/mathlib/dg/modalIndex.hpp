#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <ostream>
#include <stddef.h>
#include <stdexcept>

#include "mathlib/combinatorics.hpp"

namespace mathlib::dg {

/// Polynomial space used by the modal basis and DG operators.
enum class BasisKind { totalDegree, tensorProduct };

inline std::ostream &operator<<(std::ostream &stream, BasisKind kind) {
    switch (kind) {
    case BasisKind::totalDegree:
        return stream << "totalDegree";
    case BasisKind::tensorProduct:
        return stream << "tensorProduct";
    }
    return stream << "BasisKind(" << static_cast<int>(kind) << ')';
}

/// Number of Legendre modes. Total-degree modes satisfy sum(degrees) <
/// modeCount; tensor-product modes satisfy degree < modeCount on every axis.
template <int modeCount, int dimCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
inline constexpr size_t modalSize =
    basisKind == BasisKind::tensorProduct
        ? mathlib::integerPower(static_cast<size_t>(modeCount), dimCount)
        : mathlib::binomial(static_cast<size_t>(modeCount - 1) + static_cast<size_t>(dimCount), static_cast<size_t>(dimCount));

/// Number of points in a tensor product with nodeCount points per dimension.
template <int nodeCount, int dimCount>
    requires(nodeCount > 0 && dimCount >= 0)
inline constexpr size_t nodalSize = mathlib::integerPower(static_cast<size_t>(nodeCount), dimCount);

/// Lexicographic modal indices: coordinate zero is the outermost loop.
template <int modeCount, int dimCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr auto modalIndices() {
    std::array<std::array<int, dimCount>, modalSize<modeCount, dimCount, basisKind>> indices{};
    std::array<int, dimCount> current{};
    size_t next = 0;
    auto append = [&](auto &&self, int dimension, int remaining) constexpr -> void {
        if (dimension == dimCount) {
            indices[next++] = current;
            return;
        }
        for (int degree = 0; degree < remaining; ++degree) {
            current[dimension] = degree;
            self(self, dimension + 1, basisKind == BasisKind::tensorProduct ? modeCount : remaining - degree);
        }
    };
    append(append, 0, modeCount);
    return indices;
}

/// Rank an index without constructing the modal index table.
template <int modeCount, int dimCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr size_t modalIndex(std::array<int, dimCount> const &index) {
    size_t rank = 0;
    if constexpr (basisKind == BasisKind::tensorProduct) {
        for (int dimension = 0; dimension < dimCount; ++dimension) {
            if (index[dimension] < 0 || index[dimension] >= modeCount) {
                throw std::out_of_range("DG modal index is outside the tensor-product basis");
            }
            rank = rank * static_cast<size_t>(modeCount) + static_cast<size_t>(index[dimension]);
        }
        return rank;
    }
    int remaining = modeCount;
    for (int dimension = 0; dimension < dimCount; ++dimension) {
        if (index[dimension] < 0 || index[dimension] >= remaining) {
            throw std::out_of_range("DG modal index is outside the total-degree basis");
        }
        auto const suffixDimensions = static_cast<size_t>(dimCount - dimension - 1);
        for (int degree = 0; degree < index[dimension]; ++degree) {
            auto const total = static_cast<size_t>(remaining - degree - 1) + suffixDimensions;
            rank += mathlib::binomial(total, suffixDimensions);
        }
        remaining -= index[dimension];
    }
    return rank;
}

} // namespace mathlib::dg
