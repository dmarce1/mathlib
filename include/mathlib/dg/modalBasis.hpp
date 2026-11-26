#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <ostream>
#include <stddef.h>
#include <stdexcept>

#include "mathlib/dg/detail/simdAlgorithms.hpp"
#include "mathlib/dg/legendre.hpp"
#include "mathlib/dg/modalIndex.hpp"
#include <mathlib/format.hpp>

namespace mathlib::dg {

namespace detail {

// Arithmetic expression handles may update a shared recording graph. Only
// ordinary floating-point lane operations are promised independent here.
template <typename Scalar, size_t batchSize, typename Function> constexpr void forModalLanes(Function &&function) {
    if constexpr (std::floating_point<Scalar>) {
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < batchSize; ++lane) {
            function(lane);
        }
    } else {
        for (size_t lane = 0; lane < batchSize; ++lane) {
            function(lane);
        }
    }
}

template <typename Scalar, size_t batchSize, typename Indices>
constexpr void multiplyModalFactors(Scalar *values, Scalar const *polynomials, Indices const &indices, int dimension, size_t derivativeOffset = 0) {
    constexpr size_t stride = batchSize == 0 ? 1 : batchSize;
    size_t entry = 0;
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        if (!std::is_constant_evaluated()) {
            using Vector = SimdVector<Scalar>;
            auto const count = indices.size() * batchSize;
            for (; count - entry >= Vector::size; entry += Vector::size) {
                std::array<Scalar, Vector::size> factors;
                for (size_t lane = 0; lane < Vector::size; ++lane) {
                    auto const slot = entry + lane;
                    auto const row = derivativeOffset + size_t(indices[slot / stride][dimension]);
                    factors[lane] = polynomials[row * batchSize + slot % stride];
                }
                (Vector::load(values + entry) * Vector::load(factors.data())).store(values + entry);
            }
        }
    }
    for (; entry < indices.size() * batchSize; ++entry) {
        auto const row = derivativeOffset + size_t(indices[entry / stride][dimension]);
        values[entry] *= polynomials[row * batchSize + entry % stride];
    }
}

} // namespace detail

/// Unnormalized Legendre basis on [-1,1]^dimCount with total-degree or
/// tensor-product modes. Pointer overloads use coordinate/mode-major batches.
template <typename Scalar, int modeCount, int dimCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
struct ModalBasis {
    static constexpr size_t size() { return modalSize<modeCount, dimCount, basisKind>; }

    template <size_t batchSize = 1> constexpr void operator()(Scalar const *MATHLIB_DG_RESTRICT position, Scalar *MATHLIB_DG_RESTRICT values) const {
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
        for (size_t mode = 0; mode < size(); ++mode) {
            detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { values[mode * batchSize + lane] = Scalar(1); });
        }
        if constexpr (dimCount > 0) {
            std::array<Scalar, modeCount * batchSize> workspace{};
            auto *polynomials = workspace.data();
            for (int dimension = 0; dimension < dimCount; ++dimension) {
                legendreValues<Scalar, modeCount, batchSize>(position + dimension * batchSize, polynomials);
                detail::multiplyModalFactors<Scalar, batchSize>(values, polynomials, indices, dimension);
            }
        }
    }

    constexpr auto operator()(std::array<Scalar, dimCount> const &position) const {
        std::array<Scalar, size()> values{};
        this->template operator()<1>(position.data(), values.data());
        return values;
    }

    template <size_t batchSize = 1>
    constexpr void gradient(int direction, Scalar const *MATHLIB_DG_RESTRICT position, Scalar *MATHLIB_DG_RESTRICT values) const {
        if (direction < 0 || direction >= dimCount) {
            throw std::out_of_range("DG gradient direction is outside the reference element");
        }
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
        for (size_t mode = 0; mode < size(); ++mode) {
            detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { values[mode * batchSize + lane] = Scalar(1); });
        }
        std::array<Scalar, 2 * modeCount * batchSize> workspace{};
        auto *polynomials = workspace.data();
        for (int dimension = 0; dimension < dimCount; ++dimension) {
            if (dimension == direction) {
                legendreDerivatives<Scalar, modeCount, 1, batchSize>(position + dimension * batchSize, polynomials);
            } else {
                legendreValues<Scalar, modeCount, batchSize>(position + dimension * batchSize, polynomials);
            }
            detail::multiplyModalFactors<Scalar, batchSize>(values, polynomials, indices, dimension, dimension == direction ? modeCount : 0);
        }
    }

    constexpr auto gradient(int direction, std::array<Scalar, dimCount> const &position) const {
        std::array<Scalar, size()> values{};
        gradient<1>(direction, position.data(), values.data());
        return values;
    }

    template <size_t batchSize = 1> static constexpr void massDiagonal(Scalar *MATHLIB_DG_RESTRICT diagonal) {
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
        for (size_t mode = 0; mode < size(); ++mode) {
            Scalar mass = Scalar(1);
            for (int dimension = 0; dimension < dimCount; ++dimension) {
                mass *= Scalar(2) / (Scalar(2) * Scalar(indices[mode][dimension]) + Scalar(1));
            }
            detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { diagonal[mode * batchSize + lane] = mass; });
        }
    }

    static constexpr auto massDiagonal() {
        std::array<Scalar, size()> diagonal{};
        massDiagonal<1>(diagonal.data());
        return diagonal;
    }

    template <size_t batchSize = 1> static constexpr void inverseMassDiagonal(Scalar *MATHLIB_DG_RESTRICT diagonal) {
        if constexpr (batchSize == 0) {
            return;
        }
        constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
        for (size_t mode = 0; mode < size(); ++mode) {
            Scalar inverseMass = Scalar(1);
            for (int dimension = 0; dimension < dimCount; ++dimension) {
                inverseMass *= (Scalar(2) * Scalar(indices[mode][dimension]) + Scalar(1)) / Scalar(2);
            }
            detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { diagonal[mode * batchSize + lane] = inverseMass; });
        }
    }

    static constexpr auto inverseMassDiagonal() {
        std::array<Scalar, size()> diagonal{};
        inverseMassDiagonal<1>(diagonal.data());
        return diagonal;
    }
};

template <typename Scalar, int modeCount, int dimCount, BasisKind basisKind>
    requires(modeCount > 0 && dimCount >= 0)
std::ostream &operator<<(std::ostream &stream, ModalBasis<Scalar, modeCount, dimCount, basisKind> const &) {
    stream << "ModalBasis{kind=" << basisKind << ", dimensions=" << dimCount << ", order=" << modeCount - 1 << ", indices=";
    mathlib::detail::writeSequence(stream, modalIndices<modeCount, dimCount, basisKind>());
    return stream << '}';
}

} // namespace mathlib::dg
