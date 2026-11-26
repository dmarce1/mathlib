#pragma once

#include <array>
#include <cstddef>
#include <stddef.h>
#include <stdexcept>

#include "mathlib/dg/detail/simdAlgorithms.hpp"
#include "mathlib/dg/modalBasis.hpp"
#include "mathlib/dg/modalIndex.hpp"

namespace mathlib::dg {

namespace detail {

template <int dimCount> constexpr void checkOperatorDirection(int direction) {
    static_assert(dimCount > 0, "A directional operator requires a positive dimension count");
    if (direction < 0 || direction >= dimCount) {
        throw std::out_of_range("DG operator direction is outside the reference cell");
    }
}

constexpr void checkOperatorSide(int side) {
    if (side != -1 && side != 1) {
        throw std::invalid_argument("DG face side must be -1 or +1");
    }
}

struct DerivativeEntry {
    size_t source;
    size_t target;
    int strongFactor;
    int weakFactor;
};

template <int modeCount, int dimCount, BasisKind basisKind> constexpr size_t derivativeEntryCount() {
    size_t count = 0;
    for (auto const &index : modalIndices<modeCount, dimCount, basisKind>()) {
        count += (index[0] + 1) / 2;
    }
    return count;
}

template <int modeCount, int dimCount, BasisKind basisKind> constexpr auto makeDerivativeMappings() {
    constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
    constexpr auto entryCount = derivativeEntryCount<modeCount, dimCount, basisKind>();
    std::array<std::array<DerivativeEntry, entryCount>, dimCount> mappings{};
    for (int direction = 0; direction < dimCount; ++direction) {
        size_t next = 0;
        for (size_t source = 0; source < indices.size(); ++source) {
            auto target = indices[source];
            int const sourceDegree = target[direction];
            for (int degree = sourceDegree - 1; degree >= 0; degree -= 2) {
                target[direction] = degree;
                mappings[direction][next++] = {source, modalIndex<modeCount, dimCount, basisKind>(target), 2 * degree + 1, 2 * sourceDegree + 1};
            }
        }
    }
    return mappings;
}

template <int modeCount, int dimCount, BasisKind basisKind>
inline constexpr auto derivativeMappings = makeDerivativeMappings<modeCount, dimCount, basisKind>();

struct FaceEntry {
    size_t faceIndex;
    int negativeEndpoint;
    int inverseNormalMassNumerator;
};

template <int modeCount, int dimCount, BasisKind basisKind> constexpr auto makeFaceMappings() {
    constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
    std::array<std::array<FaceEntry, modalSize<modeCount, dimCount, basisKind>>, dimCount> mappings{};
    for (int direction = 0; direction < dimCount; ++direction) {
        for (size_t mode = 0; mode < indices.size(); ++mode) {
            std::array<int, dimCount - 1> faceIndex{};
            int faceDirection = 0;
            for (int d = 0; d < dimCount; ++d) {
                if (d != direction) {
                    faceIndex[faceDirection++] = indices[mode][d];
                }
            }
            int const normalDegree = indices[mode][direction];
            mappings[direction][mode] = {modalIndex<modeCount, dimCount - 1, basisKind>(faceIndex), normalDegree % 2 == 0 ? 1 : -1,
                                         2 * normalDegree + 1};
        }
    }
    return mappings;
}

template <int modeCount, int dimCount, BasisKind basisKind> inline constexpr auto faceMappings = makeFaceMappings<modeCount, dimCount, basisKind>();

enum class PackedModalOperation { strong, weak, trace, lift };

// Each lane owns an output coefficient. Gathering input modes permits the
// single-cell API to use packed arithmetic even for the last coordinate;
// reductions retain the scalar source-degree order and never scatter-add.
template <PackedModalOperation operation, typename Scalar, int dimCount, int modeCount, size_t batchSize, BasisKind basisKind>
void packedModalOperator(Scalar const *input, Scalar *output, int direction, int side = 1) {
    constexpr size_t stride = batchSize == 0 ? 1 : batchSize;
    using Vector = SimdVector<Scalar>;
    constexpr bool trace = operation == PackedModalOperation::trace;
    constexpr auto indices = modalIndices<modeCount, dimCount, basisKind>();
    constexpr auto faces = modalIndices<modeCount, dimCount - 1, basisKind>();
    constexpr size_t count = (trace ? faces.size() : indices.size()) * batchSize;
    if constexpr (basisKind == BasisKind::tensorProduct) {
        size_t suffix = 1;
        for (int axis = direction + 1; axis < dimCount; ++axis) {
            suffix *= modeCount;
        }
        auto const row = suffix * batchSize;
        if (row >= Vector::size) {
            std::fill_n(output, count, Scalar(0));
            auto const blocks = indices.size() / (modeCount * suffix);
            for (size_t block = 0; block < blocks; ++block) {
                for (int degree = 0; degree < modeCount; ++degree) {
                    auto const base = (block * modeCount + size_t(degree)) * row;
                    if constexpr (operation == PackedModalOperation::strong || operation == PackedModalOperation::weak) {
                        for (int lower = degree - 1; lower >= 0; lower -= 2) {
                            auto const lowerBase = (block * modeCount + size_t(lower)) * row;
                            auto const source = operation == PackedModalOperation::strong ? base : lowerBase;
                            auto const target = operation == PackedModalOperation::strong ? lowerBase : base;
                            auto const factor = Scalar(2 * (operation == PackedModalOperation::strong ? lower : degree) + 1);
                            transformSimd<Scalar>(
                                row, output + target, [=](auto sum, auto value) { return sum + factor * value; }, output + target, input + source);
                        }
                    } else if constexpr (trace) {
                        auto const factor = side < 0 && (degree & 1) ? Scalar(-1) : Scalar(1);
                        transformSimd<Scalar>(
                            row, output + block * row, [=](auto sum, auto value) { return sum + factor * value; }, output + block * row,
                            input + base);
                    } else {
                        auto const factor = Scalar(side < 0 && (degree & 1) ? -1 : 1) * Scalar(2 * degree + 1) / Scalar(2);
                        transformSimd<Scalar>(row, output + base, [=](auto value) { return factor * value; }, input + block * row);
                    }
                }
            }
            return;
        }
    }
    for (size_t begin = 0; begin < count; begin += Vector::size) {
        auto const active = std::min(Vector::size, count - begin);
        Vector sum{};
        constexpr bool derivative = operation == PackedModalOperation::strong || operation == PackedModalOperation::weak;
        for (int step = derivative ? 1 : 0; step < modeCount; step += derivative ? 2 : 1) {
            std::array<Scalar, Vector::size> values{}, factors{};
            for (size_t lane = 0; lane < active; ++lane) {
                auto const target = (begin + lane) / stride;
                auto const batch = (begin + lane) % stride;
                if constexpr (operation == PackedModalOperation::lift) {
                    auto const &entry = faceMappings<modeCount, dimCount, basisKind>[direction][target];
                    values[lane] = input[entry.faceIndex * batchSize + batch];
                    factors[lane] = Scalar(side < 0 ? entry.negativeEndpoint : 1) * Scalar(entry.inverseNormalMassNumerator) / Scalar(2);
                } else {
                    std::array<int, dimCount> source{};
                    if constexpr (trace) {
                        int tangent = 0;
                        for (int axis = 0; axis < dimCount; ++axis) {
                            source[axis] = axis == direction ? step : faces[target][tangent++];
                        }
                        factors[lane] = side < 0 && (step & 1) ? Scalar(-1) : Scalar(1);
                    } else {
                        source = indices[target];
                        factors[lane] = Scalar(2 * source[direction] + 1);
                        source[direction] += operation == PackedModalOperation::strong ? step : -step;
                    }
                    bool valid = source[direction] >= 0 && source[direction] < modeCount;
                    if constexpr (basisKind == BasisKind::totalDegree) {
                        int degree = 0;
                        for (auto const index : source) {
                            degree += index;
                        }
                        valid = valid && degree < modeCount;
                    }
                    if (valid) {
                        values[lane] = input[modalIndex<modeCount, dimCount, basisKind>(source) * batchSize + batch];
                    }
                }
            }
            sum += Vector::load(factors.data()) * Vector::load(values.data());
            if constexpr (operation == PackedModalOperation::lift) {
                break;
            }
        }
        sum.storePartial(output + begin, active);
    }
}

} // namespace detail

// Pointer overloads use input/output[mode * batchSize + lane]. Buffers must not
// overlap.
// A zero batch accesses neither buffer.

/// Multiply modal coefficients by the diagonal mass on [-1, 1]^dimCount.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr void applyMass(Scalar const *MATHLIB_DG_RESTRICT coefficients, Scalar *MATHLIB_DG_RESTRICT result) {
    if constexpr (batchSize == 0) {
        return;
    }
    auto const masses = ModalBasis<Scalar, modeCount, dimCount, basisKind>::massDiagonal();
    if constexpr (batchSize == 1) {
        detail::transformSimd<Scalar>(masses.size(), result, [](auto mass, auto value) { return mass * value; }, masses.data(), coefficients);
        return;
    }
    for (size_t mode = 0; mode < masses.size(); ++mode) {
        detail::transformSimd<Scalar>(
            batchSize, result + mode * batchSize, [&](auto value) { return masses[mode] * value; }, coefficients + mode * batchSize);
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr auto applyMass(std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> const &coefficients) {
    std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> result{};
    applyMass<Scalar, dimCount, modeCount, 1, basisKind>(coefficients.data(), result.data());
    return result;
}

/// Multiply by the full multidimensional inverse reference mass.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr void applyInverseMass(Scalar const *MATHLIB_DG_RESTRICT coefficients, Scalar *MATHLIB_DG_RESTRICT result) {
    if constexpr (batchSize == 0) {
        return;
    }
    auto const masses = ModalBasis<Scalar, modeCount, dimCount, basisKind>::inverseMassDiagonal();
    if constexpr (batchSize == 1) {
        detail::transformSimd<Scalar>(masses.size(), result, [](auto mass, auto value) { return mass * value; }, masses.data(), coefficients);
        return;
    }
    for (size_t mode = 0; mode < masses.size(); ++mode) {
        detail::transformSimd<Scalar>(
            batchSize, result + mode * batchSize, [&](auto value) { return masses[mode] * value; }, coefficients + mode * batchSize);
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount >= 0)
constexpr auto applyInverseMass(std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> const &coefficients) {
    std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> result{};
    applyInverseMass<Scalar, dimCount, modeCount, 1, basisKind>(coefficients.data(), result.data());
    return result;
}

/// Differentiate the represented polynomial in one reference coordinate.
/// Uses P_n' = sum_{k=n-1,n-3,...} (2k+1) P_k without a dense matrix.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr void modalDerivative(Scalar const *MATHLIB_DG_RESTRICT coefficients, Scalar *MATHLIB_DG_RESTRICT result, int direction) {
    detail::checkOperatorDirection<dimCount>(direction);
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        if (!std::is_constant_evaluated()) {
            detail::packedModalOperator<detail::PackedModalOperation::strong, Scalar, dimCount, modeCount, batchSize, basisKind>(coefficients, result,
                                                                                                                                 direction);
            return;
        }
    }
    for (size_t mode = 0; mode < modalSize<modeCount, dimCount, basisKind>; ++mode) {
        detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { result[mode * batchSize + lane] = Scalar(0); });
    }
    for (auto const &entry : detail::derivativeMappings<modeCount, dimCount, basisKind>[direction]) {
        auto const factor = Scalar(entry.strongFactor);
        detail::forModalLanes<Scalar, batchSize>(
            [&](size_t lane) { result[entry.target * batchSize + lane] += factor * coefficients[entry.source * batchSize + lane]; });
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr auto modalDerivative(std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> const &coefficients, int direction) {
    std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> result{};
    modalDerivative<Scalar, dimCount, modeCount, 1, basisKind>(coefficients.data(), result.data(), direction);
    return result;
}

/// Apply M^-1 D^T M, where D is modalDerivative in the chosen coordinate.
/// This is the volume term of a weak conservation-law residual; it does not
/// include boundary fluxes, an outward normal, or physical-cell scaling.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr void weakDerivative(Scalar const *MATHLIB_DG_RESTRICT coefficients, Scalar *MATHLIB_DG_RESTRICT result, int direction) {
    detail::checkOperatorDirection<dimCount>(direction);
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        if (!std::is_constant_evaluated()) {
            detail::packedModalOperator<detail::PackedModalOperation::weak, Scalar, dimCount, modeCount, batchSize, basisKind>(coefficients, result,
                                                                                                                               direction);
            return;
        }
    }
    for (size_t mode = 0; mode < modalSize<modeCount, dimCount, basisKind>; ++mode) {
        detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { result[mode * batchSize + lane] = Scalar(0); });
    }
    for (auto const &entry : detail::derivativeMappings<modeCount, dimCount, basisKind>[direction]) {
        auto const factor = Scalar(entry.weakFactor);
        detail::forModalLanes<Scalar, batchSize>(
            [&](size_t lane) { result[entry.source * batchSize + lane] += factor * coefficients[entry.target * batchSize + lane]; });
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr auto weakDerivative(std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> const &coefficients, int direction) {
    std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> result{};
    weakDerivative<Scalar, dimCount, modeCount, 1, basisKind>(coefficients.data(), result.data(), direction);
    return result;
}

/// Evaluate the normal coordinate at side (-1 or +1), retaining modal
/// coefficients in the other coordinates in their original coordinate order.
/// A one-dimensional cell has a single scalar coefficient on each 0D face.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr void modalTrace(Scalar const *MATHLIB_DG_RESTRICT coefficients, Scalar *MATHLIB_DG_RESTRICT result, int direction, int side) {
    detail::checkOperatorDirection<dimCount>(direction);
    detail::checkOperatorSide(side);
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        if (!std::is_constant_evaluated()) {
            detail::packedModalOperator<detail::PackedModalOperation::trace, Scalar, dimCount, modeCount, batchSize, basisKind>(coefficients, result,
                                                                                                                                direction, side);
            return;
        }
    }
    for (size_t mode = 0; mode < modalSize<modeCount, dimCount - 1, basisKind>; ++mode) {
        detail::forModalLanes<Scalar, batchSize>([&](size_t lane) { result[mode * batchSize + lane] = Scalar(0); });
    }
    for (size_t source = 0; source < modalSize<modeCount, dimCount, basisKind>; ++source) {
        auto const &entry = detail::faceMappings<modeCount, dimCount, basisKind>[direction][source];
        Scalar const endpointValue = side < 0 ? Scalar(entry.negativeEndpoint) : Scalar(1);
        detail::forModalLanes<Scalar, batchSize>(
            [&](size_t lane) { result[entry.faceIndex * batchSize + lane] += endpointValue * coefficients[source * batchSize + lane]; });
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr auto modalTrace(std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> const &coefficients, int direction, int side) {
    std::array<Scalar, modalSize<modeCount, dimCount - 1, basisKind>> result{};
    modalTrace<Scalar, dimCount, modeCount, 1, basisKind>(coefficients.data(), result.data(), direction, side);
    return result;
}

/// Apply the unsigned reference-face lift M^-1 T_side^T M_face.
/// The normal factor is (2n+1)/2 * P_n(side); transverse masses cancel.
/// Supply the outward-normal sign separately. For matching physical fluxes,
/// a weak residual is weakDerivative(flux) - liftFace(plus, ..., +1)
/// + liftFace(minus, ..., -1), before multiplication by 2 / cellWidth.
template <typename Scalar, int dimCount, int modeCount, size_t batchSize = 1, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr void liftFace(Scalar const *MATHLIB_DG_RESTRICT faceCoefficients, Scalar *MATHLIB_DG_RESTRICT result, int direction, int side) {
    detail::checkOperatorDirection<dimCount>(direction);
    detail::checkOperatorSide(side);
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (std::same_as<Scalar, float> || std::same_as<Scalar, double>) {
        if (!std::is_constant_evaluated()) {
            detail::packedModalOperator<detail::PackedModalOperation::lift, Scalar, dimCount, modeCount, batchSize, basisKind>(
                faceCoefficients, result, direction, side);
            return;
        }
    }
    for (size_t target = 0; target < modalSize<modeCount, dimCount, basisKind>; ++target) {
        auto const &entry = detail::faceMappings<modeCount, dimCount, basisKind>[direction][target];
        Scalar const endpointValue = side < 0 ? Scalar(entry.negativeEndpoint) : Scalar(1);
        auto const factor = endpointValue * Scalar(entry.inverseNormalMassNumerator) / Scalar(2);
        detail::forModalLanes<Scalar, batchSize>(
            [&](size_t lane) { result[target * batchSize + lane] = factor * faceCoefficients[entry.faceIndex * batchSize + lane]; });
    }
}

template <typename Scalar, int dimCount, int modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(modeCount > 0 && dimCount > 0)
constexpr auto liftFace(std::array<Scalar, modalSize<modeCount, dimCount - 1, basisKind>> const &faceCoefficients, int direction, int side) {
    std::array<Scalar, modalSize<modeCount, dimCount, basisKind>> result{};
    liftFace<Scalar, dimCount, modeCount, 1, basisKind>(faceCoefficients.data(), result.data(), direction, side);
    return result;
}

} // namespace mathlib::dg
