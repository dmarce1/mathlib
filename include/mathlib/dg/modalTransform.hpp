#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <ostream>
#include <stddef.h>
#include <type_traits>
#include <utility>
#include <vector>

#include "mathlib/dg/compiler.hpp"
#include "mathlib/dg/detail/simdAlgorithms.hpp"
#include "mathlib/dg/legendre.hpp"
#include "mathlib/dg/modalBasis.hpp"
#include "mathlib/dg/modalIndex.hpp"
#include "mathlib/dg/quadrature.hpp"
#include "mathlib/dg/batch_view.hpp"

namespace mathlib::dg {
namespace detail {

// Transform tables contain ordinary real weights; values may instead be
// recorded expressions. Keep the two types separate so a spatial transform
// records only arithmetic, never quadrature construction or comparisons.
template <typename Value, typename Scalar>
concept TransformValue = std::semiregular<Value> && requires(Value left, Value right, Scalar weight) {
    Value(0);
    { left + right } -> std::convertible_to<Value>;
    { left - right } -> std::convertible_to<Value>;
    { weight * left } -> std::convertible_to<Value>;
    { left += right } -> std::same_as<Value &>;
    { left -= right } -> std::same_as<Value &>;
};

template <typename Scalar, typename Value, typename Function, typename... Inputs>
void transformModal(size_t count, Value *output, Function const &function, Inputs... input) {
    if constexpr (std::same_as<Scalar, Value> || !std::floating_point<Value>) {
        transformSimd<Value>(count, output, function, input...);
    } else {
        // Preserve wider weight arithmetic for mixed numeric value types.
        for (size_t index = 0; index < count; ++index) {
            output[index] = function(input[index]...);
        }
    }
}

// Cache only the left half of each symmetric one-dimensional transform.
// Mirrored nodes use P_m(-x) = (-1)^m P_m(x).
template <std::floating_point Scalar, int modeCount, int nodeCount> auto const &legendreTransform() {
    struct TransformData {
        std::array<std::array<Scalar, (nodeCount + 1) / 2>, modeCount> synthesis{};
        std::array<std::array<Scalar, (nodeCount + 1) / 2>, modeCount> analysis{};
    };
    static auto const data = [] {
        TransformData result;
        auto const &rule = gaussLegendre<Scalar, nodeCount>();
        for (int node = 0; node < (nodeCount + 1) / 2; ++node) {
            auto const values = legendreValues<Scalar, modeCount>(rule.points[node]);
            for (int mode = 0; mode < modeCount; ++mode) {
                result.synthesis[mode][node] = values[mode];
                result.analysis[mode][node] = values[mode] * rule.weights[node] * (Scalar(mode) + Scalar(0.5));
            }
        }
        return result;
    }();
    return data;
}

struct ContractionIndex {
    int degree;
    size_t suffix;
};

// A lower total-degree space is NOT a prefix of the larger lexicographic
// space. Rank the suffix explicitly (the original fails here in D >= 3).
template <int modeCount, int suffixDimCount, BasisKind basisKind>
inline constexpr auto contractionIndices = [] {
    constexpr auto indices = modalIndices<modeCount, suffixDimCount, basisKind>();
    std::array<ContractionIndex, indices.size()> result{};
    for (size_t mode = 0; mode < indices.size(); ++mode) {
        std::array<int, suffixDimCount - 1> suffix{};
        for (int dimension = 1; dimension < suffixDimCount; ++dimension) {
            suffix[dimension - 1] = indices[mode][dimension];
        }
        result[mode] = {indices[mode][0], modalIndex<modeCount, suffixDimCount - 1, basisKind>(suffix)};
    }
    return result;
}();

// The two alternating buffers hold the selected basis's intermediate stages.
// Endpoints use the caller's buffers and need no workspace.
template <int dimCount, int modeCount, int nodeCount, BasisKind basisKind>
inline constexpr size_t transformStageSize = [] {
    if constexpr (dimCount <= 1) {
        return size_t{0};
    } else {
        return []<size_t... stage>(std::index_sequence<stage...>) {
            return std::max(
                {nodalSize<nodeCount, static_cast<int>(stage) + 1> * modalSize<modeCount, dimCount - static_cast<int>(stage) - 1, basisKind>...});
        }(std::make_index_sequence<dimCount - 1>{});
    }
}();

template <int dimCount, int modeCount, int nodeCount, BasisKind basisKind>
inline constexpr auto transformWorkspaceSize = transformStageSize<dimCount, modeCount, nodeCount, basisKind> * (dimCount <= 1   ? 0
                                                                                                                : dimCount == 2 ? 1
                                                                                                                                : 2);

template <std::floating_point Scalar, size_t batchSize, bool odd, typename Value>
inline void analysisPair(Value const *MATHLIB_DG_RESTRICT left, Value const *MATHLIB_DG_RESTRICT right, Value *MATHLIB_DG_RESTRICT result,
                         Scalar weight) {
    transformModal<Scalar, Value>(
        batchSize, result,
        [=](auto sum, auto a, auto b) {
            if constexpr (odd) {
                return sum + weight * (a - b);
            } else {
                return sum + weight * (a + b);
            }
        },
        result, left, right);
}

// Narrow contractions have no full transverse pack, including every 1D
// single-cell transform. Pack independent output entries instead; gathers
// retain the same coefficient order within each individual contraction.
template <bool analysis, typename Scalar, int modeCount, int nodeCount, size_t blocks, size_t suffix, size_t batchSize, typename Transform>
void packedNarrowContraction(Scalar const *input, Scalar *output, Transform const &transform) {
    using Vector = SimdVector<Scalar>;
    constexpr size_t row = suffix * batchSize;
    constexpr size_t outputDegrees = analysis ? modeCount : nodeCount;
    constexpr size_t count = blocks * outputDegrees * row;
    for (size_t begin = 0; begin < count; begin += Vector::size) {
        auto const active = std::min(Vector::size, count - begin);
        Vector sum{};
        if constexpr (analysis) {
            for (int node = 0; node < nodeCount / 2; ++node) {
                std::array<Scalar, Vector::size> left{}, right{}, weights{}, signs{};
                for (size_t lane = 0; lane < active; ++lane) {
                    auto const index = begin + lane;
                    auto const degree = index / row % modeCount;
                    auto const base = index / (modeCount * row) * nodeCount * row + index % row;
                    left[lane] = input[base + size_t(node) * row];
                    right[lane] = input[base + size_t(nodeCount - node - 1) * row];
                    weights[lane] = transform.analysis[degree][node];
                    signs[lane] = degree & 1 ? Scalar(-1) : Scalar(1);
                }
                sum += Vector::load(weights.data()) * (Vector::load(left.data()) + Vector::load(signs.data()) * Vector::load(right.data()));
            }
            if constexpr (nodeCount % 2 != 0) {
                std::array<Scalar, Vector::size> values{}, weights{};
                for (size_t lane = 0; lane < active; ++lane) {
                    auto const index = begin + lane;
                    auto const degree = index / row % modeCount;
                    if ((degree & 1) == 0) {
                        auto const base = index / (modeCount * row) * nodeCount * row + index % row;
                        values[lane] = input[base + size_t(nodeCount / 2) * row];
                        weights[lane] = transform.analysis[degree][nodeCount / 2];
                    }
                }
                sum += Vector::load(weights.data()) * Vector::load(values.data());
            }
        } else {
            for (int degree = 0; degree < modeCount; ++degree) {
                std::array<Scalar, Vector::size> values{}, weights{};
                for (size_t lane = 0; lane < active; ++lane) {
                    auto const index = begin + lane;
                    auto const node = index / row % nodeCount;
                    auto const mirrored = nodeCount - node - 1;
                    // Odd modes have no center contribution; do not read
                    // one solely to multiply it by zero.
                    if (node != mirrored || (degree & 1) == 0) {
                        auto const base = index / (nodeCount * row) * modeCount * row + index % row;
                        values[lane] = input[base + size_t(degree) * row];
                        weights[lane] = transform.synthesis[degree][std::min(node, mirrored)];
                        if (node > mirrored && (degree & 1)) {
                            weights[lane] = -weights[lane];
                        }
                    }
                }
                sum += Vector::load(weights.data()) * Vector::load(values.data());
            }
        }
        sum.storePartial(output + begin, active);
    }
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount, size_t batchSize, BasisKind basisKind, typename Value>
void modalAnalysisKernel(Value const *MATHLIB_DG_RESTRICT input, Value *MATHLIB_DG_RESTRICT output, Value *MATHLIB_DG_RESTRICT scratch) {
    if constexpr (batchSize == 0) {
        return;
    } else if constexpr (dimCount == 0) {
        std::copy_n(input, batchSize, output);
    } else {
        auto const &transform = legendreTransform<Scalar, modeCount, nodeCount>();
        auto contract = [&]<int dimension>(auto const &self, std::integral_constant<int, dimension>, Value const *stageInput) -> void {
            constexpr auto suffixSize = modalSize<modeCount, dimCount - dimension - 1, basisKind>;
            constexpr auto blockSize = modalSize<modeCount, dimCount - dimension, basisKind>;
            constexpr auto blockCount = nodalSize<nodeCount, dimension>;
            constexpr auto const &indices = contractionIndices<modeCount, dimCount - dimension, basisKind>;
            Value *stageOutput;
            if constexpr (dimension == 0) {
                stageOutput = output;
            } else {
                stageOutput = scratch + ((dimension - 1) % 2) * transformStageSize<dimCount, modeCount, nodeCount, basisKind> * batchSize;
            }
            if constexpr (basisKind == BasisKind::tensorProduct && std::same_as<Scalar, Value> &&
                          (std::same_as<Value, float> || std::same_as<Value, double>)) {
                constexpr size_t row = suffixSize * batchSize;
                if constexpr (row < SimdVector<Value>::size) {
                    packedNarrowContraction<true, Value, modeCount, nodeCount, blockCount, suffixSize, batchSize>(stageInput, stageOutput, transform);
                } else {
                    for (size_t block = 0; block < blockCount; ++block) {
                        for (int degree = 0; degree < modeCount; ++degree) {
                            auto *result = stageOutput + (block * modeCount + size_t(degree)) * row;
                            std::fill_n(result, row, Value(0));
                            for (int node = 0; node < nodeCount / 2; ++node) {
                                auto const *left = stageInput + (block * nodeCount + size_t(node)) * row;
                                auto const *right = stageInput + (block * nodeCount + size_t(nodeCount - node - 1)) * row;
                                auto const weight = transform.analysis[degree][node];
                                if (degree & 1) {
                                    analysisPair<Scalar, row, true>(left, right, result, weight);
                                } else {
                                    analysisPair<Scalar, row, false>(left, right, result, weight);
                                }
                            }
                            if constexpr (nodeCount % 2 != 0) {
                                if ((degree & 1) == 0) {
                                    auto const *center = stageInput + (block * nodeCount + nodeCount / 2) * row;
                                    auto const weight = transform.analysis[degree][nodeCount / 2];
                                    transformModal<Scalar, Value>(
                                        row, result, [=](auto sum, auto value) { return sum + weight * value; }, result, center);
                                }
                            }
                        }
                    }
                }
            } else {
                for (size_t block = 0; block < blockCount; ++block) {
                    for (size_t mode = 0; mode < blockSize; ++mode) {
                        auto const [degree, suffix] = indices[mode];
                        auto const base = block * nodeCount * suffixSize + suffix;
                        auto *result = stageOutput + (block * blockSize + mode) * batchSize;
                        std::fill_n(result, batchSize, Value(0));
                        for (int node = 0; node < nodeCount / 2; ++node) {
                            auto const *left = stageInput + (base + node * suffixSize) * batchSize;
                            auto const *right = stageInput + (base + (nodeCount - node - 1) * suffixSize) * batchSize;
                            auto const weight = transform.analysis[degree][node];
                            if (degree & 1) {
                                analysisPair<Scalar, batchSize, true>(left, right, result, weight);
                            } else {
                                analysisPair<Scalar, batchSize, false>(left, right, result, weight);
                            }
                        }
                        if constexpr (nodeCount % 2 != 0) {
                            if ((degree & 1) == 0) {
                                auto const *center = stageInput + (base + (nodeCount / 2) * suffixSize) * batchSize;
                                auto const weight = transform.analysis[degree][nodeCount / 2];
                                transformModal<Scalar, Value>(
                                    batchSize, result, [=](auto sum, auto value) { return sum + weight * value; }, result, center);
                            }
                        }
                    }
                }
            }
            if constexpr (dimension > 0) {
                self(self, std::integral_constant<int, dimension - 1>{}, stageOutput);
            }
        };
        contract(contract, std::integral_constant<int, dimCount - 1>{}, input);
    }
}

// The mirrored slices and source slice are disjoint. Keep that contract on
// this small kernel so compilers retain the no-alias information after
// inlining the dimension recursion.
template <std::floating_point Scalar, size_t batchSize, bool odd, typename Value>
inline void synthesisPair(Value const *MATHLIB_DG_RESTRICT value, Value *MATHLIB_DG_RESTRICT left, Value *MATHLIB_DG_RESTRICT right, Scalar weight) {
    if constexpr (!std::floating_point<Value>) {
        forModalLanes<Value, batchSize>([&](size_t lane) {
            auto const term = weight * value[lane];
            left[lane] += term;
            if constexpr (odd) {
                right[lane] -= term;
            } else {
                right[lane] += term;
            }
        });
        return;
    }
    transformModal<Scalar, Value>(batchSize, left, [=](auto sum, auto entry) { return sum + weight * entry; }, left, value);
    transformModal<Scalar, Value>(
        batchSize, right,
        [=](auto sum, auto entry) {
            if constexpr (odd) {
                return sum - weight * entry;
            } else {
                return sum + weight * entry;
            }
        },
        right, value);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount, size_t batchSize, BasisKind basisKind, typename Value>
void modalSynthesisKernel(Value const *MATHLIB_DG_RESTRICT input, Value *MATHLIB_DG_RESTRICT output, Value *MATHLIB_DG_RESTRICT scratch) {
    if constexpr (batchSize == 0) {
        return;
    } else if constexpr (dimCount == 0) {
        std::copy_n(input, batchSize, output);
    } else {
        auto const &transform = legendreTransform<Scalar, modeCount, nodeCount>();
        auto contract = [&]<int dimension>(auto const &self, std::integral_constant<int, dimension>, Value const *stageInput) -> void {
            constexpr auto suffixSize = modalSize<modeCount, dimCount - dimension - 1, basisKind>;
            constexpr auto blockSize = modalSize<modeCount, dimCount - dimension, basisKind>;
            constexpr auto blockCount = nodalSize<nodeCount, dimension>;
            constexpr auto const &indices = contractionIndices<modeCount, dimCount - dimension, basisKind>;
            Value *stageOutput;
            if constexpr (dimension == dimCount - 1) {
                stageOutput = output;
            } else {
                stageOutput = scratch + (dimension % 2) * transformStageSize<dimCount, modeCount, nodeCount, basisKind> * batchSize;
            }
            std::fill_n(stageOutput, blockCount * nodeCount * suffixSize * batchSize, Value(0));
            if constexpr (basisKind == BasisKind::tensorProduct && std::same_as<Scalar, Value> &&
                          (std::same_as<Value, float> || std::same_as<Value, double>)) {
                constexpr size_t row = suffixSize * batchSize;
                if constexpr (row < SimdVector<Value>::size) {
                    packedNarrowContraction<false, Value, modeCount, nodeCount, blockCount, suffixSize, batchSize>(stageInput, stageOutput,
                                                                                                                   transform);
                } else {
                    for (size_t block = 0; block < blockCount; ++block) {
                        for (int degree = 0; degree < modeCount; ++degree) {
                            auto const *value = stageInput + (block * modeCount + size_t(degree)) * row;
                            for (int node = 0; node < nodeCount / 2; ++node) {
                                auto *left = stageOutput + (block * nodeCount + size_t(node)) * row;
                                auto *right = stageOutput + (block * nodeCount + size_t(nodeCount - node - 1)) * row;
                                auto const weight = transform.synthesis[degree][node];
                                if (degree & 1) {
                                    synthesisPair<Scalar, row, true>(value, left, right, weight);
                                } else {
                                    synthesisPair<Scalar, row, false>(value, left, right, weight);
                                }
                            }
                            if constexpr (nodeCount % 2 != 0) {
                                if ((degree & 1) == 0) {
                                    auto *center = stageOutput + (block * nodeCount + nodeCount / 2) * row;
                                    auto const weight = transform.synthesis[degree][nodeCount / 2];
                                    transformModal<Scalar, Value>(
                                        row, center, [=](auto sum, auto entry) { return sum + weight * entry; }, center, value);
                                }
                            }
                        }
                    }
                }
            } else {
                for (size_t block = 0; block < blockCount; ++block) {
                    for (size_t mode = 0; mode < blockSize; ++mode) {
                        auto const [degree, suffix] = indices[mode];
                        auto const *MATHLIB_DG_RESTRICT value = stageInput + (block * blockSize + mode) * batchSize;
                        auto const base = block * nodeCount * suffixSize + suffix;
                        for (int node = 0; node < nodeCount / 2; ++node) {
                            auto *MATHLIB_DG_RESTRICT left = stageOutput + (base + node * suffixSize) * batchSize;
                            auto *MATHLIB_DG_RESTRICT right = stageOutput + (base + (nodeCount - node - 1) * suffixSize) * batchSize;
                            auto const weight = transform.synthesis[degree][node];
                            if (degree & 1) {
                                synthesisPair<Scalar, batchSize, true>(value, left, right, weight);
                            } else {
                                synthesisPair<Scalar, batchSize, false>(value, left, right, weight);
                            }
                        }
                        if constexpr (nodeCount % 2 != 0) {
                            if ((degree & 1) == 0) {
                                auto *MATHLIB_DG_RESTRICT center = stageOutput + (base + (nodeCount / 2) * suffixSize) * batchSize;
                                auto const weight = transform.synthesis[degree][nodeCount / 2];
                                transformModal<Scalar, Value>(
                                    batchSize, center, [=](auto sum, auto entry) { return sum + weight * entry; }, center, value);
                            }
                        }
                    }
                }
            }
            if constexpr (dimension < dimCount - 1) {
                self(self, std::integral_constant<int, dimension + 1>{}, stageOutput);
            }
        };
        contract(contract, std::integral_constant<int, 0>{}, input);
    }
}

} // namespace detail

/// Reusable intermediate storage for both batched modal transforms. Pointer
/// calls use only fixed-size storage, including a tensor input snapshot for
/// alias safety. Overlapping layout-view calls additionally reuse a dynamic
/// input snapshot. Use one workspace per simultaneous call; caller buffers
/// must not overlap the workspace itself.
/// Scalar selects the floating-point transform weights, while Value selects
/// stored values (including TimeExpression). They are identical by default.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct, typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
class TransformWorkspace {
  public:
    static constexpr size_t laneCount = batchSize;

    [[nodiscard]] Value *data() { return storage_.data(); }

    [[nodiscard]] Value *inputData() { return input_.data(); }

    /// Internal staging for layout views, resized only when storage is needed.
    [[nodiscard]] Value *viewInputData(size_t count) {
        viewInput_.resize(count);
        return viewInput_.data();
    }

  private:
    std::array<Value, detail::transformWorkspaceSize<dimCount, modeCount, nodeCount, basisKind> * batchSize> storage_;
    std::array<Value, basisKind == BasisKind::tensorProduct ? nodalSize<nodeCount, dimCount> * batchSize : 0> input_;
    std::vector<Value> viewInput_;
};

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount, size_t batchSize, BasisKind basisKind, typename Value>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
std::ostream &operator<<(std::ostream &stream,
                         TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind, Value> const &) {
    return stream << "TransformWorkspace{kind=" << basisKind << ", dimensions=" << dimCount << ", modes=" << modeCount
                  << ", nodes=" << nodeCount << ", lanes=" << batchSize << '}';
}

/// Weighted L2 projection from tensor Gauss nodes to the selected modal basis.
/// The input/output layout is [node or mode][lane]: index * batchSize + lane.
/// Total-degree input/output buffers must be disjoint. Tensor-product buffers
/// may overlap, including identical pointers for in-place transforms; storage
/// must cover both extents (nodeCount^dimCount * batchSize for an in-place call).
/// batchSize == 0 permits null pointers. Nodes are row-major (last coordinate
/// fastest); modalIndices defines coefficient order.
/// Value is deduced from the buffers; Scalar still selects the real transform
/// weights. For example modalAnalysis<double, D, M>(expressionNodes) records
/// the same factorized projection in an expression graph.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct, typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
void modalAnalysis(std::type_identity_t<Value> const *nodalValues, std::type_identity_t<Value> *coefficients,
                   TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind, Value> &workspace) {
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (basisKind == BasisKind::tensorProduct) {
        std::copy_n(nodalValues, nodalSize<nodeCount, dimCount> * batchSize, workspace.inputData());
        nodalValues = workspace.inputData();
    }
    detail::modalAnalysisKernel<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(nodalValues, coefficients, workspace.data());
}

/// Evaluate the selected modal coefficients at tensor Gauss nodes. Each stage expands
/// one coordinate, with contiguous batch lanes in the innermost loop. Buffer
/// layout and overlap requirements are the same as modalAnalysis.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct, typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
void modalSynthesis(std::type_identity_t<Value> const *coefficients, std::type_identity_t<Value> *nodalValues,
                    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind, Value> &workspace) {
    if constexpr (batchSize == 0) {
        return;
    }
    if constexpr (basisKind == BasisKind::tensorProduct) {
        std::copy_n(coefficients, modalSize<modeCount, dimCount, basisKind> * batchSize, workspace.inputData());
        coefficients = workspace.inputData();
    }
    detail::modalSynthesisKernel<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(coefficients, nodalValues, workspace.data());
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct, typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar> && !std::same_as<Value, Scalar>)
void modalAnalysis(Value const *nodalValues, Value *coefficients) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind, Value> workspace;
    modalAnalysis<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(nodalValues, coefficients, workspace);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct, typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar> && !std::same_as<Value, Scalar>)
void modalSynthesis(Value const *coefficients, Value *nodalValues) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind, Value> workspace;
    modalSynthesis<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(coefficients, nodalValues, workspace);
}

// Preserve scalar pointer deduction, including literal null pointers for zero
// batches. Expression overloads above deduce a distinct stored value type.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalAnalysis(Scalar const *nodalValues, Scalar *coefficients) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind> workspace;
    modalAnalysis<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(nodalValues, coefficients, workspace);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, size_t batchSize = 1,
          BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalSynthesis(Scalar const *coefficients, Scalar *nodalValues) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind> workspace;
    modalSynthesis<Scalar, dimCount, modeCount, nodeCount, batchSize, basisKind>(coefficients, nodalValues, workspace);
}

/// Single-field convenience interfaces call the same pointer kernels with one lane.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct,
          typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
auto modalAnalysis(std::array<Value, nodalSize<nodeCount, dimCount>> const &nodalValues) {
    std::array<Value, modalSize<modeCount, dimCount, basisKind>> coefficients;
    modalAnalysis<Scalar, dimCount, modeCount, nodeCount, 1, basisKind>(nodalValues.data(), coefficients.data());
    return coefficients;
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct,
          typename Value = Scalar>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount && detail::TransformValue<Value, Scalar>)
auto modalSynthesis(std::array<Value, modalSize<modeCount, dimCount, basisKind>> const &coefficients) {
    std::array<Value, nodalSize<nodeCount, dimCount>> nodalValues;
    modalSynthesis<Scalar, dimCount, modeCount, nodeCount, 1, basisKind>(coefficients.data(), nodalValues.data());
    return nodalValues;
}

namespace detail {

template <bool synthesis, std::floating_point Scalar, int dimCount, int modeCount, int nodeCount, BasisKind basisKind>
void modalTransformViews(BatchView<Scalar const> input, BatchView<Scalar> output,
                         TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, 1, basisKind> &workspace) {
    constexpr auto modes = modalSize<modeCount, dimCount, basisKind>;
    constexpr auto nodes = nodalSize<nodeCount, dimCount>;
    constexpr auto inputSize = synthesis ? modes : nodes;
    constexpr auto outputSize = synthesis ? nodes : modes;
    if (input.size() != inputSize || output.size() != outputSize || input.fieldCount() != output.fieldCount()) {
        throw std::invalid_argument("DG transform view extents or field counts do not match");
    }

    // Different fields can overlap when layouts differ, so preserve every
    // input field before writing any output in that case.
    Scalar *snapshot = nullptr;
    if (batchSpansOverlap(input.storage(), output.storage())) {
        snapshot = workspace.viewInputData(batchProduct(inputSize, input.fieldCount()));
        for (size_t field = 0; field < input.fieldCount(); ++field) {
            for (size_t index = 0; index < inputSize; ++index) {
                snapshot[field * inputSize + index] = input(index, field);
            }
        }
    }

    std::array<Scalar, inputSize> gathered;
    std::array<Scalar, outputSize> transformed;
    for (size_t field = 0; field < input.fieldCount(); ++field) {
        for (size_t index = 0; index < inputSize; ++index) {
            gathered[index] = snapshot ? snapshot[field * inputSize + index] : input(index, field);
        }
        // These fixed-size buffers are disjoint, so no tensor pointer
        // snapshot is needed. Layout conversion is fused into gather/scatter.
        if constexpr (synthesis) {
            modalSynthesisKernel<Scalar, dimCount, modeCount, nodeCount, 1, basisKind>(gathered.data(), transformed.data(), workspace.data());
        } else {
            modalAnalysisKernel<Scalar, dimCount, modeCount, nodeCount, 1, basisKind>(gathered.data(), transformed.data(), workspace.data());
        }
        for (size_t index = 0; index < outputSize; ++index) {
            output(index, field) = transformed[index];
        }
    }
}

} // namespace detail

/// Layout-aware transforms use AoS/SoA/blocked/strided views. The state
/// index denotes a mode or node, and the field index denotes an independent
/// polynomial. Input and output layouts are independent and may overlap for
/// either basis, including a layout-changing in-place transform. Only logical
/// output entries are written; padding is preserved. Extents are checked before
/// output is modified. A supplied workspace reuses any overlap snapshot.
template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalSynthesis(BatchView<Scalar const> coefficients, BatchView<Scalar> nodalValues,
                    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, 1, basisKind> &workspace) {
    detail::modalTransformViews<true, Scalar, dimCount, modeCount, nodeCount, basisKind>(coefficients, nodalValues, workspace);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalAnalysis(BatchView<Scalar const> nodalValues, BatchView<Scalar> coefficients,
                   TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, 1, basisKind> &workspace) {
    detail::modalTransformViews<false, Scalar, dimCount, modeCount, nodeCount, basisKind>(nodalValues, coefficients, workspace);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalSynthesis(BatchView<Scalar const> coefficients, BatchView<Scalar> nodalValues) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, 1, basisKind> workspace;
    modalSynthesis<Scalar, dimCount, modeCount, nodeCount, basisKind>(coefficients, nodalValues, workspace);
}

template <std::floating_point Scalar, int dimCount, int modeCount, int nodeCount = modeCount, BasisKind basisKind = BasisKind::tensorProduct>
    requires(dimCount >= 0 && modeCount > 0 && nodeCount >= modeCount)
void modalAnalysis(BatchView<Scalar const> nodalValues, BatchView<Scalar> coefficients) {
    TransformWorkspace<Scalar, dimCount, modeCount, nodeCount, 1, basisKind> workspace;
    modalAnalysis<Scalar, dimCount, modeCount, nodeCount, basisKind>(nodalValues, coefficients, workspace);
}

} // namespace mathlib::dg
