// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <mathlib/matrix.hpp>
#include <mathlib/tensor/autodiff.hpp>
#include <mathlib/tensor/core.hpp>

namespace mathlib {

namespace tensor_detail {
    template <auto Shape>
    consteval auto inverseShape() {
        if constexpr (std::integral<decltype(Shape)>) {
            return Shape;
        } else {
            auto const dual = [](Variance v) { return v == Covariant ? Contravariant : Covariant; };
            return Variances{dual(Shape.slots[1]), dual(Shape.slots[0])};
        }
    }

    template <class S, int D, auto Shape, class Symmetry>
        requires(rankOf(Shape) == 2)
    using Inverse = Tensor<S, D, inverseShape<Shape>(),
        std::conditional_t<fullSymmetric<D, Symmetry>(), Symmetry, void>>;
}    // namespace tensor_detail

/// Invert the component matrix. Only the slot types reverse and change variance.
/// Preserve the output on failure, including when the input and output alias.
template <class Policy = DefaultMatrixPolicy, std::floating_point S, int D, auto Shape,
    class Symmetry>
    requires(tensor_detail::rankOf(Shape) == 2)
MatrixStatus tryInverse(Tensor<S, D, Shape, Symmetry> const &input,
    tensor_detail::Inverse<S, D, Shape, Symmetry> &out, MatrixOptions<S> const &options = {},
    size_t *arithmeticOperations = nullptr) {
    using M = std::conditional_t<tensor_detail::fullSymmetric<D, Symmetry>(), SymmetricMatrix<S, D>,
        Matrix<S, D>>;
    M matrix(input);
    auto const status = tryInverse<Policy>(matrix, matrix, options, arithmeticOperations);
    if (status == MatrixStatus::Success) {
        out = tensor_detail::Inverse<S, D, Shape, Symmetry>(matrix);
    }
    return status;
}

/// Preserve full symmetry and return quiet NaNs in every entry on failure.
template <class Policy = DefaultMatrixPolicy, std::floating_point S, int D, auto Shape,
    class Symmetry>
    requires(tensor_detail::rankOf(Shape) == 2)
auto inverse(Tensor<S, D, Shape, Symmetry> const &input, MatrixOptions<S> const &options = {}) {
    tensor_detail::Inverse<S, D, Shape, Symmetry> result;
    if (tryInverse<Policy>(input, result, options) != MatrixStatus::Success) {
        std::fill(result.begin(), result.end(), std::numeric_limits<S>::quiet_NaN());
    }
    return result;
}

/// Use the existing coefficient-wise matrix solve for an AutoExpand field.
template <class S, int D, auto Shape, class Symmetry>
    requires(tensor_detail::rankOf(Shape) == 2 && detail::ExplicitDualSystem<Matrix<S, D>, S, S>)
auto inverse(Tensor<S, D, Shape, Symmetry> const &input,
    MatrixOptions<typename S::ValueType> const &options = {}) {
    using Result = tensor_detail::Inverse<S, D, Shape, Symmetry>;
    if constexpr (tensor_detail::fullSymmetric<D, Symmetry>()) {
        auto const matrix = inverse(SymmetricMatrix<S, D>(input), options);
        Result result;
        auto next = result.begin();
        for (int row = 0; row < D; ++row) {
            for (int col = row; col < D; ++col) {
                *next++ = matrix(row, col);
            }
        }
        return result;
    } else {
        return Result(inverse(Matrix<S, D>(input), options));
    }
}

}    // namespace mathlib
