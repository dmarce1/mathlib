// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#pragma once

#include <algorithm>
#include <concepts>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mathlib/autodiff.hpp>
#include <mathlib/tensor/core.hpp>

namespace mathlib {

namespace tensor_detail {
    template <class S, int D>
    concept CoordinateJet = IsAutoExpand<S>::value && S::kOrder > 0 && S::kVariables == D;

    // A scalar has no surviving labels to specify a convention. Its differential is a covector.
    template <char C, class... Tags>
    using DerivativeTag =
        std::conditional_t<(Label<Tags>::directed && ...), SymbolIndex<C>, Index<C>>;

    template <char C, class... Tags>
    concept DerivativeIndex = (!(Label<Tags>::directed && ...) || (C >= 'a' && C <= 'z')) &&
        valid<Tags..., DerivativeTag<C, Tags...>>();

    template <auto Shape>
    consteval auto derivativeShape() {
        if constexpr (std::integral<decltype(Shape)>) {
            return Shape + 1;
        } else {
            Variances<rankOf(Shape) + 1> result{};
            std::copy(Shape.slots.begin(), Shape.slots.end(), result.slots.begin());
            result.slots.back() = Covariant;
            return result;
        }
    }
}    // namespace tensor_detail

/// Append a coordinate partial, contracting a matching free index by the usual Einstein rules.
template <int D, class F, class... Tags, char C>
    requires tensor_detail::CoordinateJet<
        typename tensor_detail::Expression<D, F, Tags...>::value_type, D> &&
        tensor_detail::DerivativeIndex<C, Tags...>
constexpr auto partial(tensor_detail::Expression<D, F, Tags...> expr, Index<C>) {
    using namespace tensor_detail;
    using Axis = DerivativeTag<C, Tags...>;
    return makeExpression<D, Tags..., Axis>(
        [expr]<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
            return detail::axisDerivative(expr(idx), std::get<Slot<Key<Axis>>>(idx));
        });
}

/// Own the scalar so that expressions such as partial(sin(x * y), i) remain valid.
template <class S, char C>
    requires(IsAutoExpand<S>::value && S::kOrder > 0 && tensor_detail::DerivativeIndex<C>)
constexpr auto partial(S const &source, Index<C>) {
    using namespace tensor_detail;
    using Axis = SymbolIndex<C>;
    return makeExpression<S::kVariables, Axis>(
        [source]<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
            return detail::axisDerivative(source, std::get<Slot<Key<Axis>>>(idx));
        });
}

/// Extract plain components lazily, including into compact destinations.
template <int D, class F, class... Tags>
    requires IsAutoExpand<typename tensor_detail::Expression<D, F, Tags...>::value_type>::value
constexpr auto scalarValue(tensor_detail::Expression<D, F, Tags...> expr) {
    using namespace tensor_detail;
    return makeExpression<D, Tags...>(
        [expr]<class... Ts>(std::tuple<Slot<Ts>...> const &idx) { return expr(idx).value; });
}

/// Extract the stored values without expanding dependent components.
template <class S, int D, auto Shape, class Symmetry>
    requires IsAutoExpand<S>::value
constexpr auto scalarValue(Tensor<S, D, Shape, Symmetry> const &field) {
    Tensor<typename S::ValueType, D, Shape, Symmetry> result;
    std::transform(field.begin(), field.end(), result.begin(), [](S const &x) { return x.value; });
    return result;
}

/// Match the known derivative order of a product's other factors.
template <int Order, int D, class F, class... Tags>
    requires requires(typename tensor_detail::Expression<D, F, Tags...>::value_type x) {
        truncate<Order>(x);
    }
constexpr auto truncate(tensor_detail::Expression<D, F, Tags...> expr) {
    using namespace tensor_detail;
    return makeExpression<D, Tags...>([expr]<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
        return truncate<Order>(expr(idx));
    });
}

/// Lower the order of each independent component, preserving the field's storage layout.
template <int Order, class S, int D, auto Shape, class Symmetry>
    requires(IsAutoExpand<S>::value && Order >= 0 && Order <= S::kOrder)
constexpr auto truncate(Tensor<S, D, Shape, Symmetry> const &field) {
    using Entry = decltype(truncate<Order>(std::declval<S const &>()));
    Tensor<Entry, D, Shape, Symmetry> result;
    std::transform(field.begin(), field.end(), result.begin(),
        [](S const &x) { return truncate<Order>(x); });
    return result;
}

/// Materialize all coordinate derivatives, keeping a symmetric matrix's first two slots packed.
template <class S, int D, auto Shape, class Symmetry>
    requires tensor_detail::CoordinateJet<S, D>
constexpr auto jacobian(Tensor<S, D, Shape, Symmetry> const &field) {
    using namespace tensor_detail;
    using Entry = decltype(detail::axisDerivative(std::declval<S const &>(), 0));
    constexpr int rank = rankOf(Shape);
    constexpr bool packed = D > 1 && rank == 2 && fullSymmetric<D, Symmetry>();
    using StorageSymmetry = std::conditional_t<packed,
        TensorSymmetry<A(I, J, K) + A(J, I, K)>, void>;
    Tensor<Entry, D, derivativeShape<Shape>(), StorageSymmetry> result;
    auto out = result.begin();
    auto const append = [&](S const &x) {
        for (int axis = 0; axis < D; ++axis) {
            *out++ = detail::axisDerivative(x, axis);
        }
    };
    if constexpr (std::is_void_v<Symmetry> || packed) {
        for (auto const &x : field) {
            append(x);
        }
    } else {
        for (size_t p = 0; p < Full<D, rank>::size; ++p) {
            std::apply([&](auto... idx) { append(field[idx...]); }, Full<D, rank>::decode(p));
        }
    }
    return result;
}

}    // namespace mathlib
