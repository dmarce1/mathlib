// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <type_traits>

#include <mathlib/tensor/symmetry.hpp>

namespace mathlib {

using TensorIndices::Index;

template <char C>
struct TaggedInt {
    int value;
};
template <char C>
using TaggedValue = TaggedInt<C>;

enum class Variance { covariant, contravariant };
inline constexpr auto Covariant = Variance::covariant;
inline constexpr auto Contravariant = Variance::contravariant;

template <size_t N>
struct Variances {
    std::array<Variance, N> slots;
    constexpr bool operator==(Variances const &) const = default;
};
template <class... V>
Variances(V...) -> Variances<sizeof...(V)>;

namespace tensor_detail {
    struct Valence {
        int covariance;
        int contravariance;
    };
    template <auto Shape>
    consteval auto valenceOf() {
        if constexpr (std::integral<decltype(Shape)>) {
            return Valence{};
        } else {
            int const lower = std::count(Shape.slots.begin(), Shape.slots.end(), Covariant);
            return Valence{lower, int(Shape.slots.size()) - lower};
        }
    }

    template <std::integral T>
    consteval int rankOf(T rank) {
        return rank;
    }
    template <size_t N>
    consteval int rankOf(Variances<N>) {
        return N;
    }

    // Keep the case on free labels. Only coordinate lookup and dummy detection
    // identify an upper label with the lower label of the same name.
    template <class Index>
    struct Directed {};
    template <class Tag>
    struct Label {
        using key = Tag;
        static constexpr bool directed = false;
    };
    template <char C>
    struct Label<Directed<TensorIndices::Index<C>>> {
        static constexpr bool upper = C >= 'A' && C <= 'Z';
        static constexpr bool directed = upper || (C >= 'a' && C <= 'z');
        static constexpr auto variance = upper ? Contravariant : Covariant;
        using key = Directed<TensorIndices::Index<upper ? char(C - 'A' + 'a') : C>>;
    };
    template <class Tag>
    using Key = typename Label<Tag>::key;

    template <class... Tags>
    consteval auto expressionShape() {
        if constexpr (sizeof...(Tags) > 0 && (Label<Tags>::directed && ...)) {
            return Variances{Label<Tags>::variance...};
        } else {
            return int(sizeof...(Tags));
        }
    }

    template <auto Shape, class... Tags>
    consteval bool matches() {
        if constexpr (rankOf(Shape) != sizeof...(Tags)) {
            return false;
        } else if constexpr (sizeof...(Tags) == 0) {
            return true;
        } else if constexpr (std::integral<decltype(Shape)>) {
            return (!Label<Tags>::directed && ...);
        } else if constexpr ((Label<Tags>::directed && ...)) {
            return Shape == expressionShape<Tags...>();
        } else {
            return false;
        }
    }

    template <int D, auto Shape, class Symmetry>
    consteval bool compatibleSymmetry() {
        if constexpr (std::integral<decltype(Shape)> || std::is_void_v<Symmetry>) {
            return true;
        } else if constexpr (Symmetry::rank != rankOf(Shape)) {
            return false;
        } else if constexpr (requires { Symmetry::template accepts<D>(Shape.slots); }) {
            return Symmetry::template accepts<D>(Shape.slots);
        } else {
            return std::adjacent_find(Shape.slots.begin(), Shape.slots.end(),
                       std::not_equal_to{}) == Shape.slots.end();
        }
    }
}    // namespace tensor_detail

}    // namespace mathlib
