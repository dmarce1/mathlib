// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mathlib/tensor/symmetry.hpp>
#include <mathlib/tensor/variance.hpp>

namespace mathlib {

// Keep expression-only users independent of the matrix algorithms and formatting headers.
template <class T, int D, class Derived>
class Vector;
template <class T, int Rows, int Cols>
class Matrix;
template <class T, int D>
class SymmetricMatrix;
template <class T>
struct IsAutoExpand;

// The slot and expression machinery descends from astrolib/srhd, fb68ffb.
namespace tensor_detail {
    template <typename Tag>
    struct Slot {
        constexpr Slot(int value)
          : value_(value) {}
        constexpr operator int() const {
            return value_;
        }

    private:
        int value_;
    };

    template <typename T, typename... Ts>
    consteval int count(std::tuple<Ts...> = {}) {
        return ((std::is_same_v<Key<T>, Key<Ts>> ? 1 : 0) + ...);
    }

    template <typename... Tags>
    consteval auto dummies(std::tuple<Tags...> = {}) {
        if constexpr (sizeof...(Tags) == 0) {
            return std::tuple<>{};
        } else {
            auto const lambda = [&]<typename T, typename... Ts>(
                                    auto const &recurse, std::tuple<T, Ts...> = {}) {
                if constexpr (sizeof...(Ts) == 0) {
                    return std::tuple<>{};
                } else {
                    return std::tuple_cat(
                        std::conditional_t<count<T, Ts...>() == 1, std::tuple<T>, std::tuple<>>{},
                        recurse.template operator()<Ts...>(recurse));
                }
            };
            return lambda.template operator()<Tags...>(lambda);
        }
    }

    template <typename... Ts>
    consteval auto free(std::tuple<Ts...> = {}) {
        return std::tuple_cat(
            std::conditional_t<(count<Ts, Ts...>() == 1), std::tuple<Ts>, std::tuple<>>{}...);
    }

    template <class T, class... Ts>
    consteval bool occursOnce() {
        return (int(std::is_same_v<T, Ts>) + ... + 0) == 1;
    }

    template <typename... Ts>
    consteval bool valid(std::tuple<Ts...> = {}) {
        if constexpr ((Label<Ts>::directed && ...)) {
            // Each letter has just two possible valences. Each may appear once.
            return (occursOnce<Ts, Ts...>() && ...);
        } else {
            return ((!Label<Ts>::directed && count<Ts, Ts...>() <= 2) && ...);
        }
    }

    template <typename T, typename... Ts>
    consteval bool contains(std::tuple<Ts...> = {}) {
        return (std::is_same_v<T, Ts> || ...);
    }

    template <typename... As, typename... Bs>
    consteval bool subset(std::tuple<Bs...> = {}) {
        return (contains<As>(std::tuple<Bs...>{}) && ...);
    }

    template <typename... As, typename... Bs>
    consteval bool same(std::tuple<Bs...> = {}) {
        return subset<As...>(std::tuple<Bs...>{}) && subset<Bs...>(std::tuple<As...>{});
    }

    template <int, typename... Tags, typename Handle>
    constexpr auto makeExpression(Handle &&, std::tuple<Tags...> = {});

    template <char C>
    using SymbolIndex = Directed<Index<C>>;

    template <char... C>
    concept DeltaLabels = valid<SymbolIndex<C>...>() &&
        (2 * (size_t(Label<SymbolIndex<C>>::upper) + ...) == sizeof...(C));

    template <int D, char... C>
        requires DeltaLabels<C...>
    constexpr auto bindDelta(Delta<C...>) {
        return makeExpression<D, SymbolIndex<C>...>(
            []<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                constexpr size_t n = sizeof...(C) / 2;
                std::array<int, n> upper, lower;
                size_t u = 0, l = 0;
                auto append = [&]<class Tag>() {
                    int const coordinate = std::get<Slot<Key<Tag>>>(idx);
                    if constexpr (Label<Tag>::upper) {
                        upper[u++] = coordinate;
                    } else {
                        lower[l++] = coordinate;
                    }
                };
                (append.template operator()<SymbolIndex<C>>(), ...);
                return deltaValue(upper, lower);
            });
    }

    template <int dimension_, typename Handle, typename... MyTags>
    struct Expression : Handle {
        using base_type = Handle;
        using base_type::base_type;
        using base_type::operator();
        using result_type = decltype(std::declval<Handle const &>()(
            std::declval<std::tuple<Slot<Key<MyTags>>...> const &>()));
        using value_type = std::remove_cvref_t<result_type>;
        static constexpr int dimension = dimension_;
        static constexpr int rank = sizeof...(MyTags);
        template <auto Shape>
        static constexpr bool matchesShape = matches<Shape, MyTags...>();
        static constexpr size_t size = power(dimension, rank);
        static constexpr bool writable = requires(Handle h) { h.owner; };
        constexpr Expression(Expression const &) = default;
        constexpr Expression &operator=(Expression const &other)
            requires(writable)
        {
            return this->template operator=<Expression>(other);
        }
        constexpr auto value(std::array<size_t, rank> const &idx) const {
            return [&]<size_t... P>(std::index_sequence<P...>) {
                return (*this)(std::tuple(Slot<Key<MyTags>>(idx[P])...));
            }(std::index_sequence_for<MyTags...>{});
        }
        template <char... C>
            requires(sizeof...(C) > 0 && sizeof...(C) == rank &&
                same<MyTags...>(std::tuple<Directed<Index<C>>...>{}))
        constexpr decltype(auto) operator()(TaggedInt<C>... coordinates) const {
            return base_type::operator()(
                std::tuple(Slot<Key<Directed<Index<C>>>>(coordinates.value)...));
        }
        template <auto... Coordinates>
            requires(sizeof...(Coordinates) == rank)
        constexpr decltype(auto) operator()() const {
            if constexpr (rank == 0) {
                return base_type::operator()(std::tuple<>{});
            } else {
                return (*this)(Coordinates...);
            }
        }
        constexpr operator value_type() const
            requires(rank == 0)
        {
            return value({});
        }
        template <class E>
            requires requires(E const &e) { Handle::template evaluate<false>(e); }
        constexpr Expression &operator=(E const &other) {
            this->owner = Handle::template evaluate<false>(other);
            return *this;
        }
        template <class E>
            requires requires(E const &e) { Handle::template evaluate<Handle::projectIncrement>(e); }
        constexpr Expression &operator+=(E const &other) {
            this->owner += Handle::template evaluate<Handle::projectIncrement>(other);
            return *this;
        }
        template <class E>
            requires requires(E const &e) { Handle::template evaluate<Handle::projectIncrement>(e); }
        constexpr Expression &operator-=(E const &other) {
            this->owner -= Handle::template evaluate<Handle::projectIncrement>(other);
            return *this;
        }
        template <class T>
            requires requires(Handle h, T const &x) { h.owner *= x; }
        constexpr Expression &operator*=(T const &scalar) {
            this->owner *= scalar;
            return *this;
        }
        template <class T>
            requires requires(Handle h, T const &x) { h.owner /= x; }
        constexpr Expression &operator/=(T const &scalar) {
            this->owner /= scalar;
            return *this;
        }
        template <int, typename... Ts, typename H>
        friend constexpr auto makeExpression(H &&handle, std::tuple<Ts...>);

    private:
        constexpr Expression(Handle &&handle)
          : base_type(std::forward<Handle>(handle)) {}
    };

    template <int dimension, typename Handle, typename... Tags>
    constexpr auto operator+(Expression<dimension, Handle, Tags...> tensor) {
        return tensor;
    }

    template <int dimension, typename Handle, typename... Tags>
    constexpr auto operator-(Expression<dimension, Handle, Tags...> tensor) {
        return makeExpression<dimension, Tags...>(
            [tensor]<typename... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                return -tensor.template operator()<Ts...>(idx);
            });
    }

    template <int dimension, typename HandleA, typename HandleB, typename... TagsA,
        typename... TagsB>
    constexpr auto operator+(Expression<dimension, HandleA, TagsA...> tensorA,
        Expression<dimension, HandleB, TagsB...> tensorB)
        requires(same<TagsA...>(std::tuple<TagsB...>{}))
    {
        return makeExpression<dimension, TagsA...>(
            [tensorA, tensorB]<typename... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                return tensorA.template operator()<Ts...>(idx) +
                    tensorB.template operator()<Ts...>(idx);
            });
    }

    template <int dimension, typename HandleA, typename HandleB, typename... TagsA,
        typename... TagsB>
    constexpr auto operator-(Expression<dimension, HandleA, TagsA...> tensorA,
        Expression<dimension, HandleB, TagsB...> tensorB)
        requires(same<TagsA...>(std::tuple<TagsB...>{}))
    {
        return makeExpression<dimension, TagsA...>(
            [tensorA, tensorB]<typename... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                return tensorA.template operator()<Ts...>(idx) -
                    tensorB.template operator()<Ts...>(idx);
            });
    }

    template <int dimension, typename HandleA, typename HandleB, typename... TagsA,
        typename... TagsB>
    constexpr auto operator*(Expression<dimension, HandleA, TagsA...> tensorA,
        Expression<dimension, HandleB, TagsB...> tensorB)
        requires(valid<TagsA..., TagsB...>())
    {
        return makeExpression<dimension, TagsA..., TagsB...>(
            [tensorA, tensorB]<typename... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                return tensorA.template operator()<Ts...>(idx) *
                    tensorB.template operator()<Ts...>(idx);
            });
    }

    template <int dimension, typename... Tags, typename Handle>
    constexpr auto makeExpression(Handle &&handle, std::tuple<Tags...>) {
        static_assert(valid<Tags...>(), "Invalid contraction or mixed index conventions");
        constexpr auto dummyTags = dummies<Tags...>(std::tuple<Tags...>{});
        constexpr auto dummyCount = std::tuple_size_v<decltype(dummyTags)>;
        if constexpr (dummyCount == 0) {
            return Expression<dimension, std::remove_cvref_t<Handle>, Tags...>(
                std::forward<Handle>(handle));
        } else {
            return []<typename... Frees, typename... Dummies>(
                       auto &&handle, std::tuple<Frees...>, std::tuple<Dummies...>) {
                auto summationHandle = [handle = std::forward<Handle>(handle)]<typename... Ts>(
                                           std::tuple<Slot<Ts>...> const &freeIdx) {
                    auto const sum = [&](auto const &self, std::integral auto... dummyIdx) {
                        if constexpr (sizeof...(dummyIdx) == sizeof...(Dummies)) {
                            return handle(
                                std::tuple_cat(std::tuple(std::get<Slot<Key<Frees>>>(freeIdx)...),
                                    std::tuple(Slot<Key<Dummies>>(dummyIdx))...));
                        } else {
                            return [&]<size_t... I>(std::index_sequence<I...>) {
                                return (self(self, dummyIdx..., I) + ...);
                            }(std::make_index_sequence<dimension>{});
                        }
                    };
                    return sum(sum);
                };
                return Expression<dimension, decltype(summationHandle), Frees...>(
                    std::move(summationHandle));
            }(std::forward<Handle>(handle), free<Tags...>(), dummyTags);
        }
    }

    template <class>
    inline constexpr bool scalarTensor = false;

    template <class S>
    concept Scalar = std::is_arithmetic_v<S> || IsAutoExpand<S>::value || scalarTensor<S>;

    template <int D, class F, class... Tags, Scalar S>
        requires requires(typename Expression<D, F, Tags...>::value_type x, S s) { x * s; }
    constexpr auto operator*(Expression<D, F, Tags...> expr, S scalar) {
        return makeExpression<D, Tags...>(
            [expr, scalar]<class... Ts>(
                std::tuple<Slot<Ts>...> const &idx) { return expr(idx) * scalar; });
    }
    template <int D, class F, class... Tags, Scalar S>
        requires requires(typename Expression<D, F, Tags...>::value_type x, S s) { x * s; }
    constexpr auto operator*(S scalar, Expression<D, F, Tags...> expr) {
        return expr * scalar;
    }
    template <int D, class F, class... Tags, Scalar S>
        requires requires(typename Expression<D, F, Tags...>::value_type x, S s) { x / s; }
    constexpr auto operator/(Expression<D, F, Tags...> expr, S scalar) {
        return makeExpression<D, Tags...>(
            [expr, scalar]<class... Ts>(
                std::tuple<Slot<Ts>...> const &idx) { return expr(idx) / scalar; });
    }

    template <bool Left, char X, char Y, char... Rest, int D, class F, class... Tags>
    constexpr auto deltaProduct(Delta<X, Y, Rest...> symbol, Expression<D, F, Tags...> expr) {
        using A = SymbolIndex<X>;
        using B = SymbolIndex<Y>;
        if constexpr (sizeof...(Rest) == 0 && std::same_as<Key<A>, Key<B>>) {
            return expr * D;
        } else if constexpr (sizeof...(Rest) == 0 && (count<A, Tags...>() || count<B, Tags...>())) {
            // Substitute the surviving coordinate. If both labels contract, one trace remains.
            using From = std::conditional_t<count<A, Tags...>() != 0, A, B>;
            using To = std::conditional_t<std::same_as<From, A>, B, A>;
            auto read = [expr]<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                auto coordinate = [&]<class Tag>() {
                    using Source = std::conditional_t<std::same_as<Key<Tag>, Key<From>>, To, Tag>;
                    return Slot<Key<Tag>>(std::get<Slot<Key<Source>>>(idx));
                };
                return expr(std::tuple{coordinate.template operator()<Tags>()...});
            };
            constexpr auto remaining = free<From, Tags...>();
            if constexpr (Left) {
                return makeExpression<D>(
                    std::move(read), std::tuple_cat(std::tuple<To>{}, remaining));
            } else {
                return makeExpression<D>(
                    std::move(read), std::tuple_cat(remaining, std::tuple<To>{}));
            }
        } else if constexpr (Left) {
            return bindDelta<D>(symbol) * expr;
        } else {
            return expr * bindDelta<D>(symbol);
        }
    }

    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> &&
            valid(std::tuple_cat(free<SymbolIndex<C>...>(), std::tuple<Tags...>{})))
    constexpr auto operator*(Delta<C...> symbol, Expression<D, F, Tags...> expr) {
        return deltaProduct<true>(symbol, expr);
    }
    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> &&
            valid(std::tuple_cat(free<SymbolIndex<C>...>(), std::tuple<Tags...>{})))
    constexpr auto operator*(Expression<D, F, Tags...> expr, Delta<C...> symbol) {
        return deltaProduct<false>(symbol, expr);
    }

    // Keep the scale until a tensor supplies the dimension and any contracted labels.
    template <class S, char... C>
    struct ScaledDelta {
        S factor;
    };

    template <int D, class S, char... C>
    constexpr auto bindDelta(ScaledDelta<S, C...> symbol) {
        return bindDelta<D>(Delta<C...>{}) * symbol.factor;
    }

    template <Scalar S, char... C>
        requires DeltaLabels<C...>
    constexpr auto operator*(S factor, Delta<C...>) {
        return ScaledDelta<S, C...>{factor};
    }
    template <Scalar S, char... C>
        requires DeltaLabels<C...>
    constexpr auto operator*(Delta<C...> symbol, S factor) {
        return factor * symbol;
    }
    template <class S, char... C, int D, class F, class... Tags>
    constexpr auto operator*(ScaledDelta<S, C...> symbol, Expression<D, F, Tags...> expr)
        requires requires { (Delta<C...>{} * expr) * symbol.factor; }
    {
        return (Delta<C...>{} * expr) * symbol.factor;
    }
    template <class S, char... C, int D, class F, class... Tags>
    constexpr auto operator*(Expression<D, F, Tags...> expr, ScaledDelta<S, C...> symbol)
        requires requires { (expr * Delta<C...>{}) * symbol.factor; }
    {
        return (expr * Delta<C...>{}) * symbol.factor;
    }

    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> && same<Tags...>(free<SymbolIndex<C>...>()))
    constexpr auto operator+(Delta<C...> symbol, Expression<D, F, Tags...> expr) {
        return bindDelta<D>(symbol) + expr;
    }
    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> && same<Tags...>(free<SymbolIndex<C>...>()))
    constexpr auto operator+(Expression<D, F, Tags...> expr, Delta<C...> symbol) {
        return expr + bindDelta<D>(symbol);
    }
    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> && same<Tags...>(free<SymbolIndex<C>...>()))
    constexpr auto operator-(Delta<C...> symbol, Expression<D, F, Tags...> expr) {
        return bindDelta<D>(symbol) - expr;
    }
    template <char... C, int D, class F, class... Tags>
        requires(DeltaLabels<C...> && same<Tags...>(free<SymbolIndex<C>...>()))
    constexpr auto operator-(Expression<D, F, Tags...> expr, Delta<C...> symbol) {
        return expr - bindDelta<D>(symbol);
    }

    template <class E, bool Project>
    struct Conversion {
        E source;
    };

    template <class>
    inline constexpr bool indexedSource = false;
    template <int D, class F, class... Tags>
    inline constexpr bool indexedSource<Expression<D, F, Tags...>> = true;
    template <class E, bool Project>
    inline constexpr bool indexedSource<Conversion<E, Project>> = true;
    template <char... C>
    inline constexpr bool indexedSource<Delta<C...>> = true;
    template <class S, char... C>
    inline constexpr bool indexedSource<ScaledDelta<S, C...>> = true;

    template <class S, size_t D, size_t R, class Symmetry>
    struct Storage {
        static_assert(Symmetry::rank == R, "Symmetry rank must match tensor rank");
        using Map = typename Symmetry::template layout<D>;
        using Space = typename Map::space;
        static constexpr size_t size = Map::size;
        std::array<S, size> data{};

        constexpr S read(Position pos) const {
            if (!pos.sign) {
                return S{};
            }
            auto const &map = Map::tables.reconstruction;
            size_t const first = map.offsets[pos.index];
            if (first + 1 == map.offsets[pos.index + 1] && map.divisors[pos.index] == 1) {
                if (map.weights[first] == pos.sign) {
                    return data[map.columns[first]];
                }
                if (map.weights[first] == -pos.sign) {
                    return -data[map.columns[first]];
                }
            }
            auto const value =
                map.template apply<S>(pos.index, [&](size_t slot) { return data[slot]; });
            return pos.sign == 1 ? value : -value;
        }

        // A single signed storage column can be updated through any of its aliases.
        static constexpr Position component(Position pos) {
            auto const &map = Map::tables.reconstruction;
            size_t const first = map.offsets[pos.index];
            if (!pos.sign || first == map.offsets[pos.index + 1]) {
                return {0, 0};
            }
            if (first + 1 != map.offsets[pos.index + 1] || map.divisors[pos.index] != 1 ||
                (map.weights[first] != 1 && map.weights[first] != -1)) {
                throw std::logic_error("Cannot write a dependent tensor component");
            }
            return {map.columns[first], pos.sign * int(map.weights[first])};
        }

        struct Reference {
            using value_type = S;
            Storage &owner;
            Position pos;
            constexpr operator S() const {
                return owner.read(pos);
            }
            constexpr Reference &operator=(Reference const &other) {
                return *this = static_cast<S>(other);
            }
            constexpr Reference &operator=(S value) {
                auto const slot = component(pos);
                if (!slot.sign) {
                    throw std::logic_error("Cannot write a zero tensor component");
                }
                owner.data[slot.index] = slot.sign == 1 ? value : -value;
                return *this;
            }
            constexpr Reference &operator+=(auto const &x) {
                S value = *this;
                value += x;
                return *this = value;
            }
            constexpr Reference &operator-=(auto const &x) {
                S value = *this;
                value -= x;
                return *this = value;
            }
            constexpr Reference &operator*=(auto const &x) {
                S value = *this;
                value *= x;
                return *this = value;
            }
            constexpr Reference &operator/=(auto const &x) {
                S value = *this;
                value /= x;
                return *this = value;
            }
        };
        constexpr auto access(auto const &idx) {
            return Reference{*this, Space::encode(idx)};
        }
        constexpr S access(auto const &idx) const {
            return read(Space::encode(idx));
        }

        template <class E, bool Project>
        constexpr void load(Conversion<E, Project> const &input) {
            auto const &t = Map::tables;
            if constexpr (!Project) {
                for (size_t p = 0; p < size; ++p) {
                    data[p] = input.source.value(Space::decode(t.independent[p]));
                }
            } else {
                auto const sample = [&](size_t col) {
                    return Space::template sample<S>(input.source, col);
                };
                auto const project = [&](auto const &read) {
                    for (size_t p = 0; p < size; ++p) {
                        data[p] = t.projection.template apply<S>(p, read);
                    }
                };
                // Avoid recomputing the eight permutations of a curvature component.
                if constexpr (!std::is_same_v<Space, Full<D, R>> &&
                    Map::dimensions.project.entries > Space::size) {
                    std::array<S, Space::size> pairs;
                    for (size_t col = 0; col < Space::size; ++col) {
                        pairs[col] = sample(col);
                    }
                    project([&](size_t col) { return pairs[col]; });
                } else {
                    project(sample);
                }
            }
        }
    };

    template <class S, size_t D, size_t R>
    struct Storage<S, D, R, void> {
        static constexpr size_t size = power(D, R);
        std::array<S, size> data{};
        constexpr S &access(auto const &idx) {
            return data[Full<D, R>::encode(idx).index];
        }
        constexpr S const &access(auto const &idx) const {
            return data[Full<D, R>::encode(idx).index];
        }
    };

    // Compare the reconstructed components, so normalization and label spelling do not
    // matter. In 2D, even an unrestricted trace-free matrix has three independent entries.
    template <size_t D, class Symmetry>
    consteval bool fullSymmetric() {
        if constexpr (std::is_void_v<Symmetry>) {
            return false;
        } else {
            using Map = typename Symmetry::template layout<D>;
            if constexpr (!std::same_as<typename Map::space, Full<D, 2>> ||
                Map::size != D * (D + 1) / 2 || Map::dimensions.read.entries != D * D) {
                return false;
            } else {
                auto const &m = Map::tables.reconstruction;
                for (size_t p = 0; p < D * D; ++p) {
                    if (m.offsets[p] != p || m.weights[p] != 1 || m.divisors[p] != 1 ||
                        m.columns[p] != m.columns[(p % D) * D + p / D]) {
                        return false;
                    }
                }
                return true;
            }
        }
    }
}    // namespace tensor_detail

/// Alternating symbol with positive orientation for (0, 1, ..., D-1).
struct LevitaCita {
    template <char... C>
        requires(sizeof...(C) > 0 && tensor_detail::valid<tensor_detail::SymbolIndex<C>...>() &&
            ((tensor_detail::Label<tensor_detail::SymbolIndex<C>>::upper && ...) ||
                (!tensor_detail::Label<tensor_detail::SymbolIndex<C>>::upper && ...)))
    constexpr auto operator()(TensorIndices::Index<C>...) const {
        using namespace tensor_detail;
        return makeExpression<sizeof...(C), SymbolIndex<C>...>(
            []<class... Ts>(std::tuple<Slot<Ts>...> const &idx) {
                return permutationSign(
                    std::array{int(std::get<Slot<Key<SymbolIndex<C>>>>(idx))...});
            });
    }

    template <std::integral... T>
        requires(sizeof...(T) > 0)
    constexpr int operator()(T... coordinates) const {
        if (((std::uintmax_t(coordinates) >= sizeof...(T)) || ...)) {
            return 0;
        }
        return tensor_detail::permutationSign(std::array{int(coordinates)...});
    }
};

template <class E>
constexpr auto assumeSymmetry(E expression) {
    return tensor_detail::Conversion<E, false>{expression};
}
template <class E>
constexpr auto enforceSymmetry(E expression) {
    return tensor_detail::Conversion<E, true>{expression};
}

template <class S, int D, auto Shape, class Symmetry = void>
    requires(D > 0 && tensor_detail::rankOf(Shape) >= 0 &&
        tensor_detail::compatibleSymmetry<D, Shape, Symmetry>())
class Tensor : private tensor_detail::Storage<S, D, tensor_detail::rankOf(Shape), Symmetry> {
    static constexpr int R = tensor_detail::rankOf(Shape);
    template <class Tag>
    using Bound =
        std::conditional_t<std::integral<decltype(Shape)>, Tag, tensor_detail::Directed<Tag>>;
    template <class... Tags>
    static consteval bool accepts() {
        return (!std::integral<Tags> && ...) && tensor_detail::matches<Shape, Bound<Tags>...>() &&
            tensor_detail::valid<Bound<Tags>...>();
    }
    using Base = tensor_detail::Storage<S, D, R, Symmetry>;
    static constexpr bool dense = std::is_void_v<Symmetry>;
    template <class Owner, class... Tags>
    struct Indexed {
        Owner owner;
        static constexpr bool projectIncrement = !dense && !std::is_integral_v<S>;

        template <class... Ts>
        constexpr decltype(auto) operator()(
            std::tuple<tensor_detail::Slot<Ts>...> const &idx) const {
            using namespace tensor_detail;
            if constexpr (dense) {
                return owner[int(std::get<Slot<Key<Tags>>>(idx))...];
            } else {
                return std::as_const(owner)[int(std::get<Slot<Key<Tags>>>(idx))...];
            }
        }

        // Read in destination label order before projection or any aliased writes.
        template <bool Project, class F, class... Other>
            requires(tensor_detail::same<Tags...>(std::tuple<Other...>{}))
        static constexpr auto evaluate(tensor_detail::Expression<D, F, Other...> const &expr) {
            auto const ordered = tensor_detail::makeExpression<D, Tags...>(
                [&expr](auto const &idx) { return expr(idx); });
            if constexpr (sizeof...(Tags) != R) {
                using Buffer = Tensor<S, D, tensor_detail::expressionShape<Tags...>()>;
                return tensor_detail::Conversion<Buffer, Project>{ordered};
            } else if constexpr (Project) {
                return Tensor(enforceSymmetry(ordered));
            } else {
                return Tensor(ordered);
            }
        }

        template <bool Project, class Symbol>
            requires requires(Symbol s) { evaluate<Project>(tensor_detail::bindDelta<D>(s)); }
        static constexpr auto evaluate(Symbol const &symbol) {
            return evaluate<Project>(tensor_detail::bindDelta<D>(symbol));
        }

        template <bool, class E, bool Project>
            requires(!dense && (!Project || projectIncrement) &&
                requires(E const &e) { evaluate<Project>(e); })
        static constexpr auto evaluate(tensor_detail::Conversion<E, Project> const &input) {
            return evaluate<Project>(input.source);
        }
    };

    // An implicit converting constructor must not discard the free labels on assignment.
    template <class E>
    static constexpr bool needsIndices = R > 0 && tensor_detail::indexedSource<E>;

    // Evaluate rank-zero expressions and component proxies before changing any entry.
    template <class T>
    static constexpr auto scaleFactor(T const &scalar) {
        if constexpr (requires { static_cast<typename T::value_type>(scalar); }) {
            return static_cast<typename T::value_type>(scalar);
        } else {
            return scalar;
        }
    }
    static constexpr auto coordinates(std::integral auto... args) {
        std::array<size_t, R> idx{static_cast<size_t>(args)...};
#ifndef NDEBUG
        for (auto x : idx) {
            if (x >= D) {
                throw std::out_of_range("Tensor coordinate out of bounds");
            }
        }
#endif
        return idx;
    }

    template <class... Args>
    static consteval auto sliceLabels() {
        return std::tuple_cat(
            std::conditional_t<std::integral<Args>, std::tuple<>, std::tuple<Bound<Args>>>{}...);
    }
    template <class... Args>
    static consteval bool acceptsSlice() {
        if constexpr (sizeof...(Args) != R || (std::integral<Args> && ...) ||
            (!std::integral<Args> && ...)) {
            return false;
        } else {
            size_t slot = 0;
            auto const matchesSlot = [&]<class Arg>() {
                size_t const p = slot++;
                if constexpr (std::integral<Arg>) {
                    return true;
                } else if constexpr (std::integral<decltype(Shape)>) {
                    return std::is_class_v<Arg>;
                } else if constexpr (tensor_detail::Label<Bound<Arg>>::directed) {
                    return Shape.slots[p] == tensor_detail::Label<Bound<Arg>>::variance;
                } else {
                    return false;
                }
            };
            return (matchesSlot.template operator()<Args>() && ...) &&
                tensor_detail::valid(sliceLabels<Args...>());
        }
    }

    template <class Self, class... Args>
    struct Slice {
        static constexpr size_t rank = (size_t(!std::integral<Args>) + ...);
        using Space = tensor_detail::Full<D, rank>;
        Self &tensor;
        std::tuple<Args...> args;

        constexpr auto expand(typename Space::Coordinates const &free) const {
            size_t p = 0;
            auto const coordinate = [&]<class Arg>(Arg arg) -> size_t {
                if constexpr (std::integral<Arg>) {
                    return size_t(arg);
                } else {
                    return free[p++];
                }
            };
            return std::apply([&](auto... arg) {
                return std::array<size_t, R>{coordinate(arg)...};
            }, args);
        }
        constexpr decltype(auto) operator[](std::integral auto... free) const {
            auto const idx = expand({size_t(free)...});
            if constexpr (dense) {
                return tensor.access(idx);
            } else {
                return std::as_const(tensor).access(idx);
            }
        }

        template <bool Project, class Read, class Update>
        constexpr void update(Read read, Update apply) const {
            if constexpr (dense) {
                for (size_t p = 0; p < Space::size; ++p) {
                    apply(tensor.access(expand(Space::decode(p))), read(p));
                }
            } else {
                // Group signed aliases inside the slice before changing any component.
                // A link is a signed one-based slice offset, with zero marking the end.
                using Link = std::conditional_t<(Space::size <= 127), int8_t, std::ptrdiff_t>;
                std::array<Link, Base::size> first{};
                std::array<Link, Project ? Space::size : 0> next;
                for (size_t p = Space::size; p-- > 0;) {
                    auto const slot = Base::component(Base::Space::encode(expand(Space::decode(p))));
                    if (!slot.sign) {
                        continue;
                    }
                    if constexpr (Project) {
                        next[p] = first[slot.index];
                    }
                    first[slot.index] = Link(slot.sign * std::ptrdiff_t(p + 1));
                }
                auto const offset = [](Link link) { return size_t(link > 0 ? link : -link) - 1; };
                for (auto head : first) {
                    if (!head) {
                        continue;
                    }
                    auto const p = offset(head);
                    auto value = read(p);
                    if constexpr (Project) {
                        size_t count = 1;
                        for (auto link = next[p]; link; link = next[offset(link)]) {
                            auto const term = read(offset(link));
                            value += (link < 0) == (head < 0) ? term : -term;
                            ++count;
                        }
                        if (count > 1) {
                            value /= static_cast<S>(count);
                        }
                    }
                    auto target = tensor.access(expand(Space::decode(p)));
                    apply(target, value);
                }
            }
        }
        template <class E, bool Project>
        constexpr void operator=(tensor_detail::Conversion<E, Project> const &rhs) {
            update<Project>([&](size_t p) { return rhs.source.begin()[p]; },
                [](auto &x, S const &y) { x = y; });
        }
        template <class E, bool Project>
        constexpr void operator+=(tensor_detail::Conversion<E, Project> const &rhs) {
            update<Project>([&](size_t p) { return rhs.source.begin()[p]; },
                [](auto &x, S const &y) { x += y; });
        }
        template <class E, bool Project>
        constexpr void operator-=(tensor_detail::Conversion<E, Project> const &rhs) {
            update<Project>([&](size_t p) { return rhs.source.begin()[p]; },
                [](auto &x, S const &y) { x -= y; });
        }
        template <class T>
            requires requires(S &x, T const &factor) { x *= factor; }
        constexpr void operator*=(T const &scalar) {
            auto const factor = scaleFactor(scalar);
            update<false>([&](size_t) { return factor; },
                [](auto &x, auto const &y) { x *= y; });
        }
        template <class T>
            requires requires(S &x, T const &factor) { x /= factor; }
        constexpr void operator/=(T const &scalar) {
            auto const factor = scaleFactor(scalar);
            update<false>([&](size_t) { return factor; },
                [](auto &x, auto const &y) { x /= y; });
        }
    };

    template <class Self, class... Args>
    static constexpr auto slice(Self &tensor, Args... args) {
        using namespace tensor_detail;
        Slice<Self, Args...> view{tensor, {args...}};
#ifndef NDEBUG
        for (auto x : view.expand({})) {
            if (x >= D) {
                throw std::out_of_range("Tensor coordinate out of bounds");
            }
        }
#endif
        return [&]<class... Tags>(std::tuple<Tags...>) {
            if constexpr (std::is_const_v<Self>) {
                return makeExpression<D, Tags...>(
                    [view]<class... Other>(std::tuple<Slot<Other>...> const &idx) -> decltype(auto) {
                        return view[int(std::get<Slot<Key<Tags>>>(idx))...];
                    });
            } else {
                return makeExpression<D, Tags...>(Indexed<decltype(view), Tags...>{view});
            }
        }(sliceLabels<Args...>());
    }

public:
    using value_type = S;
    static constexpr int dimension = D;
    static constexpr int rank = R;
    static constexpr auto shape = Shape;
    static constexpr auto valence = tensor_detail::valenceOf<Shape>();
    using Base::size;
    constexpr Tensor() = default;
    constexpr Tensor(S const &value)
        requires(R == 0 && dense)
      : Base{{value}} {}

    /// Import components in the variance specified by the destination tensor.
    template <class Derived>
    explicit constexpr Tensor(Vector<S, D, Derived> const &v)
        requires(R == 1 && dense)
    {
        for (int p = 0; p < D; ++p) {
            this->data[p] = v[p];
        }
    }

    explicit constexpr operator Vector<S, D, void>() const
        requires(R == 1)
    {
        Vector<S, D, void> result;
        for (int p = 0; p < D; ++p) {
            result[p] = (*this)[p];
        }
        return result;
    }

    template <class M>
        requires(R == 2 &&
            ((dense && std::same_as<M, Matrix<S, D, D>>) ||
                (std::same_as<M, SymmetricMatrix<S, D>> &&
                    (dense || tensor_detail::fullSymmetric<D, Symmetry>()))))
    explicit constexpr Tensor(M const &matrix) {
        auto next = begin();
        for (int row = 0; row < D; ++row) {
            for (int col = dense ? 0 : row; col < D; ++col) {
                *next++ = matrix(row, col);
            }
        }
    }

    /// Expand dependent components when exporting a compact tensor to a dense matrix.
    explicit constexpr operator Matrix<S, D, D>() const
        requires(R == 2)
    {
        Matrix<S, D, D> result;
        for (int row = 0; row < D; ++row) {
            for (int col = 0; col < D; ++col) {
                result(row, col) = (*this)[row, col];
            }
        }
        return result;
    }

    explicit constexpr operator SymmetricMatrix<S, D>() const
        requires(R == 2 && tensor_detail::fullSymmetric<D, Symmetry>())
    {
        SymmetricMatrix<S, D> result;
        auto next = begin();
        for (int row = 0; row < D; ++row) {
            for (int col = row; col < D; ++col) {
                result(row, col) = *next++;
            }
        }
        return result;
    }

    template <class E, bool Project>
        requires(!dense && E::dimension == D && E::template matchesShape<Shape> &&
            (!Project || !std::is_integral_v<S>) )
    constexpr Tensor(tensor_detail::Conversion<E, Project> const &input) {
        this->load(input);
    }
    template <class Symbol>
        requires requires(Symbol s) {
            requires decltype(tensor_detail::bindDelta<D>(s))::template matchesShape<Shape>;
        }
    constexpr Tensor(Symbol symbol)
      : Tensor(tensor_detail::bindDelta<D>(symbol)) {}
    template <class F, class... Tags>
        requires(tensor_detail::matches<Shape, Tags...>())
    constexpr Tensor(tensor_detail::Expression<D, F, Tags...> const &expr) {
        if constexpr (dense) {
            for (size_t p = 0; p < size; ++p) {
                this->data[p] = expr.value(tensor_detail::Full<D, R>::decode(p));
            }
        } else {
            this->load(tensor_detail::Conversion<decltype(expr), false>{expr});
        }
    }

    constexpr Tensor &operator+=(Tensor const &other) {
        for (size_t p = 0; p < size; ++p) {
            this->data[p] += other.data[p];
        }
        return *this;
    }
    constexpr Tensor &operator-=(Tensor const &other) {
        for (size_t p = 0; p < size; ++p) {
            this->data[p] -= other.data[p];
        }
        return *this;
    }

    template <class T>
        requires(R == 0 && dense && requires(S &x, T const &y) { x += y; })
    constexpr Tensor &operator+=(T const &value) {
        this->data[0] += value;
        return *this;
    }
    template <class T>
        requires(R == 0 && dense && requires(S &x, T const &y) { x -= y; })
    constexpr Tensor &operator-=(T const &value) {
        this->data[0] -= value;
        return *this;
    }

    template <class E>
        requires needsIndices<E>
    Tensor &operator=(E const &) = delete;
    template <class E>
        requires needsIndices<E>
    Tensor &operator+=(E const &) = delete;
    template <class E>
        requires needsIndices<E>
    Tensor &operator-=(E const &) = delete;

    template <class T>
        requires requires(S &x, T const &factor) { x *= factor; }
    constexpr Tensor &operator*=(T const &scalar) {
        auto const factor = scaleFactor(scalar);
        for (auto &x : this->data) {
            x *= factor;
        }
        return *this;
    }
    template <class T>
        requires requires(S &x, T const &factor) { x /= factor; }
    constexpr Tensor &operator/=(T const &scalar) {
        auto const factor = scaleFactor(scalar);
        for (auto &x : this->data) {
            x /= factor;
        }
        return *this;
    }

    constexpr auto begin() {
        return this->data.begin();
    }
    constexpr auto end() {
        return this->data.end();
    }
    constexpr auto begin() const {
        return this->data.begin();
    }
    constexpr auto end() const {
        return this->data.end();
    }

    constexpr decltype(auto) operator[](std::integral auto... idx) &
        requires(sizeof...(idx) == R)
    {
        return this->access(coordinates(idx...));
    }
    constexpr decltype(auto) operator[](std::integral auto... idx) const &
        requires(sizeof...(idx) == R)
    {
        return this->access(coordinates(idx...));
    }
    constexpr decltype(auto) operator()(std::integral auto... idx) &
        requires(sizeof...(idx) == R)
    {
        return (*this)[idx...];
    }
    constexpr decltype(auto) operator()(std::integral auto... idx) const &
        requires(sizeof...(idx) == R)
    {
        return (*this)[idx...];
    }

    constexpr S operator[](std::integral auto... idx) const &&
        requires(sizeof...(idx) == R)
    {
        return this->access(coordinates(idx...));
    }
    constexpr S operator()(std::integral auto... idx) const &&
        requires(sizeof...(idx) == R)
    {
        return (*this)[idx...];
    }

    template <class... Tags>
        requires(R > 0 && accepts<Tags...>())
    constexpr auto operator()(Tags...) & {
        return tensor_detail::makeExpression<D, Bound<Tags>...>(
            Indexed<Tensor &, Bound<Tags>...>{*this});
    }
    template <class... Tags>
        requires(R > 0 && accepts<Tags...>())
    constexpr auto operator()(Tags...) const & {
        using namespace tensor_detail;
        return makeExpression<D, Bound<Tags>...>(
            [this]<class... Other>(std::tuple<Slot<Other>...> const &idx) -> decltype(auto) {
                return (*this)[static_cast<int>(std::get<Slot<Key<Bound<Tags>>>>(idx))...];
            });
    }
    template <class... Args>
        requires(acceptsSlice<Args...>())
    constexpr auto operator()(Args... args) & {
        return slice(*this, args...);
    }
    template <class... Args>
        requires(acceptsSlice<Args...>())
    constexpr auto operator()(Args... args) const & {
        return slice(*this, args...);
    }
    template <class... Tags>
        requires(R > 0 && (!std::integral<Tags> || ...))
    auto operator()(Tags...) const && = delete;
    constexpr operator S &() &
        requires(R == 0 && dense)
    {
        return this->data[0];
    }
    constexpr operator S const &() const &
        requires(R == 0 && dense)
    {
        return this->data[0];
    }
    constexpr operator S() const &
        requires(R == 0 && !dense)
    {
        return (*this)[];
    }
    constexpr operator S() const &&
        requires(R == 0)
    {
        return (*this)[];
    }
};

namespace tensor_detail {
    template <class S, int D, auto Shape, class Symmetry>
    inline constexpr bool scalarTensor<Tensor<S, D, Shape, Symmetry>> =
        rankOf(Shape) == 0 && Scalar<S>;
}

template <int D, class F, class... Tags>
Tensor(tensor_detail::Expression<D, F, Tags...> const &)
    -> Tensor<typename tensor_detail::Expression<D, F, Tags...>::value_type, D,
        tensor_detail::expressionShape<Tags...>()>;

template <class S, int D, class Derived>
Tensor(Vector<S, D, Derived> const &) -> Tensor<S, D, 1>;
template <class S, int D>
Tensor(Matrix<S, D, D> const &) -> Tensor<S, D, 2>;
template <class S, int D>
Tensor(SymmetricMatrix<S, D> const &) -> Tensor<S, D, 2, tensor_detail::Symmetric>;

namespace tensor_detail {
    template <auto Shape>
    consteval auto borderShape(size_t slot) {
        if constexpr (std::integral<decltype(Shape)>) {
            return 1;
        } else {
            return Variances{Shape.slots[slot]};
        }
    }

    template <auto Block, auto Edge>
    consteval bool matchesBorder(size_t slot) {
        if constexpr (rankOf(Block) != 2 || rankOf(Edge) != 1) {
            return false;
        } else if constexpr (std::integral<decltype(Block)> || std::integral<decltype(Edge)>) {
            return std::integral<decltype(Block)> && std::integral<decltype(Edge)>;
        } else {
            return Block.slots[slot] == Edge.slots[0];
        }
    }
}    // namespace tensor_detail

/// Prepend one component while retaining the vector's index variance.
template <class S, int D, auto Shape, class Symmetry>
    requires(tensor_detail::rankOf(Shape) == 1)
constexpr auto composeTensor(
    std::type_identity_t<S> const &first, Tensor<S, D, Shape, Symmetry> const &tail) {
    Tensor<S, D + 1, Shape> result;
    result[0] = first;
    for (int p = 0; p < D; ++p) {
        result[p + 1] = tail[p];
    }
    return result;
}

/// Add a leading row and column. The row carries slot 1 and the column carries slot 0.
template <class S, int D, auto Row, class R, auto Column, class C, auto Shape, class Symmetry>
    requires(tensor_detail::matchesBorder<Shape, Row>(1) &&
        tensor_detail::matchesBorder<Shape, Column>(0))
constexpr auto composeTensor(std::type_identity_t<S> const &corner, Tensor<S, D, Row, R> const &row,
    Tensor<S, D, Column, C> const &column, Tensor<S, D, Shape, Symmetry> const &block) {
    Tensor<S, D + 1, Shape> result;
    result[0, 0] = corner;
    for (int p = 0; p < D; ++p) {
        result[0, p + 1] = row[p];
        result[p + 1, 0] = column[p];
        for (int q = 0; q < D; ++q) {
            result[p + 1, q + 1] = block[p, q];
        }
    }
    return result;
}

/// Use the same vector for both borders. Preserve compact storage for a symmetric block.
template <class S, int D, auto Edge, class E, auto Shape, class Symmetry>
    requires(tensor_detail::matchesBorder<Shape, Edge>(0) &&
        tensor_detail::matchesBorder<Shape, Edge>(1))
constexpr auto composeTensor(std::type_identity_t<S> const &corner, Tensor<S, D, Edge, E> const &edge,
    Tensor<S, D, Shape, Symmetry> const &block) {
    if constexpr (tensor_detail::fullSymmetric<D, Symmetry>()) {
        // Upper triangles are packed by row. The old triangle follows the new first row.
        Tensor<S, D + 1, Shape, tensor_detail::Symmetric> result;
        auto next = result.begin();
        *next++ = corner;
        for (int p = 0; p < D; ++p) {
            *next++ = edge[p];
        }
        std::copy(block.begin(), block.end(), next);
        return result;
    } else {
        return composeTensor(corner, edge, edge, block);
    }
}

/// Split off coordinate zero, returning the arguments of composeTensor in order.
template <class S, int D, auto Shape, class Symmetry>
    requires(D > 1 && tensor_detail::rankOf(Shape) == 1)
constexpr auto decomposeTensor(Tensor<S, D, Shape, Symmetry> const &input) {
    std::tuple<S, Tensor<S, D - 1, Shape>> result;
    auto &[first, tail] = result;
    first = input[0];
    for (int p = 1; p < D; ++p) {
        tail[p - 1] = input[p];
    }
    return result;
}

/// A symmetric tensor has one shared border. Otherwise keep the row and column separately.
template <class S, int D, auto Shape, class Symmetry>
    requires(D > 1 && tensor_detail::rankOf(Shape) == 2)
constexpr auto decomposeTensor(Tensor<S, D, Shape, Symmetry> const &input) {
    using Row = Tensor<S, D - 1, tensor_detail::borderShape<Shape>(1)>;
    if constexpr (tensor_detail::fullSymmetric<D, Symmetry>()) {
        std::tuple<S, Row, Tensor<S, D - 1, Shape, tensor_detail::Symmetric>> result;
        auto &[corner, edge, block] = result;
        // The packed upper triangle starts with the entire first row.
        corner = *input.begin();
        std::copy_n(input.begin() + 1, D - 1, edge.begin());
        std::copy(input.begin() + D, input.end(), block.begin());
        return result;
    } else {
        using Column = Tensor<S, D - 1, tensor_detail::borderShape<Shape>(0)>;
        std::tuple<S, Row, Column, Tensor<S, D - 1, Shape>> result;
        auto &[corner, row, column, block] = result;
        corner = input[0, 0];
        for (int p = 1; p < D; ++p) {
            row[p - 1] = input[0, p];
            column[p - 1] = input[p, 0];
            for (int q = 1; q < D; ++q) {
                block[p - 1, q - 1] = input[p, q];
            }
        }
        return result;
    }
}

}    // namespace mathlib
