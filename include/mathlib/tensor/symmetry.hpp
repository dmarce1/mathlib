// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace mathlib {

using std::size_t;

namespace TensorIndices {
    template <char C>
    using Index = std::integral_constant<char, C>;
    inline constexpr Index<'i'> i{};
    inline constexpr Index<'j'> j{};
    inline constexpr Index<'k'> k{};
    inline constexpr Index<'l'> l{};
    inline constexpr Index<'m'> m{};
    inline constexpr Index<'n'> n{};
    inline constexpr Index<'I'> I{};
    inline constexpr Index<'J'> J{};
    inline constexpr Index<'K'> K{};
    inline constexpr Index<'L'> L{};
    inline constexpr Index<'M'> M{};
    inline constexpr Index<'N'> N{};
}    // namespace TensorIndices

namespace tensor_detail {
    constexpr size_t power(size_t d, size_t r) {
        size_t size = 1;
        for (size_t p = 0; p < r; ++p) {
            size *= d;
        }
        return size;
    }

    // All elimination is performed during constant evaluation, including the zero tests.
    struct Fraction {
        int64_t n, d;
        constexpr Fraction(int64_t a = 0, int64_t b = 1)
          : n(a)
          , d(b) {
            if (!b) {
                throw "Zero denominator in symmetry expression";
            }
            if (b == 1) {
                return;
            }
            auto const g = std::gcd(a, b) * (b < 0 ? -1 : 1);
            n /= g;
            d /= g;
        }
        constexpr bool operator==(Fraction const &) const = default;
        constexpr Fraction operator+(Fraction b) const {
            return {n * b.d + b.n * d, d * b.d};
        }
        constexpr Fraction operator*(Fraction b) const {
            return {n * b.n, d * b.d};
        }
        constexpr Fraction operator/(Fraction b) const {
            return {n * b.d, d * b.n};
        }
    };

    // A term maps input slots to free labels or trace pairs. Each delta restores two free slots.
    template <size_t R>
    struct Term {
        std::array<char, R> slots;
        std::array<char, R> deltas{};
        size_t used = 0;
        Fraction factor = 1;

        constexpr auto freeLabels() const {
            std::array<char, R> result{};
            size_t count = 0;
            for (auto c : slots) {
                auto const copies = std::count(slots.begin(), slots.end(), c);
                if (copies > 2) {
                    throw "Index occurs more than twice";
                }
                if (copies == 1) {
                    result[count++] = c;
                }
            }
            if (count + used != R) {
                throw "Each trace needs a pair of free delta indices";
            }
            for (size_t p = 0; p < used; ++p) {
                auto const c = deltas[p];
                if (std::count(slots.begin(), slots.end(), c) ||
                    std::count(deltas.begin(), deltas.begin() + p, c)) {
                    throw "Delta indices must be distinct free labels";
                }
                result[count++] = c;
            }
            return result;
        }
    };

    template <size_t R, size_t N>
    struct Form {
        static constexpr size_t rank = R;
        std::array<Term<R>, N> terms;
    };

    template <size_t R, size_t N, size_t M>
    consteval auto operator+(Form<R, N> a, Form<R, M> b) {
        Form<R, N + M> sum{};
        std::copy_n(a.terms.begin(), N, sum.terms.begin());
        std::copy_n(b.terms.begin(), M, sum.terms.begin() + N);
        return sum;
    }

    template <size_t R, size_t N>
    consteval auto operator*(Form<R, N> a, std::integral auto factor) {
        for (auto &t : a.terms) {
            t.factor = t.factor * factor;
        }
        return a;
    }
    template <size_t R, size_t N>
    consteval auto operator*(std::integral auto factor, Form<R, N> a) {
        return a * factor;
    }
    template <size_t R, size_t N>
    consteval auto operator/(Form<R, N> a, std::integral auto divisor) {
        for (auto &t : a.terms) {
            t.factor = t.factor / divisor;
        }
        return a;
    }
    template <size_t R, size_t N, size_t M>
    consteval auto operator-(Form<R, N> a, Form<R, M> b) {
        return a + b * (-1);
    }

    template <char... C>
    struct Delta {};

    template <char X, char Y, size_t R, size_t N>
    consteval auto operator*(Delta<X, Y>, Form<R, N> a) {
        for (auto &t : a.terms) {
            if (t.used + 2 > R) {
                throw "Too many deltas";
            }
            t.deltas[t.used++] = X;
            t.deltas[t.used++] = Y;
        }
        return a;
    }

    struct Entry {
        size_t column;
        Fraction coefficient;
    };
    struct Row : std::vector<Entry> {
        constexpr Fraction atColumn(size_t column) const {
            for (auto const &e : *this) {
                if (e.column == column) {
                    return e.coefficient;
                }
            }
            return 0;
        }
        constexpr void add(size_t column, Fraction c) {
            if (!c.n) {
                return;
            }
            for (auto &e : *this) {
                if (e.column == column) {
                    e.coefficient = e.coefficient + c;
                    if (!e.coefficient.n) {
                        e = back();
                        pop_back();
                    }
                    return;
                }
            }
            push_back({column, c});
        }
        constexpr void addScaled(Row const &row, Fraction factor) {
            if (factor.n) {
                for (auto const &e : row) {
                    add(e.column, e.coefficient * factor);
                }
            }
        }
    };

    struct Position {
        size_t index;
        int sign = 1;
    };

    template <size_t D, size_t R>
    struct Full {
        static constexpr size_t dimension = D;
        static constexpr size_t size = power(D, R);
        using Coordinates = std::array<size_t, R>;
        static constexpr Coordinates decode(size_t value) {
            Coordinates idx{};
            for (size_t p = R; p-- > 0;) {
                idx[p] = value % D;
                value /= D;
            }
            return idx;
        }
        static constexpr Position encode(Coordinates const &idx) {
            size_t in = 0;
            for (auto slot : idx) {
                in = in * D + slot;
            }
            return {in};
        }
        template <class S>
        static constexpr S sample(auto const &source, size_t index) {
            return source.value(decode(index));
        }
    };

    // Coordinates of a symmetric bilinear form on two-forms. Count each unordered
    // pair of bivectors once, including the diagonal.
    template <size_t D, size_t R>
    struct CurvaturePairs {
        static_assert(R == 4 && D >= 2);
        static constexpr size_t dimension = D;
        static constexpr size_t bivectors = D * (D - 1) / 2;
        static constexpr size_t size = bivectors * (bivectors + 1) / 2;
        using Coordinates = std::array<size_t, 4>;
        static constexpr auto representatives = [] {
            std::array<Coordinates, size> result{};
            size_t n = 0;
            for (size_t a = 0; a < D; ++a) {
                for (size_t b = a + 1; b < D; ++b) {
                    for (size_t c = a; c < D; ++c) {
                        for (size_t d = c == a ? b : c + 1; d < D; ++d) {
                            result[n++] = {a, b, c, d};
                        }
                    }
                }
            }
            return result;
        }();
        static constexpr Coordinates decode(size_t i) {
            return representatives[i];
        }
        static constexpr Position encode(Coordinates idx) {
            auto [a, b, c, d] = idx;
            if (a == b || c == d) {
                return {0, 0};
            }
            int const sign = (a < b) == (c < d) ? 1 : -1;
            if (a > b) {
                std::swap(a, b);
            }
            if (c > d) {
                std::swap(c, d);
            }
            size_t p = a * (2 * D - a - 1) / 2 + b - a - 1;
            size_t q = c * (2 * D - c - 1) / 2 + d - c - 1;
            if (p > q) {
                std::swap(p, q);
            }
            return {p * (2 * bivectors - p - 1) / 2 + q, sign};
        }
        template <class S>
        static constexpr S sample(auto const &source, size_t i) {
            auto const [a, b, c, d] = decode(i);
            auto const read = [&](Coordinates const &idx) {
                return static_cast<S>(source.value(idx));
            };
            auto const pair = [&](size_t x, size_t y, size_t z, size_t w) {
                return read({x, y, z, w}) - read({y, x, z, w}) - read({x, y, w, z}) +
                    read({y, x, w, z});
            };
            return (pair(a, b, c, d) + pair(c, d, a, b)) / S{8};
        }
    };

    // Build the map one output component at a time, enumerating only actual trace sums.
    template <class Space, size_t R>
    constexpr void expand(
        std::array<Row, Space::size> &rows, Term<R> const &term, std::array<char, R> labels) {
        constexpr auto D = Space::dimension;
        auto const free = term.freeLabels();
        for (auto c : free) {
            if (std::count(labels.begin(), labels.end(), c) != 1) {
                throw "Mismatched free indices in symmetry";
            }
        }
        std::array<size_t, R> slots{}, pairs{};
        size_t count = R;
        for (size_t p = 0; p < R; ++p) {
            size_t pos = std::find(labels.begin(), labels.end(), term.slots[p]) - labels.begin();
            if (pos == R) {
                size_t const earlier =
                    std::find(term.slots.begin(), term.slots.begin() + p, term.slots[p]) -
                    term.slots.begin();
                pos = earlier == p ? count++ : slots[earlier];
            }
            slots[p] = pos;
        }
        for (size_t p = 0; p < term.used; ++p) {
            pairs[p] = std::find(labels.begin(), labels.end(), term.deltas[p]) - labels.begin();
        }
        for (size_t out = 0; out < rows.size(); ++out) {
            std::array<size_t, R + R / 2> idx{};
            auto const point = Space::decode(out);
            std::copy_n(point.begin(), R, idx.begin());
            bool nonzero = true;
            for (size_t p = 0; p < term.used; p += 2) {
                nonzero &= idx[pairs[p]] == idx[pairs[p + 1]];
            }
            if (!nonzero) {
                continue;
            }
            for (size_t sum = 0; sum < power(D, count - R); ++sum) {
                auto value = sum;
                for (size_t p = R; p < count; ++p) {
                    idx[p] = value % D;
                    value /= D;
                }
                std::array<size_t, R> input{};
                for (size_t p = 0; p < R; ++p) {
                    input[p] = idx[slots[p]];
                }
                auto const in = Space::encode(input);
                if (in.sign) {
                    rows[out].add(in.index, term.factor * in.sign);
                }
            }
        }
    }

    // Accept unnormalized Young symmetrizers as well as projectors. A zero image
    // is legitimate, e.g. a two-form in one dimension.
    template <size_t N>
    constexpr Fraction normalization(std::array<Row, N> const &map) {
        Fraction scale = 0;
        for (auto const &row : map) {
            if (row.empty()) {
                continue;
            }
            Row square;
            for (auto const &e : row) {
                square.addScaled(map[e.column], e.coefficient);
            }
            if (!scale.n) {
                scale = square.atColumn(row.front().column) / row.front().coefficient;
            }
            square.addScaled(row, scale * (-1));
            if (!scale.n || !square.empty()) {
                return 0;
            }
        }
        return scale.n ? scale : Fraction{1};
    }

    template <size_t N>
    struct Reduction {
        std::array<Row, N> projection, reconstruction;
        std::vector<size_t> independent;
    };

    template <class Space, auto Spec>
    constexpr auto reduce() {
        constexpr auto n = Space::size;
        Reduction<n> result{};
        auto &map = result.projection;
        for (auto const &term : Spec.terms) {
            expand<Space>(map, term, Spec.terms[0].freeLabels());
        }
        auto const scale = normalization(map);
        if (!scale.n) {
            throw "Symmetry must satisfy P*P = c*P with c nonzero. Check trace normalization.";
        }

        // Reduce each output row against earlier pivots. Track how to obtain
        // each pivot from the actual stored components, not from abstract basis
        // coefficients. Disjoint sets of slots never visit one another.
        struct Pivot {
            Row residual, coordinates;
        };
        std::array<Pivot, n> pivots{};
        for (size_t out = 0; out < n; ++out) {
            auto &read = result.reconstruction[out];
            auto residual = map[out];
            while (!residual.empty()) {
                auto const lead = *std::min_element(residual.begin(), residual.end(),
                    [](Entry a, Entry b) { return a.column < b.column; });
                auto &pivot = pivots[lead.column];
                if (!pivot.residual.empty()) {
                    residual.addScaled(pivot.residual, lead.coefficient * (-1));
                    read.addScaled(pivot.coordinates, lead.coefficient);
                    continue;
                }
                size_t const k = result.independent.size();
                result.independent.push_back(out);
                auto const reciprocal = Fraction{1} / lead.coefficient;
                pivot.residual = std::move(residual);
                for (auto &e : pivot.residual) {
                    e.coefficient = e.coefficient * reciprocal;
                }
                pivot.coordinates.add(k, reciprocal);
                pivot.coordinates.addScaled(read, reciprocal * (-1));
                read.clear();
                read.add(k, 1);
                if (k != out) {
                    map[k] = std::move(map[out]);
                }
                for (auto &e : map[k]) {
                    e.coefficient = e.coefficient / scale;
                }
                break;
            }
        }
        for (size_t k = result.independent.size(); k < n; ++k) {
            map[k].clear();
        }
        return result;
    }

    // Only the nonzero coefficients and row offsets survive constant evaluation.
    struct Shape {
        size_t entries = 0;
        bool small = true;
    };
    constexpr Shape shape(auto const &rows) {
        Shape result;
        for (auto const &row : rows) {
            result.entries += row.size();
            int64_t d = 1;
            for (auto const &e : row) {
                d = std::lcm(d, e.coefficient.d);
            }
            if (d > 127) {
                result.small = false;
            }
            for (auto const &e : row) {
                auto const weight = e.coefficient.n * (d / e.coefficient.d);
                if (weight < -127 || weight > 127) {
                    result.small = false;
                }
            }
        }
        return result;
    }
    template <size_t N, size_t Rows, Shape Details>
    struct SparseMap {
        static constexpr size_t Count = Details.entries;
        using Weight = std::conditional_t<Details.small, int8_t, int64_t>;
        using Offset = std::conditional_t<(Count <= 255), uint8_t, size_t>;
        using Column = std::conditional_t<(N <= 256), uint8_t, size_t>;
        std::array<Offset, Rows + 1> offsets{};
        std::array<Column, Count> columns{};
        std::array<Weight, Count> weights{};
        std::array<Weight, Rows> divisors{};

        constexpr explicit SparseMap(auto const &rows) {
            size_t next = 0;
            for (size_t row = 0; row < Rows; ++row) {
                int64_t d = 1;
                for (auto const &e : rows[row]) {
                    d = std::lcm(d, e.coefficient.d);
                }
                divisors[row] = d;
                for (auto const &e : rows[row]) {
                    columns[next] = e.column;
                    weights[next++] = e.coefficient.n * (d / e.coefficient.d);
                }
                offsets[row + 1] = next;
            }
        }
        template <class S>
        constexpr S apply(size_t row, auto const &read) const {
            S result{};
            for (size_t pos = offsets[row]; pos < offsets[row + 1]; ++pos) {
                auto const value = read(columns[pos]);
                if (weights[pos] == 1) {
                    result += value;
                } else if (weights[pos] == -1) {
                    result -= value;
                } else {
                    result += value * static_cast<S>(weights[pos]);
                }
            }
            return divisors[row] == 1 ? result : result / static_cast<S>(divisors[row]);
        }
    };

    template <class Space, auto Spec>
    struct Layout {
        static constexpr size_t n = Space::size;
        struct Dimensions {
            size_t size;
            Shape project, read;
        };
        static constexpr auto dimensions = [] consteval {
            auto const r = reduce<Space, Spec>();
            return Dimensions{r.independent.size(), shape(r.projection), shape(r.reconstruction)};
        }();
        static constexpr size_t size = dimensions.size;
        using Projection = SparseMap<n, size, dimensions.project>;
        using Reconstruction = SparseMap<n, n, dimensions.read>;
        struct Tables {
            std::array<typename Projection::Column, size> independent;
            Projection projection;
            Reconstruction reconstruction;
        };
        static constexpr auto tables = [] consteval {
            auto const r = reduce<Space, Spec>();
            Tables t{{}, Projection(r.projection), Reconstruction(r.reconstruction)};
            std::copy_n(r.independent.begin(), size, t.independent.begin());
            return t;
        }();
        using space = Space;
    };
}    // namespace tensor_detail

/// Symbolic input to a symmetry rule. Each call supplies its own index labels.
struct TensorPrototype {
    template <char... Tags>
    consteval auto operator()(TensorIndices::Index<Tags>...) const {
        constexpr size_t rank = sizeof...(Tags);
        return tensor_detail::Form<rank, 1>{{tensor_detail::Term<rank>{{Tags...}}}};
    }
};

namespace tensor_detail {
    template <size_t N>
    constexpr int permutationSign(std::array<int, N> const &positions) {
        int sign = 1;
        for (size_t p = 0; p < N; ++p) {
            if (unsigned(positions[p]) >= N) {
                return 0;
            }
            for (size_t q = 0; q < p; ++q) {
                if (positions[p] == positions[q]) {
                    return 0;
                }
                if (positions[p] < positions[q]) {
                    sign = -sign;
                }
            }
        }
        return sign;
    }

    // The determinant of the equality matrix is the sign of the matching permutation.
    template <class Coordinate, size_t N>
    constexpr int deltaValue(
        std::array<Coordinate, N> const &upper, std::array<Coordinate, N> const &lower) {
        if constexpr (N == 1) {
            return upper[0] == lower[0];
        } else {
            std::array<int, N> positions;
            for (size_t p = 0; p < N; ++p) {
                positions[p] = std::find(lower.begin(), lower.end(), upper[p]) - lower.begin();
            }
            return permutationSign(positions);
        }
    }
}    // namespace tensor_detail

/// Generalized Kronecker delta with determinant normalization.
struct KroneckerDelta {
    template <char... C>
        requires(sizeof...(C) > 0 && sizeof...(C) % 2 == 0)
    consteval auto operator()(TensorIndices::Index<C>...) const {
        return tensor_detail::Delta<C...>{};
    }

    /// Numeric coordinates give the two lists in order, one list per half.
    template <std::integral... T>
        requires(sizeof...(T) > 0 && sizeof...(T) % 2 == 0)
    constexpr int operator()(T... coordinates) const {
        constexpr size_t n = sizeof...(T) / 2;
        if (((coordinates < 0) || ...)) {
            return 0;
        }
        std::array<std::uintmax_t, 2 * n> const idx{std::uintmax_t(coordinates)...};
        std::array<std::uintmax_t, n> upper, lower;
        std::copy_n(idx.begin(), n, upper.begin());
        std::copy_n(idx.begin() + n, n, lower.begin());
        return tensor_detail::deltaValue(upper, lower);
    }
};

template <auto Spec, template <size_t, size_t> class Domain = tensor_detail::Full>
struct TensorSymmetry {
    static constexpr size_t rank = Spec.rank;
    // Symbolic labels are slot names. Every permutation must preserve the
    // variance of each free slot, regardless of the chosen label spelling.
    template <size_t D>
    static consteval bool accepts(auto const &slots) {
        if constexpr (!std::is_same_v<Domain<D, rank>, tensor_detail::Full<D, rank>>) {
            for (auto slot : slots) {
                if (slot != slots.front()) {
                    return false;
                }
            }
        }
        auto const labels = Spec.terms.front().freeLabels();
        for (auto const &term : Spec.terms) {
            for (size_t p = 0; p < rank; ++p) {
                auto const source = std::find(labels.begin(), labels.end(), term.slots[p]);
                if (source != labels.end() && slots[p] != slots[source - labels.begin()]) {
                    return false;
                }
            }
        }
        return true;
    }
    template <size_t D>
    using layout = tensor_detail::Layout<Domain<D, rank>, Spec>;
};

namespace tensor_detail {
    using namespace TensorIndices;
    inline constexpr TensorPrototype A{};
    inline constexpr KroneckerDelta delta{};
    using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
    inline constexpr auto bianchi =
        A(I, J, K, L) - (A(I, J, K, L) + A(I, K, L, J) + A(I, L, J, K)) / 3;
    inline constexpr auto ricci = delta(I, K) * A(M, J, M, L) - delta(I, L) * A(M, J, M, K) -
        delta(J, K) * A(M, I, M, L) + delta(J, L) * A(M, I, M, K);
    inline constexpr auto scalar =
        delta(I, K) * (delta(J, L) * A(M, N, M, N)) - delta(I, L) * (delta(J, K) * A(M, N, M, N));
}    // namespace tensor_detail

using RiemannSymmetry = TensorSymmetry<tensor_detail::bianchi, tensor_detail::CurvaturePairs>;
struct WeylSymmetry {
    static constexpr size_t rank = 4;
    template <size_t D>
        requires(D >= 3)
    using layout = tensor_detail::Layout<tensor_detail::CurvaturePairs<D, 4>,
        tensor_detail::bianchi - tensor_detail::ricci / (D - 2) +
            tensor_detail::scalar / ((D - 1) * (D - 2))>;
};

}    // namespace mathlib
