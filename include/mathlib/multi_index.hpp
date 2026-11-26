#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>

#include <mathlib/combinatorics.hpp>
#include <mathlib/format.hpp>

namespace mathlib {

template <size_t dimensions>
using MultiIndex = std::array<size_t, dimensions>;

enum class IndexDegree { Total, Tensor };

inline std::ostream& operator<<(std::ostream& out, IndexDegree degree) {
    switch (degree) {
    case IndexDegree::Total: return out << "Total";
    case IndexDegree::Tensor: return out << "Tensor";
    }
    return out << "IndexDegree(" << static_cast<int>(degree) << ')';
}

template <size_t dimensions>
constexpr size_t totalDegree(MultiIndex<dimensions> const &alpha) {
    size_t result = 0;
    for (size_t component : alpha) {
        result = detail::checkedSizeSum(result, component);
    }
    return result;
}

template <size_t dimensions>
constexpr size_t multiFactorial(MultiIndex<dimensions> const &alpha) {
    size_t result = 1;
    for (size_t component : alpha) {
        result = detail::checkedSizeProduct(result, factorial(component));
    }
    return result;
}

template <size_t dimensions>
constexpr size_t multiBinomial(MultiIndex<dimensions> const &alpha,
    MultiIndex<dimensions> const &beta) {
    // A single out-of-range component makes the entire coefficient zero.
    for (size_t i = 0; i < dimensions; ++i) {
        if (beta[i] > alpha[i]) {
            return 0;
        }
    }
    size_t result = 1;
    for (size_t i = 0; i < dimensions; ++i) {
        result = detail::checkedSizeProduct(result, binomial(alpha[i], beta[i]));
    }
    return result;
}

// Lexicographic enumeration, final axis fastest, for both degree policies.
// This agrees with DG modalIndices<order+1,...>, but not AutoExpand's flat storage.
template <size_t dimensions, size_t order, IndexDegree degree = IndexDegree::Total>
struct MultiIndexSet {
    static_assert(degree == IndexDegree::Total || degree == IndexDegree::Tensor);
    static constexpr size_t size = dimensions == 0 ? 1 : degree == IndexDegree::Total
        ? binomial(detail::checkedSizeSum(order, dimensions), dimensions)
        : integerPower(detail::checkedSizeSum(order, 1), dimensions);
    static_assert(size > 0, "multi-index count must fit size_t");
    using Index = MultiIndex<dimensions>;

    static constexpr bool contains(Index const &alpha) {
        size_t remaining = order;
        for (size_t component : alpha) {
            if (component > remaining) {
                return false;
            }
            if constexpr (degree == IndexDegree::Total) {
                remaining -= component;
            }
        }
        return true;
    }

    static constexpr size_t rank(Index const &alpha) {
        if (!contains(alpha)) {
            throw std::out_of_range("multi-index is outside its degree bound");
        }
        size_t result = 0;
        size_t remaining = order;
        for (size_t axis = 0; axis < dimensions; ++axis) {
            if constexpr (degree == IndexDegree::Tensor) {
                result = result * (order + 1) + alpha[axis];
            } else {
                size_t const suffix = dimensions - axis - 1;
                for (size_t component = 0; component < alpha[axis]; ++component) {
                    result += binomial(remaining - component + suffix, suffix);
                }
                remaining -= alpha[axis];
            }
        }
        return result;
    }

    static constexpr Index unrank(size_t flat) {
        if (flat >= size) {
            throw std::out_of_range("multi-index rank is outside its degree bound");
        }
        Index result{};
        if constexpr (degree == IndexDegree::Tensor) {
            for (size_t axis = dimensions; axis > 0; --axis) {
                result[axis - 1] = flat % (order + 1);
                flat /= order + 1;
            }
        } else {
            size_t remaining = order;
            for (size_t axis = 0; axis < dimensions; ++axis) {
                size_t const suffix = dimensions - axis - 1;
                size_t block = binomial(remaining + suffix, suffix);
                while (flat >= block) {
                    flat -= block;
                    ++result[axis];
                    block = binomial(remaining - result[axis] + suffix, suffix);
                }
                remaining -= result[axis];
            }
        }
        return result;
    }

    static constexpr auto indices() {
        std::array<Index, size> result{};
        for (size_t i = 0; i < size; ++i) {
            result[i] = unrank(i);
        }
        return result;
    }
};

template <size_t dimensions, size_t order, IndexDegree degree>
std::ostream& operator<<(std::ostream& out, MultiIndexSet<dimensions, order, degree> const&) {
    out << "MultiIndexSet{dimensions=" << dimensions << ", order=" << order
        << ", degree=" << degree << ", indices=[";
    using Set = MultiIndexSet<dimensions, order, degree>;
    for (size_t i = 0; i < Set::size; ++i) {
        if (i != 0) {
            out << ", ";
        }
        out << pretty(Set::unrank(i));
    }
    return out << "]}";
}

} // namespace mathlib
