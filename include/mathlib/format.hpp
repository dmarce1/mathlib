#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <ostream>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace mathlib {

using std::size_t;

// Standard-container aliases do not acquire mathlib through ADL. These overloads
// support direct insertion with `using namespace mathlib` or `using mathlib::operator<<`.
template <class T, size_t N>
std::ostream &operator<<(std::ostream &out, std::array<T, N> const &values);

template <class T, class Allocator>
std::ostream &operator<<(std::ostream &out, std::vector<T, Allocator> const &values);

template <class T, size_t Extent>
std::ostream &operator<<(std::ostream &out, std::span<T, Extent> values);

namespace detail {
    template <class Range>
    std::ostream& writeSequence(std::ostream& out, Range const& values);

    template <class T>
    std::ostream& writeValue(std::ostream& out, T const& value) {
        using Element = std::remove_cv_t<std::remove_extent_t<T>>;
        // Numeric C arrays would otherwise decay to pointers and print addresses.
        // Character arrays retain the stream's usual C-string behavior.
        if constexpr (std::is_array_v<T> && !std::is_same_v<Element, char> &&
            !std::is_same_v<Element, signed char> && !std::is_same_v<Element, unsigned char>) {
            return writeSequence(out, value);
        } else if constexpr (requires { out << value; }) {
            return out << value;
        } else if constexpr (std::ranges::input_range<T const&>) {
            return writeSequence(out, value);
        } else {
            static_assert(sizeof(T) == 0, "mathlib::pretty requires a streamable value or range");
        }
    }

    template <class Range>
    std::ostream& writeSequence(std::ostream& out, Range const& values) {
        out << '[';
        bool first = true;
        for (auto const& value : values) {
            if (!first) {
                out << ", ";
            }
            writeValue(out, value);
            first = false;
        }
        return out << ']';
    }

    template <class Entry>
    std::ostream& writeMatrix(std::ostream& out, size_t rows, size_t columns, Entry entry) {
        std::vector<std::vector<std::string>> cells(rows, std::vector<std::string>(columns));
        std::vector<size_t> widths(columns, 0);
        for (size_t row = 0; row < rows; ++row) {
            for (size_t column = 0; column < columns; ++column) {
                std::ostringstream cell;
                cell.flags(out.flags());
                cell.precision(out.precision());
                cell.imbue(out.getloc());
                cell.fill(out.fill());
                writeValue(cell, entry(row, column));
                cells[row][column] = cell.str();
                widths[column] = std::max(widths[column], cells[row][column].size());
            }
        }
        out << '[';
        for (size_t row = 0; row < rows; ++row) {
            out << "\n  [ ";
            for (size_t column = 0; column < columns; ++column) {
                if (column != 0) {
                    out << ", ";
                }
                out << std::string(widths[column] - cells[row][column].size(), ' ')
                    << cells[row][column];
            }
            out << " ]";
            if (row + 1 != rows) {
                out << ',';
            }
        }
        if (rows != 0) {
            out << '\n';
        }
        return out << ']';
    }

    // Coefficient-bearing scalar types can display matrices one coefficient at a time.
    template <class T>
    struct CoefficientFormat {
        static constexpr int size = 0;
    };
} // namespace detail

template <class T, size_t N>
std::ostream &operator<<(std::ostream &out, std::array<T, N> const &values) {
    return detail::writeSequence(out, values);
}

template <class T, class Allocator>
std::ostream &operator<<(std::ostream &out, std::vector<T, Allocator> const &values) {
    return detail::writeSequence(out, values);
}

template <class T, size_t Extent>
std::ostream &operator<<(std::ostream &out, std::span<T, Extent> values) {
    return detail::writeSequence(out, values);
}

template <class T>
struct Pretty {
    T value;
};

// Also formats standard-library ranges, whose associated namespace is not mathlib.
template <class T>
Pretty<T> pretty(T&& value) {
    return {std::forward<T>(value)};
}

template <class T>
std::ostream& operator<<(std::ostream& out, Pretty<T> const& value) {
    return detail::writeValue(out, value.value);
}

} // namespace mathlib
