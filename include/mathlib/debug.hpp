/*
 * Adapted from OctoTiger's octotiger/math/Debug.hpp, author dmarce1.
 * Distributed under the Boost Software License, Version 1.0.
 * See licenses/BOOST_1_0.txt and provenance/debug.json.
 */
#pragma once

#include <sstream>
#include <stdexcept>

namespace mathlib::detail {

template <class T>
[[noreturn]] void expectationFailure(T const &value, char const *condition,
    char const *file, int line) {
    std::ostringstream message;
    message << "Expected " << condition << ", got v = " << value << ". " << file << ':' << line;
    throw std::runtime_error(message.str());
}

template <class A, class T, class B>
[[noreturn]] void rangeExpectationFailure(A const &lower, T const &value, B const &upper,
    char const *file, int line) {
    std::ostringstream message;
    message << "Expected " << lower << " <= v <= " << upper << ", got v = " << value
            << ". " << file << ':' << line;
    throw std::runtime_error(message.str());
}

template <class T>
constexpr auto expectPositiveImpl(T &&value, char const *file, int line) {
    if (!(value > 0)) {
        expectationFailure(value, "v > 0", file, line);
    }
    return value;
}

template <class T>
constexpr auto expectNegativeImpl(T &&value, char const *file, int line) {
    if (!(value < 0)) {
        expectationFailure(value, "v < 0", file, line);
    }
    return value;
}

template <class T>
constexpr auto expectNonPositiveImpl(T &&value, char const *file, int line) {
    if (!(value <= 0)) {
        expectationFailure(value, "v <= 0", file, line);
    }
    return value;
}

template <class T>
constexpr auto expectNonNegativeImpl(T &&value, char const *file, int line) {
    if (!(value >= 0)) {
        expectationFailure(value, "v >= 0", file, line);
    }
    return value;
}

template <class T>
constexpr auto expectNonZeroImpl(T &&value, char const *file, int line) {
    if (value == 0) {
        expectationFailure(value, "v != 0", file, line);
    }
    return value;
}

template <class A, class T, class B>
constexpr auto expectRangeImpl(A lower, T &&value, B upper, char const *file, int line) {
    if (!(value >= lower) || !(value <= upper)) {
        rangeExpectationFailure(lower, value, upper, file, line);
    }
    return value;
}

} // namespace mathlib::detail

#ifndef NDEBUG
#define expectPositive(v) ::mathlib::detail::expectPositiveImpl((v), __FILE__, __LINE__)
#define expectNegative(v) ::mathlib::detail::expectNegativeImpl((v), __FILE__, __LINE__)
#define expectNonPositive(v) ::mathlib::detail::expectNonPositiveImpl((v), __FILE__, __LINE__)
#define expectNonNegative(v) ::mathlib::detail::expectNonNegativeImpl((v), __FILE__, __LINE__)
#define expectNonZero(v) ::mathlib::detail::expectNonZeroImpl((v), __FILE__, __LINE__)
#define expectRange(a, v, b) ::mathlib::detail::expectRangeImpl((a), (v), (b), __FILE__, __LINE__)
#else
#define expectPositive(v) (v)
#define expectNegative(v) (v)
#define expectNonPositive(v) (v)
#define expectNonNegative(v) (v)
#define expectNonZero(v) (v)
#define expectRange(a, v, b) (v)
#endif
