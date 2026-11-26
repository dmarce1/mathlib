#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace mathlib {

using std::size_t;

namespace detail {

constexpr size_t checkedSizeProduct(size_t a, size_t b) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
        throw std::overflow_error("combinatorial result exceeds size_t");
    }
    return a * b;
}

constexpr size_t checkedSizeSum(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::overflow_error("combinatorial result exceeds size_t");
    }
    return a + b;
}

} // namespace detail

constexpr size_t factorial(size_t n) {
    size_t result = 1;
    for (size_t i = 2; i <= n; ++i) {
        result = detail::checkedSizeProduct(result, i);
    }
    return result;
}

// The conventions (-1)!! = 0!! = 1 are useful in Gaussian moments.
constexpr size_t doubleFactorial(int n) {
    if (n < -1) {
        throw std::invalid_argument("double factorial requires n >= -1");
    }
    size_t result = 1;
    for (int i = n; i > 1; i -= 2) {
        result = detail::checkedSizeProduct(result, static_cast<size_t>(i));
    }
    return result;
}

// Cancel before multiplying: every representable result is accepted even when
// the usual result * numerator / denominator recurrence would overflow.
constexpr size_t binomial(size_t n, size_t k) {
    if (k > n) {
        return 0;
    }
    k = k < n - k ? k : n - k;
    size_t result = 1;
    for (size_t i = 1; i <= k; ++i) {
        size_t numerator = n - k + i;
        size_t denominator = i;
        size_t const common = std::gcd(numerator, denominator);
        numerator /= common;
        denominator /= common;
        result /= denominator; // Coprimality implies denominator divides result.
        result = detail::checkedSizeProduct(result, numerator);
    }
    return result;
}

template <size_t dimensions>
constexpr size_t multinomial(std::array<size_t, dimensions> const &counts) {
    size_t total = 0;
    size_t result = 1;
    for (size_t count : counts) {
        total = detail::checkedSizeSum(total, count);
        result = detail::checkedSizeProduct(result, binomial(total, count));
    }
    return result;
}

constexpr size_t integerPower(size_t base, size_t exponent) {
    size_t result = 1;
    while (exponent != 0) {
        if (exponent % 2 != 0) {
            result = detail::checkedSizeProduct(result, base);
        }
        exponent /= 2;
        if (exponent != 0) {
            base = detail::checkedSizeProduct(base, base);
        }
    }
    return result;
}

constexpr int parity(int n) {
    return n % 2 == 0 ? 1 : -1;
}

} // namespace mathlib
