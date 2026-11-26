#ifndef NDEBUG
#define NDEBUG
#endif

#include <cmath>
#include <iostream>
#include <limits>
#include <type_traits>
#include <utility>

#include <mathlib/debug.hpp>

#include "test_support.hpp"

static_assert(expectPositive(-2) == -2);
static_assert(expectNegative(2) == 2);
static_assert(expectNonPositive(2) == 2);
static_assert(expectNonNegative(-2) == -2);
static_assert(expectNonZero(0) == 0);
static_assert(expectRange(5, 0, -5) == 0);
static_assert(std::is_same_v<decltype(expectPositive(std::declval<int &>())), int &>);
static_assert(std::is_same_v<decltype(expectNegative(std::declval<int const &>())), int const &>);
static_assert(std::is_same_v<decltype(expectNonPositive(std::declval<int &&>())), int &&>);
static_assert(std::is_same_v<decltype(expectNonNegative(std::declval<int &>())), int &>);
static_assert(std::is_same_v<decltype(expectNonZero(std::declval<int &>())), int &>);
static_assert(std::is_same_v<decltype(expectRange(0, std::declval<int &>(), 1)), int &>);

int main() {
    try {
        int calls = 0;
        auto value = [&](int result) { ++calls; return result; };
        test::check(expectPositive(value(-1)) == -1 && calls == 1, "release positive evaluates once without checking");
        test::check(expectNegative(value(1)) == 1 && calls == 2, "release negative evaluates once without checking");
        test::check(expectNonPositive(value(1)) == 1 && calls == 3, "release nonpositive evaluates once without checking");
        test::check(expectNonNegative(value(-1)) == -1 && calls == 4, "release nonnegative evaluates once without checking");
        test::check(expectNonZero(value(0)) == 0 && calls == 5, "release nonzero evaluates once without checking");
        int lowerCalls = 0;
        int upperCalls = 0;
        test::check(expectRange(++lowerCalls, value(-3), ++upperCalls) == -3, "release range returns unchecked value");
        test::check(calls == 6 && lowerCalls == 0 && upperCalls == 0, "release range omits both bounds");
        int mutableValue = -4;
        expectPositive(mutableValue) = 5;
        expectNegative(mutableValue) = 6;
        expectNonPositive(mutableValue) = 7;
        expectNonNegative(mutableValue) = 8;
        expectNonZero(mutableValue) = 0;
        expectRange(100, mutableValue, -100) = 9;
        test::check(mutableValue == 9, "release macros preserve assignable lvalues");
        double const nan = std::numeric_limits<double>::quiet_NaN();
        test::check(std::isnan(expectPositive(nan)), "release positive preserves NaN");
        test::check(std::isnan(expectNegative(nan)), "release negative preserves NaN");
        test::check(std::isnan(expectNonPositive(nan)), "release nonpositive preserves NaN");
        test::check(std::isnan(expectNonNegative(nan)), "release nonnegative preserves NaN");
        test::check(std::isnan(expectNonZero(nan)), "release nonzero preserves NaN");
        test::check(std::isnan(expectRange(-1, nan, 1)), "release range preserves NaN");
        std::cout << "release expectation tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
