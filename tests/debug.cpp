#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <mathlib/debug.hpp>

#include "test_support.hpp"

namespace {

template <typename T>
constexpr bool constantExpectations() {
    return expectPositive(T(2)) == T(2)
        && expectNegative(T(-2)) == T(-2)
        && expectNonPositive(T(0)) == T(0)
        && expectNonNegative(T(0)) == T(0)
        && expectNonZero(T(-2)) == T(-2)
        && expectRange(T(-2), T(1), T(2)) == T(1);
}

static_assert(constantExpectations<int>());
static_assert(constantExpectations<float>());
static_assert(constantExpectations<double>());
static_assert(constantExpectations<long double>());
static_assert(std::is_same_v<decltype(expectPositive(std::declval<int &>())), int>);
static_assert(std::is_same_v<decltype(expectRange(0, std::declval<double const &>(), 2)), double>);

template <typename Function>
std::string failureMessage(Function &&function) {
    try {
        function();
    } catch (std::runtime_error const &error) {
        return error.what();
    }
    throw std::runtime_error("expected a runtime_error diagnostic");
}

void contains(std::string const &message, std::string const &part) {
    test::check(message.find(part) != std::string::npos,
        "missing diagnostic text '" + part + "' in '" + message + "'");
}

template <typename T>
void scalarTests() {
    test::check(expectPositive(T(3)) == T(3), "positive value returned");
    test::check(expectNegative(T(-3)) == T(-3), "negative value returned");
    test::check(expectNonPositive(T(-3)) == T(-3), "nonpositive value returned");
    test::check(expectNonPositive(T(0)) == T(0), "nonpositive zero boundary");
    test::check(expectNonNegative(T(3)) == T(3), "nonnegative value returned");
    test::check(expectNonNegative(T(0)) == T(0), "nonnegative zero boundary");
    test::check(expectNonZero(T(3)) == T(3), "positive nonzero returned");
    test::check(expectNonZero(T(-3)) == T(-3), "negative nonzero returned");
    test::check(expectRange(T(-2), T(1), T(2)) == T(1), "interior range value returned");
    test::check(expectRange(T(-2), T(-2), T(2)) == T(-2), "inclusive lower range bound");
    test::check(expectRange(T(-2), T(2), T(2)) == T(2), "inclusive upper range bound");
    test::check(expectRange(T(2), T(2), T(2)) == T(2), "singleton range");
    test::throws<std::runtime_error>([] { expectPositive(T(0)); }, "positive rejects zero");
    test::throws<std::runtime_error>([] { expectPositive(T(-1)); }, "positive rejects negative");
    test::throws<std::runtime_error>([] { expectNegative(T(0)); }, "negative rejects zero");
    test::throws<std::runtime_error>([] { expectNegative(T(1)); }, "negative rejects positive");
    test::throws<std::runtime_error>([] { expectNonPositive(T(1)); }, "nonpositive rejects positive");
    test::throws<std::runtime_error>([] { expectNonNegative(T(-1)); }, "nonnegative rejects negative");
    test::throws<std::runtime_error>([] { expectNonZero(T(0)); }, "nonzero rejects zero");
    test::throws<std::runtime_error>([] { expectRange(T(-2), T(-3), T(2)); }, "range rejects below lower bound");
    test::throws<std::runtime_error>([] { expectRange(T(-2), T(3), T(2)); }, "range rejects above upper bound");
    test::throws<std::runtime_error>([] { expectRange(T(2), T(1), T(-2)); }, "range rejects reversed bounds");
}

template <typename T>
void floatingTests() {
    T const nan = std::numeric_limits<T>::quiet_NaN();
    T const infinity = std::numeric_limits<T>::infinity();
    test::throws<std::runtime_error>([&] { expectPositive(nan); }, "positive rejects NaN");
    test::throws<std::runtime_error>([&] { expectNegative(nan); }, "negative rejects NaN");
    test::throws<std::runtime_error>([&] { expectNonPositive(nan); }, "nonpositive rejects NaN");
    test::throws<std::runtime_error>([&] { expectNonNegative(nan); }, "nonnegative rejects NaN");
    test::check(std::isnan(expectNonZero(nan)), "NaN compares unequal to zero");
    test::throws<std::runtime_error>([&] { expectRange(T(-1), nan, T(1)); }, "range rejects NaN value");
    test::throws<std::runtime_error>([&] { expectRange(nan, T(0), T(1)); }, "range rejects NaN lower bound");
    test::throws<std::runtime_error>([&] { expectRange(T(-1), T(0), nan); }, "range rejects NaN upper bound");
    test::check(expectPositive(infinity) == infinity, "positive infinity");
    test::check(expectNegative(-infinity) == -infinity, "negative infinity");
    test::check(expectNonPositive(-infinity) == -infinity, "nonpositive infinity");
    test::check(expectNonNegative(infinity) == infinity, "nonnegative infinity");
    test::check(expectNonZero(infinity) == infinity, "nonzero infinity");
    test::check(expectRange(-infinity, infinity, infinity) == infinity, "infinite inclusive range");
    test::throws<std::runtime_error>([&] { expectPositive(-infinity); }, "positive rejects negative infinity");
    test::throws<std::runtime_error>([&] { expectNegative(infinity); }, "negative rejects positive infinity");
    test::throws<std::runtime_error>([&] { expectRange(T(-1), infinity, T(1)); }, "finite range rejects infinity");
    test::check(std::signbit(expectNonPositive(-T(0))), "nonpositive preserves signed zero");
    test::check(std::signbit(expectNonNegative(-T(0))), "nonnegative preserves signed zero");
    test::throws<std::runtime_error>([] { expectNonZero(-T(0)); }, "nonzero rejects signed zero");
}

void evaluationTests() {
    int calls = 0;
    auto value = [&](int result) { ++calls; return result; };
    test::check(expectPositive(value(1)) == 1 && calls == 1, "positive evaluates once");
    test::check(expectNegative(value(-1)) == -1 && calls == 2, "negative evaluates once");
    test::check(expectNonPositive(value(0)) == 0 && calls == 3, "nonpositive evaluates once");
    test::check(expectNonNegative(value(0)) == 0 && calls == 4, "nonnegative evaluates once");
    test::check(expectNonZero(value(1)) == 1 && calls == 5, "nonzero evaluates once");
    test::throws<std::runtime_error>([&] { expectPositive(value(0)); }, "positive failure");
    test::check(calls == 6, "positive failure evaluates once");
    test::throws<std::runtime_error>([&] { expectNegative(value(0)); }, "negative failure");
    test::check(calls == 7, "negative failure evaluates once");
    test::throws<std::runtime_error>([&] { expectNonPositive(value(1)); }, "nonpositive failure");
    test::check(calls == 8, "nonpositive failure evaluates once");
    test::throws<std::runtime_error>([&] { expectNonNegative(value(-1)); }, "nonnegative failure");
    test::check(calls == 9, "nonnegative failure evaluates once");
    test::throws<std::runtime_error>([&] { expectNonZero(value(0)); }, "nonzero failure");
    test::check(calls == 10, "nonzero failure evaluates once");
    int lowerCalls = 0;
    int upperCalls = 0;
    auto lower = [&] { ++lowerCalls; return -1; };
    auto upper = [&] { ++upperCalls; return 1; };
    test::check(expectRange(lower(), value(0), upper()) == 0, "range result");
    test::check(lowerCalls == 1 && calls == 11 && upperCalls == 1, "range evaluates each argument once");
    test::throws<std::runtime_error>([&] { expectRange(lower(), value(2), upper()); }, "range failure");
    test::check(lowerCalls == 2 && calls == 12 && upperCalls == 2, "range failure evaluates each argument once");
    test::check(expectRange(0, 0.5, 1L) == 0.5, "mixed arithmetic range types");
}

void diagnosticTests() {
    int const positiveLine = __LINE__ + 1;
    auto const positive = failureMessage([] { expectPositive(-17); });
    contains(positive, std::string(__FILE__) + ':' + std::to_string(positiveLine));
    contains(positive, ">");
    contains(positive, "0");
    contains(positive, "-17");
    int const rangeLine = __LINE__ + 1;
    auto const range = failureMessage([] { expectRange(-23, 47, 31); });
    contains(range, std::string(__FILE__) + ':' + std::to_string(rangeLine));
    contains(range, "<=");
    contains(range, "-23");
    contains(range, "47");
    contains(range, "31");
}

} // namespace

int main() {
    try {
        scalarTests<int>();
        scalarTests<float>();
        scalarTests<double>();
        scalarTests<long double>();
        floatingTests<float>();
        floatingTests<double>();
        floatingTests<long double>();
        evaluationTests();
        diagnosticTests();
        std::cout << "debug expectation tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
