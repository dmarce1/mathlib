// Verify expression simplification, shared outputs and fused evaluation.

#include <array>
#include <limits>

#include <mathlib/constexpr_expression.hpp>

#include "test_support.hpp"

namespace {

namespace ctexpr = mathlib::ctexpr;

constexpr auto identity = ctexpr::compile<2>([](auto x, auto y) { return x * 1 + (y - y); });
static_assert(identity.operationCount == 0);
static_assert(identity(7.5, std::numeric_limits<double>::quiet_NaN()) == 7.5);

constexpr auto rational = ctexpr::compile<1>(
    [](auto x) { return x * (ctexpr::Rational{1, 3} + ctexpr::Rational{1, 6}); });
static_assert(rational.operationCount == 1);
static_assert(rational(4.0) == 2.0);

constexpr auto repeated = ctexpr::compile<2>([](auto x, auto y) { return (x + y) * (y + x); });
static_assert(repeated.operationCount == 2);
static_assert(repeated(2, 3) == 25.0);

constexpr auto sharedSum = ctexpr::compile<4>(
    [](auto x, auto y, auto z, auto w) { return std::array{(x + y) * z, (y + x) * w}; });
static_assert(sharedSum.operationCount == 3);
static_assert(sharedSum(2.0, 3.0, 4.0, -2.0) == std::array{20.0, -10.0});

constexpr auto sharedProduct = ctexpr::compile<4>(
    [](auto x, auto y, auto z, auto w) { return std::array{x * y, x * y - z * w}; });
static_assert(sharedProduct.operationCount == 2);

}    // namespace

int main() {
    // Both products round to 1 separately. Fusing -z*w leaves exactly 2^-56.
    double volatile x = 1.0 + 0x1p-27;
    double volatile y = 1.0 - 0x1p-27;
    double volatile z = 1.0 + 0x1p-28;
    double volatile w = 1.0 - 0x1p-28;
    auto const result = sharedProduct(static_cast<double>(x), static_cast<double>(y),
        static_cast<double>(z), static_cast<double>(w));
    test::check(result == std::array{1.0, 0x1p-56}, "FMA reuses the rounded output product");

    constexpr auto select = ctexpr::compile<2>(
        [](auto x, auto y) { return ctexpr::selectZero(x, ctexpr::sqrt(y), x / y); });
    test::check(select(0.0, 4.0) == 2.0, "zero selects the square root");
    test::check(select(12.0, 4.0) == 3.0, "nonzero selects the quotient");
}
