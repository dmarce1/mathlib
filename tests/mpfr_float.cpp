#include <cmath>
#include <compare>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <mathlib/mpfr_float.hpp>

#include "test_support.hpp"

using mathlib::MpfrFloat;

int main() {
    static_assert(!std::is_convertible_v<MpfrFloat, double>);
    test::check(MpfrFloat{}.precision() == 1024 && MpfrFloat{} == MpfrFloat(0), "default value");
    test::throws<std::invalid_argument>([] { MpfrFloat const value(0, 0); }, "invalid precision");
    test::throws<std::invalid_argument>([] { MpfrFloat const value("1.5trailing"); }, "invalid decimal");
    test::throws<std::invalid_argument>([] { MpfrFloat const value(nullptr); }, "null decimal");

    MpfrFloat const one(1, 512);
    MpfrFloat const small("1e-100", 512);
    MpfrFloat const difference = (one + small) - one;
    test::check(difference > MpfrFloat(0), "addition preserves differences below double precision");
    test::check(mathlib::abs(difference / small - one) < MpfrFloat("1e-50", 512),
        "high-precision decimal arithmetic");
    test::check(MpfrFloat(difference.toString().c_str(), difference.precision()) == difference,
        "positive decimal round trip");
    test::check(MpfrFloat((-small).toString().c_str(), small.precision()) == -small,
        "negative decimal round trip");

    MpfrFloat const low(1, 24);
    test::check((low + small).precision() == 512 && (small + low).precision() == 512,
        "binary operands use the larger precision");
    MpfrFloat rounded = low;
    rounded += small;
    test::check(rounded.precision() == 24 && rounded == low, "compound assignment rounds in place");
    MpfrFloat halfway(1, 3);
    halfway += MpfrFloat("0.125", 128);
    test::check(halfway == low, "halfway rounds to even");
    rounded *= rounded;
    rounded /= MpfrFloat(2, 24);
    rounded -= rounded;
    test::check(rounded.precision() == 24 && rounded == MpfrFloat(0), "compound operations allow aliasing");

    MpfrFloat copy(small);
    rounded = copy;
    test::check(copy == small && rounded == small && rounded.precision() == 512, "copy value and precision");
    MpfrFloat moved(std::move(copy));
    copy = MpfrFloat(4, 64);
    test::check(moved == small && moved.precision() == 512 && copy.precision() == 64,
        "move construction and source reuse");
    rounded = std::move(copy);
    test::check(rounded == MpfrFloat(4) && rounded.precision() == 64, "move assignment");
    test::check(MpfrFloat(std::numeric_limits<std::uint64_t>::max(), 128) ==
        MpfrFloat("18446744073709551615", 128), "unsigned integer retains all bits");
    long double const next = std::nextafter(1.0L, 2.0L);
    test::check(static_cast<long double>(MpfrFloat(next)) == next, "long double conversion");

    MpfrFloat const zero(0, 96);
    MpfrFloat const nan = zero / zero;
    MpfrFloat const infinity = one / zero;
    test::check(nan != nan && !(nan < one) && !(nan >= one) &&
        (nan <=> one) == std::partial_ordering::unordered, "NaN comparisons");
    test::check(infinity > one && infinity.toString() == "inf", "infinity");
    test::check(std::signbit(static_cast<double>(mathlib::copysign(zero, -one))) &&
        MpfrFloat("-0", 96).toString() == "-0", "signed zero");
    test::check(mathlib::sqrt(rounded) == MpfrFloat(2, 16) &&
        mathlib::sqrt(rounded).precision() == 64, "square root at operand precision");
    test::check(mathlib::pow(rounded, MpfrFloat(3, 128)) == MpfrFloat(64, 16) &&
        mathlib::pow(rounded, MpfrFloat(3, 128)).precision() == 128, "power at maximum operand precision");
    test::check(mathlib::gamma(rounded) == MpfrFloat(6, 16) &&
        mathlib::cos(zero) == one && mathlib::log(one) == zero, "special and elementary functions");
}
