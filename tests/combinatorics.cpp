#include <array>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>

#include <mathlib/combinatorics.hpp>
#include <mathlib/multi_index.hpp>

#include "test_support.hpp"

using std::size_t;

static_assert(mathlib::factorial(0) == 1);
static_assert(mathlib::factorial(10) == 3628800);
static_assert(mathlib::doubleFactorial(-1) == 1);
static_assert(mathlib::doubleFactorial(9) == 945);
static_assert(mathlib::binomial(8, 3) == 56);
static_assert(mathlib::binomial(2, 3) == 0);
static_assert(mathlib::multinomial(std::array<size_t, 3>{2, 3, 1}) == 60);
static_assert(mathlib::multiBinomial<3>({3, 4, 2}, {1, 2, 0}) == 18);
static_assert(mathlib::multiFactorial<3>({2, 3, 1}) == 12);
static_assert(mathlib::integerPower(0, 0) == 1);
static_assert(mathlib::parity(-3) == -1);

int main() {
    try {
        // Independent Pascal-triangle recurrence and sum identity.
        std::array<size_t, 21> row{};
        row[0] = 1;
        for (size_t n = 0; n <= 20; ++n) {
            size_t sum = 0;
            for (size_t k = 0; k <= n; ++k) {
                test::check(mathlib::binomial(n, k) == row[k], "Pascal triangle");
                sum += mathlib::binomial(n, k);
            }
            test::check(sum == mathlib::integerPower(2, n), "binomial sum");
            for (size_t k = n + 1; k > 0 && k < row.size(); --k) {
                row[k] += row[k - 1];
            }
        }
        if constexpr (std::numeric_limits<size_t>::digits == 64) {
            test::check(mathlib::binomial(67, 33) == 14226520737620288370ULL,
                "representable binomial with overflowing naive intermediate");
            test::throws<std::overflow_error>([] { mathlib::binomial(68, 34); }, "binomial overflow");
        }
        test::throws<std::overflow_error>([] { mathlib::factorial(100); }, "factorial overflow");
        test::throws<std::overflow_error>([] { mathlib::integerPower(2, 100); }, "power overflow");
        test::throws<std::invalid_argument>([] { mathlib::doubleFactorial(-2); }, "negative double factorial");
        using Total = mathlib::MultiIndexSet<3, 4>;
        using Tensor = mathlib::MultiIndexSet<3, 4, mathlib::IndexDegree::Tensor>;
        static_assert(Total::size == 35);
        static_assert(Tensor::size == 125);
        size_t totalRank = 0;
        size_t tensorRank = 0;
        for (size_t i = 0; i <= 4; ++i) {
            for (size_t j = 0; j <= 4; ++j) {
                for (size_t k = 0; k <= 4; ++k) {
                    mathlib::MultiIndex<3> const alpha{i, j, k};
                    test::check(Tensor::rank(alpha) == tensorRank, "tensor independent order");
                    test::check(Tensor::unrank(tensorRank++) == alpha, "tensor inverse");
                    test::check(Total::contains(alpha) == (i + j + k <= 4), "total membership");
                    if (i + j + k <= 4) {
                        test::check(Total::rank(alpha) == totalRank, "total independent order");
                        test::check(Total::unrank(totalRank++) == alpha, "total inverse");
                    }
                }
            }
        }
        using Empty = mathlib::MultiIndexSet<0, 3>;
        using EmptyHuge = mathlib::MultiIndexSet<0, std::numeric_limits<size_t>::max(), mathlib::IndexDegree::Tensor>;
        using Constant = mathlib::MultiIndexSet<4, 0>;
        static_assert(Empty::size == 1 && Constant::size == 1);
        static_assert(EmptyHuge::size == 1 && EmptyHuge::rank({}) == 0);
        static_assert(Empty::rank({}) == 0 && Empty::unrank(0) == Empty::Index{});
        static_assert(Constant::unrank(0) == Constant::Index{});
        test::throws<std::out_of_range>([] { Total::rank({3, 2, 0}); }, "invalid total index");
        test::throws<std::out_of_range>([] { Tensor::unrank(Tensor::size); }, "invalid rank");
        test::check(mathlib::multiBinomial<2>({100, 0}, {50, 1}) == 0,
            "out-of-range binomial returns zero before overflow");
        std::cout << "combinatorics and multi-index tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
