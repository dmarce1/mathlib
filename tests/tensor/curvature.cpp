#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;
using std::size_t;

using Dense = Tensor<double, 4, 4>;
using Riemann = Tensor<double, 4, 4, RiemannSymmetry>;
using Weyl = Tensor<double, 4, 4, WeylSymmetry>;
static_assert(Riemann::size == 20 && sizeof(Riemann) == 20 * sizeof(double));
static_assert(Weyl::size == 10 && sizeof(Weyl) == 10 * sizeof(double));
static_assert(Tensor<double, 3, 4, RiemannSymmetry>::size == 6);
static_assert(Tensor<double, 3, 4, WeylSymmetry>::size == 0);

void checkCurvature(auto const &r) {
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            for (int c = 0; c < 4; ++c) {
                for (int d = 0; d < 4; ++d) {
                    double const x = r(a, b, c, d);
                    test::check(x == -r(b, a, c, d), "first antisymmetric pair");
                    test::check(x == -r(a, b, d, c), "second antisymmetric pair");
                    test::check(x == r(c, d, a, b), "pair exchange");
                    test::near(
                        x + r(a, c, d, b) + r(a, d, b, c), 0., 1e-12, "first Bianchi identity");
                }
            }
        }
    }
}

void testIndependentComponents() {
    auto const checkBasis = []<class T>() {
        for (size_t p = 0; p < T::size; ++p) {
            T input;
            input.begin()[p] = 1;
            checkCurvature(input);
            T const again{enforceSymmetry(input(i, j, k, l))};
            for (size_t q = 0; q < T::size; ++q) {
                test::near(
                    again.begin()[q], p == q ? 1. : 0., 1e-14, "projection of basis component");
            }
            if constexpr (T::size == 10) {
                Tensor trace = input(i, j, i, l);
                for (double x : trace) {
                    test::near(x, 0., 1e-14, "Weyl trace");
                }
            }
        }
    };
    checkBasis.template operator()<Riemann>();
    checkBasis.template operator()<Weyl>();
}

void testDenseDecomposition() {
    Dense a;
    int n = 0;
    for (auto &x : a) {
        ++n;
        x = std::sin(n * 0.7);
    }
    Riemann const r{enforceSymmetry(a(i, j, k, l))};
    Weyl const w{enforceSymmetry(a(i, j, k, l))};
    checkCurvature(r);
    checkCurvature(w);
    Tensor ric = r(i, j, i, l);
    double const scal = ric(i, i);
    test::check(std::abs(scal) > 1.e-4, "nonzero scalar curvature");
    auto const pairs = [&](int x, int y, int z, int t) {
        return (a(x, y, z, t) - a(y, x, z, t) - a(x, y, t, z) + a(y, x, t, z) + a(z, t, x, y) -
                   a(t, z, x, y) - a(z, t, y, x) + a(t, z, y, x)) /
            8.;
    };
    for (int x = 0; x < 4; ++x) {
        for (int y = 0; y < 4; ++y) {
            for (int z = 0; z < 4; ++z) {
                for (int t = 0; t < 4; ++t) {
                    auto const expected =
                        (2 * pairs(x, y, z, t) - pairs(x, z, t, y) - pairs(x, t, y, z)) / 3;
                    test::check(
                        std::abs(r(x, y, z, t) - expected) <= 1.e-14, "dense Riemann projection");
                    auto const correction = ((x == z) * ric(y, t) - (x == t) * ric(y, z) -
                                                (y == z) * ric(x, t) + (y == t) * ric(x, z)) /
                        2.;
                    auto const isotropic = scal * ((x == z) * (y == t) - (x == t) * (y == z)) / 6.;
                    test::check(
                        std::abs(w(x, y, z, t) - (expected - correction + isotropic)) <= 1.e-14,
                        "dense Weyl decomposition");
                }
            }
        }
    }
}

} // namespace

int main() {
    try {
        testIndependentComponents();
        testDenseDecomposition();
        std::cout << "tensor curvature tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
