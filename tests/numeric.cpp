#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

#include <mathlib/interpolation.hpp>
#include <mathlib/polynomial.hpp>
#include <mathlib/quadrature.hpp>

#include "test_support.hpp"

using std::size_t;

namespace {

double monomialDerivative(double x, size_t degree, size_t order) {
    if (order > degree) {
        return 0;
    }
    double result = std::pow(x, int(degree - order));
    for (size_t i = 0; i < order; ++i) {
        result *= double(degree - i);
    }
    return result;
}

void polynomialTests() {
    using P = mathlib::Polynomial<double, 16>;
    constexpr P p{1, -2, 3, 4};
    static_assert(p(2.0) == 41);
    static_assert(p.derivative()(2.0) == 58);
    static_assert(P{}.degree() == -1);
    test::check(p.size() == 4 && p.degree() == 3, "polynomial degree/storage");
    auto const shifted = p.shift(0.4);
    auto const scaled = p.scale(2.3);
    auto const composed = p.composeAffine(-0.7, 1.3);
    for (double x : {-2.1, -0.4, 0.0, 0.9, 3.0}) {
        test::near(shifted(x), p(x - 0.4), 2e-14, "polynomial shift");
        test::near(scaled(x), p(x / 2.3), 2e-14, "polynomial coordinate scale");
        test::near(composed(x), p(-0.7 * x + 1.3), 2e-14, "polynomial affine composition");
        test::near(p.integral().derivative()(x), p(x), 1e-15, "antiderivative identity");
        test::near((p * p)(x), p(x) * p(x), 2e-14, "polynomial product");
        test::near(pow(p, 3)(x), p(x) * p(x) * p(x), 2e-14, "polynomial integer power");
    }
    test::near(mathlib::integrate(p, -1.0, 2.0), 24.0, 1e-15, "definite integral");
    P const divisor{1, 2};
    P const quotient{-2, 0, 3};
    P const remainder{5};
    P const dividend = divisor * quotient + remainder;
    auto const [q, r] = dividend.divide(divisor);
    test::check(q == quotient && r == remainder, "division retains unscaled remainder for nonmonic divisor");
    test::check(q * divisor + r == dividend, "division reconstruction");
    test::check((P{1} / divisor).degree() == -1 && P{1} % divisor == P{1}, "lower-degree division");
    test::check(p.derivative(8).degree() == -1, "derivative above degree");
    test::check(P{0, 0, 0} == P{}, "exact zero normalization");
    test::check(P{1, 1e-30}.degree() == 1, "no implicit tolerance trimming");
    P aliasMultiply{2, 3};
    aliasMultiply *= aliasMultiply[0];
    test::check(aliasMultiply == P{4, 6}, "scalar product with aliased coefficient");
    P aliasDivide{2, 3};
    aliasDivide /= aliasDivide[0];
    test::check(aliasDivide == P{1, 1.5}, "scalar division with aliased coefficient");
    test::throws<std::domain_error>([&] { (void)(p / P{}); }, "zero polynomial denominator");
    test::throws<std::domain_error>([&] { (void)(p / 0.0); }, "zero scalar denominator");
    test::throws<std::domain_error>([&] { (void)p.scale(0.0); }, "zero coordinate scale");
    test::throws<std::length_error>([] { mathlib::Polynomial<double, 2> tooLarge{1, 2, 3}; }, "constructor capacity check");
    test::throws<std::length_error>([] { (void)(mathlib::Polynomial<double, 2>{1, 1} * mathlib::Polynomial<double, 2>{1, 1}); }, "product capacity check");
    test::throws<std::length_error>([] { (void)mathlib::Polynomial<double, 1>{1}.integral(); }, "integral capacity check");
    test::throws<std::out_of_range>([&] { (void)p[9]; }, "coefficient bounds");
    test::check(mathlib::legendrePolynomial<double, 1>(0)(3.0) == 1, "constant family capacity");
    for (double x : {-1.0, -0.2, 0.7, 1.0}) {
        test::near(mathlib::legendrePolynomial<double>(4)(x), (35 * std::pow(x, 4) - 30 * x * x + 3) / 8, 2e-15, "Legendre P4");
        test::near(mathlib::hermitePolynomial<double>(3)(x), 8 * x * x * x - 12 * x, 2e-15, "physicists Hermite H3");
        test::near(mathlib::laguerrePolynomial<double>(2, 0.5)(x), (x * x - 5 * x + 3.75) / 2, 2e-15, "generalized Laguerre L2");
    }
    using Complex = std::complex<double>;
    mathlib::Polynomial<Complex, 8> const complexP{Complex(1, 2), Complex(0, -1)};
    auto const complexQ = complexP * complexP;
    test::near(std::abs(complexQ(Complex(0.2, 0.4)) - std::pow(complexP(Complex(0.2, 0.4)), 2)), 0.0, 1e-14, "generic complex coefficient arithmetic");
}

template <typename Real, size_t N>
void momentTests(Real tolerance) {
    auto const &legendre = mathlib::gaussLegendre<Real, N>();
    auto const &hermite = mathlib::gaussHermite<Real, N>();
    auto const laguerre = mathlib::gaussLaguerre<Real, N>(Real(0.5));
    long double hermiteMoment = std::sqrt(std::numbers::pi_v<long double>);
    long double laguerreMoment = std::tgamma(1.5L);
    for (size_t k = 0; k < 2 * N; ++k) {
        auto const power = [k](Real x) { return std::pow(static_cast<long double>(x), int(k)); };
        auto const a = mathlib::applyQuadrature(legendre, power);
        auto const b = mathlib::applyQuadrature(hermite, power);
        auto const c = mathlib::applyQuadrature(laguerre, power);
        test::near(a, (k % 2 == 0) ? 2.0L / static_cast<long double>(k + 1) : 0.0L, tolerance, "Legendre moments");
        // Normalize odd cancellation by the neighboring even moment.
        test::near(b / hermiteMoment, (k % 2 == 0) ? 1.0L : 0.0L, Real(20) * tolerance, "Hermite moments");
        test::near(c, laguerreMoment, Real(20) * tolerance, "generalized Laguerre moments");
        if (k % 2 == 1) {
            hermiteMoment *= static_cast<long double>(k) / 2;
        }
        laguerreMoment *= static_cast<long double>(k) + 1.5L;
    }
    auto const &lobatto = mathlib::gaussLobatto<Real, N + 1>();
    test::check(lobatto.points.front() == Real(-1) && lobatto.points.back() == Real(1), "Lobatto endpoints");
    for (size_t k = 0; k <= 2 * N - 1; ++k) {
        auto const value = mathlib::applyQuadrature(lobatto, [k](Real x) { return std::pow(static_cast<long double>(x), int(k)); });
        test::near(value, (k % 2 == 0) ? 2.0L / static_cast<long double>(k + 1) : 0.0L, tolerance, "Lobatto moments");
    }
}

void quadratureTests() {
    momentTests<float, 6>(2e-6F);
    momentTests<double, 8>(2e-14);
    momentTests<long double, 8>(2e-17L);
    test::near(mathlib::gaussHermite<double, 1>().weights[0], std::sqrt(std::numbers::pi), 1e-15, "one-node Hermite");
    test::near(mathlib::gaussLaguerre<double, 1>(0.5).points[0], 1.5, 1e-15, "one-node Laguerre");
    auto const legendreExp = mathlib::applyQuadrature(mathlib::gaussLegendre<double, 16>(), [](double x) { return std::exp(x); });
    test::near(legendreExp, 2 * std::sinh(1.0), 2e-15, "Legendre nonpolynomial oracle");
    auto const hermiteCos = mathlib::applyQuadrature(mathlib::gaussHermite<double, 32>(), [](double x) { return std::cos(1.3 * x); });
    test::near(hermiteCos, std::sqrt(std::numbers::pi) * std::exp(-1.3 * 1.3 / 4), 2e-14, "Hermite Fourier transform oracle");
    auto const laguerreExp = mathlib::applyQuadrature(mathlib::gaussLaguerre<double, 32>(0.5), [](double x) { return std::exp(-x); });
    test::near(laguerreExp, std::tgamma(1.5) / std::pow(2.0, 1.5), 2e-14, "Laguerre nonpolynomial oracle");
    auto const lobattoExp = mathlib::applyQuadrature(mathlib::gaussLobatto<double, 16>(), [](double x) { return std::exp(x); });
    test::near(lobattoExp, 2 * std::sinh(1.0), 2e-15, "Lobatto nonpolynomial oracle");
    test::throws<std::invalid_argument>([] { (void)mathlib::gaussLaguerre<double, 4>(-1.0); }, "Laguerre nonintegrable alpha");
    mathlib::QuadratureOptions<double> options;
    options.absoluteTolerance = options.relativeTolerance = 1e-11;
    auto const gaussian = [](double x) { return std::exp(-x * x); };
    auto const result = mathlib::adaptiveSimpson(gaussian, -0.7, 1.8, options);
    double const exact = std::sqrt(std::numbers::pi) * (std::erf(1.8) + std::erf(0.7)) / 2;
    test::near(result.value, exact, 2e-11, "adaptive Simpson erf oracle");
    test::check(result.evaluationCount > 5 && result.errorEstimate <= 1e-11 * std::max(1.0, std::abs(result.value)), "adaptive Simpson diagnostics");
    test::near(mathlib::adaptiveSimpson(gaussian, 1.8, -0.7, options).value, -exact, 2e-11, "reversed quadrature bounds");
    auto const zero = mathlib::adaptiveSimpson([](double) -> double { throw std::logic_error("must not evaluate"); }, 1.0, 1.0);
    test::check(zero.value == 0 && zero.errorEstimate == 0 && zero.evaluationCount == 0, "zero-width quadrature");
    options.maxDepth = 0;
    test::throws<std::runtime_error>([&] { (void)mathlib::adaptiveSimpson(gaussian, -0.7, 1.8, options); }, "quadrature depth exhaustion");
    options.maxDepth = 20;
    options.maxEvaluations = 5;
    test::throws<std::runtime_error>([&] { (void)mathlib::adaptiveSimpson(gaussian, -0.7, 1.8, options); }, "quadrature work exhaustion");
    test::throws<std::runtime_error>([] { (void)mathlib::adaptiveSimpson([](double) { return std::numeric_limits<double>::infinity(); }, 0.0, 1.0); }, "nonfinite integrand");
}

template <size_t Degree>
void interpolationPolynomialTests() {
    for (size_t px = 0; px <= Degree; ++px) {
        for (size_t py = 0; py <= Degree; ++py) {
            auto const function = [=](double x, double y) { return std::pow(x, int(px)) * std::pow(y, int(py)); };
            mathlib::UniformPolynomialTable2D<double, Degree> const table(function, -0.4, 0.8, 1.2, 3.1, Degree + 4, Degree + 3);
            for (double x : {-0.4, -0.399, 0.13, 0.799, 0.8}) {
                for (double y : {1.2, 1.201, 2.37, 3.099, 3.1}) {
                    for (size_t dx = 0; dx <= 2; ++dx) {
                        for (size_t dy = 0; dy <= 2; ++dy) {
                            double const exact = monomialDerivative(x, px, dx) * monomialDerivative(y, py, dy);
                            test::near(table(x, y, dx, dy), exact, 8e-8, "tensor interpolation polynomial/derivative reproduction");
                        }
                    }
                }
            }
            test::check(table(0.1, 2.0, Degree + 1, 0) == 0, "derivative above interpolation degree");
        }
    }
}

void interpolationTests() {
    interpolationPolynomialTests<3>();
    interpolationPolynomialTests<5>();
    mathlib::CubicTable<double> const cubic([](double x) { return 2 + 3 * x - x * x + 2 * x * x * x; }, -2.0, 3.0, 17);
    for (double x : {-2.0, -1.9, 0.0, 1.13, 2.99, 3.0}) {
        test::near(cubic(x), 2 + 3 * x - x * x + 2 * x * x * x, 1e-14, "cubic endpoint/interior reproduction");
        test::near(cubic(x, 1), 3 - 2 * x + 6 * x * x, 5e-13, "cubic first derivative scaling");
        test::near(cubic(x, 2), -2 + 12 * x, 5e-12, "cubic second derivative scaling");
    }
    test::throws<std::out_of_range>([&] { (void)cubic(-2.01); }, "cubic lower bound");
    test::throws<std::out_of_range>([&] { (void)cubic(3.01); }, "cubic upper bound");
    test::throws<std::out_of_range>([&] { (void)cubic(std::numeric_limits<double>::quiet_NaN()); }, "cubic nonfinite query");
    test::throws<std::invalid_argument>([] { mathlib::CubicTable<double> table([](double x) { return x; }, 0.0, 1.0, 3); }, "undersized interpolation table");
    test::throws<std::invalid_argument>([] { mathlib::CubicTable<double> table([](double x) { return x; }, 1.0, 1.0, 4); }, "degenerate interpolation domain");
    mathlib::LogCubicTable<double> const logarithmic([](double x) { return std::pow(std::log(x), 3); }, 0.2, 7.0, 16);
    mathlib::LogCubicTable<double> const boundedLog([](double x) { return std::sqrt(3.0 - x); }, 1.0, 3.0, 16);
    test::near(boundedLog(3.0), 0.0, 1e-14, "log table samples physical upper bound exactly");
    for (double x : {0.2, 0.201, 0.8, 2.2, 6.999, 7.0}) {
        double const y = std::log(x);
        test::near(logarithmic(x), y * y * y, 3e-14, "log-coordinate cubic");
        test::near(logarithmic(x, 1), 3 * y * y / x, 3e-13, "log-coordinate chain rule first");
        test::near(logarithmic(x, 2), (6 * y - 3 * y * y) / (x * x), 2e-12, "log-coordinate chain rule second");
    }
    auto const smooth = [](double x, double y) { return std::exp(0.4 * x) * std::sin(0.7 * y); };
    mathlib::BicubicTable<double> const coarse(smooth, -1.0, 1.0, 0.5, 2.5, 9, 9);
    mathlib::BicubicTable<double> const fine(smooth, -1.0, 1.0, 0.5, 2.5, 17, 17);
    double coarseError = 0;
    double fineError = 0;
    for (int i = 0; i < 21; ++i) {
        double const x = -0.98 + 1.96 * double(i) / 20;
        double const y = 0.53 + 1.94 * double((7 * i) % 21) / 20;
        coarseError = std::max(coarseError, std::abs(coarse(x, y) - smooth(x, y)));
        fineError = std::max(fineError, std::abs(fine(x, y) - smooth(x, y)));
        test::near(fine(x, y, 1, 1), 0.28 * std::exp(0.4 * x) * std::cos(0.7 * y), 2e-4, "mixed derivative nonpolynomial oracle");
    }
    test::check(fineError < coarseError / 8, "bicubic nonpolynomial refinement");
}

} // namespace

int main() {
    try {
        polynomialTests();
        quadratureTests();
        interpolationTests();
        std::cout << "numeric checks passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
