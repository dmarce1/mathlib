#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>

#include <mathlib/auto_expand.hpp>
#include <mathlib/fermi_dirac.hpp>

#include "data/fermi_dirac_reference.hpp"
#include "test_support.hpp"

namespace {

template <class Eta, class Beta>
concept HasExpansionFermiDirac = requires(Eta eta, Beta beta) {
    mathlib::relativisticFermiDirac(eta, beta);
};

using ApiExpansion = mathlib::AutoExpand<double, 2, 2>;
static_assert(HasExpansionFermiDirac<ApiExpansion, mathlib::AutoExpand<double, 2, 1>>);
static_assert(!HasExpansionFermiDirac<ApiExpansion, mathlib::AutoExpand<float, 2, 2>>);
static_assert(!HasExpansionFermiDirac<ApiExpansion, mathlib::AutoExpand<double, 3, 2>>);
static_assert(!HasExpansionFermiDirac<ApiExpansion,
    mathlib::AutoExpand<double, 2, 2, mathlib::AutoExpandDegree::Tensor>>);
static_assert(!HasExpansionFermiDirac<ApiExpansion,
    mathlib::AutoExpand<double, 2, 2, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>>);

template <class Real>
constexpr char const* scalarName() {
    return std::is_same_v<Real, float> ? "float" : std::is_same_v<Real, double> ? "double" : "long double";
}

std::string location(long double eta, long double beta, size_t order) {
    std::ostringstream stream;
    stream << "eta=" << std::setprecision(8) << eta << ", beta=" << beta << ", n=" << order << "+1/2";
    return stream.str();
}

std::string errorSize(long double relative, long double epsilon) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(6) << " (relative error=" << relative
           << ", " << relative / epsilon << " epsilon)";
    return stream.str();
}

template <class Real>
void referenceTests() {
    mathlib::FermiDiracOptions<Real> options;
    options.relativeTolerance = Real(std::is_same_v<Real, long double> ? 64 : 8) *
        std::numeric_limits<Real>::epsilon();
    long double maximumRelative = 0;
    long double maximumEpsilonUnits = 0;
    std::string worst;
    size_t count = 0;
    for (auto const& reference : fermi_dirac_reference::cases) {
        auto const result = mathlib::relativisticFermiDirac(Real(reference.eta), Real(reference.beta), options);
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(result.values)>, std::array<Real, 4>>);
        test::check(result.evaluationCount > 0 && result.panelCount > 0 && result.panelCount <= options.maxPanels,
            "quadrature reports a nonzero amount of work within the requested budget");
        test::check(result.evaluationCount == result.directEvaluationCount + result.bulkEvaluationCount +
            result.surfaceEvaluationCount, "quadrature work counters account for all integrand evaluations");
        test::check(result.evaluationCount == 48 * result.panelCount,
            "each quadrature panel counts both Gauss-Legendre rules");
        for (size_t order = 0; order < 4; ++order) {
            long double const actual = result.values[order];
            long double const expected = reference.values[order];
            long double const absoluteError = std::abs(actual - expected);
            long double const allowed = std::max(64.0L * std::numeric_limits<Real>::epsilon() * std::abs(expected),
                3.0L * static_cast<long double>(std::numeric_limits<Real>::denorm_min()));
            test::check(std::isfinite(actual) && absoluteError <= allowed,
                std::string(scalarName<Real>()) + " Fermi-Dirac reference: " + location(reference.eta, reference.beta, order));
            test::check(std::isfinite(result.errorEstimates[order]) && result.errorEstimates[order] >= Real(0),
                "finite nonnegative quadrature error estimate");
            if (expected >= std::numeric_limits<Real>::min()) {
                long double const relative = absoluteError / expected;
                if (relative > maximumRelative) {
                    maximumRelative = relative;
                    worst = location(reference.eta, reference.beta, order);
                }
                maximumEpsilonUnits = std::max(maximumEpsilonUnits,
                    relative / static_cast<long double>(std::numeric_limits<Real>::epsilon()));
            }
            ++count;
        }
    }
    auto const batch = mathlib::relativisticFermiDirac(Real(1), Real(1), options);
    std::array<Real, 4> const individual{
        mathlib::relativisticFermiDirac<1>(Real(1), Real(1), options),
        mathlib::relativisticFermiDirac<3>(Real(1), Real(1), options),
        mathlib::relativisticFermiDirac<5>(Real(1), Real(1), options),
        mathlib::relativisticFermiDirac<7>(Real(1), Real(1), options)};
    for (size_t i = 0; i < 4; ++i) {
        test::near(individual[i], batch.values[i], Real(64) * std::numeric_limits<Real>::epsilon(),
            "individual-order and simultaneous-order APIs agree");
    }
    std::cout << scalarName<Real>() << ": " << count << " scalar references; max normal relative error="
              << std::scientific << std::setprecision(6) << maximumRelative << " (" << maximumEpsilonUnits
              << " epsilon), " << worst << '\n';
}

void rangeTests() {
    auto const underflow = mathlib::relativisticFermiDirac(-2000.0, 0.0);
    for (double value : underflow.values) {
        test::check(value == 0.0, "extreme nondegenerate underflow returns zero");
    }
    auto const rescued = mathlib::relativisticFermiDirac(-750.0, 1.0e300);
    long double const scale = std::exp(-750.0L) * std::sqrt(1.0e300L / 2);
    long double factor = 1;
    for (size_t order = 0; order < 4; ++order) {
        if (order > 0) {
            factor *= static_cast<long double>(order + 1);
        }
        long double const expected = factor * scale;
        test::check(std::isfinite(rescued.values[order]) && rescued.values[order] > 0 &&
            std::abs(static_cast<long double>(rescued.values[order]) / expected - 1) <=
                128 * std::numeric_limits<double>::epsilon(),
            "large beta rescues an otherwise underflowing Boltzmann factor");
    }
    double const eta = 1.0e200;
    auto const overflow = mathlib::relativisticFermiDirac(eta, 0.0);
    long double const expectedFirst = (2.0L / 3) * std::pow(static_cast<long double>(eta), 1.5L);
    test::check(std::isfinite(overflow.values[0]) &&
        std::abs(static_cast<long double>(overflow.values[0]) / expectedFirst - 1) <=
            128 * std::numeric_limits<double>::epsilon(), "overflow is reported separately for each order");
    for (size_t order = 1; order < 4; ++order) {
        test::check(std::isinf(overflow.values[order]) && overflow.values[order] > 0,
            "unrepresentable positive integral returns positive infinity");
    }
}

void domainTests() {
    double const infinity = std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    for (double eta : {infinity, -infinity, nan}) {
        test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(eta, 1.0); },
            "nonfinite degeneracy parameter rejected");
    }
    for (double beta : {-1.0, infinity, nan}) {
        test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(1.0, beta); },
            "invalid relativistic parameter rejected");
    }
    mathlib::FermiDiracOptions<double> options;
    options.relativeTolerance = nan;
    test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(1.0, 1.0, options); },
        "nonfinite tolerance rejected");
    options = {};
    options.absoluteTolerance = -1.0;
    test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(1.0, 1.0, options); },
        "negative absolute tolerance rejected");
    options = {};
    options.maxPanels = 0;
    test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(1.0, 1.0, options); },
        "zero work budget rejected");
    options = {};
    options.relativeTolerance = std::numeric_limits<double>::epsilon();
    options.maxPanels = 1;
    test::throws<std::runtime_error>([&] { (void)mathlib::relativisticFermiDirac(1.0, 1.0, options); },
        "exhausted quadrature budget reports nonconvergence");
}

fermi_dirac_reference::Case const& valueReference(long double eta, long double beta) {
    for (auto const& reference : fermi_dirac_reference::cases) {
        if (reference.eta == eta && reference.beta == beta) {
            return reference;
        }
    }
    throw std::runtime_error("missing scalar reference");
}

long double factorial(int order) {
    long double value = 1;
    for (int i = 2; i <= order; ++i) {
        value *= i;
    }
    return value;
}

template <class Real, mathlib::AutoExpandDegree Degree, mathlib::AutoExpandStorage Storage>
void expansionTests() {
    constexpr int order = Degree == mathlib::AutoExpandDegree::Total ? 4 : 2;
    using Expansion = mathlib::AutoExpand<Real, 2, order, Degree, Storage>;
    using Index = typename Expansion::MultiIndex;
    mathlib::FermiDiracOptions<Real> options;
    options.relativeTolerance = Real(std::is_same_v<Real, long double> ? 1024 : 8) *
        std::numeric_limits<Real>::epsilon();
    long double maximumRelative = 0;
    size_t count = 0;
    for (auto const& point : std::array<std::array<long double, 2>, 4>{{{1, 0}, {0, 1}, {10, 0.2L}, {40, 1}}}) {
        auto const eta = Expansion::variable(Real(point[0]), 0);
        auto const beta = Expansion::variable(Real(point[1]), 1);
        auto const etaBefore = eta;
        auto const betaBefore = beta;
        auto const result = [&] {
            try {
                return mathlib::relativisticFermiDirac(eta, beta, options);
            } catch (std::exception const& error) {
                throw std::runtime_error(std::string(scalarName<Real>()) + " expansion " +
                    location(point[0], point[1], 0) + ": " + error.what());
            }
        }();
        static_assert(std::is_same_v<std::remove_cvref_t<decltype(result.values)>, std::array<Expansion, 4>>);
        auto const& scalar = valueReference(point[0], point[1]);
        for (size_t n = 0; n < 4; ++n) {
            long double const expected = scalar.values[n];
            test::check(std::abs(static_cast<long double>(result.values[n].value) / expected - 1) <=
                128 * std::numeric_limits<Real>::epsilon(), "AutoExpand value agrees with independent quadrature");
            for (int i = 0; i < Expansion::size(); ++i) {
                test::check(std::isfinite(result.errorEstimates[n][i]) && result.errorEstimates[n][i] >= Real(0),
                    "each expansion coefficient has a finite nonnegative error estimate");
            }
        }
        for (auto const& reference : fermi_dirac_reference::derivatives) {
            Index const alpha(reference.etaOrder, reference.betaOrder);
            if (reference.eta != point[0] || reference.beta != point[1] || !Expansion::contains(alpha)) {
                continue;
            }
            for (size_t n = 0; n < 4; ++n) {
                long double const actual = result.values[n].derivative(alpha);
                long double const expected = reference.values[n];
                long double const relative = std::abs(actual / expected - 1);
                maximumRelative = std::max(maximumRelative, relative);
                test::check(std::isfinite(actual) && relative <= 256 * std::numeric_limits<Real>::epsilon(),
                    std::string(scalarName<Real>()) + " mixed partial (" + std::to_string(reference.etaOrder) +
                    "," + std::to_string(reference.betaOrder) + "): " + location(point[0], point[1], n) +
                    errorSize(relative, std::numeric_limits<Real>::epsilon()));
                ++count;
            }
        }
        for (int i = 0; i < Expansion::size(); ++i) {
            test::check(eta[i] == etaBefore[i] && beta[i] == betaBefore[i], "Fermi-Dirac arguments remain unchanged");
        }
    }

    // The oracle polynomial contains every parameter partial through degree four.
    // Substitution checks nonlinear inputs and, for tensor storage, the x^2 y^2 term.
    auto const x = Expansion::variable(Real(0), 0);
    auto const y = Expansion::variable(Real(0), 1);
    auto const eta = x * x + y;
    auto const beta = (Real(1) + x) * (Real(1) + x);
    auto const deltaBeta = beta - Real(1);
    auto const composed = [&] {
        try {
            return mathlib::relativisticFermiDirac(eta, beta, options);
        } catch (std::exception const& error) {
            throw std::runtime_error(std::string(scalarName<Real>()) + " nonlinear composition: " + error.what());
        }
    }();
    std::array<Expansion, 4> expected;
    auto const& scalar = valueReference(0, 1);
    for (size_t n = 0; n < 4; ++n) {
        expected[n] = Expansion(Real(scalar.values[n]));
    }
    for (auto const& reference : fermi_dirac_reference::derivatives) {
        if (reference.eta != 0 || reference.beta != 1) {
            continue;
        }
        Expansion monomial(Real(1));
        for (int a = 0; a < reference.etaOrder; ++a) {
            monomial *= eta;
        }
        for (int b = 0; b < reference.betaOrder; ++b) {
            monomial *= deltaBeta;
        }
        long double const normalization = factorial(reference.etaOrder) * factorial(reference.betaOrder);
        for (size_t n = 0; n < 4; ++n) {
            expected[n] += monomial * Real(reference.values[n] / normalization);
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (int i = 0; i < Expansion::size(); ++i) {
            test::near(composed.values[n][i], expected[n][i], Real(256) * std::numeric_limits<Real>::epsilon(),
                "nonlinear parameter composition agrees with independent Taylor polynomial");
        }
    }
    std::cout << scalarName<Real>() << ' ' << (Degree == mathlib::AutoExpandDegree::Total ? "Total" : "Tensor")
              << '/' << (Storage == mathlib::AutoExpandStorage::Derivatives ? "Derivatives" : "Taylor")
              << ": " << count << " mixed-partial references; max relative error=" << maximumRelative
              << " (" << maximumRelative / std::numeric_limits<Real>::epsilon() << " epsilon)\n";
}

template <class Real>
void allExpansionPolicies() {
    expansionTests<Real, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
    expansionTests<Real, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
    expansionTests<Real, mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
    expansionTests<Real, mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
}

template <class Real>
void largeBetaDerivativeTests() {
    using Expansion = mathlib::AutoExpand<Real, 1, 4>;
    mathlib::FermiDiracOptions<Real> options;
    if constexpr (std::is_same_v<Real, long double>) {
        options.relativeTolerance = Real(1024) * std::numeric_limits<Real>::epsilon();
    }
    long double maximumRelative = 0;
    for (auto const& point : std::array<std::array<long double, 2>, 3>{{{40, 1.0e6L}, {40, 1.0e12L}, {100, 1.0e12L}}}) {
        auto const result = [&] {
            try {
                return mathlib::relativisticFermiDirac(Expansion::variable(Real(point[0]), 0), Real(point[1]), options);
            } catch (std::exception const& error) {
                throw std::runtime_error(std::string(scalarName<Real>()) + " large-beta derivatives " +
                    location(point[0], point[1], 0) + ": " + error.what());
            }
        }();
        for (auto const& reference : fermi_dirac_reference::derivatives) {
            if (reference.eta != point[0] || reference.beta != point[1]) {
                continue;
            }
            for (size_t n = 0; n < 4; ++n) {
                long double const actual = result.values[n].derivative(typename Expansion::MultiIndex(reference.etaOrder));
                long double const relative = std::abs(actual / reference.values[n] - 1);
                maximumRelative = std::max(maximumRelative, relative);
                test::check(std::isfinite(actual) && relative <= 256 * std::numeric_limits<Real>::epsilon(),
                    std::string(scalarName<Real>()) + " large-beta eta derivative " + std::to_string(reference.etaOrder) +
                    ": " + location(point[0], point[1], n) + errorSize(relative, std::numeric_limits<Real>::epsilon()));
            }
        }
    }
    std::cout << scalarName<Real>() << ": large-beta third/fourth eta derivatives; max relative error="
              << maximumRelative << " (" << maximumRelative / std::numeric_limits<Real>::epsilon() << " epsilon)\n";
}

void expansionApiTests() {
    using Low = mathlib::AutoExpand<double, 3, 1>;
    using High = mathlib::AutoExpand<double, 3, 2>;
    using Zero = mathlib::AutoExpand<double, 3, 0>;
    using Index = High::MultiIndex;
    auto const etaLow = Low::variable(0, 2);
    auto const etaHigh = High::variable(0, 2);
    auto const betaLow = Low::variable(1, 0);
    auto const betaHigh = High::variable(1, 0);
    auto const leftLow = mathlib::relativisticFermiDirac(etaLow, betaHigh);
    auto const rightLow = mathlib::relativisticFermiDirac(etaHigh, betaLow);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(leftLow.values)>, std::array<High, 4>>);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(rightLow.values)>, std::array<High, 4>>);
    auto const etaOnly = mathlib::relativisticFermiDirac(etaHigh, 1.0);
    auto const betaOnly = mathlib::relativisticFermiDirac(0.0, betaHigh);
    auto const zero = mathlib::relativisticFermiDirac(Zero(0), Zero(1));
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(zero.values)>, std::array<Zero, 4>>);
    auto const scalarOrder = mathlib::relativisticFermiDirac<5>(etaLow, betaHigh);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(scalarOrder)>, High>);
    std::ostringstream formatted;
    formatted << mathlib::FermiDiracOptions<double>{} << '\n' << leftLow << '\n'
              << mathlib::relativisticFermiDirac(0.0, 1.0);
    for (std::string const label : {"FermiDiracOptions{", "relativeTolerance=", "maxPanels=",
             "FermiDiracResult{values=", "errorEstimates=", "evaluationCount=", "AutoExpand(", "d["}) {
        test::check(formatted.str().find(label) != std::string::npos,
            "Fermi-Dirac options and scalar/expansion results expose readable labeled output");
    }
    for (size_t n = 0; n < 4; ++n) {
        test::near(zero.values[n].value, valueReference(0, 1).values[n], 128 * std::numeric_limits<double>::epsilon(),
            "zero-degree expansion returns an expansion with the correct value");
        for (int i = 0; i < High::size(); ++i) {
            Index const alpha = High::multiIndex(i);
            test::near(leftLow.values[n][i], rightLow.values[n][i], 256 * std::numeric_limits<double>::epsilon(),
                "mixed degree result preserves both independently seeded variables");
            if (alpha[1] != 0) {
                test::check(leftLow.values[n][i] == 0, "unused seed axis remains exactly zero");
            }
            if (alpha[0] == 0) {
                test::near(etaOnly.values[n][i], leftLow.values[n][i], 256 * std::numeric_limits<double>::epsilon(),
                    "scalar beta overload preserves eta derivatives");
            }
            if (alpha[2] == 0) {
                test::near(betaOnly.values[n][i], leftLow.values[n][i], 256 * std::numeric_limits<double>::epsilon(),
                    "scalar eta overload preserves beta derivatives");
            }
            if (n == 2) {
                test::near(scalarOrder[i], leftLow.values[n][i], 256 * std::numeric_limits<double>::epsilon(),
                    "individual-order expansion overload agrees with batch");
            }
        }
    }
    for (auto const& reference : fermi_dirac_reference::derivatives) {
        if (reference.eta != 0 || reference.beta != 1 || reference.etaOrder + reference.betaOrder > 2) {
            continue;
        }
        Index const alpha(reference.betaOrder, 0, reference.etaOrder);
        for (size_t n = 0; n < 4; ++n) {
            test::near(leftLow.values[n].derivative(alpha), reference.values[n],
                256 * std::numeric_limits<double>::epsilon(), "arbitrary seed axes preserve mixed partials");
        }
    }
    High invalid = etaHigh;
    invalid.coefficient(Index(0, 2, 0)) = std::numeric_limits<double>::quiet_NaN();
    test::throws<std::invalid_argument>([&] { (void)mathlib::relativisticFermiDirac(invalid, betaHigh); },
        "nonfinite expansion coefficient rejected");

    using Eighth = mathlib::AutoExpand<double, 1, 8, mathlib::AutoExpandDegree::Total,
        mathlib::AutoExpandStorage::Taylor>;
    auto const etaEighth = mathlib::relativisticFermiDirac(Eighth::variable(1, 0), 0.0);
    auto const betaEighth = mathlib::relativisticFermiDirac(1.0, Eighth::variable(0, 0));
    for (auto const& reference : fermi_dirac_reference::derivatives) {
        if (reference.etaOrder != 8 && reference.betaOrder != 8) {
            continue;
        }
        auto const& result = reference.etaOrder == 8 ? etaEighth : betaEighth;
        for (size_t n = 0; n < 4; ++n) {
            long double const actual = result.values[n].derivative(Eighth::MultiIndex(8));
            test::check(std::isfinite(actual) && std::abs(actual / reference.values[n] - 1) <=
                256 * std::numeric_limits<double>::epsilon(),
                "eighth-order derivative agrees with differentiated quadrature and beta=0 polylog identity");
        }
    }
}

} // namespace

int main() {
    try {
        referenceTests<float>();
        referenceTests<double>();
        referenceTests<long double>();
        rangeTests();
        domainTests();
        allExpansionPolicies<float>();
        allExpansionPolicies<double>();
        allExpansionPolicies<long double>();
        largeBetaDerivativeTests<double>();
        largeBetaDerivativeTests<long double>();
        expansionApiTests();
        std::cout << "relativistic Fermi-Dirac checks passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "Fermi-Dirac validation failed: " << error.what() << '\n';
        return 1;
    }
}
