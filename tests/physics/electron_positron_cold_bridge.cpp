#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include <mathlib/physics/electron_positron_cold_bridge.hpp>
#include "data/cold_bridge_reference.hpp"
#include "../test_support.hpp"

namespace {

void relative(long double actual, long double expected, long double tolerance, std::string const &message) {
    bool const valid = std::isfinite(actual) && std::isfinite(expected) &&
        std::abs(actual - expected) <= tolerance * std::abs(expected);
    if (!valid) {
        std::cerr << message << ": actual=" << actual << ", expected=" << expected <<
            ", relative error=" << std::abs((actual - expected) / expected) << '\n';
    }
    test::check(valid, message);
}

// Independently differentiate the reference polynomial. The fixture comes
// from high-precision symbolic Legendre transforms, not the C++ recurrence.
long double expansionDerivative(cold_bridge_reference::Case const &reference,
    long double T, size_t a, size_t b, bool thermal = false) {
    long double result = 0;
    for (size_t k = 5; k-- > size_t(thermal);) {
        size_t const power = 2 * k;
        if (b <= power) {
            long double term = reference.coefficients[k][a];
            for (size_t j = 0; j < b; ++j) {
                term *= power - j;
            }
            for (size_t j = b; j < power; ++j) {
                term *= T;
            }
            result += term;
        }
    }
    return result;
}

void coefficientTests() {
    for (auto const &reference : cold_bridge_reference::cases) {
        auto const actual = mathlib::electronPositronColdExpansion(reference.n);
        relative(actual.fermiTemperature, reference.fermiTemperature, 3e-15L,
            "Fermi temperature agrees with independent high-precision reference");
        for (size_t k = 0; k < 5; ++k) {
            for (size_t a = 0; a < 4; ++a) {
                relative(actual.coefficients[k][a], reference.coefficients[k][a], 3e-15L,
                    "Sommerfeld coefficient and density derivatives agree with independent reference");
            }
        }
    }
    test::throws<std::invalid_argument>([] { mathlib::electronPositronColdExpansion(0.L); },
        "zero-density cold expansion is rejected");
}

void endpointTests() {
    using namespace mathlib;
    for (auto const &reference : cold_bridge_reference::cases) {
        long double const n = reference.n;
        ElectronPositronColdBridge<long double> const bridge(n, 1.01L * n);
        test::check(bridge.upperTemperature() == 2000 && bridge.contains(n, 0) && bridge.contains(n, 2000),
            "cold bridge contains both temperature endpoints");
        auto const cold = bridge(n, 0);
        test::check(cold.entropyDensity.value == 0 && cold.energyDensity.derivative({0, 1}) == 0 &&
            cold.entropyDensity.derivative({0, 2}) == 0,
            "zero-temperature entropy, heat capacity and second thermal entropy derivative vanish");
        for (size_t a = 0; a < 4; ++a) {
            relative(bridge.freeEnergyDensity(n, 0, {a, 0}), reference.coefficients[0][a], 3e-15L,
                "cold bridge reproduces exact cold free energy and density derivatives");
            relative(bridge.freeEnergyDensity(n, 0, {a, 2}), 2 * reference.coefficients[1][a], 3e-15L,
                "cold bridge retains the Sommerfeld curvature at zero temperature");
            test::check(bridge.freeEnergyDensity(n, 0, {a, 1}) == 0 &&
                bridge.freeEnergyDensity(n, 0, {a, 3}) == 0,
                "odd thermal derivatives vanish exactly at zero temperature");
            for (size_t b = 0; b < 4; ++b) {
                relative(bridge.freeEnergyDensity(n, 2000, {a, b}),
                    expansionDerivative(reference, 2000, a, b), 3e-13L,
                    "upper endpoint matches independent order-eight expansion through nnnTTT");
                relative(bridge.thermalFreeEnergyDensity(n, 2000, {a, b}),
                    expansionDerivative(reference, 2000, a, b, true), 3e-13L,
                    "thermal-only endpoint preserves derivatives without cold-energy subtraction");
            }
        }
        long double const curvature = -std::numbers::pi_v<long double> * std::numbers::pi_v<long double> *
            physical_constants::k_B * physical_constants::k_B / (3 * reference.coefficients[0][2]);
        relative(bridge.freeEnergyDensity(n, 0, {0, 2}), curvature, 3e-15L,
            "zero-temperature curvature obeys density-of-states identity");
    }
    auto const &reference = cold_bridge_reference::finiteBoundary;
    auto const expansion = electronPositronColdExpansion(reference.n);
    // Round inward if the decimal endpoint lands one ulp beyond the domain.
    // This changes T only at long-double roundoff, far below this tolerance.
    long double const T = std::min(reference.T, 1e-3L * expansion.fermiTemperature);
    ElectronPositronColdBridge<long double> const bridge(reference.n, 1.01L * reference.n, T);
    for (size_t b = 0; b < 4; ++b) {
        relative(bridge.thermalFreeEnergyDensity(reference.n, T, {0, b}),
            reference.thermalTemperatureDerivatives[b], 1e-11L,
            "degeneracy-boundary thermal derivatives agree with true high-precision Fermi integrals");
    }
}

void directTests() {
    using namespace mathlib;
    using State = ElectronPositronThermodynamics<long double>;
    ElectronPositronColdBridge<long double> const bridge(1e26L, 1e34L);
    for (auto const point : {std::array{1.37e26L, 333.L}, std::array{1.005e30L, 1005.L},
             std::array{7.3e33L, 1751.L}}) {
        long double const n = point[0];
        long double const T = point[1];
        auto const node = electronPositronHelmholtzNode(n, T);
        auto const state = bridge(n, T);
        // These references use independent scalar Fermi integrals and the
        // thermodynamic definitions, including all thirty returned entries.
        for (int i = 0; i < State::Jet::size(); ++i) {
            auto const index = State::Jet::multiIndex(i);
            int const a = index[0];
            int const b = index[1];
            long double const f = node.derivative({a, b});
            long double const fn = node.derivative({a + 1, b});
            long double const ft = node.derivative({a, b + 1});
            relative(state.freeEnergyDensity[i], f, 1e-5L, "interior free-energy derivatives agree with direct EOS");
            relative(state.pressure[i], n * fn + (a - 1) * f, 1e-5L,
                "interior pressure derivatives agree with direct EOS");
            relative(state.entropyDensity[i], -ft, 1e-5L, "interior entropy derivatives agree with direct EOS");
            relative(state.energyDensity[i], (1 - b) * f - T * ft, 1e-5L,
                "interior energy derivatives agree with direct EOS");
            relative(state.chemicalPotential[i], fn, 1e-5L,
                "interior chemical-potential derivatives agree with direct EOS");
        }
        for (size_t a = 0; a < 4; ++a) {
            for (size_t b = 0; a + b <= 3; ++b) {
                relative(bridge.freeEnergyDensity(n, T, {a, b}), node.derivative({int(a), int(b)}), 1e-5L,
                    "mixed free-energy derivative (" + std::to_string(a) + "," + std::to_string(b) +
                    ") agrees with direct EOS");
            }
        }
    }
    // Check traces from both cells at shared faces, independently of the tree
    // search. The error estimator controls physical derivatives through total
    // order three; continuity is a separate property of the interpolant.
    auto const &cells = bridge.interpolation().leaves();
    size_t interfaces = 0;
    for (size_t i = 0; i < cells.size(); ++i) {
        for (size_t j = i + 1; j < cells.size(); ++j) {
            for (size_t axis = 0; axis < 2; ++axis) {
                auto const &left = cells[i];
                auto const &right = cells[j];
                size_t const other = 1 - axis;
                long double const lo = std::max(left.lower[other], right.lower[other]);
                long double const hi = std::min(left.upper[other], right.upper[other]);
                if (lo >= hi || (left.upper[axis] != right.lower[axis] && right.upper[axis] != left.lower[axis])) {
                    continue;
                }
                ++interfaces;
                std::array<long double, 2> point{};
                point[axis] = left.upper[axis] == right.lower[axis] ? left.upper[axis] : right.upper[axis];
                point[other] = lo + (hi - lo) / 3;
                for (size_t a = 0; a <= 3; ++a) {
                    for (size_t b = 0; a + b <= 3; ++b) {
                        long double const x = left(point, {a, b});
                        long double const y = right(point, {a, b});
                        long double scale = std::max(std::abs(left(point)), std::abs(right(point)));
                        scale /= std::pow(std::min(left.upper[0] - left.lower[0], right.upper[0] - right.lower[0]), int(a));
                        scale /= std::pow(std::min(left.upper[1] - left.lower[1], right.upper[1] - right.lower[1]), int(b));
                        test::check(std::abs(x - y) <= 1e-11L * std::max({std::abs(x), std::abs(y), scale}),
                            "shared-cell remainder traces are C3 in scaled physical coordinates");
                    }
                }
            }
        }
    }
    test::check(interfaces > 0, "continuity test exercises an adaptively refined bridge");
    ElectronPositronColdBridge<double> const regression(1e30, 1.01e30);
    auto const state = regression(1e30, 1005);
    auto const node = electronPositronHelmholtzNode(1e30L, 1005.L);
    relative(state.energyDensity.derivative({0, 1}), -1005 * node.derivative({0, 2}), 1e-10L,
        "former 1005 K cold-table failure retains the positive electron heat capacity");
    test::check(state.energyDensity.derivative({0, 1}) > 0 && state.entropyDensity.derivative({0, 2}) < 0,
        "cold heat capacity and tiny second entropy derivative have physical signs");
    std::ostringstream out;
    out << regression << '\n' << state;
    test::check(out.str().find("ElectronPositronColdBridge") != std::string::npos &&
        out.str().find("entropyDensity") != std::string::npos, "cold bridge and thermodynamics print through ostream");
}

void invalidTests() {
    using namespace mathlib;
    using Bridge = ElectronPositronColdBridge<double>;
    test::throws<std::invalid_argument>([] { Bridge bridge(0, 1e30); }, "zero lower density rejected");
    test::throws<std::invalid_argument>([] { Bridge bridge(1e30, 1e29); }, "reversed density range rejected");
    test::throws<std::invalid_argument>([] { Bridge bridge(1e15, 1e16); }, "nondegenerate cold bridge rejected");
    test::throws<std::invalid_argument>([] { Bridge bridge(1e38, 2e38, 1e8); }, "relativistically hot bridge rejected");
    test::throws<std::invalid_argument>([] { Bridge bridge(1e30, 2e30, 0); }, "zero upper temperature rejected");
    Bridge const bridge(1e30, 1.01e30);
    for (double const T : {-1., 2001., std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::quiet_NaN()}) {
        test::check(!bridge.contains(1e30, T), "invalid temperature is outside bridge");
        test::throws<std::out_of_range>([&] { bridge(1e30, T); }, "invalid query temperature rejected");
    }
    test::throws<std::out_of_range>([&] { bridge(9e29, 1000); }, "query density outside bridge rejected");
    test::throws<std::out_of_range>([&] { bridge.freeEnergyDensity(1e30, 1000, {4, 0}); },
        "unsupported density derivative rejected");
    test::throws<std::out_of_range>([&] { bridge.thermalFreeEnergyDensity(1e30, 1000, {0, 4}); },
        "unsupported thermal derivative rejected");
}

} // namespace

int main() {
    try {
        coefficientTests();
        endpointTests();
        directTests();
        invalidTests();
        std::cout << "Electron-positron cold bridge checks passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
