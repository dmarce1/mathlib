#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

#include <mathlib/physics/electron_positron.hpp>
#include <mathlib/physics/physical_constants.hpp>
#include "data/electron_positron_reference.hpp"
#include "../test_support.hpp"

namespace {

using mathlib::physical_constants::m_e;
using mathlib::physical_constants::c;
using mathlib::physical_constants::k_B;
constexpr long double εRest = m_e * c * c;

template <class Real>
constexpr char const *scalarName() {
    return std::is_same_v<Real, float> ? "float" : std::is_same_v<Real, double> ? "double" : "long double";
}

template <class Real>
std::array<Real, 6> moments(mathlib::ElectronPositronGas<Real> const &gas) {
    return {gas.electrons.numberDensity, gas.electrons.energyDensity, gas.electrons.pressure,
        gas.positrons.numberDensity, gas.positrons.energyDensity, gas.positrons.pressure};
}

template <class Real>
void relative(Real actual, long double expected, long double tolerance, std::string const &message) {
    long double const allowed = tolerance * std::abs(expected) +
        4 * static_cast<long double>(std::numeric_limits<Real>::denorm_min());
    test::check(std::isfinite(actual) && std::abs(static_cast<long double>(actual) - expected) <= allowed,
        message);
}

template <class Real>
void referenceTests() {
    long double const ε = std::numeric_limits<Real>::epsilon();
    long double maximum = 0;
    for (auto const &reference : electron_positron_reference::cases) {
        Real const T = Real(reference.T);
        auto const forward = mathlib::electronPositronGasFromEta(Real(reference.η), T);
        auto const values = moments(forward);
        for (size_t i = 0; i < values.size(); ++i) {
            relative(values[i], reference.values[i], 4096 * ε,
                std::string(scalarName<Real>()) + " momentum reference " + reference.name +
                    " moment " + std::to_string(i));
            if (reference.values[i] >= std::numeric_limits<Real>::min()) {
                maximum = std::max(maximum, std::abs(static_cast<long double>(values[i]) / reference.values[i] - 1));
            }
        }
        Real const n = Real(reference.values[0] - reference.values[3]);
        auto const solved = mathlib::electronPositronGas(n, T);
        auto const solvedValues = moments(solved);
        for (size_t i = 0; i < solvedValues.size(); ++i) {
            relative(solvedValues[i], reference.values[i], 8192 * ε,
                std::string(scalarName<Real>()) + " Newton momentum reference " + reference.name +
                    " moment " + std::to_string(i));
        }
        test::check(std::abs(static_cast<long double>(solved.η) - reference.η) <=
            2048 * ε * std::max(1.0L, std::abs(reference.η)), "Newton recovers the independently specified η");
        relative(solved.netNumberDensity, n, 512 * ε, "Newton net density satisfies charge neutrality");
        test::check(std::isfinite(solved.numberDensityResidual) &&
            std::abs(solved.numberDensityResidual) <= Real(512 * ε) * n,
            "reported Newton density residual meets the relative tolerance");
        test::check(solved.iterations > 0 && solved.iterations <= 100,
            "nonzero-density Newton iteration count is within the default budget");
        relative(solved.β, k_B * static_cast<long double>(T) / εRest, 16 * ε,
            "dimensionless temperature uses CGS constants");
        relative(solved.μ, static_cast<long double>(solved.η) * k_B * T, 16 * ε,
            "chemical potential excludes the electron rest energy");
        test::check(std::abs(static_cast<long double>(solved.μTotal) - solved.μ - εRest) <=
            32 * ε * std::max(εRest, std::abs(static_cast<long double>(solved.μTotal))),
            "total chemical potential includes the electron rest energy");
    }
    std::cout << scalarName<Real>() << ": 36 direct momentum references and six Newton solves; max relative error="
              << maximum << '\n';
}

template <class Real>
void symmetryTests() {
    long double const ε = std::numeric_limits<Real>::epsilon();
    for (Real T : {Real(1e8), Real(1e9), Real(1e10)}) {
        auto const gas = mathlib::electronPositronGas(Real(0), T);
        test::check(gas.netNumberDensity == Real(0) && gas.numberDensityResidual == Real(0),
            "zero net density gives exact charge symmetry");
        test::check(gas.electrons.numberDensity == gas.positrons.numberDensity &&
            gas.electrons.pressure == gas.positrons.pressure,
            "charge-symmetric electrons and positrons have identical density and pressure");
        test::check(gas.μTotal == Real(0), "zero net density gives zero total chemical potential");
        relative(gas.μ, -εRest, 16 * ε, "charge-symmetric kinetic chemical potential equals minus rest energy");
        relative(gas.η, -εRest / (k_B * T), 16 * ε, "charge symmetry occurs at η=-1/β");
        long double const pairEnergy = 2 * εRest * gas.positrons.numberDensity;
        test::check(std::abs(static_cast<long double>(gas.positrons.energyDensity) -
            gas.electrons.energyDensity - pairEnergy) <= 32 * ε *
                static_cast<long double>(gas.positrons.energyDensity),
            "positron energy includes the pair-creation rest energy");
    }
}

template <class Real>
void smallChargeTests() {
    long double const ε = std::numeric_limits<Real>::epsilon();
    Real const T = Real(1e10);
    for (Real n : {Real(1e10), Real(1e15)}) {
        auto const gas = mathlib::electronPositronGas(n, T);
        test::check(gas.μTotal > Real(0), "tiny positive net density retains a positive total chemical potential");
        relative(gas.netNumberDensity, n, 512 * ε, "tiny net density survives cancellation between pair populations");
        test::check(std::abs(gas.numberDensityResidual) <= Real(512 * ε) * n,
            "tiny net-density Newton residual meets the relative tolerance");
        if (n == Real(1e10)) {
            test::check(gas.electrons.numberDensity == gas.positrons.numberDensity,
                "independent net density resolves charge below the rounded population difference");
        }
        long double const μ = static_cast<long double>(n) * k_B * T /
            electron_positron_reference::pairSusceptibilityAt1e10;
        relative(gas.μTotal, μ, 1024 * ε,
            "small-charge chemical potential agrees with independent momentum susceptibility");
    }
}

void limitingPhysicsTests() {
    auto const classical = mathlib::electronPositronGasFromEta(-30.0, 1e4);
    double const n = classical.electrons.numberDensity;
    relative(classical.electrons.pressure, n * k_B * 1e4L, 2e-6L,
        "cold dilute gas obeys P=n k_B T");
    relative(classical.electrons.energyDensity, 1.5L * n * k_B * 1e4L, 5e-6L,
        "cold dilute kinetic energy approaches 3/2 n k_B T");

    auto const relativistic = mathlib::electronPositronGas(0.0, 1e14);
    long double const energy = static_cast<long double>(relativistic.electrons.energyDensity) +
        relativistic.positrons.energyDensity;
    long double const pressure = static_cast<long double>(relativistic.electrons.pressure) +
        relativistic.positrons.pressure;
    relative(3 * pressure, energy, 1e-8L, "ultrarelativistic charge-symmetric gas approaches E=3P");
}

void domainTests() {
    double const infinity = std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    for (double n : {-1.0, infinity, nan}) {
        test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGas(n, 1e9); },
            "negative or nonfinite net density rejected");
    }
    for (double T : {0.0, -1.0, infinity, nan}) {
        test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGas(1e25, T); },
            "nonpositive or nonfinite temperature rejected by solve");
        test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGasFromEta(1.0, T); },
            "nonpositive or nonfinite temperature rejected by forward evaluation");
    }
    for (double η : {infinity, -infinity, nan}) {
        test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGasFromEta(η, 1e9); },
            "nonfinite degeneracy parameter rejected");
    }
    mathlib::ElectronPositronOptions<double> options;
    options.relativeTolerance = nan;
    test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGas(1e25, 1e9, options); },
        "nonfinite Newton relative tolerance rejected");
    options = {};
    options.absoluteTolerance = -1.0;
    test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGas(1e25, 1e9, options); },
        "negative Newton absolute tolerance rejected");
    options = {};
    options.maxIterations = 0;
    test::throws<std::invalid_argument>([&] { (void)mathlib::electronPositronGas(1e25, 1e9, options); },
        "zero Newton work budget rejected");
    options = {};
    options.maxIterations = 1;
    test::throws<std::runtime_error>([&] { (void)mathlib::electronPositronGas(1e30, 1e9, options); },
        "exhausted Newton work budget reports nonconvergence");

    mathlib::FermiDiracOptions<double> quadrature;
    quadrature.relativeTolerance = 0;
    quadrature.absoluteTolerance = 1e-12;
    auto const absoluteOnly = mathlib::electronPositronGasFromEta(0.0, 1e9, quadrature);
    auto const defaultTolerance = mathlib::electronPositronGasFromEta(0.0, 1e9);
    relative(absoluteOnly.electrons.numberDensity, defaultTolerance.electrons.numberDensity, 1e-12L,
        "forward gas accepts absolute-only Fermi-Dirac tolerance");
}

} // namespace

int main() {
    try {
        referenceTests<float>();
        referenceTests<double>();
        referenceTests<long double>();
        symmetryTests<float>();
        symmetryTests<double>();
        symmetryTests<long double>();
        smallChargeTests<float>();
        smallChargeTests<double>();
        smallChargeTests<long double>();
        limitingPhysicsTests();
        domainTests();
        std::cout << "electron-positron gas tests passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << "electron-positron gas test failure: " << error.what() << '\n';
        return 1;
    }
}
