#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include <mathlib/physics/electron_positron_table.hpp>
#include "../test_support.hpp"

namespace {

template <class A, class B>
void relative(A actual, B expected, long double tolerance, std::string const &message) {
    long double const a = actual;
    long double const b = expected;
    test::check(std::isfinite(a) && std::isfinite(b) &&
        std::abs(a - b) <= tolerance * std::abs(b), message);
}

void nodeTests() {
    for (auto const point : {std::array{1e26, 1e9}, std::array{1e30, 1e8}, std::array{1e30, 1e3}}) {
        auto const node = mathlib::electronPositronHelmholtzNode(point[0], point[1]);
        auto const gas = mathlib::electronPositronGas(point[0], point[1]);
        double const P = gas.electrons.pressure + gas.positrons.pressure;
        double const u = gas.electrons.energyDensity + gas.positrons.energyDensity;
        relative(node.value, gas.μ * point[0] - P, 2e-10, "Helmholtz value agrees with direct Fermi gas");
        relative(node.derivative({1, 0}), gas.μ, 2e-10, "f_n equals independently solved chemical potential");
        relative(point[0] * node.derivative({1, 0}) - node.value, P, 2e-10,
            "Helmholtz pressure agrees with direct Fermi gas");
        relative(node.value - point[1] * node.derivative({0, 1}), u, 2e-10,
            "Helmholtz energy agrees with direct Fermi gas");
        test::check(node.derivative({0, 1}) < 0 && node.derivative({0, 2}) < 0 &&
            node.derivative({2, 0}) > 0, "entropy, heat capacity and isothermal compressibility are positive");
        for (int i = 0; i < decltype(node)::size(); ++i) {
            test::check(std::isfinite(node[i]), "every septic mixed corner derivative is finite");
        }
    }
}

void coldThermalTest(long double n) {
    using namespace mathlib;
    using namespace physical_constants;
    using Jet = AutoExpand<long double, 1, 3>;
    long double const T = 1e3L;
    auto const node = electronPositronHelmholtzNode(n, T);
    // Independently use the first two Sommerfeld free-energy corrections at
    // fixed n. Their omitted terms are O((kT/mu_F)^6), tiny at this state.
    Jet const N = Jet::variable(n, 0);
    Jet const q = (std::cbrt(3 * n / (8 * std::numbers::pi_v<long double>)) * h / (m_e * c)) *
        exp(log(N / n) / 3.L);
    Jet const a = mc2 * sqrt(1 + q * q);
    Jet const p = mc2 * q;
    long double const C = 8 * std::numbers::pi_v<long double> / (h * h * h * c * c * c);
    Jet const D = C * a * p;
    Jet const Dμ = C * (p + a * a / p);
    Jet const Dμμ = C * (3 * a / p - a * a * a / (p * p * p));
    long double const A = std::numbers::pi_v<long double> * std::numbers::pi_v<long double> / 6;
    long double const B = 7 * A * A / 10;
    Jet const quadratic = -A * k_B * k_B * D;
    Jet const quartic = k_B * k_B * k_B * k_B * (A * A / 2 * Dμ * Dμ / D - B * Dμμ);
    for (int i = 0; i <= 3; ++i) {
        relative(node.derivative({i, 1}), (2 * T * quadratic + 4 * T * T * T * quartic).derivative(Jet::MultiIndex{i}),
            2e-8L, "cold entropy density and its n derivatives retain the thermal correction");
        relative(node.derivative({i, 2}), (2 * quadratic + 12 * T * T * quartic).derivative(Jet::MultiIndex{i}),
            2e-8L, "cold heat capacity and its n derivatives retain the thermal correction");
        relative(node.derivative({i, 3}), (24 * T * quartic).derivative(Jet::MultiIndex{i}),
            2e-7L, "cold third T derivative and f_nnnTTT agree with Sommerfeld theory");
    }
}

void pairSymmetryTests() {
    using namespace mathlib;
    auto const node = electronPositronHelmholtzNode(0.L, 1e10L);
    auto const gas = electronPositronGas(0.L, 1e10L);
    relative(node.value, -gas.electrons.pressure - gas.positrons.pressure, 2e-10L,
        "zero net density retains finite pair pressure");
    relative(node.derivative({1, 0}), -physical_constants::mc2, 2e-14L,
        "pair symmetry gives zero total chemical potential");
    test::check(node.derivative({2, 0}) > 0, "pair susceptibility remains positive at zero net density");
    for (int b = 0; b <= 3; ++b) {
        test::check(node.derivative({3, b}) == 0, "odd density derivatives of the symmetric potential vanish");
        if (b > 0) {
            test::check(node.derivative({1, b}) == 0, "rest-energy shift has no thermal derivatives");
        }
    }
}

void relativisticMomentTests() {
    using namespace mathlib;
    using namespace electron_positron_helmholtz_detail;
    FermiDiracOptions<long double> options;
    options.relativeTolerance = 1e-12L;
    options.maxPanels = 256;
    for (long double const β : {16.L, 1686.L}) {
        Jet const z = β * (Jet(0.1L) + Jet::variable(0, 0));
        Jet const temperature = β * (1.L + Jet::variable(0, 1));
        long double const cutoff = tailCutoff(options.relativeTolerance) + 0.1L;
        auto const moments = hotMoments(z, temperature, cutoff, options);
        // Pressure and density are integrated separately. Their derivatives
        // must still satisfy dP/dz=N in dimensionless physical units.
        for (int a = 0; a <= 2; ++a) {
            for (int b = 0; a + b <= 2; ++b) {
                relative((a + 1) * moments[1].coefficient({a + 1, b}) / β,
                    moments[0].coefficient({a, b}), 1e-12L,
                    "separately integrated hot moments satisfy the pressure-density identity");
            }
        }
        if (β == 16) {
            // Overlap with the unsplit occupation integral checks all used
            // coefficients of the exact polynomial/remainder decomposition.
            auto const direct = centeredMoments(z, temperature, cutoff, options);
            for (size_t k = 0; k < moments.size(); ++k) {
                for (int i = 0; i < Jet::size(); ++i) {
                    auto const α = Jet::multiIndex(i);
                    if (α[1] <= 3 && (k == 0 || α[0] + α[1] <= 3)) {
                        relative(moments[k][i], direct[k][i], 1e-9L,
                            "hot polynomial subtraction agrees with independent unsplit quadrature");
                    }
                }
            }
        }
    }
}

void timmesDomainNodeTests() {
    using namespace mathlib;
    ElectronPositronOptions<long double> options;
    options.fermiDirac.maxPanels = 256;
    // Cover both extremes and intermediate regimes without constructing an
    // expensive full-domain interpolation table. This checks the reference
    // evaluator only; it does not certify interpolation on this whole domain.
    for (int const densityPower : {-12, -6, 0, 6, 12, 15}) {
        for (int const temperaturePower : {3, 5, 7, 9, 11, 13}) {
            long double const n = physical_constants::N_A * std::pow(10.L, densityPower);
            long double const T = std::pow(10.L, temperaturePower);
            auto const node = electronPositronHelmholtzNode(n, T, options);
            auto const gas = electronPositronGas(n, T, options);
            relative(node.value - T * node.derivative({0, 1}),
                gas.electrons.energyDensity + gas.positrons.energyDensity, 2e-10L,
                "Timmes-domain derivative samples agree with independent scalar energy");
        }
    }
    // This intermediate hot state exposes a near-zero coefficient in one
    // residual interval. Its two pieces must be integrated with a combined
    // error test, while retaining the relative tolerance on their small sum.
    long double const n = physical_constants::N_A * 1e15L;
    long double const T = 2709960938229.00390625L;
    auto const node = electronPositronHelmholtzNode(n, T, options);
    auto const gas = electronPositronGas(n, T, options);
    relative(node.value - T * node.derivative({0, 1}),
        gas.electrons.energyDensity + gas.positrons.energyDensity, 2e-10L,
        "hot residual intervals converge together at the former full-table failure state");
}

void tableTests() {
    using namespace mathlib;
    ElectronPositronTableOptions<double> options;
    options.refinement = {16, 1024};
    ElectronPositronTable<double> const table({1e26, 8e8}, {2e26, 1.2e9}, options);
    test::check(table.interpolation().maximumEstimatedError() <= 1,
        "table accepts only leaves satisfying the thermodynamic error test");
    for (auto const point : {std::array{1.17e26, 8.73e8}, std::array{1.83e26, 1.137e9}}) {
        auto const state = table(point[0], point[1]);
        auto const node = electronPositronHelmholtzNode(point[0], point[1]);
        auto const truth = electron_positron_table_detail::thermodynamics<double>(point[0], point[1],
            [&](size_t a, size_t b) { return node.derivative({int(a), int(b)}); });
        test::check(electron_positron_table_detail::error(state, truth, options) < 2,
            "independent off-stencil thermodynamic values and first/second derivatives agree with direct jets");
        auto const gas = electronPositronGas(point[0], point[1]);
        relative(state.pressure.value, gas.electrons.pressure + gas.positrons.pressure,
            2 * options.relativeTolerance, "tabular pressure matches independent scalar EOS");
        relative(state.energyDensity.value, gas.electrons.energyDensity + gas.positrons.energyDensity,
            2 * options.relativeTolerance, "tabular energy matches independent scalar EOS");
        // Maxwell relation and thermodynamic definitions must hold for the
        // same polynomial even when the interpolation error is nonzero.
        relative(state.chemicalPotential.derivative({0, 1}), -state.entropyDensity.derivative({1, 0}),
            2e-14, "Maxwell relation mu_T = -s_n");
        relative(state.energyDensity.derivative({0, 1}),
            point[1] * state.entropyDensity.derivative({0, 1}), 2e-14, "u_T = T s_T");
        relative(state.pressure.derivative({1, 0}),
            point[0] * state.chemicalPotential.derivative({1, 0}), 2e-14, "P_n = n mu_n");
    }
    test::check(table.contains(1e26, 8e8) && table.contains(2e26, 1.2e9), "table includes boundary nodes");
    test::throws<std::out_of_range>([&] { (void)table(9e25, 1e9); }, "table does not extrapolate");
    test::throws<std::out_of_range>([&] { (void)table(1e26, std::numeric_limits<double>::quiet_NaN()); },
        "table rejects nonfinite queries");
    std::ostringstream out;
    out << table << '\n' << table(1.5e26, 1e9) << '\n' << options;
    test::check(out.str().find("entropyDensity") != std::string::npos &&
        out.str().find("derivativeOrder=3") != std::string::npos, "new table types support stream printing");
}

void precisionLimitTests() {
    using namespace mathlib;
    ElectronPositronTableOptions<double> options;
    options.refinement.maxDepth = 0;
    // Cold thermal corrections are much smaller than the stored free energy.
    // A four-corner cell must fail its derivative check rather than report an
    // accepted table merely because its free-energy values agree closely.
    bool rejected = false;
    try {
        ElectronPositronTable<double> table({1e30, 1e3}, {1.01e30, 1.01e3}, options);
    } catch (std::runtime_error const &error) {
        rejected = std::string(error.what()).find("depth limit") != std::string::npos;
    }
    test::check(rejected, "cold cell cannot silently accept unresolved thermal derivatives");
}

void invalidTests() {
    using namespace mathlib;
    test::throws<std::invalid_argument>([] { (void)electronPositronHelmholtzNode(-1.0, 1e9); },
        "negative net density rejected by Helmholtz sampler");
    test::throws<std::invalid_argument>([] { (void)electronPositronHelmholtzNode(1e26, 0.0); },
        "zero temperature rejected by Helmholtz sampler");
    ElectronPositronTableOptions<double> options;
    options.relativeTolerance = 0;
    test::throws<std::invalid_argument>([&] { ElectronPositronTable<double> table({1e26, 1e9}, {2e26, 2e9}, options); },
        "invalid table tolerance rejected before sampling");
    options.relativeTolerance = 1e-3;
    options.absoluteTolerance.pressure.setDerivative({1, 0}, -1);
    test::throws<std::invalid_argument>([&] { ElectronPositronTable<double> table({1e26, 1e9}, {2e26, 2e9}, options); },
        "negative derivative error allowance rejected");
}

} // namespace

int main() {
    try {
        nodeTests();
        coldThermalTest(1e30L);
        coldThermalTest(mathlib::physical_constants::N_A * 1e15L);
        pairSymmetryTests();
        relativisticMomentTests();
        timmesDomainNodeTests();
        tableTests();
        precisionLimitTests();
        invalidTests();
        std::cout << "Electron-positron Helmholtz table checks passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
