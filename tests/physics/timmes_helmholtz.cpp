#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include <mathlib/physics/timmes_helmholtz.hpp>
#include "../test_support.hpp"

namespace {

using Real = long double;
namespace constants = mathlib::physical_constants::timmes;
Real constexpr π = std::numbers::pi_v<Real>;

void relative(Real actual, Real expected, Real tolerance, std::string const &message) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance * std::abs(expected)) {
        std::ostringstream detail;
        detail.precision(18);
        detail << message << ": actual=" << actual << ", expected=" << expected;
        test::check(false, detail.str());
    }
}

void scaled(Real actual, Real expected, Real scale, Real tolerance, std::string const &message) {
    relative(actual - expected + scale, scale, tolerance, message);
}

Real pressureDensityDerivative(mathlib::TimmesHelmholtzEntry<Real> const &entry, Real d) {
    auto const &f = entry.freeEnergy;
    return d * (2 * f[1] + d * f[3]);
}

Real degeneracy(mathlib::TimmesHelmholtzEntry<Real> const &entry, Real d, Real T) {
    auto const &f = entry.freeEnergy;
    return (f[0] + d * f[1]) / (constants::N_A * constants::k_B * T);
}

void classicalLimit() {
    using namespace constants;
    Real const d = 1e-12L, T = 1e3L;
    Real const A = N_A * k_B;
    Real const λ = h / std::sqrt(2 * π * m_e * k_B * T);
    Real const η = std::log(N_A * d * λ * λ * λ / 2);
    auto const entry = mathlib::timmesHelmholtzEntry(d, T);
    // Maxwell-Boltzmann nonrelativistic free energy: A T [log(n λ³/2)-1].
    // Relativistic corrections are O(kT/mc²), and degeneracy corrections are
    // O(exp(η)); both are below the explicit limit tolerances here.
    std::array<Real, 9> const expected{A * T * (η - 1), A * T / d,
        A * (η - 2.5L), -A * T / (d * d), -1.5L * A / T,
        A / d, -A / (d * d), 0, 0};
    std::array<std::array<int, 2>, 9> constexpr orders{{
        {0, 0}, {1, 0}, {0, 1}, {2, 0}, {0, 2}, {1, 1}, {2, 1}, {1, 2}, {2, 2}}};
    for (size_t i = 0; i < expected.size(); ++i) {
        Real const scale = A * T / (std::pow(d, orders[i][0]) * std::pow(T, orders[i][1]));
        scaled(entry.freeEnergy[i], expected[i], scale, 2e-6L,
            "specific free-energy derivatives have the dilute nonrelativistic limit");
    }
    auto const &f = entry.freeEnergy;
    Real const ηValue = degeneracy(entry, d, T);
    Real const ηd = (2 * f[1] + d * f[3]) / (A * T);
    Real const ηT = (f[2] + d * f[5]) / (A * T) - ηValue / T;
    Real const ηdT = (2 * f[5] + d * f[6]) / (A * T) - ηd / T;
    relative(pressureDensityDerivative(entry, d), A * T, 2e-7L, "classical P_d derived from free energy");
    relative(d * (2 * f[5] + d * f[6]), A, 2e-7L, "classical P_dT derived from free energy");
    relative(ηValue, η, 2e-7L, "classical eta derived from free energy");
    relative(ηd, 1 / d, 2e-7L, "classical eta_d derived from free energy");
    relative(ηT, -1.5L / T, 2e-6L, "classical eta_T derived from free energy");
    scaled(ηdT, 0, 1 / (d * T), 2e-7L, "classical eta_dT vanishes");
    relative(entry.numberDensitySum[0], N_A * d, 2e-12L, "cold dilute total number equals net number");
    relative(entry.numberDensitySum[1], N_A, 2e-12L, "cold dilute number density slope");
    scaled(entry.numberDensitySum[2], 0, N_A * d / T, 2e-12L, "cold dilute number temperature derivative");
    scaled(entry.numberDensitySum[3], 0, N_A / T, 2e-12L, "cold dilute number mixed derivative");
}

void degenerateLimit() {
    using namespace constants;
    Real const d = 1e6L, T = 1e3L;
    Real const n = N_A * d;
    Real const p = h * std::cbrt(3 * n / (8 * π));
    Real const E = std::hypot(mc2, p * c);
    Real const D = 8 * π * E * p / (h * h * h * c * c);
    Real const fTT = -π * π * k_B * k_B * D / (3 * d);
    auto const entry = mathlib::timmesHelmholtzEntry(d, T);
    // Leading Sommerfeld entropy/heat capacity and zero-T susceptibility are
    // independent of the interpolator and retain tiny thermal contributions.
    relative(entry.freeEnergy[2], T * fTT, 2e-7L, "cold Sommerfeld entropy");
    relative(entry.freeEnergy[4], fTT, 2e-7L, "cold Sommerfeld heat capacity");
    test::check(entry.freeEnergy[4] < 0, "cold heat capacity is positive");
    relative(pressureDensityDerivative(entry, d), n * N_A / D, 2e-7L,
        "cold isothermal compressibility");
    relative((2 * entry.freeEnergy[1] + d * entry.freeEnergy[3]) / (N_A * k_B * T),
        N_A / (D * k_B * T), 2e-7L,
        "cold chemical-potential density derivative");
    relative(entry.numberDensitySum[0], n, 2e-12L, "cold total number equals net number");
    relative(entry.numberDensitySum[1], N_A, 2e-12L, "cold number slope");
    test::check(entry.numberDensitySum[2] == 0 && entry.numberDensitySum[3] == 0,
        "exponentially absent pairs do not create spurious thermal number derivatives");
}

void ultrarelativisticPairs() {
    using namespace constants;
    Real const d = 1e-6L, T = 1e13L;
    Real const kT = k_B * T;
    Real const Q = kT / (h * c);
    Real const Q3 = Q * Q * Q;
    Real const P = 14 * std::pow(π, 5) * kT * Q3 / 45;
    Real const ζd = 3 * N_A / (8 * std::pow(π, 3) * Q3);
    Real const sum = 24 * π * 1.2020569031595942854L * Q3;
    Real const sumd = 32 * π * std::log(2.L) * Q3 * ζd * ζd * d;
    auto const entry = mathlib::timmesHelmholtzEntry(d, T);
    // The leading massless pair gas checks derivatives that become extremely
    // small with net charge, including the mixed number-density derivative.
    std::array<Real, 9> const f{-P / d, P / (d * d), -4 * P / (d * T),
        -2 * P / (d * d * d), -12 * P / (d * T * T), 4 * P / (d * d * T),
        -8 * P / (d * d * d * T), 12 * P / (d * d * T * T),
        -24 * P / (d * d * d * T * T)};
    for (size_t i = 0; i < f.size(); ++i) {
        relative(entry.freeEnergy[i], f[i], 2e-6L, "massless pair free-energy derivative");
    }
    std::array<Real, 4> const number{sum, sumd, 3 * sum / T, -3 * sumd / T};
    for (size_t i = 0; i < 4; ++i) {
        relative(entry.numberDensitySum[i], number[i], 2e-6L,
            "massless pair total number derivative");
    }
}

void finiteDifferenceNumberDensity() {
    Real const d = 1e5L, T = 3e9L;
    Real const δd = 1e-3L * d, δT = 1e-3L * T;
    auto const center = mathlib::timmesHelmholtzEntry(d, T);
    auto const lowD = mathlib::timmesHelmholtzEntry(d - δd, T);
    auto const highD = mathlib::timmesHelmholtzEntry(d + δd, T);
    auto const lowT = mathlib::timmesHelmholtzEntry(d, T - δT);
    auto const highT = mathlib::timmesHelmholtzEntry(d, T + δT);
    auto check = [&](auto member) {
        auto const &v = center.*member;
        relative(v[1], ((highD.*member)[0] - (lowD.*member)[0]) / (2 * δd), 2e-5L,
            "auxiliary density derivative agrees with independent shifted samples");
        relative(v[2], ((highT.*member)[0] - (lowT.*member)[0]) / (2 * δT), 2e-5L,
            "auxiliary temperature derivative agrees with independent shifted samples");
        relative(v[3], ((highT.*member)[1] - (lowT.*member)[1]) / (2 * δT), 3e-5L,
            "auxiliary mixed derivative agrees with independent shifted samples");
    };
    check(&mathlib::TimmesHelmholtzEntry<Real>::numberDensitySum);
}

void historicalValues() {
    // Selected grid entries from https://cococubed.com/codes/eos/helmholtz.tbz,
    // helmholtz/helm_table.dat (541 x 201). The original numerical mixed
    // third/fourth derivatives are not accuracy references; compare the six
    // principal columns at a well-resolved, moderately degenerate state.
    auto const entry = mathlib::timmesHelmholtzEntry(1e3L, 1e8L);
    std::array<Real, 6> const expected{-2.57101294261010640e16L, 8.48880244712598535e12L,
        -3.87100266521246254e8L, -8.31501304574148369e9L, -1.28459564434219753L,
        8.21988164610675303e4L};
    for (size_t i = 0; i < expected.size(); ++i) {
        relative(entry.freeEnergy[i], expected[i], 2e-7L, "legacy-constant principal table values");
    }
    relative(degeneracy(entry, 1e3L, 1e8L), -2.07124706115100787L, 2e-7L,
        "legacy degeneracy convention derived from free energy");
    relative(entry.numberDensitySum[0], 6.02214179300000018e26L, 2e-12L,
        "legacy Avogadro constant sets table number density");
}

void gridRegression() {
    // This actual first-temperature-row point exposed cancellation in an
    // otherwise unused Fermi-Dirac derivative during complete-grid generation.
    for (auto const point : {std::array{7.0794578438413877e-6L, 1e3L},
             std::array{1e-12L, 1e13L}, std::array{1e15L, 1e3L},
             std::array{1e15L, 1e13L}}) {
        auto const entry = mathlib::timmesHelmholtzEntry(point[0], point[1]);
        for (Real const value : entry.numberDensitySum) {
            test::check(std::isfinite(value), "Timmes grid number-density derivatives are finite");
        }
        for (Real const value : entry.freeEnergy) {
            test::check(std::isfinite(value), "Timmes grid free-energy derivatives are finite");
        }
        test::check(entry.freeEnergy[4] < 0 && entry.freeEnergy[1] > 0,
            "Timmes grid states retain positive heat capacity and pressure");
    }
    // Use the rounded double inputs from the complete-grid failure, where a
    // centered mixed density coefficient nearly cancels its polynomial part.
    for (auto const &intermediate : {
             mathlib::timmesHelmholtzEntry(316227766.01683795, 5623413251.903491),
             mathlib::timmesHelmholtzEntry(39810717055.349854, 22387211385.683468),
             mathlib::timmesHelmholtzEntry(446683592150965.31, 281838293126.44604)}) {
        for (double const value : intermediate.freeEnergy) {
            test::check(std::isfinite(value), "intermediate hot grid free-energy derivatives converge");
        }
        for (double const value : intermediate.numberDensitySum) {
            test::check(std::isfinite(value), "intermediate hot grid number-density derivatives converge");
        }
        test::check(intermediate.freeEnergy[4] < 0 && intermediate.freeEnergy[1] > 0,
            "intermediate hot grid state has positive heat capacity and pressure");
    }
}

void speciesBranchOverlap() {
    using namespace mathlib;
    using Jet = timmes_helmholtz_detail::Jet;
    FermiDiracOptions<Real> options;
    options.relativeTolerance = 1e-12L;
    Real const cutoff = electron_positron_helmholtz_detail::tailCutoff(options.relativeTolerance);
    // The noncentered species changes its integration formula at eta=8.
    // Evaluate both representations at exactly the same point over a wide
    // temperature range, including every coefficient used by this table.
    for (Real const β0 : {1e-7L, 0.01L, 1.L, 100.L}) {
        Jet const y = β0 * (8.L + Jet::variable(0, 0));
        Jet const β = β0 * (1.L + Jet::variable(0, 1));
        auto const direct = timmes_helmholtz_detail::speciesMoments(y, β, cutoff, options);
        auto const split = electron_positron_helmholtz_detail::species(y, β, options);
        for (size_t moment = 0; moment < direct.size(); ++moment) {
            for (int i = 0; i < Jet::size(); ++i) {
                auto const α = Jet::multiIndex(i);
                if (α[1] <= 2 && (moment == 0 || α[0] + α[1] <= 2)) {
                    relative(direct[moment][i], split[moment][i], 2e-10L,
                        "physical and surface/bulk moments agree at the eta branch boundary");
                }
            }
        }
    }
}

void hotBranchOverlap() {
    using namespace mathlib;
    using namespace electron_positron_helmholtz_detail;
    using Jet = timmes_helmholtz_detail::Jet;
    FermiDiracOptions<Real> options;
    options.relativeTolerance = 1e-12L;
    Real const cutoff = tailCutoff(options.relativeTolerance);
    // The polynomial/remainder decomposition is exact, so it can overlap
    // direct paired occupation integration even at beta=0.5. Include almost
    // symmetric pairs and appreciable charge asymmetry at this new boundary.
    for (Real const ζ : {1e-12L, 0.1L, 1.L, 6.L, 7.L}) {
        Jet const z = 0.5L * (ζ + Jet::variable(0, 0));
        Jet const β = 0.5L * (1.L + Jet::variable(0, 1));
        auto const direct = centeredMoments(z, β, cutoff + ζ, options, 2);
        auto const split = hotMoments(z, β, cutoff + ζ, options, 2);
        for (size_t moment = 0; moment < direct.size(); ++moment) {
            for (int i = 0; i < Jet::size(); ++i) {
                auto const α = Jet::multiIndex(i);
                if (α[1] <= 2 && (moment == 0 || α[0] + α[1] <= 2)) {
                    relative(split[moment][i], direct[moment][i], 2e-9L,
                        "hot polynomial subtraction agrees with direct paired moments at beta=0.5");
                }
            }
        }
    }
}

void pairedSpeciesAgreement() {
    using namespace mathlib;
    using namespace electron_positron_helmholtz_detail;
    using Jet = timmes_helmholtz_detail::Jet;
    FermiDiracOptions<Real> options;
    options.relativeTolerance = 1e-12L;
    Real const cutoff = tailCutoff(options.relativeTolerance);
    std::array<Real, 4> const temperatures{0.5L, 4.L, 16.L, 100.L};
    // Independent 70- and 90-decimal-digit quadrature agreed on these values;
    // reproduce them with tests/physics/generate_timmes_reference.py.
    // For q(x)=1/(1+exp(x)), set B(x)=2q''(x)+xq'''(x). At zeta=16,
    // the normalized Taylor coefficient N_{21} is
    // -3 beta/2 integral E sqrt(E²-1) [B(x)-B(x+32)] dx,
    // with E=beta(x+16), x from 1/beta-16 to infinity. This scalar occupation
    // derivative integral is independent of either production decomposition.
    std::array<Real, 4> const reference{
        4.31256705082196125494e-5L, 5.10521934489428851372e-6L,
        1.27527868671866111855e-6L, 2.04033930217858658475e-7L};
    for (size_t point = 0; point < temperatures.size(); ++point) {
        Real const β0 = temperatures[point];
        Jet const z = β0 * (16.L + Jet::variable(0, 0));
        Jet const β = β0 * (1.L + Jet::variable(0, 1));
        auto const paired = hotMoments(z, β, cutoff + 16, options, 2);
        auto const electrons = timmes_helmholtz_detail::speciesMoments(z - 1.L, β, cutoff, options);
        auto const positrons = timmes_helmholtz_detail::speciesMoments(-z - 1.L, β, cutoff, options);
        std::array<Jet, 2> const individual{electrons[0] - positrons[0], electrons[1] + positrons[1]};
        for (size_t moment = 0; moment < paired.size(); ++moment) {
            for (int i = 0; i < Jet::size(); ++i) {
                auto const α = Jet::multiIndex(i);
                if (α[1] <= 2 && (moment == 0 || α[0] + α[1] <= 2)) {
                    if (moment == 0 && α[0] == 2 && α[1] == 1) {
                        // Its leading massless coefficient is identically
                        // zero. Separate Fermi-integral combinations lose
                        // relative digits here, so compare branches on the
                        // natural beta³ density scale and independently
                        // check the small paired remainder against the oracle.
                        scaled(individual[moment][i], paired[moment][i], β0 * β0 * β0, 2e-12L,
                            "paired moment cancellation is small on the density scale");
                        relative(paired[moment][i], reference[point], 2e-10L,
                            "paired small mixed density coefficient matches high-precision quadrature");
                    } else {
                        relative(paired[moment][i], individual[moment][i], 2e-9L,
                            "paired and individual species moments agree at zeta=16");
                    }
                }
            }
        }
    }
}

void coldBranchOverlap() {
    using namespace mathlib;
    using namespace electron_positron_helmholtz_detail;
    using Jet = timmes_helmholtz_detail::Jet;
    FermiDiracOptions<Real> options;
    options.relativeTolerance = 1e-12L;
    options.maxPanels = 256;
    Real const cutoff = tailCutoff(options.relativeTolerance);
    for (Real const β0 : {0.5L, 4.L, 5.L, 16.L, 100.L}) {
        Jet const x = Jet::variable(0, 0), t = Jet::variable(0, 1);
        Jet const y = β0 * (2 * cutoff + x);
        Jet const β = β0 * (1.L + t);
        auto const hot = hotMoments(y + 1.L, β, 3 * cutoff + 1 / β0, options, 2);
        auto cold = coldMoments(y, β0 * β0 * (1.L + t), cutoff, options, 2);
        // The cold moments use beta² as the thermal coordinate; convert to
        // the same fractional temperature increment used by the hot moments.
        for (auto &moment : cold) {
            moment = compose(moment, x, 2.L * t + t * t);
        }
        for (size_t moment = 0; moment < hot.size(); ++moment) {
            for (int i = 0; i < Jet::size(); ++i) {
                auto const α = Jet::multiIndex(i);
                // The cold pressure antiderivative intentionally omits its
                // integration constant, so only pressure derivatives match.
                bool const required = α[1] <= 2 && (moment == 0 ||
                    (α[0] + α[1] <= 2 && α[0] + α[1] > 0));
                if (required) {
                    relative(hot[moment][i], cold[moment][i], 2e-10L,
                        "hot and cold moments agree at the eta=2*cutoff transition");
                }
            }
        }
    }
}

void numberSumRepresentations() {
    using namespace mathlib;
    using namespace electron_positron_helmholtz_detail;
    using Jet = timmes_helmholtz_detail::SumJet;
    FermiDiracOptions<Real> options;
    options.relativeTolerance = 1e-12L;
    options.maxPanels = 256;
    Real const cutoff = tailCutoff(options.relativeTolerance);
    for (Real const β0 : {4.L, 48.L}) {
        for (Real const ζ : {8.L, 12.L, 16.L}) {
            Jet const x = Jet::variable(0, 0), t = Jet::variable(0, 1);
            Jet const z = β0 * (ζ + x), β = β0 * (1.L + t);
            Jet const net = hotMoments(z, β, cutoff + ζ, options, 2)[0];
            Jet const paired = timmes_helmholtz_detail::pairNumberSum(z, β, cutoff + ζ, options);
            Jet const positron = timmes_helmholtz_detail::speciesMoments(-z - 1.L, β, cutoff, options)[0];
            Real const nScale = std::max(net.value, net.coefficient({1, 0}));
            Jet const series = net / nScale;
            Jet const target = Jet(series.value) + x;
            Jet inverse;
            for (int degree = 1; degree <= Jet::kOrder; ++degree) {
                Jet const residual = compose(series, inverse, t) - target;
                for (int i = 1; i < Jet::size(); ++i) {
                    auto const α = Jet::multiIndex(i);
                    if (α[0] + α[1] == degree) {
                        inverse[i] = -residual[i] / series.coefficient({1, 0});
                    }
                }
            }
            Jet const direct = compose(paired, inverse, t);
            Jet const neutral = net.value + nScale * x + 2.L * compose(positron, inverse, t);
            // Compare after imposing fixed net density. This exposes the
            // cancellation of electron thermal derivatives in a direct sum,
            // which comparison at fixed chemical potential would miss.
            for (auto const α : {Jet::MultiIndex{0, 0}, Jet::MultiIndex{1, 0},
                     Jet::MultiIndex{0, 1}, Jet::MultiIndex{1, 1}}) {
                relative(direct.coefficient(α), neutral.coefficient(α), 2e-9L,
                    "paired total number agrees with neutrality plus twice the positron number");
            }
        }
    }
}

void interfaceTests() {
    test::throws<std::invalid_argument>([] { (void)mathlib::timmesHelmholtzEntry(0.L, 1e3L); },
        "zero specific-free-energy density rejected");
    test::throws<std::invalid_argument>([] { (void)mathlib::timmesHelmholtzEntry(1.L, 0.L); },
        "zero temperature rejected");
    test::throws<std::invalid_argument>([] {
        (void)mathlib::timmesHelmholtzEntry(std::numeric_limits<Real>::infinity(), 1e3L);
    }, "nonfinite density rejected");
    auto const entry = mathlib::timmesHelmholtzEntry(1e3L, 1e8L);
    auto const narrow = mathlib::timmesHelmholtzEntry(1e3, 1e8);
    for (size_t i = 0; i < entry.freeEnergy.size(); ++i) {
        relative(narrow.freeEnergy[i], entry.freeEnergy[i], 2e-10L, "double output retains the sampled derivatives");
    }
    std::ostringstream stream;
    stream << entry;
    test::check(stream.str().find("numberDensitySum") != std::string::npos,
        "Timmes entries support stream formatting");
}

} // namespace

int main() {
    try {
        classicalLimit();
        degenerateLimit();
        ultrarelativisticPairs();
        finiteDifferenceNumberDensity();
        historicalValues();
        gridRegression();
        speciesBranchOverlap();
        hotBranchOverlap();
        pairedSpeciesAgreement();
        coldBranchOverlap();
        numberSumRepresentations();
        interfaceTests();
        std::cout << "Timmes Helmholtz table checks passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
