#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <ostream>

#include <mathlib/physics/electron_positron_helmholtz.hpp>

namespace mathlib {

// One point of a two-block, thirteen-entry table on Timmes' grid. The independent
// variables are d=ρY_e [g/cm³] and T [K]. All entries are physical derivatives,
// without factorials or logarithmic-coordinate factors. F=f_volume/d is in erg/g.
template <std::floating_point Real> struct TimmesHelmholtzEntry {
    // F, F_d, F_T, F_dd, F_TT, F_dT, F_ddT, F_dTT, F_ddTT.
    std::array<Real, 9> freeEnergy{};
    // The number block is ordered value, d derivative, T derivative, dT.
    std::array<Real, 4> numberDensitySum{}; // n_e+n_p, cm^-3
};

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, TimmesHelmholtzEntry<Real> const &entry) {
    auto print = [&](char const *name, auto const &values) {
        out << "  " << name << "=[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << values[i];
        }
        out << "]\n";
    };
    out << "TimmesHelmholtzEntry{\n";
    print("freeEnergy", entry.freeEnergy);
    print("numberDensitySum", entry.numberDensitySum);
    return out << '}';
}

namespace timmes_helmholtz_detail {

using Jet = AutoExpand<long double, 2, 3, AutoExpandDegree::Total, AutoExpandStorage::Taylor>;
using SumJet = AutoExpand<long double, 2, 2, AutoExpandDegree::Total, AutoExpandStorage::Taylor>;

// Integrate physical density and pressure together. Separate Fermi-integral
// derivatives can nearly cancel before they are combined into these moments,
// imposing an unrelated quadrature requirement on the individual integrals.
template <class Expansion>
std::array<Expansion, 2> speciesMoments(Expansion const &y, Expansion const &β, long double cutoff,
    FermiDiracOptions<long double> const &options) {
    using namespace electron_positron_helmholtz_detail;
    using Jet = Expansion;
    Jet const η = y / β;
    if (η.value < std::log(std::numeric_limits<long double>::min()) / 2) {
        return {};
    }
    if (η.value > 8) {
        // In a degenerate species, direct temperature derivatives integrate
        // strongly cancelling kernels. The Fermi-integral surface/bulk split
        // removes that cancellation before quadrature.
        return species(y, β, options);
    }
    Jet const A = (3 * std::numbers::sqrt2_v<long double>) * β * sqrt(β);
    long double const surface = std::sqrt(std::max(0.L, η.value));
    return integrate([&](long double t) {
        long double const x = t * t;
        Jet const z = η - x;
        Jet const e = exp(z.value > 0 ? -z : z);
        Jet const occupation = z.value > 0 ? 1.L / (1.L + e) : e / (1.L + e);
        Jet const measure = (2 * t * t) * A * sqrt(1.L + (x / 2) * β) * occupation;
        return std::array<Jet, 2>{measure * (1.L + x * β),
            (2.L / 3) * measure * β * x * (1.L + (x / 2) * β)};
    }, std::sqrt(std::max(0.L, η.value) + cutoff), options, surface, 2, 2);
}

// At pair symmetry a direct sum of the two occupations is well conditioned.
// Only order two is needed for the last auxiliary table block.
inline SumJet pairNumberSum(SumJet const &z, SumJet const &β, long double cutoff,
    FermiDiracOptions<long double> const &options) {
    using namespace electron_positron_helmholtz_detail;
    auto const hyperbolic = sinhCosh(z / β);
    SumJet const A = (3 * std::numbers::sqrt2_v<long double>) * β * sqrt(β);
    return integrate([&](long double t) {
        long double const x = t * t;
        SumJet const e = exp(-1.L / β - x);
        SumJet const denominator = 1.L + 2.L * e * hyperbolic[1] + e * e;
        SumJet const sum = 2.L * e * (hyperbolic[1] + e) / denominator;
        SumJet const measure = (2 * t * t) * A * sqrt(1.L + (x / 2) * β);
        return std::array<SumJet, 2>{measure * (1.L + x * β) * sum, SumJet{}};
    }, std::sqrt(cutoff), options)[0];
}

} // namespace timmes_helmholtz_detail

// Sample the free energy and total electron/positron number density using the
// historical physical constants of Timmes' generator. No interpolation is involved.
// n and T are rescaled to preserve the dimensionless density and temperature
// of the historical EOS while reusing our modern-constant scalar Newton solve.
// Order-three analytic series suffice: F_ddTT follows from μ_nTT.
template <std::floating_point Real>
TimmesHelmholtzEntry<Real> timmesHelmholtzEntry(Real d, Real T, ElectronPositronOptions<Real> options = {}) {
    using namespace electron_positron_helmholtz_detail;
    using Jet = timmes_helmholtz_detail::Jet;
    using SumJet = timmes_helmholtz_detail::SumJet;
    namespace constants = physical_constants;
    namespace legacy = physical_constants::timmes;
    if (!std::isfinite(d) || d <= 0 || !std::isfinite(T) || T <= 0) {
        throw std::invalid_argument("Timmes table density and temperature must be finite and positive");
    }
    long double const d0 = static_cast<long double>(d);
    long double const T0 = static_cast<long double>(T);
    long double const oldK = (8 * std::numbers::pi_v<long double> / 3) *
        std::pow(legacy::m_e * legacy::c / legacy::h, 3);
    long double const densityFactor = legacy::N_A * K / oldK;
    long double const temperatureFactor = (legacy::k_B / legacy::mc2) /
        (constants::k_B / constants::mc2);
    long double const pressureFactor = (oldK / K) * (legacy::mc2 / constants::mc2);
    long double const n = densityFactor * d0;
    long double const temperature = temperatureFactor * T0;
    auto work = electron_positron_detail::workingOptions(options.fermiDirac);
    work.relativeTolerance = std::max(work.relativeTolerance, 1e-12L);
    ElectronPositronOptions<long double> const solveOptions{static_cast<long double>(options.relativeTolerance),
        static_cast<long double>(options.absoluteTolerance), options.maxIterations, work};
    auto const gas = electronPositronGas(n, temperature, solveOptions);
    long double const β0 = gas.β;
    long double const ζ0 = gas.μTotal / (constants::mc2 * β0);
    long double const y0 = gas.μ / constants::mc2;
    long double const cutoff = tailCutoff(work.relativeTolerance);
    bool const cold = gas.η > 2 * cutoff;
    // Every noncold relativistic state uses the exact polynomial subtraction.
    // Here η<=2*cutoff and β>1/2 imply ζ<=2*cutoff+2, safely within the
    // hyperbolic occupation's range. Cold states use the sea/surface split.
    bool const centered = !cold && (β0 > 0.5L || std::abs(ζ0) < 8.L);
    bool const symmetricNumberSum = std::abs(ζ0) < 8.L;
    long double const rootScale = centered ? β0 : std::max(std::abs(y0), β0);
    Jet const x = Jet::variable(0, 0);
    Jet const t = Jet::variable(0, 1);
    Jet const root = Jet(centered ? gas.μTotal / constants::mc2 : y0) + rootScale * x;
    std::array<Jet, 2> moments;
    SumJet numberSum;
    if (cold) {
        moments = coldMoments(root, (β0 * β0) * (1.L + t), cutoff, work, 2);
    } else {
        Jet const β = β0 * (1.L + t);
        if (centered) {
            // Even near β≈1, N_μμT cancels the leading relativistic polynomial.
            // Its exact subtraction is needed well before the ultrahot regime.
            moments = β0 > 0.5L ? hotMoments(root, β, cutoff + std::abs(ζ0), work, 2) :
                centeredMoments(root, β, cutoff + std::abs(ζ0), work, 2);
            SumJet sumRoot, sumβ;
            sumRoot += root;
            sumβ += β;
            if (symmetricNumberSum) {
                numberSum = timmes_helmholtz_detail::pairNumberSum(sumRoot, sumβ,
                    cutoff + std::abs(ζ0), work);
            } else {
                // This root is μ_total/(mc²), so the positron kinetic
                // chemical potential is -root-1. Use n+2n_p below.
                numberSum = 2.L * timmes_helmholtz_detail::speciesMoments(
                    -sumRoot - 1.L, sumβ, cutoff, work)[0];
            }
        } else {
            auto const electrons = timmes_helmholtz_detail::speciesMoments(root, β, cutoff, work);
            auto const positrons = timmes_helmholtz_detail::speciesMoments(-root - 2.L, β, cutoff, work);
            moments = {electrons[0] - positrons[0], electrons[1] + positrons[1]};
            // Charge neutrality gives n_e+n_p=n+2n_p exactly. This
            // retains vanishing thermal derivatives when positrons disappear.
            numberSum += 2.L * positrons[0];
        }
    }
    long double const susceptibility = moments[0].coefficient({1, 0}) * K;
    if (!(susceptibility > 0) || !std::isfinite(susceptibility)) {
        throw std::range_error("Timmes table density susceptibility is not representable");
    }
    long double const nScale = std::max(n, susceptibility);
    Jet densitySeries = (K / nScale) * moments[0];
    densitySeries.value = n / nScale;
    Jet const target = Jet(densitySeries.value) + x;
    long double const jacobian = densitySeries.coefficient({1, 0});
    Jet inverse;
    for (int degree = 1; degree <= Jet::kOrder; ++degree) {
        Jet const residual = compose(densitySeries, inverse, t) - target;
        for (int i = 1; i < Jet::size(); ++i) {
            auto const α = Jet::multiIndex(i);
            if (α[0] + α[1] == degree) {
                inverse[i] = -residual[i] / jacobian;
            }
        }
    }
    Jet μ = constants::mc2 * (Jet(y0) + rootScale * inverse);
    Jet const number = Jet(n) + nScale * x;
    Jet f = μ * number - (K * constants::mc2) * compose(moments[1], inverse, t);
    if (cold) {
        // The cold series uses β². Restore τ=(T-T0)/T0 before taking derivatives.
        Jet const w = 2.L * t + t * t;
        μ = compose(μ, x, w);
        f = compose(f, x, w);
    }
    f.value = gas.μ * n - gas.electrons.pressure - gas.positrons.pressure;
    if (cold) {
        // Positrons are exponentially absent on the cold branch. Neutrality
        // then makes the total number density the prescribed net density.
        numberSum.value = n;
        numberSum.coefficient({1, 0}) = nScale;
    } else {
        SumJet inverse2, t2;
        inverse2 += inverse;
        t2 += t;
        numberSum = K * compose(numberSum, inverse2, t2);
        if (!symmetricNumberSum) {
            numberSum.value += n;
            numberSum.coefficient({1, 0}) += nScale;
        }
        numberSum.value = symmetricNumberSum ? gas.electrons.numberDensity + gas.positrons.numberDensity :
            n + 2 * gas.positrons.numberDensity;
    }
    // Derivatives below use physical d and T. f_n=μ avoids cancelling the
    // differentiated Legendre transform, including the fourth derivative.
    auto volumeDerivative = [&](int a, int b) {
        long double value = a == 0 ? f.derivative({0, b}) : μ.derivative({a - 1, b});
        for (int i = 0; i < a; ++i) {
            value *= densityFactor;
            if (i > 0) {
                value /= nScale;
            }
        }
        for (int j = 0; j < b; ++j) {
            value /= T0;
        }
        return pressureFactor * value;
    };
    auto specificDerivative = [&](int a, int b) {
        long double value = volumeDerivative(a, b) / d0;
        if (a >= 1) {
            value -= a * volumeDerivative(a - 1, b) / (d0 * d0);
        }
        if (a == 2) {
            value += 2 * volumeDerivative(0, b) / (d0 * d0 * d0);
        }
        return value;
    };
    TimmesHelmholtzEntry<Real> result;
    std::array<std::array<int, 2>, 9> constexpr freeOrders{{
        {0, 0}, {1, 0}, {0, 1}, {2, 0}, {0, 2}, {1, 1}, {2, 1}, {1, 2}, {2, 2}}};
    for (size_t i = 0; i < freeOrders.size(); ++i) {
        result.freeEnergy[i] = electron_positron_detail::represent<Real>(
            specificDerivative(freeOrders[i][0], freeOrders[i][1]));
    }
    std::array<std::array<int, 2>, 4> constexpr auxiliaryOrders{{{0, 0}, {1, 0}, {0, 1}, {1, 1}}};
    for (size_t i = 0; i < auxiliaryOrders.size(); ++i) {
        auto const [a, b] = auxiliaryOrders[i];
        long double sumDerivative = (oldK / K) * numberSum.derivative({a, b});
        if (a == 1) {
            long double const factor = densityFactor / nScale;
            sumDerivative *= factor;
        }
        if (b == 1) {
            sumDerivative /= T0;
        }
        result.numberDensitySum[i] = electron_positron_detail::represent<Real>(sumDerivative);
    }
    return result;
}

} // namespace mathlib
