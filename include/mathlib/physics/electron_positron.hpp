#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <ostream>
#include <stdexcept>

#include <mathlib/fermi_dirac.hpp>
#include <mathlib/physics/physical_constants.hpp>

namespace mathlib {

template <std::floating_point Real> struct FermiGasSpecies {
    Real numberDensity{}; // cm^-3
    Real energyDensity{}; // erg/cm^3: kinetic for electrons, kinetic + 2mc2n for positrons
    Real pressure{}; // dyn/cm^2
};

template <std::floating_point Real> struct ElectronPositronGas {
    Real η{}; // electron degeneracy, excluding rest mass
    Real β{}; // k_B T / mc2
    Real μ{}; // electron chemical potential excluding rest mass, erg
    Real μTotal{}; // electron chemical potential including rest mass, erg
    FermiGasSpecies<Real> electrons;
    FermiGasSpecies<Real> positrons;
    Real netNumberDensity{}; // evaluated independently near pair symmetry
    Real numberDensityResidual{}; // evaluated net density minus requested density
    size_t iterations{};
};

template <std::floating_point Real> struct ElectronPositronOptions {
    Real relativeTolerance = Real(256) * std::numeric_limits<Real>::epsilon();
    Real absoluteTolerance = Real(0); // cm^-3
    size_t maxIterations = 100;
    FermiDiracOptions<Real> fermiDirac{};
};

// Use the destination stream's precision and numeric format; leave its settings intact.
template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, FermiGasSpecies<Real> const &gas) {
    return out << "FermiGasSpecies{numberDensity=" << gas.numberDensity << " cm^-3"
        << ", energyDensity=" << gas.energyDensity << " erg/cm^3"
        << ", pressure=" << gas.pressure << " dyn/cm^2}";
}

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, ElectronPositronGas<Real> const &gas) {
    return out << "ElectronPositronGas{\n"
        << "  η=" << gas.η << ", β=" << gas.β << '\n'
        << "  μ=" << gas.μ << " erg (excluding rest energy)\n"
        << "  μTotal=" << gas.μTotal << " erg (including rest energy)\n"
        << "  electrons=" << gas.electrons << '\n'
        << "  positrons=" << gas.positrons << '\n'
        << "  energy convention: electron kinetic; positron kinetic + 2 m_e c^2 n_p\n"
        << "  netNumberDensity=" << gas.netNumberDensity << " cm^-3\n"
        << "  numberDensityResidual=" << gas.numberDensityResidual << " cm^-3\n"
        << "  iterations=" << gas.iterations << "\n}";
}

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, ElectronPositronOptions<Real> const &options) {
    return out << "ElectronPositronOptions{relativeTolerance=" << options.relativeTolerance
        << ", absoluteTolerance=" << options.absoluteTolerance << " cm^-3"
        << ", maxIterations=" << options.maxIterations
        << ", fermiDirac=" << options.fermiDirac << '}';
}

namespace electron_positron_detail {

using namespace physical_constants;
// One independent variable (η), retaining its value and first derivative.
using Jet = AutoExpand<long double, 1, 1>;

// Common number-density prefactor A = 8π√2 (m_e c/h)^3 β^(3/2), in cm^-3.
inline long double numberScale(long double β) {
    long double const q = (m_e * c / h) * std::sqrt(β);
    return 8 * std::numbers::pi_v<long double> * std::numbers::sqrt2_v<long double> * q * q * q;
}

template <std::floating_point Real>
FermiDiracOptions<long double> workingOptions(FermiDiracOptions<Real> const &options) {
    // Validate even when both populations underflow or n is exactly zero.
    if (!std::isfinite(options.relativeTolerance) || options.relativeTolerance < 0 ||
        !std::isfinite(options.absoluteTolerance) || options.absoluteTolerance < 0 ||
        (options.relativeTolerance == 0 && options.absoluteTolerance == 0) || options.maxPanels == 0) {
        throw std::invalid_argument("Invalid electron-positron Fermi-Dirac options");
    }
    return {static_cast<long double>(options.relativeTolerance),
        static_cast<long double>(options.absoluteTolerance), options.maxPanels};
}

inline long double temperatureParameter(long double T) {
    if (!std::isfinite(T) || T <= 0) {
        throw std::invalid_argument("Electron-positron temperature must be finite and positive");
    }
    long double const β = T * (k_B / mc2);
    if (!std::isfinite(β) || β <= 0 || !std::isfinite(1 / β) ||
        !std::isfinite(numberScale(β)) || numberScale(β) == 0) {
        throw std::range_error("Electron-positron temperature exceeds the working range");
    }
    return β;
}

// Thermodynamic state of one species at a specified degeneracy and temperature,
// together with the number-density derivative needed by the chemical-potential solve.
// "Population" means either the electrons or the positrons, not their sum.
struct Population {
    // population() returns number density, kinetic energy density, and pressure.
    // pair() subsequently adds the pair-rest-energy offset for positrons.
    FermiGasSpecies<long double> gas;
    long double dη{}; // ∂n/∂η at fixed β, in cm^-3; a derivative, not a Newton step
};

// Evaluate one species using its own η = μ_kinetic/(k_B T) and β = k_B T/(m_e c²).
// This formula is shared by electrons and positrons. The caller supplies the
// appropriate η; the relation between the two chemical potentials belongs to pair().
inline Population population(long double η, long double β, FermiDiracOptions<long double> options) {
    std::array<long double, 4> F; // F_{1/2}, F_{3/2}, F_{5/2}, F_{7/2}
    long double derivative; // ∂[F_{1/2} + β F_{3/2}]/∂η before multiplying by A
    if (η < std::min(-48.L, std::log(std::numeric_limits<long double>::epsilon() / 16))) {
        F = relativisticFermiDirac(η, β, options).values;
        // |N'/N - 1| <= exp(η); here the correction is below working precision.
        // The scalar integral retains its exponent-scaled dilute/underflow path.
        derivative = F[0] + β * F[1];
    } else {
        // Seed η only: differentiating at fixed β is differentiating at fixed T.
        auto const expansion = relativisticFermiDirac(Jet::variable(η, 0), β, options).values;
        for (size_t i = 0; i < F.size(); ++i) {
            F[i] = expansion[i].value;
        }
        derivative = (expansion[0] + β * expansion[1]).derivative(Jet::MultiIndex{1});
    }
    long double const A = numberScale(β);
    // The Jacobian of the momentum-to-energy substitution produces the β F_{3/2}
    // term in n. Multiplication by kinetic energy gives u; momentum flux gives P.
    long double const n = A * (F[0] + β * F[1]);
    long double const u = A * (mc2 * β) * (F[1] + β * F[2]);
    long double const P = (2.L / 3) * A * (mc2 * β) * (F[1] + (β / 2) * F[2]);
    Population result{{n, u, P}, A * derivative};
    if (!std::isfinite(n) || !std::isfinite(u) || !std::isfinite(P) ||
        !std::isfinite(result.dη)) {
        throw std::range_error("Electron-positron moments exceed the working range");
    }
    return result;
}

// Both equilibrium species and the net density used in the neutrality constraint.
struct Pair {
    Population electrons;
    Population positrons;
    long double n{}; // n_e - n_p, in cm^-3
    long double dη{}; // ∂(n_e - n_p)/∂η_e at fixed β; also ∂(n_e - n_p)/∂ζ
};

// η is the electron degeneracy; ζ = η + 1/β = μ_total/(k_B T).
// Pass ζ separately to preserve a tiny departure from equal pair densities:
// subtracting 1/β to form η, then adding it back, can round that departure away.
inline Pair pair(long double η, long double ζ, long double β, FermiDiracOptions<long double> options) {
    // Pair equilibrium gives η_p = -η_e - 2/β = -ζ - 1/β.
    Pair result{population(η, β, options), population(-ζ - 1 / β, β, options)};
    // The two derivatives add: both n_e - n_p and η_p(η_e) contain a minus sign.
    result.dη = result.electrons.dη + result.positrons.dη;
    if (std::abs(ζ) < 0.1L) {
        // Avoid cancellation between nearly equal electron and positron densities.
        // With a = 1/β and N(η) the single-species number density at fixed β,
        // N(ζ-a)-N(-ζ-a) = ζ integral_-1^1 N'(-a+ζt) dt.
        // Gauss-8 relative truncation bound is < 4.9e-20 in this interval;
        // Gauss-16 also covers binary128 long double (bound < 1.5e-40).
        long double sum = 0;
        if (ζ != 0) {
            constexpr size_t nodes = std::numeric_limits<long double>::digits <= 64 ? 8 : 16;
            auto const &rule = dg::gaussLegendre<long double, nodes>();
            for (size_t i = 0; i < rule.points.size(); ++i) {
                sum += rule.weights[i] * population(-1 / β + ζ * rule.points[i], β, options).dη;
            }
        }
        result.n = ζ * sum;
    } else {
        result.n = result.electrons.gas.numberDensity - result.positrons.gas.numberDensity;
    }
    // EOS energy excludes the rest energy of conserved net electrons. Each
    // created pair therefore contributes 2m_e c², assigned to the positron term.
    result.positrons.gas.energyDensity += 2 * mc2 * result.positrons.gas.numberDensity;
    return result;
}

template <std::floating_point Real>
Real represent(long double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<Real>::max()) {
        throw std::range_error("Electron-positron result exceeds the output type's range");
    }
    return static_cast<Real>(value);
}

template <std::floating_point Real>
ElectronPositronGas<Real> result(Pair const &state, long double η, long double ζ, long double β) {
    auto convert = [](FermiGasSpecies<long double> const &s) {
        return FermiGasSpecies<Real>{represent<Real>(s.numberDensity),
            represent<Real>(s.energyDensity), represent<Real>(s.pressure)};
    };
    // Compute μTotal from ζ directly; μ + m_e c² would lose precision near ζ = 0.
    return {represent<Real>(η), represent<Real>(β), represent<Real>(η * (mc2 * β)),
        represent<Real>(ζ * (mc2 * β)), convert(state.electrons.gas), convert(state.positrons.gas),
        represent<Real>(state.n), Real(0), 0};
}

} // namespace electron_positron_detail

// Forward evaluation at prescribed electron η and temperature T in kelvin.
template <std::floating_point Real>
ElectronPositronGas<Real> electronPositronGasFromEta(Real η, Real T, FermiDiracOptions<Real> options = {}) {
    using namespace electron_positron_detail;
    if (!std::isfinite(η)) {
        throw std::invalid_argument("Electron degeneracy must be finite");
    }
    auto const work = workingOptions(options);
    long double const β = temperatureParameter(T);
    long double const ζ = static_cast<long double>(η) + 1 / β;
    return result<Real>(pair(η, ζ, β, work), η, ζ, β);
}

// Solve n_e - n_p = n (cm^-3) at T (kelvin) with safeguarded Newton-Raphson.
// Requires n >= 0 and T > 0. Returns each species' state and the electron
// chemical potential both excluding (μ) and including (μTotal) rest energy.
template <std::floating_point Real>
ElectronPositronGas<Real> electronPositronGas(Real n, Real T, ElectronPositronOptions<Real> options = {}) {
    using namespace electron_positron_detail;
    if (!std::isfinite(n) || n < 0 || !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance <= 0 || !std::isfinite(options.absoluteTolerance) ||
        options.absoluteTolerance < 0 || options.maxIterations == 0) {
        throw std::invalid_argument("Invalid electron-positron density or Newton options");
    }
    auto work = workingOptions(options.fermiDirac);
    work.relativeTolerance = std::min(work.relativeTolerance,
        std::max(64 * std::numeric_limits<long double>::epsilon(),
            static_cast<long double>(options.relativeTolerance) / 16));
    long double const β = temperatureParameter(T);
    long double const a = 1 / β;
    if (n == 0) {
        // Exact pair symmetry: ζ = 0, η_e = η_p = -1/β, and μTotal = 0.
        return result<Real>(pair(-a, 0, β, work), -a, 0, β);
    }
    long double const tolerance = std::max(static_cast<long double>(options.absoluteTolerance),
        static_cast<long double>(options.relativeTolerance) * n);
    // Choose the root coordinate x: ζ near pair symmetry, η in electron-dominated
    // states. The latter avoids subtracting large rest-energy terms in cold gas.
    // ζ = 0.5 is a numerical switching point, not a physical phase boundary.
    auto const boundary = pair(0.5L - a, 0.5L, β, work);
    bool const centered = n < boundary.n;
    auto evaluate = [&](long double x) {
        return centered ? pair(x - a, x, β, work) : pair(x, x + a, β, work);
    };
    long double lower = centered ? 0 : 0.5L - a;
    long double upper;
    long double x;
    if (centered) {
        upper = 0.5L;
        // Interpolate the initial guess between zero charge and the switch point.
        x = upper * (n / boundary.n);
    } else {
        // q = p_F/(m_e c) supplies the zero-temperature degenerate estimate
        // ηF = (sqrt(1 + q²) - 1)/β, evaluated without cancellation at small q.
        long double const q = (h / (m_e * c)) * std::cbrt(3.L * n / (8 * std::numbers::pi_v<long double>));
        long double const ηF = (q / (std::hypot(1.L, q) + 1)) * (q / β);
        upper = std::max(0.L, ηF) + 1;
        auto const n0 = population(0, β, work).gas.numberDensity;
        // A dilute gas has n proportional to exp(η); anchor that guess at η = 0.
        x = n < n0 ? std::log(static_cast<long double>(n)) - std::log(n0) : ηF;
        bool bracketed = false;
        // Increase the upper bound until the monotone net density brackets n.
        for (size_t i = 0; i < options.maxIterations; ++i) {
            if (evaluate(upper).n >= n) {
                bracketed = true;
                break;
            }
            upper = 2 * upper + 1;
            if (!std::isfinite(upper)) {
                break;
            }
        }
        if (!bracketed) {
            throw std::runtime_error("Electron-positron Newton solve could not bracket the density");
        }
        x = std::clamp(x, lower, upper);
    }
    for (size_t i = 0; i < options.maxIterations; ++i) {
        auto const state = evaluate(x);
        long double const residual = state.n - n;
        // Converge the density constraint itself, not just the size of the step.
        if (std::abs(residual) <= tolerance) {
            auto answer = result<Real>(state, centered ? x - a : x, centered ? x : x + a, β);
            answer.numberDensityResidual = represent<Real>(residual);
            answer.iterations = i + 1;
            return answer;
        }
        if (residual < 0) {
            lower = x;
        } else {
            upper = x;
        }
        // At fixed T, dη/dζ = 1, so the same derivative serves either coordinate.
        // Keep the root bracket: use bisection if the Newton proposal leaves it.
        long double const next = x - residual / state.dη;
        x = std::isfinite(next) && next > lower && next < upper ? next : std::midpoint(lower, upper);
    }
    throw std::runtime_error("Electron-positron Newton solve did not converge within maxIterations");
}

} // namespace mathlib
