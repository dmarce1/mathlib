#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mathlib/physics/electron_positron.hpp>
#include <mathlib/hermite.hpp>

namespace mathlib {

namespace electron_positron_helmholtz_detail {

// The implicit chemical potential needs n derivatives through order two and T
// derivatives through order three. Their largest total degree is five. Taylor
// storage makes polynomial composition and the implicit-series solve explicit.
using Jet = AutoExpand<long double, 2, 5, AutoExpandDegree::Total, AutoExpandStorage::Taylor>;
using Moments = std::array<Jet, 2>; // N/K and P/(K m_e c²), respectively.
inline long double const K = (8 * std::numbers::pi_v<long double> / 3) *
    std::pow(physical_constants::m_e * physical_constants::c / physical_constants::h, 3);

template <class Expansion>
Expansion compose(Expansion const &series, Expansion const &x, Expansion const &t) {
    using Jet = Expansion;
    std::array<Jet, size_t(Jet::kOrder + 1)> xp, tp;
    xp[0] = tp[0] = Jet(1);
    for (size_t i = 1; i < xp.size(); ++i) {
        xp[i] = xp[i - 1] * x;
        tp[i] = tp[i - 1] * t;
    }
    Jet result;
    for (int i = 0; i < Jet::size(); ++i) {
        auto const α = Jet::multiIndex(i);
        result += series[i] * xp[size_t(α[0])] * tp[size_t(α[1])];
    }
    return result;
}

// sinh at a small primal argument must not be computed by subtracting two
// exponentials: the net charge can be far below the individual pair densities.
template <class Expansion>
std::array<Expansion, 2> sinhCosh(Expansion const &z) {
    using Jet = Expansion;
    Jet δ = z;
    δ.value = 0;
    Jet power(1), s, c;
    long double factorial = 1;
    for (int i = 0; i <= Jet::kOrder; ++i) {
        if (i > 0) {
            power *= δ;
            factorial *= i;
        }
        s += (i % 2 == 0 ? std::sinh(z.value) : std::cosh(z.value)) / factorial * power;
        c += (i % 2 == 0 ? std::cosh(z.value) : std::sinh(z.value)) / factorial * power;
    }
    return {s, c};
}

template <class Function>
auto integrate(Function const &function, long double upper, FermiDiracOptions<long double> const &options,
    long double split = 0, int temperatureOrder = 3, int pressureOrder = 3) {
    using Moments = decltype(function(0.L));
    using Jet = typename Moments::value_type;
    constexpr size_t count = 2 * size_t(Jet::size());
    std::array<long double, count> absolute{}, reference{};
    std::vector<std::pair<long double, long double>> intervals{{0, upper}};
    if (split > 0 && split < upper) {
        intervals = {{0, split}, {split, upper}};
    }
    fermi_detail::WorkStatistics statistics;
    auto const result = fermi_detail::integrate<count>([&](long double x) {
        auto const values = function(x);
        std::array<long double, count> sample{};
        for (size_t k = 0; k < 2; ++k) {
            for (int i = 0; i < Jet::size(); ++i) {
                auto const α = Jet::multiIndex(i);
                // The septic implicit solve needs three explicit thermal
                // derivatives; the quintic Timmes sampler requests two.
                // Pressure supplies the pure-T f derivatives; other f entries
                // come from μ. Skip unused, nearly cancelling moments.
                bool const needed = α[1] <= temperatureOrder && (k == 0 || α[0] + α[1] <= pressureOrder);
                sample[k * Jet::size() + size_t(i)] = needed ? values[k][i] : 0;
            }
        }
        return sample;
    }, intervals, absolute, options.relativeTolerance, reference, options.maxPanels,
        statistics, fermi_detail::KernelKind::Surface);
    Moments answer;
    for (size_t k = 0; k < 2; ++k) {
        for (int i = 0; i < Jet::size(); ++i) {
            answer[k][i] = result.values[k * Jet::size() + size_t(i)];
        }
    }
    return answer;
}

inline long double tailCutoff(long double relative) {
    // Exponential tails dominate the polynomial factors introduced by five
    // derivatives. This cutoff leaves a substantial margin below quadrature
    // accuracy; the cold split is used only while both sides remain above E=0.
    long double const digits = -std::log(relative);
    return std::max(64.L, digits + 32 + 12 * std::log1p(digits));
}

// Degenerate electron sea plus its thermal correction, in physical kinetic
// energy y=μ/(m_e c²). The second input is β², not β. This preserves the small
// T^4 contribution needed by third T derivatives instead of cancelling T^2
// terms numerically. The final result is transformed back to physical n,T.
template <class Expansion>
std::array<Expansion, 2> coldMoments(Expansion const &y, Expansion const &β2, long double cutoff,
    FermiDiracOptions<long double> const &options, int temperatureOrder = 3) {
    using Jet = Expansion;
    using Moments = std::array<Jet, 2>;
    bool const relativistic = y.value > 1;
    Jet const a = y + 1.L;
    auto correction = integrate([&](long double t) {
        Jet const b2 = (t * t) * β2;
        Jet const Q = y * (y + 2.L);
        Jet const product = sqrt((y * y - b2) * ((y + 2.L) * (y + 2.L) - b2));
        // R=p_++p_- and S=p_+²+p_+p_-+p_-², written as even functions of b.
        Jet const R = sqrt(2.L * (Q + b2 + product));
        Jet const S = 2.L * (Q + b2) + product;
        long double const weight = t / (1 + std::exp(t));
        if (relativistic) {
            // The leading ultrarelativistic terms are low-degree polynomials.
            // Their higher derivatives vanish exactly; differentiating the
            // unsplit expressions would instead subtract much larger terms.
            // d=R-2a is rationalized so its O(1/a) remainder is retained.
            Jet const d = -8.L * a * a / ((product + a * a + 1.L - b2) * (R + 2.L * a));
            Jet const d2 = d * d;
            return Moments{3.L * weight * β2 * d2 / R,
                weight * β2 * d2 * (-0.75L + b2 * (R + 4.L * a) / (R * R * R))};
        }
        return Moments{3.L * weight * β2 * (R + 4.L * (y + 1.L) * (y + 1.L) / R),
            4.L * weight * (y + 1.L) * β2 * S / R};
    }, cutoff, options, 0, temperatureOrder, temperatureOrder);
    if (relativistic) {
        long double const π2 = std::numbers::pi_v<long double> * std::numbers::pi_v<long double>;
        // Exact integrals: integral t/(1+e^t)=π²/12 and
        // integral t³/(1+e^t)=7π⁴/120, over [0,infinity).
        correction[0] += π2 * a * β2;
        correction[1] += π2 * β2 * (a * a / 2.L - 0.25L) +
            (7 * π2 * π2 / 60) * β2 * β2;
    }
    Jet const q = sqrt(y * (y + 2.L));
    Jet const sea = relativistic ? a * a * a - 1.5L * a + (a / 2.L + q) / ((a + q) * (a + q)) :
        q * q * q;
    correction[0] += sea;
    // dP0/dy=N0. Integrating the density series gives the sea's pressure
    // derivatives without the cancellation in closed-form P0 at small p_F.
    // Its integration constant is unnecessary: f itself comes from the scalar
    // EOS below, while every derivative is independent of this constant.
    for (int a = 1; a <= Jet::kOrder; ++a) {
        correction[1].coefficient({a, 0}) +=
            y.coefficient({1, 0}) * sea.coefficient({a - 1, 0}) / a;
    }
    return correction;
}

template <class Expansion>
std::array<Expansion, 2> species(Expansion const &y, Expansion const &β, FermiDiracOptions<long double> const &options) {
    using Jet = Expansion;
    Jet const η = y / β;
    // This branch is reached only for a negligible species accompanying a
    // representable dominant species. The pair-symmetric case is separate.
    if (η.value < std::log(std::numeric_limits<long double>::min()) / 2) {
        return {};
    }
    auto const F = relativisticFermiDirac(η, β, options).values;
    Jet const A = (3 * std::numbers::sqrt2_v<long double>) * β * sqrt(β);
    return {A * (F[0] + β * F[1]), (2.L / 3) * A * β * (F[1] + β * F[2] / 2.L)};
}

// At high temperature the massless and mass-squared terms are polynomials in
// z=μ_total/(m_e c²) and β. Integrate only their exact, rationalized remainder:
// differentiating the original moments would lose the small higher derivatives
// through cancellation of those polynomial terms.
template <class Expansion>
std::array<Expansion, 2> hotMoments(Expansion const &z, Expansion const &β, long double cutoff,
    FermiDiracOptions<long double> const &options, int temperatureOrder = 3) {
    using Jet = Expansion;
    using Moments = std::array<Jet, 2>;
    Jet const ζ = z / β;
    auto const hyperbolic = sinhCosh(ζ);
    // At large positive ζ, tanh(ζ/2) is almost one. Construct its small
    // correction explicitly so its derivatives survive subtraction of the
    // leading exponentials. The symmetric form retains tiny ζ near zero.
    bool const degenerate = ζ.value > 8;
    Jet const eζ = degenerate ? exp(-ζ) : Jet{};
    Jet const difference0 = degenerate ? 1.L - 2.L * eζ / (1.L + eζ) :
        hyperbolic[0] / (1.L + hyperbolic[1]);
    auto occupation = [&](long double energy) {
        Jet const a = energy / β;
        Jet const e = exp(-a);
        Jet const denominator = 1.L + 2.L * e * hyperbolic[1] + e * e;
        // 1-exp(-a) needs its small primal retained as well as its derivatives.
        Jet δ = -e;
        δ.value = -std::expm1(-a.value);
        Jet sum;
        if (degenerate) {
            // Below the Fermi surface q_e=1-hole. Differentiating a ratio
            // whose numerator and denominator are almost equal would erase
            // the exponentially small hole derivatives in a degenerate gas.
            Jet const electronArgument = ζ - a;
            Jet const electronExponential = exp(electronArgument.value > 0 ?
                -electronArgument : electronArgument);
            Jet const electronCorrection = electronExponential / (1.L + electronExponential);
            Jet const electron = electronArgument.value > 0 ? 1.L - electronCorrection : electronCorrection;
            Jet const positronExponential = exp(-ζ - a);
            sum = electron + positronExponential / (1.L + positronExponential);
        } else {
            sum = 2.L * e * (hyperbolic[1] + e) / denominator;
        }
        return Moments{-difference0 * δ * δ / denominator, sum};
    };
    // Fix the integration bounds at the primal state. The only omitted terms
    // are the exponentially small occupation tails, including their jets.
    long double const upper = 1 + β.value * cutoff;
    // The density remainder has zero integral over [0,infinity), permitting
    // q_e-q_p at zero energy to be subtracted inside the quadrature. Its
    // resulting algebraic tail is restored exactly here, not discarded.
    long double const momentum = std::sqrt((upper - 1) * (upper + 1));
    long double const tail = (upper / 2 + momentum) / ((upper + momentum) * (upper + momentum));
    long double const π2 = std::numbers::pi_v<long double> * std::numbers::pi_v<long double>;
    Jet const z2 = z * z;
    Jet const β2 = β * β;
    Moments const baseline{z * (z2 + π2 * β2 - 1.5L) + tail * difference0,
        z2 * z2 / 4.L + (π2 / 2) * z2 * β2 +
            (7 * π2 * π2 / 60) * β2 * β2 - 0.75L * z2 - (π2 / 4) * β2};
    // Error control applies to each combined mass-correction coefficient.
    // Requiring relative accuracy of each separate tiny residual piece would
    // fail when one piece crosses zero although the combined correction is
    // resolved. The much larger polynomial baseline does not relax this test.
    auto result = integrate([&](long double coordinate) {
        if (coordinate < 1) {
            long double const energy = coordinate;
            auto const q = occupation(energy);
            return Moments{(1.5L - 3 * energy * energy) * q[0],
                (1.5L * energy - energy * energy * energy) * q[1]};
        }
        long double const v = coordinate - 1;
        long double const energy = 1 + v * v;
        long double const momentum = v * std::sqrt(2 + v * v);
        long double const denominator = (energy + momentum) * (energy + momentum);
        auto const q = occupation(energy);
        return Moments{(-3 * v / denominator) * q[0],
            (2 * v * (energy / 2 + momentum) / denominator) * q[1]};
    }, 1 + std::sqrt(upper - 1), options, 1, temperatureOrder, temperatureOrder);
    result[0] += baseline[0];
    result[1] += baseline[1];
    return result;
}

// Direct paired occupations retain a tiny net density near charge symmetry.
// The same formula remains well conditioned at modest charge asymmetry and
// integrates the physical moments before differentiation errors can accumulate
// in separate, nearly cancelling Fermi-integral coefficients.
// q_e-q_p = 2 e^-a sinh(ζ)/(1+2e^-a cosh(ζ)+e^-2a),
// a=E_total/(k_B T), ζ=μ_total/(k_B T). No subtraction of pair populations.
template <class Expansion>
std::array<Expansion, 2> centeredMoments(Expansion const &z, Expansion const &β, long double cutoff,
    FermiDiracOptions<long double> const &options, int temperatureOrder = 3) {
    using Jet = Expansion;
    using Moments = std::array<Jet, 2>;
    Jet const ζ = z / β;
    auto const hyperbolic = sinhCosh(ζ);
    Jet const A = (3 * std::numbers::sqrt2_v<long double>) * β * sqrt(β);
    return integrate([&](long double t) {
        long double const x = t * t;
        Jet const e = exp(-1.L / β - x);
        Jet const denominator = 1.L + 2.L * e * hyperbolic[1] + e * e;
        Jet const difference = 2.L * e * hyperbolic[0] / denominator;
        Jet const sum = 2.L * e * (hyperbolic[1] + e) / denominator;
        Jet const root = sqrt(1.L + (x / 2) * β);
        Jet const measure = (2 * t * t) * A * root;
        return Moments{measure * (1.L + x * β) * difference,
            (2.L / 3) * measure * β * x * (1.L + (x / 2) * β) * sum};
    }, std::sqrt(cutoff), options, 0, temperatureOrder, temperatureOrder);
}

} // namespace electron_positron_helmholtz_detail

// Corner data for a septic (degree-seven) tensor Hermite interpolant of the
// Helmholtz free-energy density f=μn−P. Entry {a,b} is ∂_n^a ∂_T^b f for
// 0<=a,b<=3, in physical CGS coordinates n [cm^-3], T [K], f [erg/cm^3].
// The energy zero matches electronPositronGas: net-electron rest energy is
// excluded. n>=0 and T>0 are required; an unrepresentable susceptibility,
// failed scalar solve, or unconverged derivative quadrature throws.
template <std::floating_point Real>
auto electronPositronHelmholtzNode(Real n, Real T, ElectronPositronOptions<Real> options = {})
    -> typename HermiteInterpolator<Real, 2, 3>::Node {
    using namespace electron_positron_helmholtz_detail;
    using Node = typename HermiteInterpolator<Real, 2, 3>::Node;
    using physical_constants::mc2;
    auto work = electron_positron_detail::workingOptions(options.fermiDirac);
    // High-order composed FD derivatives have a much larger roundoff estimate
    // than scalar moments. Requesting the scalar default can make refinement
    // chase this floor indefinitely. 1e-12 controls the reference quadrature;
    // it is not a bound on every derived thermodynamic quantity. In particular,
    // cancellation in the intermediate-degeneracy branch can limit the smallest
    // third thermal derivatives to roughly 1e-9 relative accuracy.
    work.relativeTolerance = std::max(work.relativeTolerance, 1e-12L);
    ElectronPositronOptions<long double> solveOptions{static_cast<long double>(options.relativeTolerance),
        static_cast<long double>(options.absoluteTolerance), options.maxIterations, work};
    auto const gas = electronPositronGas(static_cast<long double>(n), static_cast<long double>(T), solveOptions);
    long double const β0 = gas.β;
    long double const ζ0 = gas.μTotal / (mc2 * β0);
    // This is an evaluation-coordinate choice, not a physical boundary. The
    // hyperbolic occupation formula is safe throughout this modest ζ range.
    bool const centered = std::abs(ζ0) < 8.L;
    long double const y0 = gas.μ / mc2;
    long double const cutoff = tailCutoff(work.relativeTolerance);
    bool const cold = !centered && gas.η > 2 * cutoff;
    long double const rootScale = centered ? β0 : std::max(std::abs(y0), β0);
    Jet const x = Jet::variable(0, 0);
    Jet const t = Jet::variable(0, 1);
    Jet const root = Jet(centered ? gas.μTotal / mc2 : y0) + rootScale * x;
    Moments moments;
    if (cold) {
        moments = coldMoments(root, (β0 * β0) * (1.L + t), cutoff, work);
    } else {
        Jet const β = β0 * (1.L + t);
        if (centered) {
            moments = β0 > 16 ? hotMoments(root, β, cutoff + std::abs(ζ0), work) :
                centeredMoments(root, β, cutoff + std::abs(ζ0), work);
        } else {
            auto const e = species(root, β, work);
            auto const p = species(-root - 2.L, β, work);
            moments = {e[0] - p[0], e[1] + p[1]};
        }
    }
    long double const susceptibility = moments[0].coefficient({1, 0}) * K;
    if (!(susceptibility > 0) || !std::isfinite(susceptibility)) {
        throw std::range_error("Helmholtz node density susceptibility is not representable");
    }
    long double const nScale = std::max(static_cast<long double>(n), susceptibility);
    Jet densitySeries = (K / nScale) * moments[0];
    densitySeries.value = static_cast<long double>(n) / nScale;
    Jet const target = Jet(densitySeries.value) + x;
    long double const jacobian = densitySeries.coefficient({1, 0});
    // Invert the analytic neutrality relation coefficient by coefficient.
    // The primal root stays fixed at the safeguarded scalar Newton solution.
    // Each correction fixes one additional total degree; no finite differences.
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
    Jet μ = mc2 * (Jet(y0) + rootScale * inverse);
    Jet const number = Jet(static_cast<long double>(n)) + nScale * x;
    Jet f = μ * number - (K * mc2) * compose(moments[1], inverse, t);
    if (cold) {
        // w=(T/T0)^2−1=2τ+τ² restores physical temperature derivatives.
        Jet const w = 2.L * t + t * t;
        μ = compose(μ, x, w);
        f = compose(f, x, w);
    }
    f.value = gas.μ * static_cast<long double>(n) - gas.electrons.pressure - gas.positrons.pressure;
    Node result;
    for (int i = 0; i < Node::size(); ++i) {
        auto const α = Node::multiIndex(i);
        // f_n=μ avoids differentiating a cancellation between μn and P.
        long double value = α[0] == 0 ? f.derivative({0, α[1]}) : μ.derivative({α[0] - 1, α[1]});
        int const densityOrder = α[0] == 0 ? 0 : α[0] - 1;
        for (int a = 0; a < densityOrder; ++a) {
            value /= nScale;
        }
        for (int b = 0; b < α[1]; ++b) {
            value /= static_cast<long double>(T);
        }
        result[i] = electron_positron_detail::represent<Real>(value);
        if (value != 0 && result[i] == 0) {
            throw std::range_error("Helmholtz node derivative underflows the output type");
        }
    }
    return result;
}

} // namespace mathlib
