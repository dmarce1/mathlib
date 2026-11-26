#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <ostream>
#include <stdexcept>

#include <mathlib/autodiff.hpp>
#include <mathlib/physics/physical_constants.hpp>

namespace mathlib {

// Fixed-net-density Sommerfeld expansion, with the conserved electron rest
// energy excluded: f(n,T)=f0(n)+f2(n)T²+...+f8(n)T⁸+O(T¹⁰).
// coefficients[k][a] is ∂_n^a f_{2k}, for k=0..4 and a=0..3, without
// factorials. CGS: n in cm^-3, T in K, and f in erg/cm³. This is an
// asymptotic cold-electron expansion; its caller must restrict T/T_F and β.
template <std::floating_point Real> struct ElectronPositronColdExpansion {
    std::array<std::array<Real, 4>, 5> coefficients{};
    Real fermiTemperature{}; // kinetic Fermi energy / k_B, in kelvin
};

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, ElectronPositronColdExpansion<Real> const &expansion) {
    out << "ElectronPositronColdExpansion{T_F=" << expansion.fermiTemperature << " K";
    for (size_t k = 0; k < expansion.coefficients.size(); ++k) {
        out << "\n  f" << 2 * k << "=[";
        for (size_t a = 0; a < expansion.coefficients[k].size(); ++a) {
            if (a != 0) {
                out << ", ";
            }
            out << expansion.coefficients[k][a];
        }
        out << ']';
    }
    return out << "\n}";
}

namespace electron_positron_cold_detail {

using Jet = AutoExpand<long double, 1, 3, AutoExpandDegree::Total, AutoExpandStorage::Taylor>;
using Polynomial = std::array<Jet, 4>; // coefficients of w=(k_B T/mc²)²
using Base = std::array<std::array<long double, 4>, 2>;
inline long double const K = (8 * std::numbers::pi_v<long double> / 3) *
    std::pow(physical_constants::m_e * physical_constants::c / physical_constants::h, 3);

struct State {
    long double n;
    Jet q; // p_F/(mc), with derivatives in x=(n-n0)/n0
    Jet a; // total Fermi energy/(mc²)=sqrt(1+q²)
    Jet y; // kinetic Fermi energy/(mc²), rationalized at small q

    explicit State(long double density) : n(density) {
        if (!std::isfinite(n) || n <= 0) {
            throw std::invalid_argument("Cold electron density must be finite and positive");
        }
        long double const q0 = std::cbrt(n / K);
        if (!(q0 > 0) || !std::isfinite(q0 * q0)) {
            throw std::range_error("Cold electron density exceeds the working range");
        }
        Jet const x = Jet::variable(0, 0);
        q = q0 * exp(log(1.L + x) / 3.L);
        a = sqrt(1.L + q * q);
        y = q * q / (a + 1.L);
    }
};

inline long double fermiTemperature(long double n) {
    return (physical_constants::mc2 / physical_constants::k_B) * State(n).y.value;
}

// Positive kinetic-energy integral 3∫₀^q p²(sqrt(1+p²)-1)dp. The series
// avoids subtracting rest energy from two almost equal nonrelativistic terms.
inline long double kineticIntegral(long double q) {
    long double const q2 = q * q;
    if (q <= 0.5L) {
        long double binomial = 0.5L;
        long double power = q2 * q2 * q;
        long double sum = 0;
        for (int j = 1; j <= 64; ++j) {
            long double const term = 3 * binomial * power / (2 * j + 3);
            sum += term;
            if (std::abs(term) <= std::numeric_limits<long double>::epsilon() * std::abs(sum) / 4) {
                break;
            }
            binomial *= (0.5L - j) / (j + 1);
            power *= q2;
        }
        return sum;
    }
    long double const a = std::sqrt(1 + q2);
    return (3.L / 8) * (a * q * (2 * q2 + 1) - std::asinh(q)) - q * q2;
}

inline std::array<long double, 4> physicalDerivatives(Jet const &jet, long double n, long double scale) {
    std::array<long double, 4> result{};
    for (int a = 0; a <= 3; ++a) {
        result[size_t(a)] = scale * jet.derivative(Jet::MultiIndex{a});
        for (int j = 0; j < a; ++j) {
            result[size_t(a)] /= n;
        }
    }
    return result;
}

inline Base base(State const &state) {
    using namespace physical_constants;
    Base result{};
    result[0][0] = (K * mc2) * kineticIntegral(state.q.value);
    // f0_n=μ_F determines all density derivatives without differentiating
    // the closed-form energy's subtraction or any numerical quadrature.
    for (int a = 1; a <= 3; ++a) {
        result[0][size_t(a)] = mc2 * state.y.derivative(Jet::MultiIndex{a - 1});
        for (int j = 1; j < a; ++j) {
            result[0][size_t(a)] /= state.n;
        }
    }
    long double const π2 = std::numbers::pi_v<long double> * std::numbers::pi_v<long double>;
    result[1] = physicalDerivatives(state.a * state.q, state.n, -π2 * K * k_B * k_B / (2 * mc2));
    return result;
}

// Cheap analytic f0/f2 path used for every cold-bridge query.
inline Base base(long double n) {
    return base(State(n));
}

// D_r=d^r(q³)/dy^r, where q²=y(y+2), a=y+1. For r>=4 the leading
// relativistic polynomial vanishes exactly. Its small remainder obeys
// D_r=P_r(a)/q^(2r-3), P_{r+1}=(a²-1)P'_r-(2r-3)aP_r, P_4=9.
// Integer polynomial coefficients have one sign, avoiding large cancellations.
inline std::array<Jet, 8> densityDerivatives(State const &state) {
    Jet const &q = state.q;
    Jet const &a = state.a;
    Jet const q2 = q * q;
    std::array<Jet, 8> D{};
    D[0] = q * q2;
    D[1] = 3.L * a * q;
    D[2] = 3.L * (2.L * q2 + 1.L) / q;
    D[3] = 3.L * a * (2.L * q2 - 1.L) / (q * q2);
    std::array<long double, 5> polynomial{9, 0, 0, 0, 0};
    Jet denominator = q * q2 * q2;
    for (int r = 4; r <= 7; ++r) {
        Jet numerator;
        for (int j = r - 4; j >= 0; --j) {
            numerator = a * numerator + polynomial[size_t(j)];
        }
        D[size_t(r)] = numerator / denominator;
        std::array<long double, 5> next{};
        for (int j = 0; j <= r - 4; ++j) {
            next[size_t(j + 1)] += (j - (2 * r - 3)) * polynomial[size_t(j)];
            if (j > 0) {
                next[size_t(j - 1)] -= j * polynomial[size_t(j)];
            }
        }
        polynomial = next;
        denominator *= q2;
    }
    return D;
}

inline Polynomial multiply(Polynomial const &left, Polynomial const &right, int degree) {
    Polynomial result{};
    for (int k = 0; k <= degree; ++k) {
        for (int j = 0; j <= k; ++j) {
            result[size_t(k)] += left[size_t(j)] * right[size_t(k - j)];
        }
    }
    return result;
}

inline Polynomial compose(std::array<Jet, 8> const &D, int derivative, Polynomial const &δ, int degree) {
    Polynomial result{}, power{};
    power[0] = Jet(1);
    long double factorial = 1;
    for (int j = 0; j <= degree; ++j) {
        for (int k = 0; k <= degree; ++k) {
            result[size_t(k)] += (D[size_t(derivative + j)] / factorial) * power[size_t(k)];
        }
        power = multiply(power, δ, degree);
        factorial *= j + 1;
    }
    return result;
}

template <std::floating_point Real> Real represent(long double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<Real>::max()) {
        throw std::range_error("Cold electron coefficient exceeds the output type's range");
    }
    Real const result = static_cast<Real>(value);
    if (value != 0 && result == 0) {
        throw std::range_error("Cold electron coefficient underflows the output type");
    }
    return result;
}

} // namespace electron_positron_cold_detail

template <std::floating_point Real>
ElectronPositronColdExpansion<Real> electronPositronColdExpansion(Real n) {
    using namespace electron_positron_cold_detail;
    using namespace physical_constants;
    State const state(static_cast<long double>(n));
    auto const leading = base(state);
    auto const D = densityDerivatives(state);
    long double const π2 = std::numbers::pi_v<long double> * std::numbers::pi_v<long double>;
    // Sommerfeld coefficients: N/K=D0+Σ c_j w^j D_(2j),
    // P/(Kmc²)=P0+Σ c_j w^j D_(2j-1), w=(k_B T/mc²)².
    std::array<long double, 5> const c{0, π2 / 6, 7 * π2 * π2 / 360,
        31 * π2 * π2 * π2 / 15120, 127 * π2 * π2 * π2 * π2 / 604800};
    Polynomial δ{}; // y(n,w)-y(n,0), with exactly zero constant coefficient
    for (int order = 1; order <= 3; ++order) {
        Jet residual;
        Polynomial power{};
        power[0] = Jet(1);
        long double factorial = 1;
        for (int j = 1; j <= order; ++j) {
            power = multiply(power, δ, order);
            factorial *= j;
            residual += (D[size_t(j)] / factorial) * power[size_t(order)];
            auto const thermal = compose(D, 2 * j, δ, order - j);
            residual += c[size_t(j)] * thermal[size_t(order - j)];
        }
        δ[size_t(order)] = -residual / D[1];
    }
    ElectronPositronColdExpansion<Real> result;
    result.fermiTemperature = represent<Real>((mc2 / k_B) * state.y.value);
    for (size_t k = 0; k < 2; ++k) {
        for (size_t a = 0; a < 4; ++a) {
            result.coefficients[k][a] = represent<Real>(leading[k][a]);
        }
    }
    long double scale = K * mc2;
    long double const temperatureScale2 = (k_B / mc2) * (k_B / mc2);
    for (int k = 1; k <= 4; ++k) {
        scale *= temperatureScale2;
        if (k == 1) {
            continue;
        }
        // At fixed n the Legendre transform obeys df/dw=-∂P/∂w|_y.
        // This integrates only thermal coefficients, never two total energies.
        Jet coefficient;
        for (int j = 1; j <= k; ++j) {
            auto const thermal = compose(D, 2 * j - 1, δ, k - j);
            coefficient -= (j * c[size_t(j)] / k) * thermal[size_t(k - j)];
        }
        if (k == 2) {
            // Separate the constant massless limit from f4 so its density
            // derivatives cannot erase the O(q^-2) relativistic correction.
            Jet const q2 = state.q * state.q;
            coefficient = π2 * π2 / 20 + (π2 * π2 / 120) *
                (13.L * q2 + 12.L - 6.L * state.q * q2 / (state.a + state.q)) /
                (state.a * state.q * q2);
        }
        auto const derivatives = physicalDerivatives(coefficient, state.n, scale);
        for (size_t a = 0; a < 4; ++a) {
            result.coefficients[size_t(k)][a] = represent<Real>(derivatives[a]);
        }
    }
    return result;
}

} // namespace mathlib
