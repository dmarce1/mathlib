#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <map>
#include <ostream>
#include <stdexcept>

#include <mathlib/physics/electron_positron_cold.hpp>
#include <mathlib/physics/electron_positron_table.hpp>

namespace mathlib {

namespace electron_positron_cold_bridge_detail {

// D^b T^p, including its exact value at T=0. All exponents here are small
// nonnegative integers; avoiding division by T also preserves the cold limit.
inline long double monomial(long double T, size_t p, size_t b) {
    if (b > p) {
        return 0;
    }
    long double value = 1;
    for (size_t i = 0; i < b; ++i) {
        value *= p - i;
    }
    for (size_t i = b; i < p; ++i) {
        value *= T;
    }
    return value;
}

// A septic f matches f,f_T,f_TT,f_TTT at both T=0 and T_b. Factor out the
// exact cold and quadratic terms before storing its remaining cubic H:
//   f = f0 + f2*T² + T⁴*H,
//   H = f4 + f6*T² + f8*[T⁴-(T-T_b)⁴].
// The last bracket is cubic, so this is precisely the Hermite bridge to the
// order-eight Sommerfeld endpoint. Its error is -f8*T⁴*(T-T_b)⁴. Storing f
// itself, or even f2+T²*H, would erase the small third thermal derivative.
inline long double remainder(ElectronPositronColdExpansion<long double> const &expansion,
    long double T, long double T_b, size_t a, size_t b) {
    long double const τ = T / T_b;
    long double shape = 0;
    switch (b) {
    case 0: shape = ((4 * τ - 6) * τ + 4) * τ - 1; break;
    case 1: shape = (12 * τ - 12) * τ + 4; break;
    case 2: shape = 24 * τ - 12; break;
    case 3: shape = 24; break;
    default: break;
    }
    auto const &f = expansion.coefficients;
    return (b == 0 ? f[2][a] : 0) + f[3][a] * monomial(T, 2, b) +
        f[4][a] * std::pow(T_b, int(4 - b)) * shape;
}

template <class Remainder>
long double thermal(long double f2, long double T, size_t a, size_t b, Remainder &&H) {
    long double value = f2 * monomial(T, 2, b);
    long double binomial = 1;
    for (size_t j = 0; j <= b; ++j) {
        value += binomial * monomial(T, 4, j) * H(a, b - j);
        binomial *= static_cast<long double>(b - j) / (j + 1);
    }
    return value;
}

inline long double reference(ElectronPositronColdExpansion<long double> const &expansion,
    long double T, size_t a, size_t b) {
    long double value = 0;
    // Sum small terms first. In temperature derivatives the cold term is
    // identically absent, rather than numerically cancelled after evaluation.
    for (size_t k = 5; k-- > 0;) {
        value += expansion.coefficients[k][a] * monomial(T, 2 * k, b);
    }
    return value;
}

} // namespace electron_positron_cold_bridge_detail

// A low-temperature strip for strongly degenerate, pair-free electrons.
// Inputs are net number density [cm^-3] and T [K]; all results use modern CGS
// constants and the same energy zero as electronPositronGas. The upper edge
// matches the order-eight Sommerfeld EOS, not a rounded total-F Timmes cell.
// This restricted bridge requires T_b/T_F <= 1e-3 and k_B*T_b/(mc²) <= 1e-3.
// It is not a cold extension for dilute classical matter or pair-rich plasma.
template <std::floating_point Real>
class ElectronPositronColdBridge {
public:
    using Table = AdaptiveHermiteTable<long double, 3>;
    using Derivative = typename Table::Derivative;
    using State = ElectronPositronThermodynamics<Real>;

private:
    Real upperTemperature_;
    Table table_;

    static Table build(Real lowerDensity, Real upperDensity, Real upperTemperature,
        ElectronPositronTableOptions<Real> const &options) {
        using namespace electron_positron_cold_bridge_detail;
        using namespace electron_positron_table_detail;
        if (!std::isfinite(lowerDensity) || !std::isfinite(upperDensity) ||
            !(lowerDensity > 0) || !(upperDensity > lowerDensity) ||
            !std::isfinite(upperTemperature) || !(upperTemperature > 0) ||
            !std::isfinite(options.relativeTolerance) || !(options.relativeTolerance > 0)) {
            throw std::invalid_argument("Cold bridge requires 0 < n_lower < n_upper, T_b > 0 and positive tolerance");
        }
        for (auto const field : fields(options.absoluteTolerance)) {
            for (int i = 0; i < State::Jet::size(); ++i) {
                if (!std::isfinite((*field)[i]) || (*field)[i] < 0) {
                    throw std::invalid_argument("Cold bridge absolute tolerances must be finite and nonnegative");
                }
            }
        }
        long double const T_b = upperTemperature;
        std::map<long double, ElectronPositronColdExpansion<long double>> samples;
        auto expansion = [&](long double n) -> ElectronPositronColdExpansion<long double> const & {
            auto found = samples.find(n);
            if (found == samples.end()) {
                found = samples.emplace(n, electronPositronColdExpansion(n)).first;
            }
            return found->second;
        };
        if (T_b > 1e-3L * expansion(lowerDensity).fermiTemperature ||
            T_b * physical_constants::k_B > 1e-3L * physical_constants::mc2) {
            throw std::invalid_argument("Cold bridge requires T_b/T_F <= 1e-3 and k_B*T_b/(mc²) <= 1e-3");
        }
        auto sample = [&](typename Table::Point const &point) {
            typename Table::Node node;
            auto const &f = expansion(point[0]);
            for (int i = 0; i < Table::Node::size(); ++i) {
                auto const α = Table::Node::multiIndex(i);
                node[i] = remainder(f, point[1], T_b, size_t(α[0]), size_t(α[1]));
            }
            return node;
        };
        auto estimate = [&](typename Table::Point const &point, typename Table::Cell const &cell) {
            auto const &f = expansion(point[0]);
            auto const exact = thermodynamics<long double>(point[0], point[1], [&](size_t a, size_t b) {
                return reference(f, point[1], a, b);
            });
            auto const interpolated = thermodynamics<long double>(point[0], point[1], [&](size_t a, size_t b) {
                return (b == 0 ? f.coefficients[0][a] : 0) + thermal(f.coefficients[1][a], point[1], a, b,
                    [&](size_t c, size_t d) { return cell(point, {c, d}); });
            });
            // This compares every returned thermodynamic derivative against
            // the unsimplified order-eight expansion. Thus it includes the
            // septic bridge error as well as density interpolation and output
            // rounding. It does not estimate the omitted Sommerfeld tail.
            return error(narrow<Real>(interpolated), exact, options);
        };
        return Table({lowerDensity, 0}, {upperDensity, T_b}, sample, estimate, options.refinement);
    }

    static void checkDerivative(Derivative const &α) {
        if (α[0] > 3 || α[1] > 3) {
            throw std::out_of_range("Cold bridge supplies at most three derivatives per coordinate");
        }
    }

public:
    ElectronPositronColdBridge(Real lowerDensity, Real upperDensity, Real upperTemperature = Real(2000),
        ElectronPositronTableOptions<Real> options = {})
        : upperTemperature_(upperTemperature), table_(build(lowerDensity, upperDensity, upperTemperature, options)) {}

    // This is the table of H, not of the total free energy. Its C³ interface
    // constraints also make f C³, since f0 and f2 are analytic functions of n.
    Table const &interpolation() const { return table_; }
    Real upperTemperature() const { return upperTemperature_; }
    bool contains(Real n, Real T) const { return table_.contains({n, T}); }

    Real thermalFreeEnergyDensity(Real n, Real T, Derivative const &α = {}) const {
        checkDerivative(α);
        auto const &cell = table_.leaf({n, T});
        auto const f = electron_positron_cold_detail::base(static_cast<long double>(n));
        long double const value = electron_positron_cold_bridge_detail::thermal(f[1].at(α[0]), T, α[0], α[1],
            [&](size_t a, size_t b) { return cell({n, T}, {a, b}); });
        return electron_positron_table_detail::represent<Real>(value);
    }

    Real freeEnergyDensity(Real n, Real T, Derivative const &α = {}) const {
        checkDerivative(α);
        auto const &cell = table_.leaf({n, T});
        auto const f = electron_positron_cold_detail::base(static_cast<long double>(n));
        long double const value = (α[1] == 0 ? f[0].at(α[0]) : 0) +
            electron_positron_cold_bridge_detail::thermal(f[1].at(α[0]), T, α[0], α[1],
                [&](size_t a, size_t b) { return cell({n, T}, {a, b}); });
        return electron_positron_table_detail::represent<Real>(value);
    }

    State operator()(Real n, Real T) const {
        auto const &cell = table_.leaf({n, T});
        auto const f = electron_positron_cold_detail::base(static_cast<long double>(n));
        auto const state = electron_positron_table_detail::thermodynamics<long double>(n, T, [&](size_t a, size_t b) {
            return (b == 0 ? f[0][a] : 0) +
                electron_positron_cold_bridge_detail::thermal(f[1][a], T, a, b,
                    [&](size_t c, size_t d) { return cell({n, T}, {c, d}); });
        });
        return electron_positron_table_detail::narrow<Real>(state);
    }

    friend std::ostream &operator<<(std::ostream &out, ElectronPositronColdBridge const &bridge) {
        return out << "ElectronPositronColdBridge{coordinates=[n (cm^-3), T (K)], upperTemperature="
            << bridge.upperTemperature_ << " K, storedRemainder=H in f=f0+f2*T²+T⁴*H, interpolation="
            << bridge.table_ << '}';
    }
};

} // namespace mathlib
