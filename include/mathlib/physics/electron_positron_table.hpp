#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <mathlib/adaptive_hermite.hpp>
#include <mathlib/physics/electron_positron_helmholtz.hpp>

namespace mathlib {

// Every expansion uses the physical independent variables (n, T), in that
// order, and stores raw derivatives through total order two. Values are the
// combined electron + positron contribution, with the gas module's energy zero.
template <std::floating_point Real>
struct ElectronPositronThermodynamics {
    using Jet = AutoExpand<Real, 2, 2, AutoExpandDegree::Total, AutoExpandStorage::Derivatives>;

    Jet freeEnergyDensity; // erg/cm^3
    Jet pressure;         // dyn/cm^2 = erg/cm^3
    Jet entropyDensity;   // erg/(cm^3 K)
    Jet energyDensity;    // erg/cm^3
    Jet chemicalPotential; // erg; excludes electron rest energy
};

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, ElectronPositronThermodynamics<Real> const &state) {
    return out << "ElectronPositronThermodynamics{variables=[n (cm^-3), T (K)]\n"
        << "  freeEnergyDensity (erg/cm^3)=" << state.freeEnergyDensity
        << "\n  pressure (dyn/cm^2)=" << state.pressure
        << "\n  entropyDensity (erg/(cm^3 K))=" << state.entropyDensity
        << "\n  energyDensity (erg/cm^3)=" << state.energyDensity
        << "\n  chemicalPotential (erg, excluding rest energy)=" << state.chemicalPotential << "\n}";
}

template <std::floating_point Real>
struct ElectronPositronTableOptions {
    Real relativeTolerance = Real(1e-5);
    // Each coefficient is an absolute error allowance for the corresponding
    // physical derivative. For example, pressure.derivative({0,1}) has units
    // dyn/(cm^2 K). Nonzero allowances are useful where a derivative crosses zero.
    ElectronPositronThermodynamics<Real> absoluteTolerance{};
    AdaptiveHermiteOptions refinement{};
    ElectronPositronOptions<Real> gas{};
};

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &out, ElectronPositronTableOptions<Real> const &options) {
    return out << "ElectronPositronTableOptions{relativeTolerance=" << options.relativeTolerance
        << ", absoluteTolerance=" << options.absoluteTolerance << ", refinement=" << options.refinement
        << ", gas=" << options.gas << '}';
}

namespace electron_positron_table_detail {

template <std::floating_point Real, class Derivative>
ElectronPositronThermodynamics<Real> thermodynamics(Real n, Real T, Derivative &&f) {
    using State = ElectronPositronThermodynamics<Real>;
    using Jet = typename State::Jet;
    State result;
    // Leibniz's rule differentiates P=n*f_n-f and u=f-T*f_T without needing
    // to differentiate a tree search. The selected leaf supplies every f jet.
    for (int i = 0; i < Jet::size(); ++i) {
        auto const α = Jet::multiIndex(i);
        size_t const a = size_t(α[0]);
        size_t const b = size_t(α[1]);
        Real const fα = f(a, b);
        Real const fαn = f(a + 1, b);
        Real const fαT = f(a, b + 1);
        result.freeEnergyDensity[i] = fα;
        result.chemicalPotential[i] = fαn;
        result.pressure[i] = std::fma(n, fαn, Real(α[0] - 1) * fα);
        result.entropyDensity[i] = -fαT;
        result.energyDensity[i] = std::fma(-T, fαT, Real(1 - α[1]) * fα);
    }
    return result;
}

template <class State>
auto fields(State &state) {
    return std::array{&state.freeEnergyDensity, &state.pressure,
        &state.entropyDensity, &state.energyDensity, &state.chemicalPotential};
}

template <std::floating_point Real>
Real represent(long double value) {
    Real const result = electron_positron_detail::represent<Real>(value);
    if (value != 0 && result == 0) {
        throw std::range_error("Electron-positron table derivative underflows the output type");
    }
    return result;
}

template <std::floating_point Real>
ElectronPositronThermodynamics<Real> narrow(ElectronPositronThermodynamics<long double> const &source) {
    ElectronPositronThermodynamics<Real> result;
    auto const from = fields(source);
    auto const to = fields(result);
    for (size_t field = 0; field < from.size(); ++field) {
        for (int i = 0; i < ElectronPositronThermodynamics<Real>::Jet::size(); ++i) {
            (*to[field])[i] = represent<Real>((*from[field])[i]);
        }
    }
    return result;
}

template <std::floating_point Real, std::floating_point Reference>
Real error(ElectronPositronThermodynamics<Real> const &actual,
    ElectronPositronThermodynamics<Reference> const &reference, ElectronPositronTableOptions<Real> const &options) {
    using Jet = typename ElectronPositronThermodynamics<Real>::Jet;
    auto const actualFields = fields(actual);
    auto const referenceFields = fields(reference);
    auto const tolerances = fields(options.absoluteTolerance);
    long double maximum = 0;
    for (size_t field = 0; field < actualFields.size(); ++field) {
        for (int i = 0; i < Jet::size(); ++i) {
            long double const a = (*actualFields[field])[i];
            long double const r = (*referenceFields[field])[i];
            if (!std::isfinite(a) || !std::isfinite(r)) {
                throw std::range_error("Electron-positron table thermodynamic derivatives must be finite");
            }
            long double const difference = std::abs(a - r);
            long double const allowance = (*tolerances[field])[i] +
                static_cast<long double>(options.relativeTolerance) * std::abs(r);
            if (difference != 0) {
                maximum = std::max(maximum, allowance > 0 ? difference / allowance :
                    std::numeric_limits<long double>::max());
            }
        }
    }
    // Keep a failed check finite: the generic table treats nonfinite estimates
    // as malformed callbacks, whereas a large valid error should cause refinement.
    return Real(std::min(maximum, static_cast<long double>(std::numeric_limits<Real>::max())));
}

} // namespace electron_positron_table_detail

// One thermodynamic potential, interpolated on an adaptive k-d tree. The
// constrained septic leaves form a C^3 free-energy surface, so the returned
// pressure, entropy and energy have continuous second derivatives in (n,T).
template <std::floating_point Real>
class ElectronPositronTable {
public:
    // Derivatives of small thermal/charge corrections can be many orders below
    // the total free energy. Retain working precision through interpolation,
    // then narrow the completed thermodynamic jets to the caller's Real type.
    using Table = AdaptiveHermiteTable<long double, 3>;
    using Point = std::array<Real, 2>;
    using Node = typename Table::Node;
    using Derivative = typename Table::Derivative;
    using State = ElectronPositronThermodynamics<Real>;

private:
    Table table_;

    static Table build(Point const &lower, Point const &upper, ElectronPositronTableOptions<Real> const &options) {
        using namespace electron_positron_table_detail;
        if (!(lower[0] >= Real(0)) || !(lower[1] > Real(0)) ||
            !std::isfinite(options.relativeTolerance) || !(options.relativeTolerance > Real(0))) {
            throw std::invalid_argument("Electron-positron table requires n >= 0, T > 0 and positive relative tolerance");
        }
        for (auto const field : fields(options.absoluteTolerance)) {
            for (int i = 0; i < State::Jet::size(); ++i) {
                if (!std::isfinite((*field)[i]) || (*field)[i] < Real(0)) {
                    throw std::invalid_argument("Electron-positron table absolute tolerances must be finite and nonnegative");
                }
            }
        }
        // The same expensive direct EOS jet supplies corner data and error
        // references. Cache probe points too: subdivision reuses their coordinates.
        // No sampler or EOS evaluator is retained after construction.
        ElectronPositronOptions<long double> const gasOptions{
            static_cast<long double>(options.gas.relativeTolerance),
            static_cast<long double>(options.gas.absoluteTolerance), options.gas.maxIterations,
            electron_positron_detail::workingOptions(options.gas.fermiDirac)};
        std::map<typename Table::Point, Node> reference;
        auto sample = [&](typename Table::Point const &point) -> Node const & {
            auto found = reference.find(point);
            if (found == reference.end()) {
                Node node;
                try {
                    node = electronPositronHelmholtzNode(point[0], point[1], gasOptions);
                } catch (std::runtime_error const &failure) {
                    // A broad-domain construction may evaluate thousands of
                    // references. Identify the physical state that failed so
                    // quadrature failures can be reproduced independently.
                    std::ostringstream message;
                    message.precision(std::numeric_limits<long double>::max_digits10);
                    message << "Electron-positron reference at n=" << point[0]
                        << " cm^-3, T=" << point[1] << " K after " << reference.size()
                        << " successful references: " << failure.what();
                    throw std::runtime_error(message.str());
                }
                found = reference.emplace(point, std::move(node)).first;
            }
            return found->second;
        };
        auto estimate = [&](typename Table::Point const &point, typename Table::Cell const &cell) {
            auto const &node = sample(point);
            auto const exact = thermodynamics<long double>(point[0], point[1], [&](size_t a, size_t b) {
                return node.derivative({int(a), int(b)});
            });
            auto const interpolated = thermodynamics<long double>(point[0], point[1], [&](size_t a, size_t b) {
                return cell(point, {a, b});
            });
            // Include output rounding in the acceptance test as well.
            return error(narrow<Real>(interpolated), exact, options);
        };
        return Table({lower[0], lower[1]}, {upper[0], upper[1]}, sample, estimate, options.refinement);
    }

public:
    ElectronPositronTable(Point lower, Point upper, ElectronPositronTableOptions<Real> options = {})
        : table_(build(lower, upper, options)) {}

    // Inspect raw f derivatives or leaf metadata without exposing mutable cells.
    Table const &interpolation() const { return table_; }
    bool contains(Real n, Real T) const { return table_.contains({n, T}); }
    Real freeEnergyDensity(Real n, Real T, Derivative const &derivative = {}) const {
        return electron_positron_table_detail::represent<Real>(table_({n, T}, derivative));
    }

    State operator()(Real n, Real T) const {
        auto const &cell = table_.leaf({n, T});
        auto const state = electron_positron_table_detail::thermodynamics<long double>(n, T, [&](size_t a, size_t b) {
            return cell({n, T}, {a, b});
        });
        return electron_positron_table_detail::narrow<Real>(state);
    }

    friend std::ostream &operator<<(std::ostream &out, ElectronPositronTable const &table) {
        return out << "ElectronPositronTable{coordinates=[n (cm^-3), T (K)], energyDensity=erg/cm^3, interpolation="
            << table.table_ << '}';
    }
};

} // namespace mathlib
