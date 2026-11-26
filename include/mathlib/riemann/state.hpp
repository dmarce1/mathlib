// Adapted from riemann/include/state.hpp by Dominic C. Marcello.
// Source snapshot and adaptation details: provenance/riemann.json.
#pragma once

#include <cmath>
#include <ostream>
#include <stdexcept>
#include <type_traits>

#include <mathlib/vector.hpp>

namespace mathlib::riemann {

namespace detail {

    template <int dimCount>
    void validateAxis(int dim) {
        if (dim < 0 || dim >= dimCount) {
            throw std::out_of_range("Riemann normal axis is out of range");
        }
    }

    template <typename Real>
    void validateGamma(Real γ) {
        if (!(std::isfinite(γ) && γ > Real(1))) {
            throw std::domain_error("Riemann solvers require finite gamma greater than one");
        }
    }

}    // namespace detail

template <typename, int>
struct ConservedState;

template <typename, int>
struct PrimitiveState;

template <typename, int>
struct FluxState;

namespace detail {

    template <typename Real, int dimCount>
    void validatePrimitive(PrimitiveState<Real, dimCount> const& V, int dim, Real γ);

    template <typename Real, int dimCount>
    void validateConserved(ConservedState<Real, dimCount> const& U, int dim, Real γ);

}    // namespace detail

template <typename Real, int dimCount>
struct ConservedState {
    static_assert(dimCount > 0);
    static_assert(std::is_floating_point_v<Real>);

    Real ρ{};
    Vector<Real, dimCount> S{};
    Real E{};
    ConservedState(FluxState<Real, dimCount> const& F);
    ConservedState& operator+=(ConservedState<Real, dimCount> const& rhs);
    ConservedState& operator-=(ConservedState<Real, dimCount> const& rhs);
    ConservedState() = default;
    ConservedState(PrimitiveState<Real, dimCount> const&, Real γ = ratioOfSpecificHeats());
    static constexpr Real ratioOfSpecificHeats() {
        return Real(5) / Real(3);
    }
};

template <typename Real, int dimCount>
struct PrimitiveState {
    static_assert(dimCount > 0);
    static_assert(std::is_floating_point_v<Real>);

    Real ρ{};
    Vector<Real, dimCount> u{};
    Real p{};
    Real maxEigenvalue(
        int dim = 0, Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) const;
    PrimitiveState() = default;
    PrimitiveState(Real ρ_, Vector<Real, dimCount> const& u_, Real p_)
      : ρ(ρ_)
      , u(u_)
      , p(p_) {}
    PrimitiveState(ConservedState<Real, dimCount> const&,
        Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats());
};

template <typename Real, int dimCount>
struct FluxState {
    static_assert(dimCount > 0);
    static_assert(std::is_floating_point_v<Real>);

    Real ρ{};
    Vector<Real, dimCount> S{};
    Real E{};
    FluxState operator*(Real const h) const;
    FluxState operator-(FluxState const& rhs) const;
    FluxState() = default;
    FluxState(Real ρ_, Vector<Real, dimCount> const& S_, Real E_)
      : ρ(ρ_)
      , S(S_)
      , E(E_) {}
    FluxState(PrimitiveState<Real, dimCount> const&, int dim = 0,
        Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats());
};

template <typename Real, int dimCount>
ConservedState<Real, dimCount>::ConservedState(FluxState<Real, dimCount> const& F) {
    ρ = F.ρ;
    S = F.S;
    E = F.E;
}

template <typename Real, int dimCount>
ConservedState<Real, dimCount>::ConservedState(PrimitiveState<Real, dimCount> const& V, Real γ) {
    detail::validatePrimitive(V, 0, γ);
    Real const γm1 = γ - Real(1);
    ρ = V.ρ;
    S = V.ρ * V.u;
    E = V.p / γm1 + Real(0.5) * S.dot(V.u);
}

template <typename Real, int dimCount>
ConservedState<Real, dimCount>& ConservedState<Real, dimCount>::operator+=(
    ConservedState<Real, dimCount> const& rhs) {
    ρ += rhs.ρ;
    S += rhs.S;
    E += rhs.E;
    return *this;
}

template <typename Real, int dimCount>
ConservedState<Real, dimCount>& ConservedState<Real, dimCount>::operator-=(
    ConservedState<Real, dimCount> const& rhs) {
    ρ -= rhs.ρ;
    S -= rhs.S;
    E -= rhs.E;
    return *this;
}

template <typename Real, int dimCount>
PrimitiveState<Real, dimCount>::PrimitiveState(ConservedState<Real, dimCount> const& U, Real γ) {
    detail::validateGamma(γ);
    if (!(U.ρ > Real(0) && std::isfinite(U.ρ) && std::isfinite(U.E))) {
        throw std::domain_error("Riemann states require positive finite density and finite energy");
    }
    Real const γm1 = γ - Real(1);
    ρ = U.ρ;
    u = U.S / U.ρ;
    p = γm1 * (U.E - Real(0.5) * U.S.dot(u));
    detail::validatePrimitive(*this, 0, γ);
}

template <typename Real, int dimCount>
Real PrimitiveState<Real, dimCount>::maxEigenvalue(int dim, Real γ) const {
    detail::validatePrimitive(*this, dim, γ);
    using std::sqrt;
    return (u[dim] < 0 ? -u[dim] : u[dim]) + sqrt(γ * p / ρ);
}

template <typename Real, int dimCount>
FluxState<Real, dimCount>::FluxState(PrimitiveState<Real, dimCount> const& V, int dim, Real γ) {
    detail::validateAxis<dimCount>(dim);
    detail::validateGamma(γ);
    if (V.ρ == Real(0) && V.p == Real(0)) {
        for (int d = 0; d < dimCount; ++d) {
            if (!std::isfinite(V.u[d])) {
                throw std::domain_error("Riemann states require finite velocity");
            }
        }
        return;
    }
    detail::validatePrimitive(V, dim, γ);
    Real const γm1 = γ - Real(1);
    ρ = V.u[dim] * V.ρ;
    S = ρ * V.u;
    S[dim] += V.p;
    E = V.u[dim] * (γ * V.p / γm1 + Real(0.5) * V.ρ * V.u.dot(V.u));
}

template <typename Real, int dimCount>
FluxState<Real, dimCount> FluxState<Real, dimCount>::operator-(
    FluxState<Real, dimCount> const& rhs) const {
    return FluxState<Real, dimCount>{ρ - rhs.ρ, S - rhs.S, E - rhs.E};
}

template <typename Real, int dimCount>
FluxState<Real, dimCount> FluxState<Real, dimCount>::operator*(Real const h) const {
    return FluxState<Real, dimCount>{ρ * h, S * h, E * h};
}

namespace detail {

    template <typename Real, int dimCount>
    void validatePrimitive(PrimitiveState<Real, dimCount> const& V, int dim, Real γ) {
        validateAxis<dimCount>(dim);
        validateGamma(γ);
        if (!(V.ρ > Real(0) && V.p > Real(0) && std::isfinite(V.ρ) && std::isfinite(V.p))) {
            throw std::domain_error("Riemann states require positive finite density and pressure");
        }
        for (int d = 0; d < dimCount; ++d) {
            if (!std::isfinite(V.u[d])) {
                throw std::domain_error("Riemann states require finite velocity");
            }
        }
    }

    template <typename Real, int dimCount>
    void validateConserved(ConservedState<Real, dimCount> const& U, int dim, Real γ) {
        validateAxis<dimCount>(dim);
        PrimitiveState<Real, dimCount> const V(U, γ);
        (void) V;
    }

}    // namespace detail

template <typename Real, int dimCount>
std::ostream& operator<<(std::ostream& out, ConservedState<Real, dimCount> const& U) {
    return out << "ConservedState{rho=" << U.ρ << ", S=" << U.S << ", E=" << U.E << '}';
}

template <typename Real, int dimCount>
std::ostream& operator<<(std::ostream& out, PrimitiveState<Real, dimCount> const& V) {
    return out << "PrimitiveState{rho=" << V.ρ << ", u=" << V.u << ", p=" << V.p << '}';
}

template <typename Real, int dimCount>
std::ostream& operator<<(std::ostream& out, FluxState<Real, dimCount> const& F) {
    return out << "FluxState{rho=" << F.ρ << ", S=" << F.S << ", E=" << F.E << '}';
}

}    // namespace mathlib::riemann
