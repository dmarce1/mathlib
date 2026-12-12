// Physical Euler flux through a fixed face for momentum and energy relative to a velocity.
#pragma once

#include <cmath>
#include <stdexcept>

#include <mathlib/riemann/state.hpp>

namespace mathlib::riemann {

/// Evaluate F_rho, F_S - w F_rho and F_E - w·F_S + |w|² F_rho/2
/// from positive primitive data. The face stays fixed in laboratory coordinates.
template <typename Real, int dimCount>
FluxState<Real, dimCount> relativeEulerFlux(PrimitiveState<Real, dimCount> const& state,
    Vector<Real, dimCount> const& w, int dim = 0,
    Real gamma = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validatePrimitive(state, dim, gamma);
    for (int d = 0; d < dimCount; ++d) {
        if (!std::isfinite(w[d])) {
            throw std::domain_error("Relative Euler flux requires a finite reference velocity");
        }
    }
    auto const relative = state.u - w;
    Real const mass = state.ρ * state.u[dim];
    auto momentum = mass * relative;
    momentum[dim] += state.p;
    Real const energy = state.p / (gamma - Real(1)) + Real(0.5) * state.ρ * relative.dot(relative);
    return {mass, momentum, state.u[dim] * energy + state.p * relative[dim]};
}

}    // namespace mathlib::riemann
