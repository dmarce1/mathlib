// Adapted from riemann/include/riemann.hpp by Dominic C. Marcello.
// Source snapshot and adaptation details: provenance/riemann.json.
#pragma once

#include <cmath>
#include <stdexcept>

#include <mathlib/riemann/state.hpp>

namespace mathlib::riemann {

template <typename Real, int dimCount>
FluxState<Real, dimCount> roeRiemann(ConservedState<Real, dimCount> const& UL,
    ConservedState<Real, dimCount> const& UR, int dim = 0,
    Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validateConserved(UL, dim, γ);
    detail::validateConserved(UR, dim, γ);
    constexpr Real half = Real(0.5);
    constexpr Real one = Real(1);
    auto const VL = PrimitiveState<Real, dimCount>(UL, γ);
    auto const VR = PrimitiveState<Real, dimCount>(UR, γ);
    auto const& [ρL, uL, pL] = VL;
    auto const& [ρR, uR, pR] = VR;
    Real const wL = std::sqrt(ρL);
    Real const wR = std::sqrt(ρR);
    Vector<Real, dimCount> const uRoe = (wL * uL + wR * uR) / (wL + wR);
    Real const hRoe = (wL / (wL + wR)) * ((pL + UL.E) / ρL) + (wR / (wL + wR)) * ((pR + UR.E) / ρR);
    Real const aRoe = std::sqrt((γ - one) * (hRoe - half * uRoe.dot(uRoe)));
    if (!(aRoe > Real(0) && std::isfinite(aRoe))) {
        throw std::runtime_error("roeRiemann sound speed is not representable");
    }
    Real const dρ = UR.ρ - UL.ρ;
    Vector<Real, dimCount> const dS = UR.S - UL.S;
    Real const dE = UR.E - UL.E;
    Real const dp = pR - pL;
    Real const ds = dS[dim] - uRoe[dim] * dρ;
    Real const αL = half * (dp - aRoe * ds) / (aRoe * aRoe);
    Real const αR = half * (dp + aRoe * ds) / (aRoe * aRoe);
    Real const λ0 = std::abs(uRoe[dim]);
    Real const βL = (std::abs(uRoe[dim] - aRoe) - λ0) * αL;
    Real const βR = (std::abs(uRoe[dim] + aRoe) - λ0) * αR;
    FluxState<Real, dimCount> D;
    D.ρ = λ0 * dρ + βL + βR;
    D.S = λ0 * dS + (βL + βR) * uRoe;
    D.S[dim] += aRoe * (βR - βL);
    D.E = λ0 * dE + βL * (hRoe - uRoe[dim] * aRoe) + βR * (hRoe + uRoe[dim] * aRoe);
    FluxState<Real, dimCount> const FL(VL, dim, γ);
    FluxState<Real, dimCount> const FR(VR, dim, γ);
    return {half * (FL.ρ + FR.ρ - D.ρ), half * (FL.S + FR.S - D.S), half * (FL.E + FR.E - D.E)};
}

}    // namespace mathlib::riemann
