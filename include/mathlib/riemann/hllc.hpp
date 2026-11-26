// Contact- and shear-resolving HLLC flux for the ideal-gas Euler equations.
#pragma once

#include <cmath>

#include <mathlib/riemann/hll.hpp>

namespace mathlib::riemann {

/// Return the directional HLLC flux. Invalid contact speeds or star states fall
/// back to the HLL flux with the same outer wave speeds.
template <typename Real, int dimCount, WaveSpeedEstimate estimate = WaveSpeedEstimate::FullDavis>
FluxState<Real, dimCount> hllcRiemann(ConservedState<Real, dimCount> const& UL,
    ConservedState<Real, dimCount> const& UR, int dim = 0,
    Real gamma = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validateConserved(UL, dim, gamma);
    detail::validateConserved(UR, dim, gamma);
    PrimitiveState<Real, dimCount> const VL(UL, gamma);
    PrimitiveState<Real, dimCount> const VR(UR, gamma);
    auto const [sL, sR] = detail::hllWaveSpeeds<Real, dimCount, estimate>(VL, VR, dim, gamma);
    FluxState<Real, dimCount> const FL(VL, dim, gamma);
    FluxState<Real, dimCount> const FR(VR, dim, gamma);
    if (sL >= Real(0)) {
        return FL;
    }
    if (sR <= Real(0)) {
        return FR;
    }
    auto const fallback = [&]() { return detail::hllFlux(UL, UR, FL, FR, sL, sR); };
    Real const qL = VL.ρ * (sL - VL.u[dim]);
    Real const qR = VR.ρ * (sR - VR.u[dim]);
    Real const denominator = qL - qR;
    if (!(std::isfinite(denominator) && denominator != Real(0))) {
        return fallback();
    }
    Real const sStar = (VR.p - VL.p + qL * VL.u[dim] - qR * VR.u[dim]) / denominator;
    if (!(std::isfinite(sStar) && sL < sStar && sStar < sR)) {
        return fallback();
    }
    Real const pStarL = VL.p + qL * (sStar - VL.u[dim]);
    Real const pStarR = VR.p + qR * (sStar - VR.u[dim]);
    if (!(std::isfinite(pStarL) && std::isfinite(pStarR) && pStarL > Real(0) && pStarR > Real(0))) {
        return fallback();
    }
    auto const starState = [&](ConservedState<Real, dimCount> const& U,
                               PrimitiveState<Real, dimCount> const& V, Real speed, Real pressure) {
        ConservedState<Real, dimCount> star;
        star.ρ = V.ρ * (speed - V.u[dim]) / (speed - sStar);
        star.S = star.ρ * V.u;
        star.S[dim] = star.ρ * sStar;
        star.E = ((speed - V.u[dim]) * U.E - V.p * V.u[dim] + pressure * sStar) / (speed - sStar);
        return star;
    };
    auto const validStar = [](ConservedState<Real, dimCount> const& star) {
        if (!(std::isfinite(star.ρ) && star.ρ > Real(0) && std::isfinite(star.E))) {
            return false;
        }
        for (int axis = 0; axis < dimCount; ++axis) {
            if (!std::isfinite(star.S[axis])) {
                return false;
            }
        }
        Real const internalEnergy = star.E - Real(0.5) * star.S.dot(star.S / star.ρ);
        return std::isfinite(internalEnergy) && internalEnergy > Real(0);
    };
    auto const starL = starState(UL, VL, sL, pStarL);
    auto const starR = starState(UR, VR, sR, pStarR);
    if (!(validStar(starL) && validStar(starR))) {
        return fallback();
    }
    auto const& U = sStar >= Real(0) ? UL : UR;
    auto const& F = sStar >= Real(0) ? FL : FR;
    auto const& star = sStar >= Real(0) ? starL : starR;
    Real const speed = sStar >= Real(0) ? sL : sR;
    FluxState<Real, dimCount> const result{
        F.ρ + speed * (star.ρ - U.ρ), F.S + speed * (star.S - U.S), F.E + speed * (star.E - U.E)};
    return detail::finiteRiemannFlux(result) ? result : fallback();
}

}    // namespace mathlib::riemann
