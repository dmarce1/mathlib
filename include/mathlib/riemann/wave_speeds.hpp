// Adapted from riemann/include/riemann.hpp by Dominic C. Marcello.
// Source snapshot and adaptation details: provenance/riemann.json.
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <mathlib/riemann/state.hpp>

namespace mathlib::riemann {

enum class WaveSpeedEstimate { SymmetricRusanov, HalfDavis, FullDavis, Roe };

template <typename Real, int dimCount, WaveSpeedEstimate estimate = WaveSpeedEstimate::FullDavis>
std::pair<Real, Real> waveSpeedEstimate(PrimitiveState<Real, dimCount> const& VL,
    PrimitiveState<Real, dimCount> const& VR, int dim = 0,
    Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validatePrimitive(VL, dim, γ);
    detail::validatePrimitive(VR, dim, γ);
    constexpr Real one = Real(1);
    constexpr Real half = Real(0.5);
    Real sL, sR;
    auto const& [ρL, uL, pL] = VL;
    auto const& [ρR, uR, pR] = VR;
    auto const vL = uL[dim];
    auto const vR = uR[dim];
    Real const cL = std::sqrt(γ * pL / ρL);
    Real const cR = std::sqrt(γ * pR / ρR);
    if constexpr (estimate == WaveSpeedEstimate::SymmetricRusanov) {
        Real const aL = std::fabs(vL) + cL;
        Real const aR = std::fabs(vR) + cR;
        Real const a = std::max(aL, aR);
        sL = -a;
        sR = +a;
    } else if constexpr (estimate == WaveSpeedEstimate::HalfDavis) {
        sL = vL - cL;
        sR = vR + cR;
    } else if constexpr (estimate == WaveSpeedEstimate::FullDavis) {
        sL = std::min(vL - cL, vR - cR);
        sR = std::max(vL + cL, vR + cR);
    } else if constexpr (estimate == WaveSpeedEstimate::Roe) {
        Real const hL = γ * pL / (ρL * (γ - one)) + half * uL.dot(uL);
        Real const hR = γ * pR / (ρR * (γ - one)) + half * uR.dot(uR);
        Real const wL = std::sqrt(ρL);
        Real const wR = std::sqrt(ρR);
        auto const u = (wR * uR + wL * uL) / (wR + wL);
        Real const h = (wR * hR + wL * hL) / (wR + wL);
        Real const a = std::sqrt((γ - one) * (h - half * u.dot(u)));
        sL = u[dim] - a;
        sR = u[dim] + a;
    } else {
        throw std::invalid_argument("Unknown wave speed estimate");
    }
    return {sL, sR};
}

}    // namespace mathlib::riemann
