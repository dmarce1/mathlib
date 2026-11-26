// Two-wave Harten-Lax-van Leer flux for the ideal-gas Euler equations.
#pragma once

#include <cmath>
#include <stdexcept>
#include <utility>

#include <mathlib/riemann/state.hpp>
#include <mathlib/riemann/wave_speeds.hpp>

namespace mathlib::riemann {

namespace detail {

    template <typename Real, int dimCount>
    bool finiteRiemannFlux(FluxState<Real, dimCount> const& F) {
        if (!(std::isfinite(F.ρ) && std::isfinite(F.E))) {
            return false;
        }
        for (int dim = 0; dim < dimCount; ++dim) {
            if (!std::isfinite(F.S[dim])) {
                return false;
            }
        }
        return true;
    }

    template <typename Real, int dimCount, WaveSpeedEstimate estimate>
    std::pair<Real, Real> hllWaveSpeeds(PrimitiveState<Real, dimCount> const& VL,
        PrimitiveState<Real, dimCount> const& VR, int dim, Real gamma) {
        auto speeds = waveSpeedEstimate<Real, dimCount, estimate>(VL, VR, dim, gamma);
        if (!(std::isfinite(speeds.first) && std::isfinite(speeds.second) &&
                speeds.first < speeds.second)) {
            speeds =
                waveSpeedEstimate<Real, dimCount, WaveSpeedEstimate::FullDavis>(VL, VR, dim, gamma);
        }
        if (!(std::isfinite(speeds.first) && std::isfinite(speeds.second) &&
                speeds.first < speeds.second)) {
            throw std::runtime_error("HLL requires finite, distinct wave speeds");
        }
        return speeds;
    }

    template <typename Real, int dimCount>
    FluxState<Real, dimCount> hllFlux(ConservedState<Real, dimCount> const& UL,
        ConservedState<Real, dimCount> const& UR, FluxState<Real, dimCount> const& FL,
        FluxState<Real, dimCount> const& FR, Real sL, Real sR) {
        if (sL >= Real(0)) {
            return FL;
        }
        if (sR <= Real(0)) {
            return FR;
        }
        Real const wL = sR / (sR - sL);
        Real const wR = -sL / (sR - sL);
        Real const wD = sL * wL;
        FluxState<Real, dimCount> const F{wL * FL.ρ + wR * FR.ρ + wD * (UR.ρ - UL.ρ),
            wL * FL.S + wR * FR.S + wD * (UR.S - UL.S), wL * FL.E + wR * FR.E + wD * (UR.E - UL.E)};
        if (!finiteRiemannFlux(F)) {
            throw std::runtime_error("HLL produced a nonfinite flux");
        }
        return F;
    }

}    // namespace detail

/// Return the directional HLL flux. Unordered or nonfinite selected wave-speed
/// estimates fall back to FullDavis bounds.
template <typename Real, int dimCount, WaveSpeedEstimate estimate = WaveSpeedEstimate::FullDavis>
FluxState<Real, dimCount> hllRiemann(ConservedState<Real, dimCount> const& UL,
    ConservedState<Real, dimCount> const& UR, int dim = 0,
    Real gamma = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validateConserved(UL, dim, gamma);
    detail::validateConserved(UR, dim, gamma);
    PrimitiveState<Real, dimCount> const VL(UL, gamma);
    PrimitiveState<Real, dimCount> const VR(UR, gamma);
    auto const [sL, sR] = detail::hllWaveSpeeds<Real, dimCount, estimate>(VL, VR, dim, gamma);
    FluxState<Real, dimCount> const FL(VL, dim, gamma);
    FluxState<Real, dimCount> const FR(VR, dim, gamma);
    return detail::hllFlux(UL, UR, FL, FR, sL, sR);
}

}    // namespace mathlib::riemann
