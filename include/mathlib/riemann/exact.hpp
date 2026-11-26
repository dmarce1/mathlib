// Adapted from riemann/include/riemann.hpp by Dominic C. Marcello.
// Source snapshot and adaptation details: provenance/riemann.json.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include <mathlib/riemann/state.hpp>

namespace mathlib::riemann {

template <typename Real, int dimCount>
FluxState<Real, dimCount> exactRiemann(ConservedState<Real, dimCount> const& UL,
    ConservedState<Real, dimCount> const& UR, int dim = 0,
    Real γ = ConservedState<Real, dimCount>::ratioOfSpecificHeats()) {
    detail::validateConserved(UL, dim, γ);
    detail::validateConserved(UR, dim, γ);
    using std::abs;
    using std::pow;
    using std::sqrt;
    constexpr Real tol = Real(10) * std::numeric_limits<Real>::epsilon();
    constexpr Real zero = Real(0);
    constexpr Real half = Real(0.5);
    constexpr Real one = Real(1);
    constexpr Real two = Real(2);
    Real const iγ = one / γ;
    Real const γm1 = γ - one;
    Real const γp1 = γ + one;
    PrimitiveState<Real, dimCount> sample;
    auto const fStar = [=](Real A, Real B, Real a, Real p, Real pStar) {
        auto const fShock = [=](Real A, Real B, Real p, Real pStar) {
            Real f, dfdx;
            Real const factor = sqrt(A) / sqrt(pStar + B);
            f = (pStar - p) * factor;
            dfdx = factor * ((two * B + p + pStar) / (two * (B + pStar)));
            return std::pair(f, dfdx);
        };
        auto const fRare = [=](Real a, Real p, Real pStar) {
            Real f, dfdx;
            f = (two * a / γm1) * (pow(pStar / p, half * γm1 * iγ) - one);
            dfdx = a * iγ / p * pow(pStar / p, -half * γp1 * iγ);
            return std::pair(f, dfdx);
        };
        return (pStar > p) ? fShock(A, B, p, pStar) : fRare(a, p, pStar);
    };
    auto const ρShock = [=](Real ρ, Real p, Real pStar) {
        return ρ * ((γp1 * pStar + p * γm1) / (γm1 * pStar + p * γp1));
    };
    auto const ρRare = [=](Real ρ, Real p, Real pStar) { return ρ * pow(pStar / p, iγ); };
    PrimitiveState<Real, dimCount> const VL(UL, γ);
    PrimitiveState<Real, dimCount> const VR(UR, γ);
    auto const& [ρL, uL, pL] = VL;
    auto const& [ρR, uR, pR] = VR;
    Real const aR = sqrt(γ * pR / ρR);
    Real const aL = sqrt(γ * pL / ρL);
    Real const num = aL + aR - half * γm1 * (uR[dim] - uL[dim]);
    if (num <= zero) {
        Real const SR = uR[dim] - two * aR / γm1;
        Real const SL = uL[dim] + two * aL / γm1;
        if (uL[dim] - aL >= zero) {
            sample = VL;
        } else if (SL > zero) {
            Vector<Real, dimCount> u = uL;
            Real const ρ = ρL * pow(two / γp1 + (γm1 * uL[dim]) / (γp1 * aL), two / γm1);
            u[dim] = two / γp1 * (aL + half * γm1 * uL[dim]);
            sample = {ρ, u, pL * pow(ρ / ρL, γ)};
        } else if (zero <= SR) {
            sample = PrimitiveState<Real, dimCount>{};
        } else if (uR[dim] + aR > zero) {
            Vector<Real, dimCount> u = uR;
            Real const ρ = ρR * pow(two / γp1 - (γm1 * uR[dim]) / (γp1 * aR), two / γm1);
            u[dim] = two / γp1 * (-aR + half * γm1 * uR[dim]);
            sample = {ρ, u, pR * pow(ρ / ρR, γ)};
        } else {
            sample = VR;
        }
    } else {
        Real const denL = aL * pow(pL, -half * γm1 * iγ);
        Real const denR = aR * pow(pR, -half * γm1 * iγ);
        Real pStar = pow(num / (denL + denR), two * γ / γm1);
        if (!(pStar > zero && std::isfinite(pStar))) {
            throw std::runtime_error("exactRiemann star pressure is not representable");
        }
        Real const pmin = std::min(pL, pR);
        Real const AR = two / (γp1 * ρR);
        Real const AL = two / (γp1 * ρL);
        Real const BR = γm1 * pR / γp1;
        Real const BL = γm1 * pL / γp1;
        Real uStar;
        Real const du = uR[dim] - uL[dim];
        Real err = std::numeric_limits<Real>::infinity();
        for (int i = 0; err > tol; i++) {
            if (i == 100) {
                throw std::runtime_error("exactRiemann failed to converge");
            }
            auto const [fL, dfdxL] = fStar(AL, BL, aL, pL, pStar);
            auto const [fR, dfdxR] = fStar(AR, BR, aR, pR, pStar);
            if ((i == 0 && pStar < pmin) || abs(fL + fR + du) <= tol * (aL + aR + abs(du))) {
                break;
            }
            Real const pStar0 = pStar;
            Real dx = -(fL + fR + du) / (dfdxL + dfdxR);
            pStar = std::max((pmin * Real(0.9) + pStar * Real(0.1)), pStar + dx);
            if (!std::isfinite(pStar)) {
                throw std::runtime_error("exactRiemann failed to converge");
            }
            err = 2 * abs(pStar - pStar0) / (pStar + pStar0);
        }
        uStar = half *
            (uL[dim] + uR[dim] + fStar(AR, BR, aR, pR, pStar).first -
                fStar(AL, BL, aL, pL, pStar).first);
        Vector<Real, dimCount> uStarL = uL;
        Vector<Real, dimCount> uStarR = uR;
        uStarL[dim] = uStarR[dim] = uStar;
        auto const aStarL = aL * pow(pStar / pL, half * γm1 * iγ);
        auto const aStarR = aR * pow(pStar / pR, half * γm1 * iγ);
        Real const SR =
            uR[dim] + aR * ((pStar > pR) ? sqrt((γp1 * (pStar / pR) + γm1) / (two * γ)) : one);
        Real const SL =
            uL[dim] - aL * ((pStar > pL) ? sqrt((γp1 * (pStar / pL) + γm1) / (two * γ)) : one);
        if (SL >= zero) {
            sample = VL;
        } else if ((SL <= zero) && (zero <= uStar)) {
            if (pStar > pL) {
                sample = PrimitiveState<Real, dimCount>(ρShock(ρL, pL, pStar), uStarL, pStar);
            } else {
                Real const SHL = uL[dim] - aL;
                Real const STL = uStar - aStarL;
                if (zero <= SHL) {
                    sample = VL;
                } else if ((SHL <= zero) && (zero <= STL)) {
                    Vector<Real, dimCount> u = uL;
                    Real const ρ = ρL * pow(two / γp1 + (γm1 * uL[dim]) / (γp1 * aL), two / γm1);
                    u[dim] = two / γp1 * (aL + half * γm1 * uL[dim]);
                    Real const p = pL * pow(ρ / ρL, γ);
                    sample = {ρ, u, p};
                } else {
                    sample = PrimitiveState<Real, dimCount>(ρRare(ρL, pL, pStar), uStarL, pStar);
                }
            }
        } else if ((uStar <= zero) && (zero <= SR)) {
            if (pStar > pR) {
                sample = PrimitiveState<Real, dimCount>(ρShock(ρR, pR, pStar), uStarR, pStar);
            } else {
                Real const SHR = uR[dim] + aR;
                Real const STR = uStar + aStarR;
                if ((uStar <= zero) && (zero <= STR)) {
                    sample = PrimitiveState<Real, dimCount>(ρRare(ρR, pR, pStar), uStarR, pStar);
                } else if ((STR <= zero) && (zero <= SHR)) {
                    Real const ρ = ρR * pow(two / γp1 - (γm1 * uR[dim]) / (γp1 * aR), two / γm1);
                    Vector<Real, dimCount> u = uR;
                    u[dim] = two / γp1 * (-aR + half * γm1 * uR[dim]);
                    Real const p = pR * pow(ρ / ρR, γ);
                    sample = PrimitiveState<Real, dimCount>(ρ, u, p);
                } else {
                    sample = VR;
                }
            }
        } else {
            sample = VR;
        }
    }
    return FluxState<Real, dimCount>(sample, dim, γ);
}

}    // namespace mathlib::riemann
