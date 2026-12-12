#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mathlib/riemann.hpp>
#include "test_support.hpp"

namespace {

using namespace mathlib::riemann;

enum class Solver { Exact, Roe, Hll, Hllc };

constexpr std::array solvers{Solver::Exact, Solver::Roe, Solver::Hll, Solver::Hllc};

template <typename Real>
constexpr Real tolerance() {
    return std::is_same_v<Real, float> ? Real(5e-5) : Real(2e-12);
}

template <typename Real, int dimensions>
using Velocity = mathlib::Vector<Real, dimensions>;

template <typename Real, int dimensions>
FluxState<Real, dimensions> solve(Solver solver, ConservedState<Real, dimensions> const& left,
    ConservedState<Real, dimensions> const& right, int axis, Real gamma) {
    switch (solver) {
    case Solver::Exact:
        return exactRiemann(left, right, axis, gamma);
    case Solver::Roe:
        return roeRiemann(left, right, axis, gamma);
    case Solver::Hll:
        return hllRiemann(left, right, axis, gamma);
    case Solver::Hllc:
        return hllcRiemann(left, right, axis, gamma);
    }
    throw std::logic_error("Unknown test solver");
}

template <typename Real, int dimensions>
void fluxNear(FluxState<Real, dimensions> const& actual,
    FluxState<Real, dimensions> const& expected, std::string const& message,
    Real tol = tolerance<Real>()) {
    test::near(actual.ρ, expected.ρ, tol, message + ": mass");
    test::near(actual.E, expected.E, tol, message + ": energy");
    for (int axis = 0; axis < dimensions; ++axis) {
        test::near(actual.S[axis], expected.S[axis], tol, message + ": momentum");
    }
}

template <typename Real, int dimensions, WaveSpeedEstimate estimate>
void estimateTests(int axis, Real gamma) {
    Velocity<Real, dimensions> velocity(Real(0.25));
    velocity[axis] = Real(0.4);
    PrimitiveState<Real, dimensions> const state(Real(1.25), velocity, Real(0.75));
    Real const sound = std::sqrt(gamma * state.p / state.ρ);
    auto const speeds = waveSpeedEstimate<Real, dimensions, estimate>(state, state, axis, gamma);
    Real const left = estimate == WaveSpeedEstimate::SymmetricRusanov ? -velocity[axis] - sound :
                                                                        velocity[axis] - sound;
    test::near(speeds.first, left, tolerance<Real>(), "Equal-state left wave estimate");
    test::near(speeds.second, velocity[axis] + sound, tolerance<Real>(),
        "Equal-state right wave estimate");
    ConservedState<Real, dimensions> const conserved(state, gamma);
    FluxState<Real, dimensions> const expected(state, axis, gamma);
    fluxNear(hllRiemann<Real, dimensions, estimate>(conserved, conserved, axis, gamma), expected,
        "HLL consistency with each wave estimate");
    fluxNear(hllcRiemann<Real, dimensions, estimate>(conserved, conserved, axis, gamma), expected,
        "HLLC consistency with each wave estimate");
    auto other = state;
    other.ρ *= Real(2);
    ConservedState<Real, dimensions> const right(other, gamma);
    fluxNear(hllcRiemann<Real, dimensions, estimate>(conserved, right, axis, gamma), expected,
        "HLLC contact with each wave estimate");
}

template <typename Real, int dimensions>
void relativeEulerFluxTests() {
    Real const gamma = Real(1.4);
    Velocity<Real, dimensions> u, w;
    for (int d = 0; d < dimensions; ++d) {
        u[d] = Real(d + 1) / Real(2);
        w[d] = Real(1 - d) / Real(3);
    }
    PrimitiveState<Real, dimensions> const v{Real(1.25), u, Real(0.5)};
    for (int dim = 0; dim < dimensions; ++dim) {
        FluxState<Real, dimensions> const lab(v, dim, gamma);
        FluxState<Real, dimensions> const expected{lab.ρ, lab.S - lab.ρ * w,
            lab.E - w.dot(lab.S) + Real(0.5) * lab.ρ * w.dot(w)};
        fluxNear(relativeEulerFlux(v, w, dim, gamma), expected, "Shifted physical flux identity");
        fluxNear(relativeEulerFlux(v, Velocity<Real, dimensions>(Real(0)), dim, gamma), lab,
            "Zero reference velocity gives laboratory flux");

        for (Real const boost : {Real(-1e10), Real(1e10)}) {
            auto fast = v;
            fast.u[dim] = boost;
            Velocity<Real, dimensions> pressure(Real(0));
            pressure[dim] = fast.p;
            FluxState<Real, dimensions> const thermal{
                fast.ρ * boost, pressure, boost * (fast.p / (gamma - Real(1)))};
            fluxNear(relativeEulerFlux(fast, fast.u, dim, gamma), thermal,
                "Uniform boost retains advected internal energy and pressure flux",
                Real(2) * std::numeric_limits<Real>::epsilon());
        }
    }
}

template <typename Real, int dimensions>
void stateAndConsistencyTests() {
    for (Real const gamma : {Real(1.4), Real(5) / Real(3)}) {
        Velocity<Real, dimensions> velocity(Real(0));
        for (int axis = 0; axis < dimensions; ++axis) {
            velocity[axis] = Real(axis + 1) / Real(4);
        }
        PrimitiveState<Real, dimensions> const state(Real(1.25), velocity, Real(0.75));
        ConservedState<Real, dimensions> const conserved(state, gamma);
        PrimitiveState<Real, dimensions> const recovered(conserved, gamma);
        test::near(recovered.ρ, state.ρ, tolerance<Real>(), "Density round trip");
        test::near(recovered.p, state.p, tolerance<Real>(), "Pressure round trip");
        test::near(conserved.E,
            state.p / (gamma - Real(1)) + Real(0.5) * state.ρ * velocity.dot(velocity),
            tolerance<Real>(), "Total energy contains all transverse kinetic energy");
        for (int axis = 0; axis < dimensions; ++axis) {
            test::near(recovered.u[axis], state.u[axis], tolerance<Real>(), "Velocity round trip");
            FluxState<Real, dimensions> const physical(state, axis, gamma);
            test::near(
                physical.ρ, state.ρ * velocity[axis], tolerance<Real>(), "Physical mass flux");
            test::near(physical.E, (conserved.E + state.p) * velocity[axis], tolerance<Real>(),
                "Physical energy flux");
            for (int component = 0; component < dimensions; ++component) {
                test::near(physical.S[component],
                    conserved.S[component] * velocity[axis] +
                        (component == axis ? state.p : Real(0)),
                    tolerance<Real>(), "Physical momentum flux");
            }
            test::near(state.maxEigenvalue(axis, gamma),
                std::abs(velocity[axis]) + std::sqrt(gamma * state.p / state.ρ), tolerance<Real>(),
                "Maximum Euler characteristic speed");
            for (Solver const solver : solvers) {
                fluxNear(solve(solver, conserved, conserved, axis, gamma), physical,
                    "All solvers reproduce the equal-state physical flux");
            }
            estimateTests<Real, dimensions, WaveSpeedEstimate::SymmetricRusanov>(axis, gamma);
            estimateTests<Real, dimensions, WaveSpeedEstimate::HalfDavis>(axis, gamma);
            estimateTests<Real, dimensions, WaveSpeedEstimate::FullDavis>(axis, gamma);
            estimateTests<Real, dimensions, WaveSpeedEstimate::Roe>(axis, gamma);
        }
    }
}

template <typename Real, int dimensions>
void contactAndUpwindTests() {
    Real const gamma = Real(5) / Real(3);
    for (int axis = 0; axis < dimensions; ++axis) {
        for (Real const normal : {Real(-0.4), Real(0), Real(0.4)}) {
            Velocity<Real, dimensions> leftVelocity(Real(0.2));
            Velocity<Real, dimensions> rightVelocity(Real(-0.3));
            leftVelocity[axis] = rightVelocity[axis] = normal;
            PrimitiveState<Real, dimensions> const left(Real(1), leftVelocity, Real(1));
            PrimitiveState<Real, dimensions> const right(Real(2), rightVelocity, Real(1));
            ConservedState<Real, dimensions> const leftU(left, gamma);
            ConservedState<Real, dimensions> const rightU(right, gamma);
            FluxState<Real, dimensions> const expected(
                normal < Real(0) ? right : left, axis, gamma);
            for (Solver const solver : {Solver::Exact, Solver::Roe, Solver::Hllc}) {
                fluxNear(solve(solver, leftU, rightU, axis, gamma), expected,
                    "Contact and transverse shear use the upwind physical state");
            }
            auto const hll = hllRiemann(leftU, rightU, axis, gamma);
            test::check(std::abs(hll.ρ - expected.ρ) > Real(0.1),
                "HLL diffuses the density contact that HLLC resolves");
        }
        for (Real const sign : {Real(-1), Real(1)}) {
            Velocity<Real, dimensions> leftVelocity(Real(0.1));
            Velocity<Real, dimensions> rightVelocity(Real(-0.2));
            leftVelocity[axis] = Real(5) * sign;
            rightVelocity[axis] = Real(6) * sign;
            PrimitiveState<Real, dimensions> const left(Real(1.2), leftVelocity, Real(0.6));
            PrimitiveState<Real, dimensions> const right(Real(0.8), rightVelocity, Real(0.9));
            ConservedState<Real, dimensions> const leftU(left, gamma);
            ConservedState<Real, dimensions> const rightU(right, gamma);
            FluxState<Real, dimensions> const expected(sign > Real(0) ? left : right, axis, gamma);
            for (Solver const solver : solvers) {
                fluxNear(solve(solver, leftU, rightU, axis, gamma), expected,
                    "Supersonic states select the upwind physical flux");
            }
        }
    }
}

template <typename Real, int dimensions>
void shockAndExactTests() {
    Real const gamma = Real(5) / Real(3);
    for (int axis = 0; axis < dimensions; ++axis) {
        Velocity<Real, dimensions> leftVelocity(Real(0.25));
        Velocity<Real, dimensions> rightVelocity(Real(0.25));
        leftVelocity[axis] = Real(2);
        rightVelocity[axis] = Real(7) / Real(8);
        PrimitiveState<Real, dimensions> const left(Real(1), leftVelocity, Real(3) / Real(5));
        PrimitiveState<Real, dimensions> const right(
            Real(16) / Real(7), rightVelocity, Real(57) / Real(20));
        ConservedState<Real, dimensions> const leftU(left, gamma);
        ConservedState<Real, dimensions> const rightU(right, gamma);
        FluxState<Real, dimensions> const expected(left, axis, gamma);
        fluxNear(FluxState<Real, dimensions>(right, axis, gamma), expected,
            "Mach-two stationary shock satisfies Rankine-Hugoniot");
        test::near(expected.ρ, Real(2), tolerance<Real>(), "Stationary shock analytic mass flux");
        test::near(expected.S[axis], Real(23) / Real(5), tolerance<Real>(),
            "Stationary shock analytic momentum flux");
        test::near(expected.E, Real(7) + Real(dimensions - 1) / Real(16), tolerance<Real>(),
            "Stationary shock analytic energy flux including transverse motion");
        fluxNear(exactRiemann(leftU, rightU, axis, gamma), expected, "Exact stationary shock");
        fluxNear(roeRiemann(leftU, rightU, axis, gamma), expected, "Roe stationary shock");

        Velocity<Real, dimensions> const zero(Real(0));
        Real const sodGamma = Real(1.4);
        ConservedState<Real, dimensions> const sodLeft(
            PrimitiveState<Real, dimensions>(Real(1), zero, Real(1)), sodGamma);
        ConservedState<Real, dimensions> const sodRight(
            PrimitiveState<Real, dimensions>(Real(0.125), zero, Real(0.1)), sodGamma);
        // Fixed Sod star-state reference; this test does not solve the pressure equation.
        Velocity<Real, dimensions> starVelocity(Real(0));
        starVelocity[axis] = Real(0.9274526200489499);
        PrimitiveState<Real, dimensions> const star(
            Real(0.4263194281784952), starVelocity, Real(0.30313017805064685));
        FluxState<Real, dimensions> const sodExpected(star, axis, sodGamma);
        fluxNear(exactRiemann(sodLeft, sodRight, axis, sodGamma), sodExpected,
            "Exact Sod reference flux", Real(10) * tolerance<Real>());
        auto reflected = sodExpected;
        reflected.ρ = -reflected.ρ;
        reflected.E = -reflected.E;
        fluxNear(exactRiemann(sodRight, sodLeft, axis, sodGamma), reflected,
            "Exact reflected Sod reference flux", Real(10) * tolerance<Real>());

        leftVelocity = rightVelocity = zero;
        leftVelocity[axis] = Real(-5);
        rightVelocity[axis] = Real(5);
        ConservedState<Real, dimensions> const vacuumLeft(
            PrimitiveState<Real, dimensions>(Real(1), leftVelocity, Real(0.6)), gamma);
        ConservedState<Real, dimensions> const vacuumRight(
            PrimitiveState<Real, dimensions>(Real(1), rightVelocity, Real(0.6)), gamma);
        FluxState<Real, dimensions> const zeroFlux(Real(0), zero, Real(0));
        fluxNear(exactRiemann(vacuumLeft, vacuumRight, axis, gamma), zeroFlux,
            "Generated central vacuum has zero flux");
        for (Real const separation : {Real(3), Real(8)}) {
            for (Real const sign : {Real(-1), Real(1)}) {
                leftVelocity = rightVelocity = Velocity<Real, dimensions>(Real(0.25));
                leftVelocity[axis] = sign > Real(0) ? Real(0) : -separation;
                rightVelocity[axis] = sign > Real(0) ? separation : Real(0);
                ConservedState<Real, dimensions> const fanLeft(
                    PrimitiveState<Real, dimensions>(Real(1), leftVelocity, Real(0.6)), gamma);
                ConservedState<Real, dimensions> const fanRight(
                    PrimitiveState<Real, dimensions>(Real(1), rightVelocity, Real(0.6)), gamma);
                Velocity<Real, dimensions> fanVelocity(Real(0.25));
                fanVelocity[axis] = sign * Real(3) / Real(4);
                // For gamma=5/3 and initial sound speed 1, the xi=0 fan has c=3/4.
                PrimitiveState<Real, dimensions> const fan(
                    Real(27) / Real(64), fanVelocity, Real(729) / Real(5120));
                fluxNear(exactRiemann(fanLeft, fanRight, axis, gamma),
                    FluxState<Real, dimensions>(fan, axis, gamma),
                    "Exact rarefaction fan with or without a generated vacuum");
            }
        }
    }
}

template <typename Real>
void invalidInputAndWaveTests() {
    using Primitive = PrimitiveState<Real, 2>;
    using Conserved = ConservedState<Real, 2>;
    using Vector = Velocity<Real, 2>;
    Real const gamma = Real(1.4);
    Primitive const primitive(Real(1), Vector(Real(0)), Real(1));
    Conserved const valid(primitive, gamma);
    Real const nan = std::numeric_limits<Real>::quiet_NaN();
    Real const infinity = std::numeric_limits<Real>::infinity();
    std::array<Conserved, 7> invalid{valid, valid, valid, valid, valid, valid, valid};
    invalid[0].ρ = Real(0);
    invalid[1].ρ = Real(-1);
    invalid[2].ρ = nan;
    invalid[3].E = Real(-1);
    invalid[4].E = infinity;
    invalid[5].S[1] = infinity;
    invalid[6].E = Real(0);
    for (Solver const solver : solvers) {
        for (auto const& state : invalid) {
            test::throws<std::domain_error>(
                [&] { solve(solver, state, valid, 0, gamma); }, "Invalid left state is rejected");
            test::throws<std::domain_error>(
                [&] { solve(solver, valid, state, 0, gamma); }, "Invalid right state is rejected");
        }
        for (Real const badGamma : {Real(1), Real(0.5), nan, infinity}) {
            test::throws<std::domain_error>([&] { solve(solver, valid, valid, 0, badGamma); },
                "Invalid adiabatic index is rejected");
        }
        for (int const axis : {-1, 2}) {
            test::throws<std::out_of_range>(
                [&] { solve(solver, valid, valid, axis, gamma); }, "Invalid flux axis is rejected");
        }
    }
    Primitive const hot(Real(1), Vector(Real(0)), Real(100));
    Primitive const cold(Real(1), Vector(Real(0)), Real(1));
    auto const speeds =
        waveSpeedEstimate<Real, 2, WaveSpeedEstimate::SymmetricRusanov>(hot, cold, 0, gamma);
    Real const maximum = std::sqrt(gamma * hot.p / hot.ρ);
    test::near(speeds.first, -maximum, tolerance<Real>(), "Rusanov includes left sound speed");
    test::near(speeds.second, maximum, tolerance<Real>(), "Rusanov includes left sound speed");
    auto const reversed =
        waveSpeedEstimate<Real, 2, WaveSpeedEstimate::SymmetricRusanov>(cold, hot, 0, gamma);
    test::near(
        reversed.first, speeds.first, tolerance<Real>(), "Rusanov is symmetric in the states");
    test::near(
        reversed.second, speeds.second, tolerance<Real>(), "Rusanov is symmetric in the states");
    auto invalidPrimitive = primitive;
    invalidPrimitive.p = Real(-1);
    test::throws<std::domain_error>([&] { relativeEulerFlux(invalidPrimitive, primitive.u); },
        "Relative flux rejects negative pressure");
    auto invalidFrame = primitive.u;
    invalidFrame[1] = infinity;
    test::throws<std::domain_error>([&] { relativeEulerFlux(primitive, invalidFrame); },
        "Relative flux rejects a nonfinite transverse reference velocity");
    test::throws<std::out_of_range>([&] { relativeEulerFlux(primitive, primitive.u, 2); },
        "Relative flux rejects invalid axes");
    test::throws<std::domain_error>(
        [&] { waveSpeedEstimate(invalidPrimitive, primitive, 0, gamma); },
        "Wave estimates reject negative pressure");
    test::throws<std::out_of_range>([&] { waveSpeedEstimate(primitive, primitive, 2, gamma); },
        "Wave estimates reject invalid axes");
    Primitive vacuum(Real(0), Vector(Real(0)), Real(0));
    vacuum.u[1] = nan;
    test::throws<std::domain_error>([&] { FluxState<Real, 2> const flux(vacuum, 0, gamma); },
        "Vacuum flux rejects nonfinite transverse velocity");

    Primitive const incomingLeft(Real(1), Vector(Real(4), Real(0)), Real(1));
    Primitive const incomingRight(Real(1), Vector(Real(-4), Real(0)), Real(1));
    Conserved const incomingLeftU(incomingLeft, gamma);
    Conserved const incomingRightU(incomingRight, gamma);
    fluxNear(
        hllRiemann<Real, 2, WaveSpeedEstimate::HalfDavis>(incomingLeftU, incomingRightU, 0, gamma),
        hllRiemann(incomingLeftU, incomingRightU, 0, gamma),
        "HLL replaces crossed HalfDavis speeds with FullDavis bounds");
    fluxNear(
        hllcRiemann<Real, 2, WaveSpeedEstimate::HalfDavis>(incomingLeftU, incomingRightU, 0, gamma),
        hllcRiemann(incomingLeftU, incomingRightU, 0, gamma),
        "HLLC replaces crossed HalfDavis speeds with FullDavis bounds");
    fluxNear(hllcRiemann(incomingRightU, incomingLeftU, 0, gamma),
        hllRiemann(incomingRightU, incomingLeftU, 0, gamma),
        "HLLC falls back to HLL for a nonphysical star pressure");

    constexpr Real gammaTwo = Real(2);
    Conserved const roeLeft(Primitive(Real(1), Vector(Real(-2), Real(0)), Real(8)), gammaTwo);
    Conserved const roeRight(Primitive(Real(4), Vector(Real(1), Real(0)), Real(8)), gammaTwo);
    fluxNear(hllcRiemann<Real, 2, WaveSpeedEstimate::Roe>(roeLeft, roeRight, 0, gammaTwo),
        hllRiemann<Real, 2, WaveSpeedEstimate::Roe>(roeLeft, roeRight, 0, gammaTwo),
        "Positive star pressure and negative star internal energy trigger HLL fallback");

    // The right state has E = 16 rho, but its star-energy numerator is 64 rho.
    Real const density = std::ldexp(Real(1), std::numeric_limits<Real>::max_exponent - 6);
    Conserved const shearLeft(Primitive(density, Vector(Real(0)), Real(8) * density), gammaTwo);
    Conserved const shearRight(
        Primitive(density, Vector(Real(0), Real(4)), Real(8) * density), gammaTwo);
    test::check(hllcRiemann(shearLeft, shearRight, 0, gammaTwo).E == Real(-16) * density,
        "Overflow in the unselected star energy triggers the HLL shear flux");

    Conserved const defaultState(primitive);
    FluxState<Real, 2> const defaultFlux(primitive);
    fluxNear(exactRiemann(defaultState, defaultState), defaultFlux, "Default exact API");
    fluxNear(roeRiemann(defaultState, defaultState), defaultFlux, "Default Roe API");
    fluxNear(hllRiemann(defaultState, defaultState), defaultFlux, "Default HLL API");
    fluxNear(hllcRiemann(defaultState, defaultState), defaultFlux, "Default HLLC API");
}

template <typename Real>
void scaleInvarianceTests() {
    using Primitive = PrimitiveState<Real, 1>;
    using Conserved = ConservedState<Real, 1>;
    Real const gamma = Real(5) / Real(3);
    auto const scales = [] {
        if constexpr (std::is_same_v<Real, float>) {
            return std::array<Real, 2>{Real(1e-25), Real(1e25)};
        } else {
            return std::array<Real, 2>{Real(1e-200), Real(1e200)};
        }
    }();
    Primitive const left(Real(1), Velocity<Real, 1>(Real(0.25)), Real(1));
    Primitive const right(Real(0.125), Velocity<Real, 1>(Real(-0.125)), Real(0.1));
    for (Primitive const& referenceRight : {left, right}) {
        Conserved const leftU(left, gamma);
        Conserved const rightU(referenceRight, gamma);
        for (Solver const solver : solvers) {
            auto const expected = solve(solver, leftU, rightU, 0, gamma);
            for (Real const scale : scales) {
                Primitive const scaledLeft(scale * left.ρ, left.u, scale * left.p);
                Primitive const scaledRight(
                    scale * referenceRight.ρ, referenceRight.u, scale * referenceRight.p);
                auto normalized = solve(
                    solver, Conserved(scaledLeft, gamma), Conserved(scaledRight, gamma), 0, gamma);
                normalized.ρ /= scale;
                normalized.S[0] /= scale;
                normalized.E /= scale;
                fluxNear(normalized, expected,
                    "Density-pressure scaling preserves normalized equal-state and jump fluxes",
                    Real(10) * tolerance<Real>());
            }
        }
    }
}

double sodDensity(double coordinate, double time) {
    double const similarity = (coordinate - 0.5) / time;
    double const sound = std::sqrt(1.4);
    double const contact = 0.9274526200489499;
    double const tail = contact - std::sqrt(1.4 * 0.30313017805064685 / 0.4263194281784952);
    if (similarity < -sound) {
        return 1;
    }
    if (similarity < tail) {
        return std::pow(2.0 / 2.4 - 0.4 * similarity / (2.4 * sound), 5);
    }
    if (similarity < contact) {
        return 0.4263194281784952;
    }
    if (similarity < 1.752155732030178) {
        return 0.2655737117053071;
    }
    return 0.125;
}

void finiteVolumeSod(Solver solver) {
    using Primitive = PrimitiveState<double, 1>;
    using Conserved = ConservedState<double, 1>;
    using Flux = FluxState<double, 1>;
    constexpr size_t count = 160;
    constexpr double gamma = 1.4;
    constexpr double dx = 1.0 / count;
    constexpr double finalTime = 0.15;
    std::vector<Conserved> states(count);
    for (size_t cell = 0; cell < count; ++cell) {
        states[cell] = Conserved(Primitive(cell < count / 2 ? 1 : 0.125, Velocity<double, 1>(0),
                                     cell < count / 2 ? 1 : 0.1),
            gamma);
    }
    std::vector<Flux> fluxes(count + 1);
    double time = 0;
    while (time < finalTime) {
        double maximumSpeed = 0;
        for (auto const& state : states) {
            Primitive const primitive(state, gamma);
            test::check(primitive.ρ > 0 && primitive.p > 0,
                "Finite-volume Sod maintains positive density and pressure");
            maximumSpeed = std::max(maximumSpeed, primitive.maxEigenvalue(0, gamma));
        }
        double const dt = std::min(0.4 * dx / maximumSpeed, finalTime - time);
        fluxes.front() = Flux(Primitive(states.front(), gamma), 0, gamma);
        fluxes.back() = Flux(Primitive(states.back(), gamma), 0, gamma);
        for (size_t face = 1; face < count; ++face) {
            fluxes[face] = solve(solver, states[face - 1], states[face], 0, gamma);
        }
        for (size_t cell = 0; cell < count; ++cell) {
            states[cell].ρ -= dt / dx * (fluxes[cell + 1].ρ - fluxes[cell].ρ);
            states[cell].S[0] -= dt / dx * (fluxes[cell + 1].S[0] - fluxes[cell].S[0]);
            states[cell].E -= dt / dx * (fluxes[cell + 1].E - fluxes[cell].E);
        }
        time += dt;
    }
    double mass = 0;
    double momentum = 0;
    double energy = 0;
    double densityError = 0;
    for (size_t cell = 0; cell < count; ++cell) {
        Primitive const primitive(states[cell], gamma);
        test::check(std::isfinite(primitive.p) && primitive.p > 0 && primitive.ρ > 0,
            "Final finite-volume Sod state is physical");
        mass += dx * states[cell].ρ;
        momentum += dx * states[cell].S[0];
        energy += dx * states[cell].E;
        densityError += dx * std::abs(primitive.ρ - sodDensity((cell + 0.5) * dx, finalTime));
    }
    test::near(mass, 0.5625, 1e-11, "Finite-volume Sod conserves mass");
    test::near(
        momentum, 0.9 * finalTime, 1e-11, "Finite-volume Sod includes boundary pressure impulse");
    test::near(energy, 1.375, 1e-11, "Finite-volume Sod conserves energy");
    test::check(densityError < 0.025, "Finite-volume Sod density agrees with the exact profile");
}

template <typename Real, int dimensions>
void dimensionTests() {
    relativeEulerFluxTests<Real, dimensions>();
    stateAndConsistencyTests<Real, dimensions>();
    contactAndUpwindTests<Real, dimensions>();
    shockAndExactTests<Real, dimensions>();
}

template <typename Real>
void scalarTests() {
    dimensionTests<Real, 1>();
    dimensionTests<Real, 2>();
    dimensionTests<Real, 3>();
    invalidInputAndWaveTests<Real>();
    scaleInvarianceTests<Real>();
}

}    // namespace

int main() {
    try {
        scalarTests<float>();
        scalarTests<double>();
        finiteVolumeSod(Solver::Hll);
        finiteVolumeSod(Solver::Hllc);
        std::cout << "Riemann validation passed for float/double, dimensions 1-3 and all axes\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "Riemann validation failed: " << error.what() << '\n';
        return 1;
    }
}
