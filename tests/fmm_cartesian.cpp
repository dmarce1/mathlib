#include <cmath>
#include <numbers>

#include "cartesian_tracefree.hpp"
#include "cartesian_tracefree/ewald_green.hpp"
#include "cartesian_tracefree/ewald_m2l.hpp"
#include "test_support.hpp"

namespace {

namespace cart = mathlib::fmm::cartesian;
using Vector = cart::Vector3<double>;

void translatedMoments() {
    Vector const offset{0.25, -0.4, 0.06};
    Vector const center{0.1, -0.15, -0.27};
    double constexpr ratio = 0.6;
    cart::Multipole<double> child{}, parent{}, expected{};
    cart::P2M(2.5, offset, child);
    cart::M2M(child, center, ratio, parent);
    cart::P2M(2.5, center + ratio * offset, expected);
    for (int i = 0; i < parent.size(); ++i) {
        test::near(parent[i], expected[i], 1e-13, "M2M translated particle");
    }
}

void localField() {
    double constexpr mass = 1.25;
    Vector const separation{2.4, -1.3, 1.1};
    Vector const zero{0.};
    cart::Multipole<double> monopole{};
    cart::P2M(mass, zero, monopole);
    cart::Expansion<double> parent{}, child{};
    cart::P2L(mass, separation, parent);
    cart::Field<double> direct{}, local{};
    cart::M2P(monopole, separation, direct);
    cart::L2P(parent, zero, local);
    double const invR = 1. / std::sqrt(separation.squaredNorm());
    test::near(direct[0], -mass * invR, 1e-14, "M2P monopole potential");
    for (int i = 0; i < 3; ++i) {
        test::near(direct[i + 1], -mass * separation[i] * invR * invR * invR,
            1e-14, "M2P monopole acceleration");
    }
    for (int i = 0; i < 4; ++i) {
        test::near(local[i], direct[i], 1e-14, "P2L field at expansion center");
    }

    Vector const center{0.03, -0.024, 0.051}, probe{-0.051, 0.064, 0.01};
    double constexpr ratio = 0.7;
    cart::L2L(parent, center, ratio, child);
    cart::Field<double> shifted{}, original{};
    cart::L2P(child, probe, shifted);
    cart::L2P(parent, center + ratio * probe, original);
    test::near(shifted[0], original[0], 1e-13, "L2L shifted potential");
    for (int i = 1; i < 4; ++i) {
        test::near(shifted[i], ratio * original[i], 1e-13, "L2L rescaled gradient");
    }
}

void periodicCorrection() {
    Vector const offset{0.25, -0.125, 0.17};
    cart::Green<double> green{};
    cart::evaluateEwaldGreen(offset, green);
    cart::Multipole<double> moment{};
    moment[0] = 1.75;
    cart::Expansion<double> local{};
    cart::M2Lewald(moment, green, local);
    for (int i = 0; i < local.size(); ++i) {
        test::near(local[i], moment[0] * green[i], 1e-13, "periodic monopole translation");
    }
    if constexpr (cart::kQuadrupoleTrace) {
        double const laplacian = green(2, 0, 0) + green(0, 2, 0) + green(0, 0, 2);
        test::near(laplacian, -4. * std::numbers::pi, 1e-14, "unit-box Poisson background");
    }
    double constexpr delta = 1e-5;
    cart::Green<double> plus{}, minus{};
    cart::evaluateEwaldGreen(offset + Vector{delta, 0., 0.}, plus);
    cart::evaluateEwaldGreen(offset - Vector{delta, 0., 0.}, minus);
    test::near(green(1, 0, 0), (plus[0] - minus[0]) / (2. * delta), 2e-8,
        "Ewald unit-box derivative");
}

} // namespace

void checkCartesianOperators() {
    translatedMoments();
    localField();
    periodicCorrection();
}
