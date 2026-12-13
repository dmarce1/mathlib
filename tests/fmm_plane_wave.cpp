#include <array>
#include <cmath>
#include <string>
#include <type_traits>

#include "cartesian_tracefree.hpp"
#include "plane_wave.hpp"
#include "test_support.hpp"

void checkCartesianOperators();

namespace {

namespace cart = mathlib::fmm::cartesian;
namespace pw = mathlib::fmm::plane_wave;
using Vector = cart::Vector3<double>;
using Multipole = cart::Multipole<double>;
using Local = cart::Expansion<double>;

Local cartesianTranslated(Multipole const &moment, Vector const &offset) {
    Local result{};
    cart::M2L(moment, offset, result);
    return result;
}

Local translated(Multipole const &moment, Vector const &offset, double sourceScale,
    double targetScale, double waveScale) {
    auto const direction = pw::choose_direction(offset);
    auto const outgoing = pw::multipole_to_wave(moment, direction, sourceScale, waveScale);
    auto const diagonal = pw::translation(direction, offset, waveScale);
    pw::Bands<double> incoming{};
    pw::translate_add(incoming, outgoing, diagonal);
    Local local{};
    pw::wave_to_local(local, incoming, direction, targetScale, waveScale);
    return local;
}

Multipole keepRank(Multipole const &all, int rank) {
    Multipole result{};
    for (int i = rank * rank; i < (rank + 1) * (rank + 1); ++i) {
        result[i] = all[i];
    }
    if constexpr (cart::kQuadrupoleTrace && cart::kMaxMultipoleDegree >= 2) {
        if (rank == 2) {
            result(0, 0, 2) = all(0, 0, 2);
        }
    }
    return result;
}

void compareDegrees(Vector const &offset) {
    Vector const source{0.34, -0.29, 0.26};
    double constexpr sourceScale = 0.62;
    double constexpr targetScale = 1.17;
    Multipole physical{}, normalized{};
    cart::P2M(1.7, source, physical);
    cart::P2M(1.7, source / sourceScale, normalized);
    for (int n = 0; n <= cart::kMaxMultipoleDegree; ++n) {
        auto const reference = cartesianTranslated(keepRank(physical, n), offset);
        Local const actual = translated(keepRank(normalized, n), offset, sourceScale, targetScale, 1.28);
        for (int k = 0; n + k <= cart::kMaxLocalDegree; ++k) {
            double const scale = std::pow(targetScale, k);
            std::string const label = "STF M2L, source rank " + std::to_string(n)
                + ", local rank " + std::to_string(k);
            for (int i = k * k; i < (k + 1) * (k + 1); ++i) {
                test::near(actual[i], scale * reference[i], 1e-9, label + ", component " + std::to_string(i));
            }
            if (k == 2) {
                test::near(actual(0, 0, 2), scale * reference(0, 0, 2), 1e-9, label + ", zz");
            }
        }
    }
}

void axialMultipole() {
    // The rank-n term of -1/(z-a) is -a^n / z^(n+1). Its axial derivatives
    // cover the additional rectangular terms beyond the Cartesian total degree.
    int constexpr n = cart::kMaxMultipoleDegree >= 2 ? 2 : 1;
    double constexpr a = 0.55;
    double constexpr z = 2.;
    Multipole all{};
    cart::P2M(1., Vector{0., 0., a}, all);
    auto const moment = keepRank(all, n);
    Vector const offset{0., 0., z};
    auto const local = translated(moment, offset, 1., 1., z);
    auto const cartesian = cartesianTranslated(moment, offset);
    double derivative = -std::pow(a, n) / std::pow(z, n + 1);
    for (int k = 0; k <= cart::kMaxLocalDegree; ++k) {
        test::near(local(0, 0, k), derivative, 1e-9, "axial rank-" + std::to_string(k) + " derivative");
        if (n + k > cart::kMaxLocalDegree) {
            test::near(cartesian(0, 0, k), 0., 0., "Cartesian total-degree cutoff");
        }
        derivative *= -static_cast<double>(n + k + 1) / z;
    }

    if constexpr (cart::kQuadrupoleTrace && cart::kMaxMultipoleDegree >= 2) {
        Multipole isotropic{};
        isotropic(2, 0, 0) = isotropic(0, 2, 0) = isotropic(0, 0, 2) = 1.;
        auto const traceLocal = translated(isotropic, offset, 1., 1., z);
        for (int i = 0; i < traceLocal.size(); ++i) {
            test::near(traceLocal[i], 0., 1e-10, "isotropic quadrupole contracts to zero");
        }
    }
}

void directionalFields() {
    using enum pw::Direction;
    std::array const directions{positive_x, negative_x, positive_y, negative_y, positive_z, negative_z};
    double constexpr waveScale = 1.1;
    double constexpr sourceScale = 0.7;
    double constexpr targetScale = 1.3;
    Vector const source{0.006, -0.009, 0.004};
    Vector const target{-0.007, 0.003, 0.005};
    double constexpr mass = 1.8;
    Multipole moment{};
    cart::P2M(mass, source / sourceScale, moment);
    for (int i = 0; i < 6; ++i) {
        Vector first{0.31, -0.56, 0.27};
        first[i / 2] = i % 2 == 0 ? 2.4 : -2.4;
        compareDegrees(first);
        Vector const second = first * 1.17 + Vector{-0.12, 0.16, -0.06};
        auto const direction = directions[i];
        test::check(pw::choose_direction(first) == direction, "signed direction for displacement");
        pw::Bands<double> incoming{};
        auto const outgoing = pw::multipole_to_wave(moment, direction, sourceScale, waveScale);
        cart::Field<double> expected{};
        double constexpr backgroundPotential = 0.03125;
        expected[0] = backgroundPotential;
        for (Vector const &offset : {first, second}) {
            pw::translate_add(incoming, outgoing, pw::translation(direction, offset, waveScale));
            Vector const delta = offset + target - source;
            double const invR = 1. / std::sqrt(delta.squaredNorm());
            expected[0] -= mass * invR;
            for (int j = 0; j < 3; ++j) {
                expected[1 + j] -= mass * delta[j] * invR * invR * invR;
            }
        }
        Local local{};
        local[0] = backgroundPotential;
        pw::wave_to_local(local, incoming, direction, targetScale, waveScale);
        cart::Field<double> field{};
        cart::L2P(local, target / targetScale, field);
        std::string const label = "direction " + std::to_string(i);
        double constexpr tolerance = cart::kMaxLocalDegree >= 3 ? 2e-6 : 3e-5;
        test::near(field[0], expected[0], tolerance, label + " negative potential");
        for (int j = 0; j < 3; ++j) {
            test::near(field[j + 1] / targetScale, expected[j + 1], tolerance, label + " acceleration");
        }
    }
}

template <class Real>
void cornerMonopole() {
    using Vec = cart::Vector3<Real>;
    Vec const offset{1, 1, 1};
    Vec const first{Real(0.375), Real(0.25), Real(0.5)};
    auto const direction = pw::choose_direction(offset);
    cart::Multipole<Real> moment{};
    cart::P2M(Real(1), Vec{}, moment);
    auto const outgoing = pw::multipole_to_wave(moment, direction, Real(1), Real(1));
    pw::Bands<Real> intermediate{}, incoming{};
    pw::translate_add(intermediate, outgoing, pw::translation(direction, first, Real(1)));
    pw::translate_add(incoming, intermediate, pw::translation(direction, offset - first, Real(1)));
    cart::Expansion<Real> local{};
    pw::wave_to_local(local, incoming, direction, Real(1), Real(1));
    cart::Field<Real> field{};
    cart::L2P(local, Vec{}, field);
    double const invR = 1. / std::sqrt(3.);
    double constexpr tolerance = std::is_same_v<Real, float> ? 3.e-6 : 2.e-10;
    test::near(field[0], -invR, tolerance, "corner monopole potential after two diagonal shifts");
    for (int i = 1; i < 4; ++i) {
        test::near(field[i], -invR / 3., tolerance, "corner monopole acceleration");
    }
    test::near(local(2, 0, 0), 0., tolerance, "corner monopole dxx");
    test::near(local(1, 1, 0), -invR / 3., tolerance, "corner monopole dxy");
}

} // namespace

int main() {
    checkCartesianOperators();
    axialMultipole();
    directionalFields();
    cornerMonopole<float>();
    cornerMonopole<double>();
}
