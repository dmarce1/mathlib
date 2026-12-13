#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <span>
#include <stddef.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "mathlib/dg.hpp"

namespace {
namespace dg = mathlib::dg;

void check(bool condition, std::string const &message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void near(long double actual, long double expected, long double tolerance, std::string const &message) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance * (1 + std::abs(expected))) {
        throw std::runtime_error(message + ": actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
    }
}

template <typename Exception, typename Function> void throws(Function const &function, std::string const &message) {
    bool caught = false;
    try {
        function();
    } catch (Exception const &) {
        caught = true;
    }
    check(caught, message);
}

constexpr bool quadraticBernsteinMatrix() {
    std::array<double, 9> matrix{};
    dg::legendreToBernsteinMatrix<double>(3, matrix);
    return matrix == std::array<double, 9>{1, -1, 1, 1, 0, -2, 1, 1, 1};
}
static_assert(quadraticBernsteinMatrix());

template <typename Scalar, size_t modes> void checkBernstein() {
    std::array<Scalar, modes * modes> matrix{};
    dg::legendreToBernsteinMatrix<Scalar>(modes, matrix);
    auto const tolerance = 64 * std::numeric_limits<Scalar>::epsilon();
    for (size_t k = 0; k < modes; ++k) {
        std::array<long double, modes> controls{};
        for (size_t j = 0; j < modes; ++j) {
            controls[j] = matrix[j * modes + k];
        }
        check(controls.front() == (k % 2 == 0 ? 1 : -1) && controls.back() == 1, "Bernstein endpoints");
        auto const [minimum, maximum] = std::minmax_element(controls.begin(), controls.end());
        for (int sample = 0; sample <= 32; ++sample) {
            long double const t = sample / 32.0L;
            auto work = controls;
            for (size_t n = modes - 1; n > 0; --n) {
                for (size_t j = 0; j < n; ++j) {
                    work[j] = std::lerp(work[j], work[j + 1], t);
                }
            }
            auto const expected = dg::legendreValues<long double, modes>(2 * t - 1)[k];
            near(work[0], expected, tolerance, "de Casteljau vs Legendre evaluation");
            check(*minimum - tolerance <= expected && expected <= *maximum + tolerance, "Bernstein convex hull");
        }
    }
}

long double polynomial(int degree, long double x) {
    switch (degree) {
    case 0:
        return 1;
    case 1:
        return x;
    case 2:
        return (3 * x * x - 1) / 2;
    case 3:
        return (5 * x * x * x - 3 * x) / 2;
    default:
        throw std::runtime_error("Reference polynomial degree out of range");
    }
}

long double polynomialDerivative(int degree, long double x) {
    switch (degree) {
    case 0:
        return 0;
    case 1:
        return 1;
    case 2:
        return 3 * x;
    case 3:
        return (15 * x * x - 3) / 2;
    default:
        throw std::runtime_error("Reference derivative degree out of range");
    }
}

template <typename Scalar, size_t points> void checkQuadrature() {
    auto const &rule = dg::gaussLegendre<Scalar, points>();
    auto const tolerance = std::is_same_v<Scalar, float> ? 2e-6L : 3e-14L;
    for (size_t degree = 0; degree < 2 * points; ++degree) {
        long double sum = 0;
        for (size_t node = 0; node < points; ++node) {
            check(rule.weights[node] > Scalar(0), "quadrature positive weight");
            near(rule.points[node], -rule.points[points - 1 - node], 0, "quadrature exact symmetry");
            sum += rule.weights[node] * std::pow(static_cast<long double>(rule.points[node]), degree);
        }
        near(sum, degree % 2 == 0 ? 2.0L / (degree + 1) : 0, tolerance, "Gauss exact monomial moment");
    }
}

template <typename Scalar, int dimensions, dg::BasisKind space> void checkSpace() {
    constexpr int modes = 4;
    constexpr int nodes = 5;
    constexpr size_t lanes = 3;
    constexpr auto modeSize = dg::modalSize<modes, dimensions, space>;
    constexpr auto nodeSize = dg::nodalSize<nodes, dimensions>;
    constexpr auto indices = dg::modalIndices<modes, dimensions, space>();
    auto const tolerance = std::is_same_v<Scalar, float> ? 8e-5L : 5e-12L;
    dg::Quadrature<Scalar, nodes, dimensions> quadrature;
    dg::ModalBasis<Scalar, modes, dimensions, space> basis;
    std::array<Scalar, modeSize * lanes> coefficients{};
    for (size_t mode = 0; mode < modeSize; ++mode) {
        check(dg::modalIndex<modes, dimensions, space>(indices[mode]) == mode, "modal rank enumeration inverse");
        for (size_t lane = 0; lane < lanes; ++lane) {
            coefficients[mode * lanes + lane] = Scalar((int(mode % 5) - 2) * (1.0L + lane) / (2.0L + mode));
        }
    }
    std::array<Scalar, nodeSize * lanes> values{};
    std::array<Scalar, modeSize * lanes> recovered{};
    dg::TransformWorkspace<Scalar, dimensions, modes, nodes, lanes, space> workspace;
    dg::modalSynthesis<Scalar, dimensions, modes, nodes, lanes, space>(coefficients.data(), values.data(), workspace);
    for (size_t node = 0; node < nodeSize; ++node) {
        auto const point = quadrature.point(node);
        auto const actualBasis = basis(point);
        for (size_t lane = 0; lane < lanes; ++lane) {
            long double expected = 0;
            for (size_t mode = 0; mode < modeSize; ++mode) {
                long double value = 1;
                for (int axis = 0; axis < dimensions; ++axis) {
                    value *= polynomial(indices[mode][axis], point[axis]);
                }
                near(actualBasis[mode], value, tolerance, "modal basis explicit Legendre product");
                expected += value * coefficients[mode * lanes + lane];
            }
            near(values[node * lanes + lane], expected, tolerance, "factorized synthesis vs dense evaluation");
        }
    }
    dg::modalAnalysis<Scalar, dimensions, modes, nodes, lanes, space>(values.data(), recovered.data(), workspace);
    auto const mass = basis.massDiagonal();
    for (size_t mode = 0; mode < modeSize; ++mode) {
        for (size_t lane = 0; lane < lanes; ++lane) {
            long double integral = 0;
            for (size_t node = 0; node < nodeSize; ++node) {
                auto const point = quadrature.point(node);
                long double value = 1;
                for (int axis = 0; axis < dimensions; ++axis) {
                    value *= polynomial(indices[mode][axis], point[axis]);
                }
                integral += quadrature.weight(node) * value * values[node * lanes + lane];
            }
            near(recovered[mode * lanes + lane], integral / mass[mode], tolerance, "factorized analysis vs dense projection");
            near(recovered[mode * lanes + lane], coefficients[mode * lanes + lane], tolerance, "batched transform roundtrip");
        }
    }
    if constexpr (space == dg::BasisKind::tensorProduct) {
        auto inPlace = values;
        dg::modalAnalysis<Scalar, dimensions, modes, nodes, lanes, space>(inPlace.data(), inPlace.data(), workspace);
        for (size_t slot = 0; slot < coefficients.size(); ++slot) {
            near(inPlace[slot], coefficients[slot], tolerance, "in-place tensor analysis");
        }
        dg::modalSynthesis<Scalar, dimensions, modes, nodes, lanes, space>(inPlace.data(), inPlace.data(), workspace);
        for (size_t slot = 0; slot < values.size(); ++slot) {
            near(inPlace[slot], values[slot], tolerance, "in-place tensor synthesis");
        }
    }
    std::array<Scalar, modeSize> c{};
    for (size_t mode = 0; mode < modeSize; ++mode) {
        c[mode] = coefficients[mode * lanes];
    }
    auto const weighted = dg::applyMass<Scalar, dimensions, modes, space>(c);
    auto const restored = dg::applyInverseMass<Scalar, dimensions, modes, space>(weighted);
    for (size_t mode = 0; mode < modeSize; ++mode) {
        near(restored[mode], c[mode], tolerance, "mass inverse identity");
    }
    std::array<Scalar, dimensions> position{};
    for (int axis = 0; axis < dimensions; ++axis) {
        position[axis] = Scalar(0.21 + 0.13 * axis);
    }
    auto const basisValues = basis(position);
    for (int axis = 0; axis < dimensions; ++axis) {
        auto const derivative = dg::modalDerivative<Scalar, dimensions, modes, space>(c, axis);
        auto const weak = dg::weakDerivative<Scalar, dimensions, modes, space>(c, axis);
        auto const plus = dg::modalTrace<Scalar, dimensions, modes, space>(c, axis, 1);
        auto const minus = dg::modalTrace<Scalar, dimensions, modes, space>(c, axis, -1);
        auto const liftPlus = dg::liftFace<Scalar, dimensions, modes, space>(plus, axis, 1);
        auto const liftMinus = dg::liftFace<Scalar, dimensions, modes, space>(minus, axis, -1);
        auto const gradients = basis.gradient(axis, position);
        long double actualDerivative = 0;
        long double expectedDerivative = 0;
        for (size_t mode = 0; mode < modeSize; ++mode) {
            long double gradient = 1;
            for (int coordinate = 0; coordinate < dimensions; ++coordinate) {
                gradient *= coordinate == axis ? polynomialDerivative(indices[mode][coordinate], position[coordinate])
                                               : polynomial(indices[mode][coordinate], position[coordinate]);
            }
            near(gradients[mode], gradient, tolerance, "basis gradient explicit polynomial");
            actualDerivative += derivative[mode] * basisValues[mode];
            expectedDerivative += c[mode] * gradient;
            near(derivative[mode] + weak[mode], liftPlus[mode] - liftMinus[mode], tolerance, "modal integration by parts");
        }
        near(actualDerivative, expectedDerivative, tolerance, "modal derivative of polynomial");
        for (int side : {-1, 1}) {
            auto facePoint = std::array<Scalar, dimensions - 1>{};
            size_t next = 0;
            auto endpoint = position;
            endpoint[axis] = Scalar(side);
            for (int coordinate = 0; coordinate < dimensions; ++coordinate) {
                if (coordinate != axis) {
                    facePoint[next++] = position[coordinate];
                }
            }
            auto const endpointValues = basis(endpoint);
            auto const trace = dg::modalTrace<Scalar, dimensions, modes, space>(c, axis, side);
            dg::ModalBasis<Scalar, modes, dimensions - 1, space> faceBasis;
            auto const faceValues = faceBasis(facePoint);
            long double full = 0;
            long double face = 0;
            for (size_t mode = 0; mode < modeSize; ++mode) {
                full += c[mode] * endpointValues[mode];
            }
            for (size_t mode = 0; mode < trace.size(); ++mode) {
                face += trace[mode] * faceValues[mode];
            }
            near(face, full, tolerance, "modal trace evaluates endpoint");
            auto load = trace;
            for (size_t mode = 0; mode < load.size(); ++mode) {
                load[mode] = Scalar(1.0L / (1 + mode));
            }
            auto const lift = dg::liftFace<Scalar, dimensions, modes, space>(load, axis, side);
            auto const faceMass = faceBasis.massDiagonal();
            long double faceInner = 0;
            long double volumeInner = 0;
            for (size_t mode = 0; mode < load.size(); ++mode) {
                faceInner += load[mode] * faceMass[mode] * trace[mode];
            }
            for (size_t mode = 0; mode < modeSize; ++mode) {
                volumeInner += c[mode] * mass[mode] * lift[mode];
            }
            near(volumeInner, faceInner, tolerance, "face lift weighted adjoint identity");
        }
    }
}

dg::BatchView<double> view(std::vector<double> &storage, size_t count, size_t fields, dg::BatchLayout layout) {
    if (layout == dg::BatchLayout::strided) {
        return dg::BatchView<double>::strided(storage, count, fields, 11, 2);
    }
    return dg::BatchView<double>(storage, count, fields, layout, 5);
}

template <dg::BasisKind space> void checkLayouts() {
    constexpr auto modes = dg::modalSize<3, 2, space>;
    constexpr auto nodes = dg::nodalSize<4, 2>;
    constexpr size_t fields = 3;
    std::array<double, modes * fields> coefficients{};
    std::array<double, nodes * fields> expected{};
    for (size_t i = 0; i < coefficients.size(); ++i) {
        coefficients[i] = std::sin(double(i + 1));
    }
    dg::modalSynthesis<double, 2, 3, 4, fields, space>(coefficients.data(), expected.data());
    std::array layouts{dg::BatchLayout::aos, dg::BatchLayout::soa, dg::BatchLayout::blockedSoa, dg::BatchLayout::strided};
    for (auto inputLayout : layouts) {
        for (auto outputLayout : layouts) {
            for (bool overlap : {false, true}) {
                std::vector<double> inputStorage(256, -999), separateOutput(256, -999);
                auto &outputStorage = overlap ? inputStorage : separateOutput;
                auto input = view(inputStorage, modes, fields, inputLayout);
                auto output = view(outputStorage, nodes, fields, outputLayout);
                for (size_t mode = 0; mode < modes; ++mode) {
                    for (size_t field = 0; field < fields; ++field) {
                        input(mode, field) = coefficients[mode * fields + field];
                    }
                }
                auto const prior = outputStorage;
                std::vector<bool> written(outputStorage.size(), false);
                for (size_t node = 0; node < nodes; ++node) {
                    for (size_t field = 0; field < fields; ++field) {
                        written[size_t(&output(node, field) - outputStorage.data())] = true;
                    }
                }
                dg::modalSynthesis<double, 2, 3, 4, space>(dg::BatchView<double const>(input), output);
                for (size_t node = 0; node < nodes; ++node) {
                    for (size_t field = 0; field < fields; ++field) {
                        near(output(node, field), expected[node * fields + field], 2e-12L, "layout synthesis with overlap");
                    }
                }
                for (size_t index = 0; index < outputStorage.size(); ++index) {
                    if (!written[index]) {
                        near(outputStorage[index], prior[index], 0, "layout transform preserves padding");
                    }
                }
                dg::modalAnalysis<double, 2, 3, 4, space>(dg::BatchView<double const>(output), input);
                for (size_t mode = 0; mode < modes; ++mode) {
                    for (size_t field = 0; field < fields; ++field) {
                        near(input(mode, field), coefficients[mode * fields + field], 2e-12L, "layout roundtrip with overlap");
                    }
                }
            }
        }
    }
}

void checkDerivatives() {
    for (double x : {-1.0, -0.31, 0.0, 0.47, 1.0}) {
        auto const values = dg::legendreDerivatives<double, 4, 5>(x);
        for (int degree = 0; degree < 4; ++degree) {
            near(values[0][degree], polynomial(degree, x), 1e-14L, "Legendre explicit value");
            near(values[1][degree], polynomialDerivative(degree, x), 1e-14L, "Legendre explicit derivative");
            for (size_t derivative = size_t(degree + 1); derivative < values.size(); ++derivative) {
                near(values[derivative][degree], 0, 0, "Legendre derivatives above degree vanish");
            }
        }
        near(values[2][3], 15 * x, 1e-14L, "Legendre second derivative");
        near(values[3][3], 15, 1e-14L, "Legendre third derivative");
    }
    std::array<double, 7> outer{1, 1, 1, 1, 1, 1, 1};
    std::array<double, 7> inner{0, 0, 2, 0, 0, 0, 0};
    auto const composed = dg::composeDerivatives<double, 6>(outer, inner);
    std::array<double, 7> expected{1, 0, 2, 0, 12, 0, 120};
    for (size_t degree = 0; degree < expected.size(); ++degree) {
        near(composed[degree], expected[degree], 1e-13L, "Faa di Bruno exp(t squared)");
    }
    auto const oscillator = dg::timeDerivatives<8>([](auto const &state, auto) { return std::array{state[1], -state[0]}; }, std::array{1.0, 0.0});
    for (size_t degree = 0; degree < oscillator.size(); ++degree) {
        std::array<double, 4> a{1, 0, -1, 0}, b{0, -1, 0, 1};
        near(oscillator[degree][0], a[degree % 4], 1e-13L, "coupled ODE first component raw derivative");
        near(oscillator[degree][1], b[degree % 4], 1e-13L, "coupled ODE second component raw derivative");
    }
    auto const expression = dg::derivatives<6>([](auto x) { return exp(x * x); }, 0.0);
    for (size_t degree = 0; degree < expected.size(); ++degree) {
        near(expression[degree], expected[degree], 1e-13L, "Taylor graph exp(t squared)");
    }
    dg::CompensatedSum<double> sum;
    sum.add(1e16);
    sum.add(1);
    sum.add(-1e16);
    near(sum.value(), 1, 0, "compensated cancellation");
}

// Compare the degree recurrence with the defining Bernstein polynomials and verify
// the reproduction of a linear field at interior points and both reference endpoints.
template <typename Scalar, size_t modeCount> void checkBernsteinValues() {
    constexpr size_t degree = modeCount - 1;
    long double const tolerance = 8 * std::numeric_limits<Scalar>::epsilon();
    for (Scalar xi : {Scalar(-1), std::nextafter(Scalar(-1), Scalar(0)), Scalar(-0.37), Scalar(0),
                      Scalar(0.73), std::nextafter(Scalar(1), Scalar(0)), Scalar(1)}) {
        auto const values = dg::bernsteinValues<Scalar, modeCount>(xi);
        std::array<Scalar, modeCount + 2> storage;
        storage.fill(Scalar(-7));
        dg::bernsteinValues(xi, std::span{storage}.subspan(1, modeCount));
        check(storage.front() == Scalar(-7) && storage.back() == Scalar(-7), "Bernstein respects output extent");
        long double const t = (1.L + xi) * 0.5L;
        long double const s = (1.L - xi) * 0.5L;
        long double coefficient = 1;
        long double sum = 0;
        long double moment = 0;
        for (size_t i = 0; i < modeCount; ++i) {
            long double const expected = coefficient * std::pow(t, static_cast<int>(i)) *
                std::pow(s, static_cast<int>(degree - i));
            check(values[i] >= 0 && storage[i + 1] == values[i], "Bernstein caller-owned evaluation");
            near(values[i], expected, tolerance, "Bernstein explicit polynomial");
            sum += values[i];
            moment += i * static_cast<long double>(values[i]);
            coefficient *= static_cast<long double>(degree - i) / (i + 1);
        }
        near(sum, 1, tolerance, "Bernstein partition of unity");
        near(moment, degree * t, tolerance, "Bernstein linear precision");
    }
}

void checkErrorsAndEmpty() {
    static_assert(dg::modalSize<4, 0> == 1);
    static_assert(dg::modalSize<4, 3, dg::BasisKind::totalDegree> == 20);
    static_assert(dg::modalSize<4, 3> == 64);
    dg::Quadrature<double, 4, 0> point;
    check(point.point(0).empty(), "zero-dimensional quadrature point");
    near(point.weight(0), 1, 0, "zero-dimensional quadrature weight");
    throws<std::out_of_range>([&] { point.point(1); }, "quadrature invalid point");
    throws<std::out_of_range>([&] { dg::modalIndex<3, 2>(std::array{-1, 0}); }, "negative modal index");
    throws<std::out_of_range>([&] { dg::modalIndex<3, 2, dg::BasisKind::totalDegree>(std::array{2, 2}); }, "invalid total modal index");
    std::array<double, 9> values{};
    throws<std::out_of_range>([&] { dg::modalDerivative<double, 2, 3>(values, 2); }, "invalid derivative direction");
    throws<std::invalid_argument>([&] { dg::modalTrace<double, 2, 3>(values, 0, 0); }, "invalid trace side");
    std::vector<double> buffer(100, 5), output(100, 6);
    throws<std::invalid_argument>([&] { dg::BatchView<double>(buffer, 20, 10); }, "batch storage extent");
    throws<std::invalid_argument>([&] { dg::BatchView<double>(buffer, 1, 1, dg::BatchLayout::soa, 0); }, "batch zero block");
    throws<std::invalid_argument>([&] { dg::BatchView<double>::strided(buffer, 4, 4, 1, 1); }, "batch distinct-entry alias");
    throws<std::length_error>([&] { dg::BatchView<double>(buffer, std::numeric_limits<size_t>::max(), 2); }, "batch product overflow");
    throws<std::invalid_argument>(
        [&] { dg::modalSynthesis<double, 2, 3, 4>(dg::BatchView<double const>(buffer, 8, 1), dg::BatchView<double>(output, 16, 1)); },
        "transform extent mismatch");
    check(std::all_of(output.begin(), output.end(), [](double x) { return x == 6; }), "extent error leaves output unchanged");
    dg::modalAnalysis<double, 2, 3, 4, 0>(nullptr, nullptr);
    dg::modalSynthesis<double, 2, 3, 4, 0>(nullptr, nullptr);
    dg::modalDerivative<double, 2, 3, 0>(nullptr, nullptr, 0);
    dg::legendreDerivatives<double, 4, 3, 0>(nullptr, nullptr);
    std::array<double, 1> scalar{7};
    auto const identity = dg::modalAnalysis<double, 0, 3>(scalar);
    near(identity[0], 7, 0, "zero-dimensional transform identity");
}

template <typename Scalar, dg::BasisKind space> void checkDimensions() {
    checkSpace<Scalar, 1, space>();
    checkSpace<Scalar, 2, space>();
    checkSpace<Scalar, 3, space>();
}
} // namespace

int main() {
    try {
        dg::legendreToBernsteinMatrix<double>(0, {});
        throws<std::invalid_argument>([] { dg::legendreToBernsteinMatrix<double>(2, {}); }, "Bernstein matrix extent");
        throws<std::overflow_error>([] {
            std::vector<float> matrix(141 * 141);
            dg::legendreToBernsteinMatrix<float>(141, matrix);
        }, "unrepresentable native Bernstein control");
        checkBernstein<double, 1>();
        checkBernstein<float, 4>();
        checkBernstein<double, 7>();
        checkBernstein<double, 12>();
        checkQuadrature<double, 1>();
        checkQuadrature<double, 2>();
        checkQuadrature<double, 5>();
        checkQuadrature<double, 16>();
        checkQuadrature<float, 7>();
        checkQuadrature<long double, 7>();
        checkDimensions<double, dg::BasisKind::totalDegree>();
        checkDimensions<double, dg::BasisKind::tensorProduct>();
        checkDimensions<float, dg::BasisKind::totalDegree>();
        checkDimensions<float, dg::BasisKind::tensorProduct>();
        checkLayouts<dg::BasisKind::totalDegree>();
        checkLayouts<dg::BasisKind::tensorProduct>();
        checkDerivatives();
        checkErrorsAndEmpty();
        static_assert(dg::bernsteinValues<double, 0>(0.).empty());
        static_assert(dg::bernsteinValues<double, 3>(0.) == std::array{0.25, 0.5, 0.25});
        checkBernsteinValues<float, 4>();
        checkBernsteinValues<double, 1>();
        checkBernsteinValues<double, 17>();
        checkBernsteinValues<long double, 8>();
        std::cout << "DG extraction checks passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
