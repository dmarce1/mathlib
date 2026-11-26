#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stddef.h>
#include <stdexcept>
#include <type_traits>

#include "mathlib/dg.hpp"
#include "test_support.hpp"

namespace {
namespace dg = mathlib::dg;
using test::check;
using test::near;
using test::throws;

template <typename Scalar> constexpr long double tolerance() {
    return std::is_same_v<Scalar, float> ? 8e-4L : 2e-11L;
}

long double power(long double x, int exponent) {
    long double result = 1;
    for (int i = 0; i < exponent; ++i) {
        result *= x;
    }
    return result;
}

template <size_t dimensions> auto exponents(size_t index, int nodes) {
    std::array<int, dimensions> result{};
    for (size_t axis = dimensions; axis > 0; --axis) {
        result[axis - 1] = int(index % size_t(nodes));
        index /= size_t(nodes);
    }
    return result;
}

template <typename Scalar, size_t dimensions>
long double monomial(std::array<Scalar, dimensions> const &point, std::array<int, dimensions> const &degree, int derivative = -1) {
    long double result = 1;
    for (size_t axis = 0; axis < dimensions; ++axis) {
        if (int(axis) == derivative) {
            if (degree[axis] == 0) {
                return 0;
            }
            result *= degree[axis] * power(point[axis], degree[axis] - 1);
        } else {
            result *= power(point[axis], degree[axis]);
        }
    }
    return result;
}

template <typename Scalar, int dimensions, int nodes> void checkPolynomials() {
    using Basis = dg::NodalBasis<Scalar, nodes, dimensions>;
    Basis basis;
    dg::Quadrature<Scalar, nodes, dimensions> quadrature;
    dg::Quadrature<Scalar, nodes, dimensions - 1> faceQuadrature;
    constexpr auto count = Basis::size();
    static_assert(count == dg::nodalSize<nodes, dimensions>);
    auto const tol = tolerance<Scalar>();
    std::array<Scalar, dimensions> sample{};
    for (int axis = 0; axis < dimensions; ++axis) {
        sample[axis] = Scalar(-0.37L + 0.23L * axis);
    }
    auto const sampleBasis = basis(sample);
    std::array<std::array<Scalar, count>, dimensions> sampleGradient{};
    std::array<std::array<std::array<Scalar, count>, count>, dimensions> nodeGradients{};
    for (int axis = 0; axis < dimensions; ++axis) {
        sampleGradient[axis] = basis.gradient(axis, sample);
    }
    for (size_t node = 0; node < count; ++node) {
        auto const cardinal = basis(quadrature.point(node));
        for (size_t entry = 0; entry < count; ++entry) {
            near(cardinal[entry], entry == node ? 1 : 0, tol, "nodal basis cardinality");
        }
        for (int axis = 0; axis < dimensions; ++axis) {
            nodeGradients[axis][node] = basis.gradient(axis, quadrature.point(node));
        }
    }
    auto const masses = Basis::massDiagonal();
    auto const inverseMasses = Basis::inverseMassDiagonal();
    for (size_t node = 0; node < count; ++node) {
        check(masses[node] > Scalar(0), "nodal mass is positive");
        near(masses[node], quadrature.weight(node), tol, "nodal mass equals Gauss weight");
        near(masses[node] * inverseMasses[node], 1, tol, "nodal mass diagonal inverse");
    }
    for (size_t term = 0; term < count; ++term) {
        auto const degree = exponents<dimensions>(term, nodes);
        std::array<Scalar, count> values{};
        long double interpolated = 0;
        long double integral = 0;
        long double exactIntegral = 1;
        for (int axis = 0; axis < dimensions; ++axis) {
            exactIntegral *= degree[axis] % 2 == 0 ? 2.0L / (degree[axis] + 1) : 0;
        }
        for (size_t node = 0; node < count; ++node) {
            values[node] = Scalar(monomial(quadrature.point(node), degree));
            interpolated += values[node] * sampleBasis[node];
            integral += masses[node] * values[node];
        }
        near(interpolated, monomial(sample, degree), tol, "nodal polynomial interpolation");
        near(integral, exactIntegral, tol, "nodal mass polynomial integral");
        auto const weighted = dg::applyNodalMass<Scalar, dimensions, nodes>(values);
        auto const recovered = dg::applyNodalInverseMass<Scalar, dimensions, nodes>(weighted);
        for (size_t node = 0; node < count; ++node) {
            near(weighted[node], masses[node] * values[node], tol, "nodal mass application");
            near(recovered[node], values[node], tol, "nodal inverse mass application");
        }
        for (int axis = 0; axis < dimensions; ++axis) {
            auto const derivative = dg::nodalDerivative<Scalar, dimensions, nodes>(values, axis);
            long double interpolatedGradient = 0;
            for (size_t node = 0; node < count; ++node) {
                near(derivative[node], monomial(quadrature.point(node), degree, axis), tol, "nodal exact polynomial derivative");
                interpolatedGradient += values[node] * sampleGradient[axis][node];
                long double nodeGradient = 0;
                for (size_t source = 0; source < count; ++source) {
                    nodeGradient += values[source] * nodeGradients[axis][node][source];
                }
                near(nodeGradient, monomial(quadrature.point(node), degree, axis), tol, "nodal basis gradient at interpolation nodes");
            }
            near(interpolatedGradient, monomial(sample, degree, axis), tol, "nodal basis polynomial gradient");
            for (int side : {-1, 1}) {
                auto const trace = dg::nodalTrace<Scalar, dimensions, nodes>(values, axis, side);
                for (size_t node = 0; node < faceQuadrature.size(); ++node) {
                    auto const tangent = faceQuadrature.point(node);
                    std::array<Scalar, dimensions> point{};
                    size_t next = 0;
                    for (int direction = 0; direction < dimensions; ++direction) {
                        point[direction] = direction == axis ? Scalar(side) : tangent[next++];
                    }
                    near(trace[node], monomial(point, degree), tol, "nodal exact polynomial face trace");
                }
            }
        }
    }
}

template <typename Scalar, int dimensions, int nodes> void checkAdjointsAndModalAgreement() {
    constexpr auto count = dg::NodalBasis<Scalar, nodes, dimensions>::size();
    constexpr auto faceCount = dg::NodalBasis<Scalar, nodes, dimensions - 1>::size();
    auto const tol = tolerance<Scalar>();
    auto const masses = dg::NodalBasis<Scalar, nodes, dimensions>::massDiagonal();
    auto const faceMasses = dg::NodalBasis<Scalar, nodes, dimensions - 1>::massDiagonal();
    std::array<Scalar, count> u{}, v{};
    std::array<Scalar, faceCount> face{};
    for (size_t node = 0; node < count; ++node) {
        u[node] = Scalar((int(node % 7) - 3) / (1.0L + node));
        v[node] = Scalar((int(node % 5) - 2) / (2.0L + node));
    }
    for (size_t node = 0; node < faceCount; ++node) {
        face[node] = Scalar((int(node % 5) - 2) / (3.0L + node));
    }
    auto const modal = dg::modalAnalysis<Scalar, dimensions, nodes>(u);
    auto const modalV = dg::modalAnalysis<Scalar, dimensions, nodes>(v);
    auto const modalMassV = dg::applyMass<Scalar, dimensions, nodes>(modalV);
    long double nodalInner = 0;
    long double modalInner = 0;
    for (size_t node = 0; node < count; ++node) {
        nodalInner += u[node] * masses[node] * v[node];
        modalInner += modal[node] * modalMassV[node];
    }
    near(nodalInner, modalInner, tol, "nodal and modal mass inner products agree");
    auto const modalFace = dg::modalAnalysis<Scalar, dimensions - 1, nodes>(face);
    for (int axis = 0; axis < dimensions; ++axis) {
        auto const strong = dg::nodalDerivative<Scalar, dimensions, nodes>(u, axis);
        auto const weak = dg::nodalWeakDerivative<Scalar, dimensions, nodes>(u, axis);
        auto const strongV = dg::nodalDerivative<Scalar, dimensions, nodes>(v, axis);
        auto const modalStrong = dg::modalSynthesis<Scalar, dimensions, nodes>(dg::modalDerivative<Scalar, dimensions, nodes>(modal, axis));
        auto const modalWeak = dg::modalSynthesis<Scalar, dimensions, nodes>(dg::weakDerivative<Scalar, dimensions, nodes>(modal, axis));
        auto const plus = dg::nodalTrace<Scalar, dimensions, nodes>(u, axis, 1);
        auto const minus = dg::nodalTrace<Scalar, dimensions, nodes>(u, axis, -1);
        auto const liftPlus = dg::nodalLiftFace<Scalar, dimensions, nodes>(plus, axis, 1);
        auto const liftMinus = dg::nodalLiftFace<Scalar, dimensions, nodes>(minus, axis, -1);
        long double weakInner = 0;
        long double strongInner = 0;
        for (size_t node = 0; node < count; ++node) {
            near(strong[node], modalStrong[node], tol, "nodal and modal strong derivatives agree");
            near(weak[node], modalWeak[node], tol, "nodal and modal weak derivatives agree");
            near(strong[node] + weak[node], liftPlus[node] - liftMinus[node], tol, "nodal integration by parts");
            weakInner += v[node] * masses[node] * weak[node];
            strongInner += strongV[node] * masses[node] * u[node];
        }
        near(weakInner, strongInner, tol, "nodal weak derivative weighted adjoint");
        for (int side : {-1, 1}) {
            auto const trace = dg::nodalTrace<Scalar, dimensions, nodes>(u, axis, side);
            auto const lift = dg::nodalLiftFace<Scalar, dimensions, nodes>(face, axis, side);
            auto const modalTrace = dg::modalSynthesis<Scalar, dimensions - 1, nodes>(dg::modalTrace<Scalar, dimensions, nodes>(modal, axis, side));
            auto const modalLift = dg::modalSynthesis<Scalar, dimensions, nodes>(dg::liftFace<Scalar, dimensions, nodes>(modalFace, axis, side));
            long double volumeInner = 0;
            long double faceInner = 0;
            for (size_t node = 0; node < count; ++node) {
                near(lift[node], modalLift[node], tol, "nodal and modal lifts agree");
                volumeInner += u[node] * masses[node] * lift[node];
            }
            for (size_t node = 0; node < faceCount; ++node) {
                near(trace[node], modalTrace[node], tol, "nodal and modal traces agree");
                faceInner += trace[node] * faceMasses[node] * face[node];
            }
            near(volumeInner, faceInner, tol, "nodal face lift weighted adjoint");
        }
    }
}

template <typename Scalar, int dimensions, int nodes, size_t lanes> void checkBatches() {
    dg::NodalBasis<Scalar, nodes, dimensions> basis;
    constexpr auto count = basis.size();
    constexpr auto faceCount = dg::NodalBasis<Scalar, nodes, dimensions - 1>::size();
    auto const tol = tolerance<Scalar>();
    std::array<Scalar, dimensions * lanes> positions{};
    std::array<Scalar, count * lanes> values{}, output{}, basisValues{};
    std::array<Scalar, faceCount * lanes> face{}, trace{};
    basis.template massDiagonal<lanes>(output.data());
    basis.template inverseMassDiagonal<lanes>(basisValues.data());
    auto const masses = basis.massDiagonal();
    for (size_t node = 0; node < count; ++node) {
        for (size_t lane = 0; lane < lanes; ++lane) {
            near(output[node * lanes + lane], masses[node], tol, "batched nodal mass diagonal lane layout");
            near(output[node * lanes + lane] * basisValues[node * lanes + lane], 1, tol, "batched nodal inverse mass diagonal");
        }
    }
    for (size_t lane = 0; lane < lanes; ++lane) {
        for (int axis = 0; axis < dimensions; ++axis) {
            positions[axis * lanes + lane] = Scalar(-0.6L + 0.09L * lane + 0.13L * axis);
        }
        for (size_t node = 0; node < count; ++node) {
            values[node * lanes + lane] = Scalar((int(node % 7) - 3) * (lane + 1.0L) / (node + 2.0L));
        }
        for (size_t node = 0; node < faceCount; ++node) {
            face[node * lanes + lane] = Scalar((node + 1.0L) / (lane + 2.0L));
        }
    }
    auto checkVolume = [&](auto const &single, auto const &batched, size_t lane, char const *message) {
        for (size_t node = 0; node < count; ++node) {
            near(batched[node * lanes + lane], single[node], tol, message);
        }
    };
    basis.template operator()<lanes>(positions.data(), basisValues.data());
    dg::applyNodalMass<Scalar, dimensions, nodes, lanes>(values.data(), output.data());
    for (size_t lane = 0; lane < lanes; ++lane) {
        std::array<Scalar, dimensions> point{};
        std::array<Scalar, count> single{};
        for (int axis = 0; axis < dimensions; ++axis) {
            point[axis] = positions[axis * lanes + lane];
        }
        for (size_t node = 0; node < count; ++node) {
            single[node] = values[node * lanes + lane];
        }
        checkVolume(basis(point), basisValues, lane, "batched nodal basis lane layout");
        checkVolume(dg::applyNodalMass<Scalar, dimensions, nodes>(single), output, lane, "batched nodal mass lane layout");
    }
    dg::applyNodalInverseMass<Scalar, dimensions, nodes, lanes>(output.data(), basisValues.data());
    for (size_t entry = 0; entry < values.size(); ++entry) {
        near(basisValues[entry], values[entry], tol, "batched nodal inverse mass");
    }
    for (int axis = 0; axis < dimensions; ++axis) {
        basis.template gradient<lanes>(axis, positions.data(), basisValues.data());
        dg::nodalDerivative<Scalar, dimensions, nodes, lanes>(values.data(), output.data(), axis);
        std::array<Scalar, count * lanes> weak{};
        dg::nodalWeakDerivative<Scalar, dimensions, nodes, lanes>(values.data(), weak.data(), axis);
        for (size_t lane = 0; lane < lanes; ++lane) {
            std::array<Scalar, dimensions> point{};
            std::array<Scalar, count> single{};
            for (int direction = 0; direction < dimensions; ++direction) {
                point[direction] = positions[direction * lanes + lane];
            }
            for (size_t node = 0; node < count; ++node) {
                single[node] = values[node * lanes + lane];
            }
            checkVolume(basis.gradient(axis, point), basisValues, lane, "batched nodal gradient lane layout");
            checkVolume(dg::nodalDerivative<Scalar, dimensions, nodes>(single, axis), output, lane, "batched nodal derivative lane layout");
            checkVolume(dg::nodalWeakDerivative<Scalar, dimensions, nodes>(single, axis), weak, lane, "batched nodal weak derivative lane layout");
        }
        for (int side : {-1, 1}) {
            dg::nodalTrace<Scalar, dimensions, nodes, lanes>(values.data(), trace.data(), axis, side);
            dg::nodalLiftFace<Scalar, dimensions, nodes, lanes>(face.data(), output.data(), axis, side);
            for (size_t lane = 0; lane < lanes; ++lane) {
                std::array<Scalar, count> single{};
                std::array<Scalar, faceCount> singleFace{};
                for (size_t node = 0; node < count; ++node) {
                    single[node] = values[node * lanes + lane];
                }
                for (size_t node = 0; node < faceCount; ++node) {
                    singleFace[node] = face[node * lanes + lane];
                }
                auto const singleTrace = dg::nodalTrace<Scalar, dimensions, nodes>(single, axis, side);
                for (size_t node = 0; node < faceCount; ++node) {
                    near(trace[node * lanes + lane], singleTrace[node], tol, "batched nodal trace lane layout");
                }
                checkVolume(dg::nodalLiftFace<Scalar, dimensions, nodes>(singleFace, axis, side), output, lane, "batched nodal lift lane layout");
            }
        }
    }
}

void checkErrorsAndEmpty() {
    dg::NodalBasis<double, 3, 2> basis;
    std::array<double, 2> point{};
    std::array<double, 9> volume{};
    std::array<double, 3> face{};
    for (int direction : {-1, 2}) {
        throws<std::out_of_range>([&] { basis.gradient(direction, point); }, "nodal gradient invalid direction");
        throws<std::out_of_range>([&] { dg::nodalDerivative<double, 2, 3>(volume, direction); }, "nodal derivative invalid direction");
        throws<std::out_of_range>([&] { dg::nodalWeakDerivative<double, 2, 3>(volume, direction); }, "nodal weak derivative invalid direction");
        throws<std::out_of_range>([&] { dg::nodalTrace<double, 2, 3>(volume, direction, 1); }, "nodal trace invalid direction");
        throws<std::out_of_range>([&] { dg::nodalLiftFace<double, 2, 3>(face, direction, 1); }, "nodal lift invalid direction");
        throws<std::out_of_range>([&] { basis.gradient<0>(direction, nullptr, nullptr); }, "zero-batch nodal gradient validates direction");
        throws<std::out_of_range>([&] { dg::nodalDerivative<double, 2, 3, 0>(nullptr, nullptr, direction); }, "zero-batch nodal derivative validates direction");
        throws<std::out_of_range>([&] { dg::nodalWeakDerivative<double, 2, 3, 0>(nullptr, nullptr, direction); }, "zero-batch nodal weak derivative validates direction");
        throws<std::out_of_range>([&] { dg::nodalTrace<double, 2, 3, 0>(nullptr, nullptr, direction, 1); }, "zero-batch nodal trace validates direction");
        throws<std::out_of_range>([&] { dg::nodalLiftFace<double, 2, 3, 0>(nullptr, nullptr, direction, 1); }, "zero-batch nodal lift validates direction");
    }
    for (int side : {-2, 0, 2}) {
        throws<std::invalid_argument>([&] { dg::nodalTrace<double, 2, 3>(volume, 0, side); }, "nodal trace invalid side");
        throws<std::invalid_argument>([&] { dg::nodalLiftFace<double, 2, 3>(face, 0, side); }, "nodal lift invalid side");
        throws<std::invalid_argument>([&] { dg::nodalTrace<double, 2, 3, 0>(nullptr, nullptr, 0, side); }, "zero-batch nodal trace validates side");
        throws<std::invalid_argument>([&] { dg::nodalLiftFace<double, 2, 3, 0>(nullptr, nullptr, 0, side); }, "zero-batch nodal lift validates side");
    }
    basis.operator()<0>(nullptr, nullptr);
    basis.gradient<0>(0, nullptr, nullptr);
    basis.massDiagonal<0>(nullptr);
    basis.inverseMassDiagonal<0>(nullptr);
    dg::applyNodalMass<double, 2, 3, 0>(nullptr, nullptr);
    dg::applyNodalInverseMass<double, 2, 3, 0>(nullptr, nullptr);
    dg::nodalDerivative<double, 2, 3, 0>(nullptr, nullptr, 0);
    dg::nodalWeakDerivative<double, 2, 3, 0>(nullptr, nullptr, 0);
    dg::nodalTrace<double, 2, 3, 0>(nullptr, nullptr, 0, 1);
    dg::nodalLiftFace<double, 2, 3, 0>(nullptr, nullptr, 0, -1);
    dg::NodalBasis<double, 3, 0> scalarBasis;
    static_assert(scalarBasis.size() == 1);
    near(scalarBasis(std::array<double, 0>{})[0], 1, 0, "zero-dimensional nodal basis");
    near(scalarBasis.massDiagonal()[0], 1, 0, "zero-dimensional nodal mass");
    near(scalarBasis.inverseMassDiagonal()[0], 1, 0, "zero-dimensional nodal inverse mass");
    throws<std::out_of_range>([&] { scalarBasis.gradient(0, std::array<double, 0>{}); }, "zero-dimensional nodal gradient rejects direction");
    near(dg::applyNodalMass<double, 0, 3>(std::array{7.0})[0], 7, 0, "zero-dimensional mass identity");
    near(dg::applyNodalInverseMass<double, 0, 3>(std::array{7.0})[0], 7, 0, "zero-dimensional inverse mass identity");
    std::array<double, 3> scalarValues{};
    scalarBasis.operator()<3>(nullptr, scalarValues.data());
    for (auto const value : scalarValues) {
        near(value, 1, 0, "zero-dimensional batched nodal basis");
    }
}

template <bool pointer> void checkExpressions() {
    auto const result = dg::derivatives<4>([](auto time) {
        using Value = decltype(time);
        auto const &points = dg::gaussLegendre<double, 3>().points;
        std::array<Value, 3> values{};
        for (size_t node = 0; node < values.size(); ++node) {
            values[node] = (1 + points[node] + points[node] * points[node]) * exp(time);
        }
        std::array<Value, 3> weighted{}, recovered{}, strong{}, weak{}, plus{}, minus{};
        if constexpr (pointer) {
            std::array<Value, 1> plusTrace{}, minusTrace{};
            dg::applyNodalMass<double, 1, 3, 1, Value>(values.data(), weighted.data());
            dg::applyNodalInverseMass<double, 1, 3, 1, Value>(weighted.data(), recovered.data());
            dg::nodalDerivative<double, 1, 3, 1, Value>(recovered.data(), strong.data(), 0);
            dg::nodalWeakDerivative<double, 1, 3, 1, Value>(recovered.data(), weak.data(), 0);
            dg::nodalTrace<double, 1, 3, 1, Value>(recovered.data(), plusTrace.data(), 0, 1);
            dg::nodalTrace<double, 1, 3, 1, Value>(recovered.data(), minusTrace.data(), 0, -1);
            dg::nodalLiftFace<double, 1, 3, 1, Value>(plusTrace.data(), plus.data(), 0, 1);
            dg::nodalLiftFace<double, 1, 3, 1, Value>(minusTrace.data(), minus.data(), 0, -1);
        } else {
            weighted = dg::applyNodalMass<double, 1, 3>(values);
            recovered = dg::applyNodalInverseMass<double, 1, 3>(weighted);
            strong = dg::nodalDerivative<double, 1, 3>(recovered, 0);
            weak = dg::nodalWeakDerivative<double, 1, 3>(recovered, 0);
            plus = dg::nodalLiftFace<double, 1, 3>(dg::nodalTrace<double, 1, 3>(recovered, 0, 1), 0, 1);
            minus = dg::nodalLiftFace<double, 1, 3>(dg::nodalTrace<double, 1, 3>(recovered, 0, -1), 0, -1);
        }
        std::array<Value, 3> twiceDerivative{};
        for (size_t node = 0; node < values.size(); ++node) {
            twiceDerivative[node] = strong[node] + plus[node] - minus[node] - weak[node];
        }
        if constexpr (pointer) {
            std::array<Value, 1> trace{};
            dg::nodalTrace<double, 1, 3, 1, Value>(twiceDerivative.data(), trace.data(), 0, 1);
            return trace[0];
        } else {
            return dg::nodalTrace<double, 1, 3>(twiceDerivative, 0, 1)[0];
        }
    }, 0.4);
    for (auto const derivative : result) {
        near(derivative, 6 * std::exp(0.4), 2e-11L, "nodal operators preserve recorded time derivatives");
    }
}

template <typename Scalar, int nodes> void checkHighOrder() {
    dg::NodalBasis<Scalar, nodes, 1> basis;
    auto const &points = dg::gaussLegendre<Scalar, nodes>().points;
    long double const epsilon = std::numeric_limits<Scalar>::epsilon();
    long double const valueTolerance = 16 * nodes * epsilon;
    long double const derivativeTolerance = 16 * nodes * nodes * epsilon;
    std::array<Scalar, nodes> constant{};
    constant.fill(Scalar(1));
    auto const constantDerivative = dg::nodalDerivative<Scalar, 1, nodes>(constant, 0);
    auto const linearDerivative = dg::nodalDerivative<Scalar, 1, nodes>(points, 0);
    for (size_t node = 0; node < points.size(); ++node) {
        near(constantDerivative[node], 0, derivativeTolerance, "high-order derivative of constant");
        near(linearDerivative[node], 1, derivativeTolerance, "high-order derivative of linear polynomial");
    }
    std::array<Scalar, 8> const samples{Scalar(-1), Scalar(-0.27), Scalar(0), Scalar(0.39), Scalar(1), points[0], points[nodes / 2], points[nodes - 1]};
    for (auto const x : samples) {
        auto const values = basis(std::array{x});
        auto const gradient = basis.gradient(0, std::array{x});
        long double partition = 0;
        long double linear = 0;
        long double constantGradient = 0;
        long double linearGradient = 0;
        for (size_t node = 0; node < points.size(); ++node) {
            partition += values[node];
            linear += points[node] * values[node];
            constantGradient += gradient[node];
            linearGradient += points[node] * gradient[node];
        }
        near(partition, 1, valueTolerance, "high-order nodal partition of unity");
        near(linear, x, valueTolerance, "high-order nodal linear interpolation");
        near(constantGradient, 0, derivativeTolerance, "high-order nodal gradient sums to zero");
        near(linearGradient, 1, derivativeTolerance, "high-order nodal linear gradient");
    }
}

template <typename Scalar, int dimensions, int nodes> void checkSpace() {
    checkPolynomials<Scalar, dimensions, nodes>();
    checkAdjointsAndModalAgreement<Scalar, dimensions, nodes>();
}

template <typename Scalar> void checkDimensions() {
    checkSpace<Scalar, 1, 1>();
    checkSpace<Scalar, 2, 1>();
    checkSpace<Scalar, 3, 1>();
    checkSpace<Scalar, 1, 2>();
    checkSpace<Scalar, 2, 2>();
    checkSpace<Scalar, 3, 2>();
    checkSpace<Scalar, 1, 4>();
    checkSpace<Scalar, 2, 4>();
    checkSpace<Scalar, 3, 4>();
    checkSpace<Scalar, 1, 7>();
    checkBatches<Scalar, 1, 1, 3>();
    checkBatches<Scalar, 1, 4, 3>();
    checkBatches<Scalar, 2, 4, 3>();
    checkBatches<Scalar, 3, 4, 3>();
    checkHighOrder<Scalar, 16>();
    checkHighOrder<Scalar, 32>();
}
} // namespace

int main() {
    try {
        checkDimensions<double>();
        checkDimensions<float>();
        checkErrorsAndEmpty();
        checkExpressions<false>();
        checkExpressions<true>();
        std::cout << "Nodal DG checks passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
