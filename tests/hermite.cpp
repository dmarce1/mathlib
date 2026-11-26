#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mathlib/hermite.hpp>

#include "test_support.hpp"

namespace {

constexpr size_t integerPower(size_t base, int exponent) {
    size_t result = 1;
    for (int i = 0; i < exponent; ++i) {
        result *= base;
    }
    return result;
}

long double polynomialCoefficient(size_t index) {
    int const magnitude = int((index * 7 + 3) % 11) + 1;
    return (index % 3 == 0 ? -magnitude : magnitude) / 128.0L;
}

template <int Dimensions, int Degree, class Value>
Value polynomial(std::array<Value, Dimensions> const& point, std::array<size_t, Dimensions> const& alpha = {}) {
    Value result(0);
    for (size_t flat = 0; flat < integerPower(Degree + 1, Dimensions); ++flat) {
        Value term(typename Value::ValueType(polynomialCoefficient(flat)));
        size_t remaining = flat;
        for (int axis = 0; axis < Dimensions; ++axis) {
            size_t const exponent = remaining % (Degree + 1);
            remaining /= Degree + 1;
            if (alpha[axis] > exponent) {
                term = Value(0);
                break;
            }
            for (size_t power = 0; power < alpha[axis]; ++power) {
                term *= typename Value::ValueType(exponent - power);
            }
            for (size_t power = alpha[axis]; power < exponent; ++power) {
                term *= point[axis];
            }
        }
        result += term;
    }
    return result;
}

template <int Dimensions, int Degree, class Real>
long double derivative(std::array<Real, Dimensions> const& point,
    std::array<size_t, Dimensions> const& alpha) {
    long double result = 0;
    for (size_t flat = 0; flat < integerPower(Degree + 1, Dimensions); ++flat) {
        long double term = polynomialCoefficient(flat);
        size_t remaining = flat;
        for (int axis = 0; axis < Dimensions; ++axis) {
            size_t const exponent = remaining % (Degree + 1);
            remaining /= Degree + 1;
            if (alpha[axis] > exponent) {
                term = 0;
                break;
            }
            for (size_t power = 0; power < alpha[axis]; ++power) {
                term *= exponent - power;
            }
            for (size_t power = alpha[axis]; power < exponent; ++power) {
                term *= static_cast<long double>(point[axis]);
            }
        }
        result += term;
    }
    return result;
}

template <class Table>
typename Table::Axes nonuniformAxes() {
    typename Table::Axes axes;
    axes[0] = {-1.0, 0.25, 2.0};
    if constexpr (std::tuple_size_v<typename Table::Axes> > 1) {
        axes[1] = {-0.75, 0.125, 0.875, 2.125};
    }
    if constexpr (std::tuple_size_v<typename Table::Axes> > 2) {
        axes[2] = {-0.5, 0.5, 2.25};
    }
    return axes;
}

template <class Table>
typename Table::Shape shapeOf(typename Table::Axes const& axes) {
    typename Table::Shape shape{};
    for (size_t axis = 0; axis < axes.size(); ++axis) {
        shape[axis] = axes[axis].size();
    }
    return shape;
}

template <class Table>
typename Table::Shape indexOf(size_t flat, typename Table::Shape const& shape) {
    typename Table::Shape index{};
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        index[axis] = flat % shape[axis];
        flat /= shape[axis];
    }
    return index;
}

template <class Table>
typename Table::Point pointAt(typename Table::Axes const& axes, typename Table::Shape const& index) {
    typename Table::Point point{};
    for (size_t axis = 0; axis < axes.size(); ++axis) {
        point[axis] = axes[axis][index[axis]];
    }
    return point;
}

template <int Dimensions, int Order, class Real>
auto polynomialNode(std::array<Real, Dimensions> const& point) {
    using Table = mathlib::HermiteInterpolator<Real, Dimensions, Order>;
    typename Table::Node node;
    for (int flat = 0; flat < Table::Node::size(); ++flat) {
        auto const index = Table::Node::multiIndex(flat);
        typename Table::Derivative alpha{};
        for (int axis = 0; axis < Dimensions; ++axis) {
            alpha[axis] = size_t(index[axis]);
        }
        node[flat] = Real(derivative<Dimensions, 2 * Order + 1>(point, alpha));
    }
    return node;
}

template <int Dimensions, int Order>
void polynomialTests() {
    using Table = mathlib::HermiteInterpolator<double, Dimensions, Order>;
    using Node = typename Table::Node;
    constexpr int degree = 2 * Order + 1;
    static_assert(std::is_same_v<Node, mathlib::AutoExpand<double, Dimensions, Order,
        mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>>);
    static_assert(integerPower(2, Dimensions) * size_t(Node::size()) == integerPower(degree + 1, Dimensions));
    auto const axes = nonuniformAxes<Table>();
    auto const shape = shapeOf<Table>(axes);
    size_t size = 1;
    for (size_t count : shape) {
        size *= count;
    }
    std::vector<Node> data;
    for (size_t flat = 0; flat < size; ++flat) {
        data.push_back(polynomialNode<Dimensions, Order>(pointAt<Table>(axes, indexOf<Table>(flat, shape))));
    }
    Table const table(axes, data);
    test::check(table.shape() == shape && table.size() == size && table.axes() == axes,
        "Hermite grid shape, total size and axes are preserved");
    for (size_t flat = 0; flat < size; ++flat) {
        auto const index = indexOf<Table>(flat, shape);
        auto const point = pointAt<Table>(axes, index);
        test::check(table.contains(point), "Hermite grid nodes belong to the closed domain");
        for (int coefficient = 0; coefficient < Node::size(); ++coefficient) {
            auto const alpha = Node::multiIndex(coefficient);
            typename Table::Derivative query{};
            for (int axis = 0; axis < Dimensions; ++axis) {
                query[axis] = size_t(alpha[axis]);
            }
            test::check(table.node(index)[coefficient] == data[flat][coefficient],
                "Hermite samples are stored with axis zero varying fastest");
            test::near(table(point, query), data[flat][coefficient], 4e-12,
                "every supplied physical derivative is interpolated at every node");
        }
    }
    typename Table::Shape cells{};
    size_t cellCount = 1;
    for (int axis = 0; axis < Dimensions; ++axis) {
        cells[axis] = shape[axis] - 1;
        cellCount *= cells[axis];
    }
    long double maximumScaledError = 0;
    double const tolerance = Order == 1 ? 2e-12 : 2e-11;
    for (size_t cell = 0; cell < cellCount; ++cell) {
        auto const index = indexOf<Table>(cell, cells);
        typename Table::Point point{};
        for (int axis = 0; axis < Dimensions; ++axis) {
            point[axis] = (5 * axes[axis][index[axis]] + 3 * axes[axis][index[axis] + 1]) / 8;
        }
        for (size_t flat = 0; flat < integerPower(degree + 1, Dimensions); ++flat) {
            typename Table::Derivative query{};
            size_t remaining = flat;
            for (int axis = 0; axis < Dimensions; ++axis) {
                query[axis] = remaining % (degree + 1);
                remaining /= degree + 1;
            }
            long double const expected = derivative<Dimensions, degree>(point, query);
            long double const actual = table(point, query);
            maximumScaledError = std::max(maximumScaledError, std::abs(actual - expected) / std::max(1.0L, std::abs(expected)));
            test::near(actual, expected, tolerance, "tensor Hermite polynomial and mixed-derivative reproduction");
        }
        typename Table::Derivative beyond{};
        beyond[Dimensions - 1] = degree + 1;
        test::check(table(point, beyond) == 0, "derivatives above the cell polynomial degree are zero");
        beyond[Dimensions - 1] = std::numeric_limits<size_t>::max();
        test::check(table(point, beyond) == 0, "large derivative orders return zero without index overflow");
    }
    std::cout << Dimensions << "D order" << Order << ": maximum scaled polynomial derivative error="
              << maximumScaledError << '\n';
}

template <int Dimensions, int Order>
void isolatedMixedDofTests() {
    using Table = mathlib::HermiteInterpolator<double, Dimensions, Order>;
    using Node = typename Table::Node;
    typename Table::Axes axes;
    typename Table::Point point{};
    typename Table::Node::MultiIndex mixed{Order};
    double expected = 1;
    for (int axis = 0; axis < Dimensions; ++axis) {
        double const lower = axis - 1.5;
        double const width = axis + 2.0;
        double const t = 0.2 + 0.1 * axis;
        axes[axis] = {lower, lower + width};
        point[axis] = lower + width * t;
        expected *= Order == 1 ? width * t * (1 - t) * (1 - t) :
            0.5 * width * width * t * t * (1 - t) * (1 - t) * (1 - t);
    }
    std::vector<Node> data(integerPower(2, Dimensions));
    data[0].setDerivative(mixed, 1.0);
    Table const table(axes, data);
    test::near(table(point), expected, 4e-14, "isolated highest mixed partial contributes the correct tensor basis function");
    auto const shape = shapeOf<Table>(axes);
    for (size_t flat = 0; flat < data.size(); ++flat) {
        auto const corner = pointAt<Table>(axes, indexOf<Table>(flat, shape));
        for (int coefficient = 0; coefficient < Node::size(); ++coefficient) {
            auto const alpha = Node::multiIndex(coefficient);
            typename Table::Derivative query{};
            for (int axis = 0; axis < Dimensions; ++axis) {
                query[axis] = size_t(alpha[axis]);
            }
            test::near(table(corner, query), data[flat][coefficient], 1e-13,
                "mixed-partial cardinal basis isolates exactly one corner degree of freedom");
        }
    }
}

template <int Order>
void continuityTests() {
    using Table = mathlib::HermiteInterpolator<double, 2, Order>;
    auto const axes = nonuniformAxes<Table>();
    auto const shape = shapeOf<Table>(axes);
    std::vector<typename Table::Node> data(shape[0] * shape[1]);
    for (size_t node = 0; node < data.size(); ++node) {
        for (int coefficient = 0; coefficient < Table::Node::size(); ++coefficient) {
            data[node][coefficient] = (double((node * 13 + size_t(coefficient) * 7) % 23) - 11) / 8;
        }
    }
    Table const table(axes, data);
    for (size_t normal = 0; normal < 2; ++normal) {
        typename Table::Point face{0.6, 0.4};
        face[normal] = axes[normal][1];
        auto left = face;
        auto right = face;
        left[normal] = std::nextafter(face[normal], -std::numeric_limits<double>::infinity());
        right[normal] = std::nextafter(face[normal], std::numeric_limits<double>::infinity());
        for (size_t dn = 0; dn <= Order; ++dn) {
            for (size_t dt = 0; dt <= 2 * Order + 1; ++dt) {
                typename Table::Derivative query{};
                query[normal] = dn;
                query[1 - normal] = dt;
                test::near(table(left, query), table(right, query), 4e-11,
                    "arbitrary shared nodal data give matching physical derivatives across cell faces");
                test::near(table(face, query), table(right, query), 4e-11,
                    "an exact internal face evaluates the common derivative trace");
            }
        }
    }
}

template <int Dimensions, int Order>
void automaticSamplingTests() {
    using Table = mathlib::HermiteInterpolator<double, Dimensions, Order>;
    using Node = typename Table::Node;
    auto const axes = nonuniformAxes<Table>();
    auto const table = Table::fromFunction(axes, [](std::array<Node, Dimensions> const& point) {
        return polynomial<Dimensions, 2 * Order + 1>(point);
    });
    auto const shape = shapeOf<Table>(axes);
    for (size_t flat = 0; flat < table.size(); ++flat) {
        auto const index = indexOf<Table>(flat, shape);
        auto const expected = polynomialNode<Dimensions, Order>(pointAt<Table>(axes, index));
        for (int coefficient = 0; coefficient < Node::size(); ++coefficient) {
            test::near(table.node(index)[coefficient], expected[coefficient], 4e-13,
                "fromFunction seeds physical axes and captures all required mixed derivatives");
        }
    }
    Table const sampled(axes, [](typename Table::Point const& point) {
        return polynomialNode<Dimensions, Order>(point);
    });
    typename Table::Point point{};
    typename Table::Derivative mixed{};
    for (int axis = 0; axis < Dimensions; ++axis) {
        point[axis] = (axes[axis][0] + axes[axis][1]) / 2;
        mixed[axis] = Order;
    }
    long double const expected = derivative<Dimensions, 2 * Order + 1>(point, mixed);
    test::near(table(point, mixed), expected, 2e-10, "automatically sampled Hermite interpolant reproduces mixed derivatives");
    test::near(sampled(point, mixed), expected, 2e-10, "explicit Node sampler agrees with automatic differentiation");
}

void constructorAndDomainTests() {
    using Table = mathlib::HermiteInterpolator<double>;
    using Node = Table::Node;
    auto const sample = [](double x) {
        Node result(2 + 3 * x - x * x + 2 * x * x * x);
        result.gradient[0] = 3 - 2 * x + 6 * x * x;
        return result;
    };
    auto const formula = [](Node const& x) { return 2 + 3 * x - x * x + 2 * x * x * x; };
    std::vector<double> const axis{-2, -0.5, 0.75, 3};
    std::vector<Node> data;
    for (double x : axis) {
        data.push_back(sample(x));
    }
    Table const explicitData(axis, data);
    Table const sampled(axis, sample);
    Table const uniform(sample, -2.0, 3.0, 7);
    auto const automatic = Table::fromFunction(axis, formula);
    auto const automaticUniform = Table::fromFunction(formula, -2.0, 3.0, 7);
    for (double x : {-2.0, -1.9, 0.1, 2.8, 3.0}) {
        for (Table const* table : {&explicitData, &sampled, &uniform, &automatic, &automaticUniform}) {
            test::check(table->contains(x), "one-dimensional Hermite domain includes both endpoints");
            test::near((*table)(x), sample(x).value, 2e-13, "one-dimensional constructors reproduce a cubic");
            test::near((*table)(x, 1), sample(x).gradient[0], 2e-12, "one-dimensional physical derivative scaling");
            test::near((*table)(x, 3), 12.0, 2e-11, "one-dimensional highest polynomial derivative");
        }
    }
    test::check(uniform.axes()[0].front() == -2 && uniform.axes()[0].back() == 3,
        "uniform sampling retains exact domain endpoints");
    for (double x : {std::nextafter(-2.0, -3.0), std::nextafter(3.0, 4.0),
             std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        test::check(!sampled.contains(x), "contains rejects nonfinite and out-of-domain coordinates");
        test::throws<std::out_of_range>([&] { (void)sampled(x); }, "invalid Hermite query rejected");
    }
    for (auto const& badAxis : std::vector<std::vector<double>>{{}, {0}, {0, 0}, {1, 0},
             {0, std::numeric_limits<double>::infinity()}, {0, std::numeric_limits<double>::quiet_NaN()}}) {
        test::throws<std::invalid_argument>([&] { Table invalid(badAxis, sample); }, "invalid Hermite axis rejected");
    }
    test::throws<std::invalid_argument>([&] { Table invalid(axis, std::vector<Node>(3)); }, "sample count mismatch rejected");
    data[1].gradient[0] = std::numeric_limits<double>::quiet_NaN();
    test::throws<std::domain_error>([&] { Table invalid(axis, data); }, "nonfinite derivative data rejected");
    test::throws<std::invalid_argument>([&] { Table invalid(sample, 0.0, 1.0, 1); }, "uniform grid needs two nodes");
    test::throws<std::invalid_argument>([&] { Table invalid(sample, 1.0, 1.0, 3); }, "zero-width uniform domain rejected");
    test::throws<std::invalid_argument>([&] { Table invalid(sample, 2.0, 1.0, 3); }, "reversed uniform domain rejected");
    test::throws<std::out_of_range>([&] { (void)sampled.node(Table::Shape{sampled.size()}); }, "invalid Hermite node index rejected");
    std::ostringstream stream;
    stream << automatic;
    test::check(stream.str().find("HermiteInterpolator") != std::string::npos &&
        stream.str().find("AutoExpand") != std::string::npos, "Hermite stream displays the table and derivative-bearing nodes");
}

void linearAndUniformTensorTests() {
    using Linear = mathlib::HermiteInterpolator<double, 1, 0>;
    Linear const linear(std::vector<double>{-2, 0.25, 3}, [](double x) { return Linear::Node(1 + 2 * x); });
    for (double x : {-2.0, -1.0, 0.25, 1.4, 3.0}) {
        test::near(linear(x), 1 + 2 * x, 2e-15, "order zero is piecewise linear interpolation");
        test::near(linear(x, 1), 2, 2e-15, "order zero retains the linear slope");
        test::check(linear(x, 2) == 0, "order zero has no second derivative");
    }
    using Table = mathlib::HermiteInterpolator<float, 2, 1>;
    auto const sampler = [](Table::Point const& point) {
        Table::Node node(3 + 2 * point[0] - point[1] + point[0] * point[1]);
        node.gradient[0] = 2 + point[1];
        node.gradient[1] = -1 + point[0];
        node.setDerivative({1, 1}, 1);
        return node;
    };
    Table const table(sampler, Table::Point{-1, 2}, Table::Point{2, 5}, Table::Shape{4, 3});
    test::check(table.shape() == Table::Shape{4, 3} && table.size() == 12, "multidimensional uniform constructor shape");
    Table::Point const point{0.3f, 4.1f};
    test::near(table(point), sampler(point).value, 3e-6f, "float tensor interpolation reproduces a bilinear function");
    test::near(table(point, {1, 1}), 1, 3e-6f, "float tensor interpolation preserves its mixed derivative");
    using Constant = mathlib::HermiteInterpolator<double, 3, 2>;
    auto const constant = Constant::fromFunction(nonuniformAxes<Constant>(), [](std::array<Constant::Node, 3> const&) {
        return Constant::Node(7);
    });
    test::near(constant({0.1, 0.2, 0.3}), 7, 2e-13, "constant functions are reproduced in three dimensions");
    test::near(constant({0.1, 0.2, 0.3}, {1, 2, 1}), 0, 2e-12, "constant mixed derivatives vanish");
}

void nodeConversionTests() {
    using Table = mathlib::HermiteInterpolator<double, 2, 2>;
    using Source = mathlib::AutoExpand<double, 2, 4, mathlib::AutoExpandDegree::Total,
        mathlib::AutoExpandStorage::Taylor>;
    auto const axes = nonuniformAxes<Table>();
    Table const expanded(axes, [](Table::Point const& point) {
        return polynomial<2, 5>(std::array<Source, 2>{Source::variable(point[0], 0), Source::variable(point[1], 1)});
    });
    Table const raw(axes, [](Table::Point const& point) {
        std::array<double, Table::Node::size()> data{};
        for (size_t flat = 0; flat < data.size(); ++flat) {
            data[flat] = double(derivative<2, 5>(point, Table::Derivative{flat % 3, flat / 3}));
        }
        return data;
    });
    auto const shape = shapeOf<Table>(axes);
    for (size_t flat = 0; flat < expanded.size(); ++flat) {
        auto const index = indexOf<Table>(flat, shape);
        auto const expected = polynomialNode<2, 2>(pointAt<Table>(axes, index));
        for (int coefficient = 0; coefficient < Table::Node::size(); ++coefficient) {
            test::near(expanded.node(index)[coefficient], expected[coefficient], 4e-13,
                "sufficient total-degree Taylor input converts to physical tensor derivatives");
            test::near(raw.node(index)[coefficient], expected[coefficient], 4e-13,
                "raw derivative arrays use axis zero fastest without factorial normalization");
        }
    }
    Table::Point const point{0.4, 0.6};
    test::near(expanded(point, {2, 2}), raw(point, {2, 2}), 2e-11,
        "equivalent input coefficient layouts produce the same Hermite interpolant");
}

template <mathlib::AutoExpandDegree Degree, mathlib::AutoExpandStorage Storage>
void expansionQueryTests() {
    using Table = mathlib::HermiteInterpolator<double, 2, 2>;
    using Query = mathlib::AutoExpand<double, 3, Degree == mathlib::AutoExpandDegree::Total ? 3 : 2, Degree, Storage>;
    Table const table(nonuniformAxes<Table>(), [](Table::Point const& point) { return polynomialNode<2, 2>(point); });
    auto const u = Query::variable(0.25, 0);
    auto const v = Query::variable(0.4, 1);
    auto const w = Query::variable(0, 2);
    std::array<Query, 2> const point{u + v * w, v + u * u};
    auto const result = table(point);
    auto const differentiated = table(point, Table::Derivative{1, 2});
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(result)>, Query>);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(differentiated)>, Query>);
    auto const expected = polynomial<2, 5>(point);
    auto const expectedDerivative = polynomial<2, 5>(point, {1, 2});
    auto const zero = table(point, Table::Derivative{0, 6});
    for (int coefficient = 0; coefficient < Query::size(); ++coefficient) {
        test::near(result[coefficient], expected[coefficient], 2e-10,
            "AutoExpand coordinate composition preserves independent variables and coefficient policy");
        test::near(differentiated[coefficient], expectedDerivative[coefficient], 2e-9,
            "AutoExpand query differentiates a requested physical partial through the coordinate map");
        test::check(zero[coefficient] == 0, "an over-degree physical derivative is an identically zero expansion");
    }
    auto invalid = point;
    invalid[1].value = 100;
    test::throws<std::out_of_range>([&] { (void)table(invalid); },
        "AutoExpand queries use their values to enforce the physical domain");
    invalid = point;
    invalid[0][Query::size() - 1] = std::numeric_limits<double>::quiet_NaN();
    test::throws<std::out_of_range>([&] { (void)table(invalid); },
        "nonfinite higher AutoExpand query coefficients are rejected");
}

void oneDimensionalExpansionQueryTest() {
    using Table = mathlib::HermiteInterpolator<double, 1, 1>;
    auto const table = Table::fromFunction([](Table::Node const& x) { return 2 + 3 * x - x * x + 2 * x * x * x; },
        -1.0, 2.0, 5);
    using Query = mathlib::AutoExpand<double, 2, 3, mathlib::AutoExpandDegree::Tensor,
        mathlib::AutoExpandStorage::Taylor>;
    auto const u = Query::variable(0.3, 0);
    auto const v = Query::variable(0.2, 1);
    auto const x = u + u * v;
    auto const actual = table(x);
    auto const actualDerivative = table(x, 1);
    auto const expected = 2 + 3 * x - x * x + 2 * x * x * x;
    auto const expectedDerivative = 3 - 2 * x + 6 * x * x;
    for (int coefficient = 0; coefficient < Query::size(); ++coefficient) {
        test::near(actual[coefficient], expected[coefficient], 2e-12,
            "one-dimensional scalar AutoExpand query preserves higher mixed orders");
        test::near(actualDerivative[coefficient], expectedDerivative[coefficient], 2e-12,
            "one-dimensional scalar AutoExpand derivative query applies the chain rule");
    }
}

double smallResidualDerivative(double x, int order) {
    if (order == 1) {
        return 1 - 6 * x + 6 * x * x;
    }
    if (order == 2) {
        return -6 + 12 * x;
    }
    return order == 3 ? 12 : 0;
}

template <mathlib::AutoExpandDegree Degree, mathlib::AutoExpandStorage Storage>
void dynamicRangeExpansionTests() {
    using Cubic = mathlib::HermiteInterpolator<double, 1, 1>;
    using Quintic = mathlib::HermiteInterpolator<double, 1, 2>;
    using Query = mathlib::AutoExpand<double, 2, Degree == mathlib::AutoExpandDegree::Total ? 4 : 2, Degree, Storage>;
    double constexpr epsilon = 1e-40;
    Cubic const cubic(std::vector<double>{0, 1}, [](double) {
        Cubic::Node node(1);
        node.gradient[0] = epsilon;
        return node;
    });
    Quintic const quintic(std::vector<double>{0, 1}, [](double x) {
        Quintic::Node node(x);
        node.gradient[0] = 1;
        node.setDerivative(Quintic::Node::MultiIndex(2), epsilon);
        return node;
    });
    for (double t : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        auto const x = Query::variable(t, 0) + Query::variable(0, 1);
        auto const cubicValue = cubic(x);
        auto const cubicFirst = cubic(x, 1);
        auto const quinticValue = quintic(x);
        auto const quinticSecond = quintic(x, 2);
        for (int coefficient = 1; coefficient < Query::size(); ++coefficient) {
            auto const alpha = Query::multiIndex(coefficient);
            int const order = alpha[0] + alpha[1];
            test::near(cubicValue.derivative(alpha) / epsilon, smallResidualDerivative(t, order), 3e-12,
                "AutoExpand retains tiny cubic derivatives beside a unit constant value");
            test::near(cubicFirst.derivative(alpha) / epsilon, smallResidualDerivative(t, order + 1), 3e-12,
                "derivative queries retain all mixed derivatives of a tiny cubic slope");
            if (order >= 2) {
                test::near(quinticValue.derivative(alpha) / epsilon, smallResidualDerivative(t, order - 1), 3e-12,
                    "AutoExpand retains tiny quintic curvature beside a unit affine baseline");
            }
            test::near(quinticSecond.derivative(alpha) / epsilon, smallResidualDerivative(t, order + 1), 3e-12,
                "curvature queries retain mixed derivatives without cancellation against the affine baseline");
        }
    }
    for (bool reversed : {false, true}) {
        std::vector<Cubic::Node> endpoints(2, Cubic::Node(1));
        endpoints[0].gradient[0] = reversed ? epsilon : 1e100;
        endpoints[1].gradient[0] = reversed ? 1e100 : epsilon;
        Cubic const disparate(std::vector<double>{0, 1}, endpoints);
        for (size_t endpoint = 0; endpoint < 2; ++endpoint) {
            double const expected = endpoints[endpoint].gradient[0];
            auto const query = Query::variable(double(endpoint), 0);
            auto const value = disparate(query);
            test::near(disparate(double(endpoint), 1) / expected, 1, 2e-13,
                "scalar endpoint derivative survives a much larger slope at the opposite endpoint");
            test::near(value.derivative(typename Query::MultiIndex(1, 0)) / expected, 1, 3e-12,
                "AutoExpand endpoint derivative survives slopes spanning one hundred forty orders of magnitude");
        }
    }
}

void dynamicRangeTests() {
    using Cubic = mathlib::HermiteInterpolator<double, 1, 1>;
    using Quintic = mathlib::HermiteInterpolator<double, 1, 2>;
    double constexpr epsilon = 1e-40;
    Cubic const cubic(std::vector<double>{0, 1}, [](double) {
        Cubic::Node node(1);
        node.gradient[0] = epsilon;
        return node;
    });
    Quintic const quintic(std::vector<double>{0, 1}, [](double x) {
        Quintic::Node node(x);
        node.gradient[0] = 1;
        node.setDerivative(Quintic::Node::MultiIndex(2), epsilon);
        return node;
    });
    for (double t : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        test::near(cubic(t), 1, 1e-15, "cubic residual below value precision preserves its constant baseline");
        test::near(quintic(t), t, 1e-15, "quintic residual below value precision preserves its affine baseline");
        for (int order = 1; order <= 3; ++order) {
            test::near(cubic(t, size_t(order)) / epsilon, smallResidualDerivative(t, order), 2e-13,
                "tiny physical cubic slopes survive separately from endpoint values");
            test::near(quintic(t, size_t(order + 1)) / epsilon, smallResidualDerivative(t, order), 2e-13,
                "tiny physical quintic curvatures survive separately from endpoint values and slopes");
        }
    }
    dynamicRangeExpansionTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
    dynamicRangeExpansionTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
    dynamicRangeExpansionTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
    dynamicRangeExpansionTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
}

void moveSafetyTests() {
    using Table = mathlib::HermiteInterpolator<double>;
    auto formula = [](Table::Node const& x) { return 2 + x * x; };
    auto source = Table::fromFunction(formula, 0.0, 2.0, 3);
    Table moved(std::move(source));
    test::near(moved(0.75), 2.5625, 1e-14, "move construction preserves the Hermite interpolant");
    test::check(!source.contains(0.75), "moved-from Hermite table contains no coordinates");
    test::throws<std::out_of_range>([&] { (void)source(0.75); }, "moved-from Hermite query fails safely");
    test::throws<std::out_of_range>([&] { (void)source.node({0}); }, "moved-from Hermite node access fails safely");
    auto target = Table::fromFunction(formula, -2.0, -1.0, 2);
    target = std::move(moved);
    test::near(target(1.25), 3.5625, 1e-14, "move assignment preserves the Hermite interpolant");
    test::check(!moved.contains(1.25), "move-assigned source contains no coordinates");
    test::throws<std::out_of_range>([&] { (void)moved(1.25); }, "move-assigned source query fails safely");
    test::throws<std::out_of_range>([&] { (void)moved.node({0}); }, "move-assigned source node access fails safely");
    std::ostringstream stream;
    stream << source << moved << target;
    test::check(stream.str().find("HermiteInterpolator") != std::string::npos,
        "moved-from Hermite tables remain printable");
}

} // namespace

int main() {
    try {
        polynomialTests<1, 1>();
        polynomialTests<1, 2>();
        polynomialTests<2, 1>();
        polynomialTests<2, 2>();
        polynomialTests<3, 1>();
        polynomialTests<3, 2>();
        isolatedMixedDofTests<2, 1>();
        isolatedMixedDofTests<2, 2>();
        isolatedMixedDofTests<3, 2>();
        continuityTests<1>();
        continuityTests<2>();
        automaticSamplingTests<2, 1>();
        automaticSamplingTests<2, 2>();
        automaticSamplingTests<3, 2>();
        constructorAndDomainTests();
        linearAndUniformTensorTests();
        nodeConversionTests();
        expansionQueryTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
        expansionQueryTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
        expansionQueryTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
        expansionQueryTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
        oneDimensionalExpansionQueryTest();
        dynamicRangeTests();
        moveSafetyTests();
        std::cout << "Hermite checks passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << "Hermite validation failed: " << error.what() << '\n';
        return 1;
    }
}
