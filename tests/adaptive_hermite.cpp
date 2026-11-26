#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mathlib/adaptive_hermite.hpp>

#include "test_support.hpp"

namespace {

using Table = mathlib::AdaptiveHermiteTable<double>;
using Point = Table::Point;
using Node = Table::Node;
using Derivative = Table::Derivative;

Node polynomial(Point const &point) {
    Node const x = Node::variable(point[0], 0);
    Node const y = Node::variable(point[1], 1);
    Node a(1);
    Node b(1);
    Node xPower(1);
    Node yPower(1);
    for (int i = 1; i <= 7; ++i) {
        xPower *= x;
        yPower *= y;
        a += xPower * (1.0 / (i + 1));
        b += yPower * ((i % 2 == 0 ? 1.0 : -1.0) / (i + 2));
    }
    return a * b + x * x * y * y * y;
}

void polynomialTests() {
    static_assert(Table::kDerivativeOrder == 3 && Table::kDegree == 7);
    Point const lower{0.25, -0.75};
    Point const upper{1.25, 0.5};
    size_t samples = 0;
    Table const table(lower, upper, [&](Point const &point) {
        ++samples;
        return polynomial(point);
    }, [](Point const &, Table::Cell const &) { return 0.0; }, {0, 1});
    test::check(samples == 4 && table.leafCount() == 1 && table.maxDepth() == 0,
        "an accepted root uses exactly four corner jets and one septic cell");
    test::check(table.treeNodeCount() == 1 && table.pointCount() == 4,
        "an unrefined table reports one tree node and four shared corner points");
    test::check(table.lower() == lower && table.upper() == upper,
        "adaptive table preserves the original physical coordinate bounds");
    for (double y : {0.0, 0.13, 0.5, 0.87, 1.0}) {
        for (double x : {0.0, 0.19, 0.5, 0.79, 1.0}) {
            Point const point{std::lerp(lower[0], upper[0], x), std::lerp(lower[1], upper[1], y)};
            Node const expected = polynomial(point);
            for (int i = 0; i < Node::size(); ++i) {
                auto const alpha = Node::multiIndex(i);
                test::near(table(point, {size_t(alpha[0]), size_t(alpha[1])}), expected[i], 4e-11,
                    "septic interpolation reproduces a full tensor degree-seven polynomial and its derivatives");
            }
            test::check(table.contains(point), "the adaptive domain includes both outer boundaries");
            test::near(table.leaf(point)(point), table(point), 0.0,
                "point lookup selects the same polynomial as direct table evaluation");
        }
    }
    test::check(table.maximumEstimatedError() == 0.0,
        "an accepted zero-error table reports its estimated error");
}

void splitDirectionTests() {
    Point const lower{-2, 10};
    Point const upper{6, 14};
    std::array<Point, 4> expectedProbes{Point{2, 10}, Point{2, 14}, Point{-2, 12}, Point{6, 12}};
    std::sort(expectedProbes.begin(), expectedProbes.end());
    for (size_t splitAxis = 0; splitAxis < 2; ++splitAxis) {
        size_t samples = 0;
        std::vector<Point> rootProbes;
        // A horizontal worst edge must halve x, while a vertical worst edge
        // must halve y: the dividing line is perpendicular to that edge.
        Point const worstEdge = splitAxis == 0 ? Point{2, 10} : Point{-2, 12};
        Table const table(lower, upper, [&](Point const &) {
            ++samples;
            return Node(2.0);
        }, [&](Point const &point, Table::Cell const &cell) {
            if (cell.depth == 0) {
                rootProbes.push_back(point);
                return point == worstEdge ? 2.0 : 0.5;
            }
            return 1.0;
        }, {1, 2});
        std::sort(rootProbes.begin(), rootProbes.end());
        test::check(rootProbes.size() == expectedProbes.size() &&
            std::equal(rootProbes.begin(), rootProbes.end(), expectedProbes.begin()),
            "the refinement estimator probes exactly the four edge midpoints");
        test::check(table.leafCount() == 2 && table.maxDepth() == 1 && samples == 6,
            "one binary split creates two cells and samples only two new shared corners");
        test::check(table.treeNodeCount() == 3 && table.pointCount() == 6,
            "the first binary split reports its parent, two children and six unique corners");
        for (auto const &cell : table.leaves()) {
            for (size_t axis = 0; axis < 2; ++axis) {
                double const expectedWidth = (upper[axis] - lower[axis]) * (axis == splitAxis ? 0.5 : 1.0);
                test::near(cell.upper[axis] - cell.lower[axis], expectedWidth, 0.0,
                    "a binary split halves only the coordinate tangent to the worst edge");
            }
        }
    }
}

void oneDimensionalRefinementTests() {
    double maximumOffStencilError = 0;
    for (size_t axis = 0; axis < 2; ++axis) {
        auto sample = [=](Point const &point) {
            return exp(-12.0 * Node::variable(point[axis], int(axis)));
        };
        auto error = [=](Point const &point, Table::Cell const &cell) {
            double const exact = std::exp(-12.0 * point[axis]);
            double maximum = 0;
            double scale = 1;
            for (size_t order = 0; order <= 3; ++order) {
                Derivative derivative{};
                derivative[axis] = order;
                maximum = std::max(maximum, std::abs(cell(point, derivative) / scale - exact) / 4e-5);
                scale *= -12;
            }
            return maximum;
        };
        Table const table({0, 0}, {1, 1}, sample, error, {12, 256});
        test::check(table.leafCount() > 1, "a nonpolynomial varying in one coordinate is refined");
        for (auto const &cell : table.leaves()) {
            test::check(cell.lower[1 - axis] == 0 && cell.upper[1 - axis] == 1,
                "one-coordinate variation causes no subdivision of the constant coordinate");
            Point const point{std::lerp(cell.lower[0], cell.upper[0], 0.37),
                std::lerp(cell.lower[1], cell.upper[1], 0.63)};
            double const offStencilError = error(point, cell);
            maximumOffStencilError = std::max(maximumOffStencilError, offStencilError);
            // This bound is a regression for this smooth example, not a
            // guarantee derived from the four midpoint estimates.
            test::check(offStencilError <= 3,
                "the smooth one-coordinate example stays within its measured off-stencil error bound");
        }
    }
    test::check(maximumOffStencilError > 1,
        "accepted midpoint estimates do not imply a global derivative-error bound");
}

Node localizedFunction(Point const &point) {
    Node const x = Node::variable(point[0], 0);
    Node const y = Node::variable(point[1], 1);
    return exp(-12.0 * x - 6.0 * y);
}

// Normalize each derivative by its analytic scale. This tests derivative
// accuracy directly, rather than assuming that an accurate value implies it.
double localizedError(Point const &point, Table::Cell const &cell) {
    constexpr double tolerance = 4e-5;
    double const exact = std::exp(-12.0 * point[0] - 6.0 * point[1]);
    double error = 0;
    double yScale = 1;
    for (size_t j = 0; j <= 3; ++j) {
        double xScale = 1;
        for (size_t i = 0; i <= 3; ++i) {
            double const scaled = cell(point, {i, j}) / (xScale * yScale);
            error = std::max(error, std::abs(scaled - exact) / tolerance);
            xScale *= -12;
        }
        yScale *= -6;
    }
    return error;
}

void dependencyOrderTests() {
    auto error = [](Point const &point, Table::Cell const &cell) {
        double const width = cell.upper[0] - cell.lower[0];
        double const height = cell.upper[1] - cell.lower[1];
        size_t axis;
        if (width == 1 || (cell.lower[0] >= 0.5 && width > 0.125)) {
            axis = 0;
        } else if (cell.upper[0] <= 0.5 && height == 1) {
            axis = 1;
        } else {
            return 0.0;
        }
        Point worst = cell.lower;
        worst[axis] = std::midpoint(cell.lower[axis], cell.upper[axis]);
        return point == worst ? 2.0 : 0.0;
    };
    Table const table({0, 0}, {1, 1}, localizedFunction, error, {4, 8});
    auto const &source = table.leaf({0.51, 0.5});
    test::check(table.leafCount() == 6 && source.depth == 3,
        "crossed refinement creates a deep narrow cell with an unsplit vertical edge");
    for (double y : {0.0, 0.17, 0.5, 0.83, 1.0}) {
        Point const point{0.5, y};
        auto const &dependent = table.leaf({0.49, y});
        test::check(dependent.depth == 2 && source.depth > dependent.depth,
            "hanging-edge dependencies are ordered by geometry rather than tree depth");
        double yScale = 1;
        for (size_t j = 0; j <= 3; ++j) {
            double xScale = 1;
            for (size_t i = 0; i <= 3; ++i) {
                double const scale = xScale * yScale;
                test::near(source(point, {i, j}) / scale, dependent(point, {i, j}) / scale, 2e-9,
                    "a deeper edge source supplies continuous mixed jets to shallower dependent cells");
                xScale *= -12;
            }
            yScale *= -6;
        }
    }
}

void localRefinementWithHangingCornerTests() {
    bool rejectedFineEdge = false;
    auto error = [&](Point const &point, Table::Cell const &cell) {
        Point worst;
        if (cell.lower == Point{0, 0} && cell.upper == Point{1, 1}) {
            worst = {0.5, 0}; // Divide the root into left and right halves.
        } else if (cell.lower == Point{0, 0} && cell.upper == Point{0.5, 1}) {
            worst = {0, 0.5}; // Subdivide only the left half horizontally.
        } else if (cell.lower == Point{0, 0} && cell.upper == Point{0.5, 0.5}) {
            // The upper-right corner hangs on the right neighbor's vertical
            // edge. The failed bottom edge is independent of that constraint.
            worst = {0.25, 0};
            rejectedFineEdge = rejectedFineEdge || point == worst;
        } else {
            return 0.0;
        }
        return point == worst ? 2.0 : 0.0;
    };
    Table const table({0, 0}, {1, 1}, [](Point const &) { return Node(2.0); }, error, {3, 4});
    auto const &neighbor = table.leaf({0.75, 0.25});
    test::check(rejectedFineEdge && table.leafCount() == 4,
        "a failed fine-cell edge is refined locally despite an unrelated hanging corner");
    test::check(neighbor.lower == Point{0.5, 0} && neighbor.upper == Point{1, 1} && neighbor.depth == 1,
        "an accurate coarse neighbor is unchanged when the failed edge does not inherit its data");
    auto const &lowerLeft = table.leaf({0.125, 0.25});
    auto const &lowerRight = table.leaf({0.375, 0.25});
    test::check(lowerLeft.lower == Point{0, 0} && lowerLeft.upper == Point{0.25, 0.5} &&
        lowerRight.lower == Point{0.25, 0} && lowerRight.upper == Point{0.5, 0.5},
        "the local dividing line remains perpendicular to the fine cell's failed horizontal edge");
}

void continuityTests(Table const &table) {
    size_t interfaces = 0;
    size_t hangingInterfaces = 0;
    auto const &leaves = table.leaves();
    for (size_t a = 0; a < leaves.size(); ++a) {
        for (size_t b = a + 1; b < leaves.size(); ++b) {
            auto const &left = leaves[a];
            auto const &right = leaves[b];
            for (size_t normal = 0; normal < 2; ++normal) {
                size_t const tangent = 1 - normal;
                bool const adjacent = left.upper[normal] == right.lower[normal] ||
                    right.upper[normal] == left.lower[normal];
                double const lower = std::max(left.lower[tangent], right.lower[tangent]);
                double const upper = std::min(left.upper[tangent], right.upper[tangent]);
                if (!adjacent || !(upper > lower)) {
                    continue;
                }
                ++interfaces;
                if (left.lower[tangent] != right.lower[tangent] || left.upper[tangent] != right.upper[tangent]) {
                    ++hangingInterfaces;
                }
                // Evaluate each incident polynomial at the very same physical
                // point. Table lookup alone would conceal a discontinuity.
                for (double t : {0.0, 0.17, 0.5, 0.83, 1.0}) {
                    Point point{};
                    point[normal] = left.upper[normal] == right.lower[normal] ?
                        left.upper[normal] : left.lower[normal];
                    point[tangent] = std::lerp(lower, upper, t);
                    double yScale = 1;
                    for (size_t j = 0; j <= 3; ++j) {
                        double xScale = 1;
                        for (size_t i = 0; i <= 3; ++i) {
                            double const scale = xScale * yScale;
                            test::near(left(point, {i, j}) / scale,
                                right(point, {i, j}) / scale, 2e-9,
                                "all mixed jets through order three match across conforming and hanging edges");
                            xScale *= -12;
                        }
                        yScale *= -6;
                    }
                    test::check(localizedError(point, left) <= 2.0 && localizedError(point, right) <= 2.0,
                        "constrained edge derivatives remain accurate after coarse-source refinement");
                }
            }
        }
    }
    test::check(interfaces > 0 && hangingInterfaces > 0,
        "continuity checks exercise actual nonconforming interfaces in an anisotropic binary tree");
}

void adaptationTests() {
    Table const table({0.0, 0.0}, {1.0, 1.0}, localizedFunction, localizedError, {16, 4096});
    test::check(table.leafCount() > 2 && table.maxDepth() > 1,
        "a localized nonpolynomial requires repeated refinement");
    size_t minimumDepth = table.maxDepth();
    bool anisotropic = false;
    std::set<Point> corners;
    for (auto const &cell : table.leaves()) {
        minimumDepth = std::min(minimumDepth, cell.depth);
        anisotropic = anisotropic || cell.upper[0] - cell.lower[0] != cell.upper[1] - cell.lower[1];
        for (size_t corner = 0; corner < 4; ++corner) {
            corners.insert({corner & 1 ? cell.upper[0] : cell.lower[0],
                corner & 2 ? cell.upper[1] : cell.lower[1]});
        }
        test::check(cell.estimatedError <= 1.0,
            "every final cell satisfies the requested normalized probe tolerance");
        // These points differ from the construction stencil. Include boundary
        // probes so inherited data are checked after the final mesh rebuild.
        for (double y : {0.0, 0.11, 0.37, 0.69, 1.0}) {
            for (double x : {0.0, 0.23, 0.43, 0.81, 1.0}) {
                Point const point{std::lerp(cell.lower[0], cell.upper[0], x),
                    std::lerp(cell.lower[1], cell.upper[1], y)};
                test::check(localizedError(point, cell) <= 3.0,
                    "the smooth two-coordinate example stays within its measured off-stencil error bound");
            }
        }
    }
    test::check(minimumDepth < table.maxDepth(),
        "recursive refinement concentrates cells where the function varies rapidly");
    test::check(anisotropic, "two-coordinate error control produces genuinely rectangular cells");
    test::check(table.treeNodeCount() == 2 * table.leafCount() - 1 && table.pointCount() == corners.size(),
        "reported tree nodes and shared grid points match the finalized binary mesh");
    test::check(table.maximumEstimatedError() <= 1.0,
        "the largest reported error satisfies the acceptance tolerance");
    continuityTests(table);
}

void validationTests() {
    auto sample = [](Point const &) { return Node(2.0); };
    auto accept = [](Point const &, Table::Cell const &) { return 0.0; };
    auto reject = [](Point const &, Table::Cell const &) { return 2.0; };
    double const infinity = std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    for (Point const upper : {Point{0, 1}, Point{-1, 1}, Point{1, 0},
             Point{infinity, 1}, Point{1, nan}}) {
        test::throws<std::invalid_argument>([&] { Table table({0, 0}, upper, sample, accept); },
            "empty, reversed and nonfinite domains are rejected");
    }
    test::throws<std::invalid_argument>([&] { Table table({0, 0}, {1, 1}, sample, accept, {8, 0}); },
        "zero cell capacity is invalid");
    test::throws<std::runtime_error>([&] { Table table({0, 0}, {1, 1}, sample, reject, {0, 100}); },
        "a failed root cannot silently bypass a zero refinement-depth limit");
    test::throws<std::runtime_error>([&] { Table table({0, 0}, {1, 1}, sample, reject, {2, 100}); },
        "an unresolved function reports exhaustion of the refinement-depth limit");
    test::throws<std::runtime_error>([&] { Table table({0, 0}, {1, 1}, sample, reject, {8, 1}); },
        "refinement cannot exceed the leaf-cell budget");
    test::throws<std::runtime_error>([&] {
        Table table({1, 0}, {std::nextafter(1.0, 2.0), 1}, sample,
            [](Point const &point, Table::Cell const &) { return point[1] == 0 ? 2.0 : 0.0; });
    }, "unrepresentable midpoints fail explicitly instead of looping");
    for (double invalid : {-1.0, infinity, nan}) {
        test::throws<std::domain_error>([&] {
            Table table({0, 0}, {1, 1}, sample,
                [=](Point const &, Table::Cell const &) { return invalid; });
        }, "error estimates must be finite and nonnegative");
        test::throws<std::domain_error>([&] {
            Table table({0, 0}, {1, 1}, [=](Point const &) {
                Node node(2.0);
                node[Node::size() - 1] = invalid == -1.0 ? nan : invalid;
                return node;
            }, accept);
        }, "nonfinite mixed derivatives in sampled jets are rejected");
    }
    Table const table({0, 0}, {1, 1}, sample,
        [](Point const &, Table::Cell const &cell) { return cell.depth == 0 ? 2.0 : 1.0; }, {1, 2});
    test::check(table.leafCount() == 2 && table.maxDepth() == 1 && table.maximumEstimatedError() == 1.0,
        "a tolerance exactly equal to one and exact depth/cell budgets are accepted");
    for (Point const point : {Point{-0.01, 0.5}, Point{1.01, 0.5}, Point{0.5, -0.01},
             Point{0.5, 1.01}, Point{nan, 0.5}, Point{0.5, infinity}}) {
        test::check(!table.contains(point), "invalid query points are outside the table domain");
        test::throws<std::out_of_range>([&] { (void)table(point); },
            "invalid queries throw rather than extrapolate or index invalid leaves");
    }
    std::ostringstream stream;
    stream << table << table.leaves().front() << mathlib::AdaptiveHermiteOptions{};
    test::check(stream.str().find("degree=7") != std::string::npos &&
        stream.str().find("AdaptiveHermiteCell") != std::string::npos &&
        stream.str().find("AdaptiveHermiteOptions") != std::string::npos,
        "adaptive table, cells and options support ordinary stream output");
}

void moveSafetyTests() {
    auto accept = [](Point const &, Table::Cell const &) { return 0.0; };
    Table source({0, 0}, {1, 1}, polynomial, accept);
    Point const point{0.25, 0.75};
    double const expected = source(point);
    Table moved(std::move(source));
    test::near(moved(point), expected, 0.0,
        "move construction preserves adaptive polynomial evaluation");
    test::check(!source.contains(point), "a moved-from adaptive table contains no query points");
    test::throws<std::out_of_range>([&] { (void)source(point); },
        "a moved-from adaptive table rejects evaluation safely");
    test::throws<std::out_of_range>([&] { (void)source.leaf(point); },
        "a moved-from adaptive table rejects leaf lookup safely");
    Table target({-1, -1}, {0, 0}, polynomial, accept);
    target = std::move(moved);
    test::near(target(point), expected, 0.0,
        "move assignment preserves adaptive polynomial evaluation");
    test::check(!moved.contains(point), "a move-assigned source contains no query points");
    test::throws<std::out_of_range>([&] { (void)moved(point); },
        "a move-assigned source rejects evaluation safely");
    test::throws<std::out_of_range>([&] { (void)moved.leaf(point); },
        "a move-assigned source rejects leaf lookup safely");
}

} // namespace

int main() {
    try {
        polynomialTests();
        splitDirectionTests();
        oneDimensionalRefinementTests();
        dependencyOrderTests();
        localRefinementWithHangingCornerTests();
        adaptationTests();
        validationTests();
        moveSafetyTests();
        std::cout << "Adaptive Hermite checks passed\n";
        return 0;
    } catch (std::exception const &error) {
        std::cerr << "Adaptive Hermite validation failed: " << error.what() << '\n';
        return 1;
    }
}
