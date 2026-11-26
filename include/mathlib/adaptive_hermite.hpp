#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mathlib/hermite.hpp>

namespace mathlib {

struct AdaptiveHermiteOptions {
    size_t maxDepth = 30;
    size_t maxCells = 100000;
};

inline std::ostream &operator<<(std::ostream &out, AdaptiveHermiteOptions const &options) {
    return out << "AdaptiveHermiteOptions{maxDepth=" << options.maxDepth
               << ", maxCells=" << options.maxCells << '}';
}

// A binary kd-tree of tensor Hermite cells in the original physical coordinates.
// The sampler supplies all mixed derivatives with at most Order derivatives
// in each coordinate. Order=3 gives degree-seven cells and a C^3 surface.
// Hanging vertices inherit the coarse cell's jet so adjacent leaves represent
// the same value and first Order normal derivatives along their common edge.
template <std::floating_point Real, int Order = 3>
class AdaptiveHermiteTable {
public:
    using Interpolator = HermiteInterpolator<Real, 2, Order>;
    using Point = typename Interpolator::Point;
    using Node = typename Interpolator::Node;
    using Derivative = typename Interpolator::Derivative;

    static constexpr int kDimensions = 2;
    static constexpr int kDerivativeOrder = Order;
    static constexpr int kDegree = Interpolator::kDegree;

    struct Cell {
        Point lower;
        Point upper;
        size_t depth;
        Interpolator interpolation;
        Real estimatedError{};

        Real operator()(Point const &point, Derivative const &derivative = {}) const {
            return interpolation(point, derivative);
        }

        friend std::ostream &operator<<(std::ostream &out, Cell const &cell) {
            out << "AdaptiveHermiteCell{lower=";
            detail::writeSequence(out, cell.lower);
            out << ", upper=";
            detail::writeSequence(out, cell.upper);
            return out << ", depth=" << cell.depth << ", estimatedError=" << cell.estimatedError << '}';
        }
    };

private:
    static constexpr size_t absent_ = std::numeric_limits<size_t>::max();

    struct TreeNode {
        Point lower;
        Point upper;
        size_t depth;
        std::array<size_t, 2> children{absent_, absent_};
        size_t splitAxis{};
        size_t cell = absent_;

        bool isLeaf() const { return children[0] == absent_; }
    };

    struct Constraint {
        size_t source;
        size_t axis; // coordinate along the coarse edge, to split if it is inaccurate
        Point point;
    };

    struct Refinement {
        size_t node;
        size_t axis;
        Real error{};
        bool constrained{};
    };

    Point lower_;
    Point upper_;
    AdaptiveHermiteOptions options_;
    std::vector<TreeNode> tree_;
    std::vector<Cell> leaves_;
    // Exact physical coordinates are inherited through subdivision; shared
    // corners therefore use the same key without a fuzzy coordinate tolerance.
    std::map<Point, Node> samples_;
    std::vector<std::vector<Constraint>> constraints_;
    size_t maximumDepth_{};
    size_t pointCount_{};
    Real maximumEstimatedError_{};

    // Choose the incident leaf in an infinitesimal quadrant around a vertex.
    // Symbolic sidedness also works when nextafter would step across a leaf
    // whose width is only one representable floating-point interval.
    size_t incidentLeaf(Point const &point, size_t quadrant) const {
        for (size_t axis = 0; axis < 2; ++axis) {
            bool const positive = (quadrant & (size_t(1) << axis)) != 0;
            if ((point[axis] == lower_[axis] && !positive) ||
                (point[axis] == upper_[axis] && positive)) {
                return absent_;
            }
        }
        size_t index = 0;
        while (!tree_[index].isLeaf()) {
            auto const &node = tree_[index];
            size_t const axis = node.splitAxis;
            Real const middle = std::midpoint(node.lower[axis], node.upper[axis]);
            bool const positive = (quadrant & (size_t(1) << axis)) != 0;
            size_t const child = size_t(point[axis] > middle || (point[axis] == middle && positive));
            index = tree_[index].children[child];
        }
        return index;
    }

    Constraint constraint(Point const &point) const {
        Constraint result{absent_, 0, point};
        for (size_t quadrant = 0; quadrant < 4; ++quadrant) {
            size_t const index = incidentLeaf(point, quadrant);
            if (index == absent_) {
                continue;
            }
            auto const &candidate = tree_[index];
            bool const vertical = (point[0] == candidate.lower[0] || point[0] == candidate.upper[0]) &&
                point[1] > candidate.lower[1] && point[1] < candidate.upper[1];
            bool const horizontal = (point[1] == candidate.lower[1] || point[1] == candidate.upper[1]) &&
                point[0] > candidate.lower[0] && point[0] < candidate.upper[0];
            if (vertical || horizontal) {
                // At an actual mesh vertex, at most one incident rectangle can
                // contain the vertex strictly inside an edge. A second such
                // rectangle would overlap either it or a vertex-owning leaf.
                if (result.source != absent_ && result.source != index) {
                    throw std::logic_error("Adaptive Hermite vertex has incompatible containing edges");
                }
                result.source = index;
                result.axis = vertical ? 1 : 0;
            }
        }
        return result;
    }

    static Point corner(TreeNode const &node, size_t index) {
        return {(index & 1) ? node.upper[0] : node.lower[0],
            (index & 2) ? node.upper[1] : node.lower[1]};
    }

    template <class Sampler>
    Node const &sample(Point const &point, Sampler &sampler) {
        auto const found = samples_.find(point);
        if (found != samples_.end()) {
            return found->second;
        }
        Node const value = std::invoke(sampler, point);
        for (int i = 0; i < Node::size(); ++i) {
            if (!std::isfinite(value[i])) {
                throw std::domain_error("Adaptive Hermite sample derivatives must be finite");
            }
        }
        return samples_.emplace(point, value).first->second;
    }

    template <class Sampler>
    std::vector<size_t> rebuild(Sampler &sampler) {
        for (;;) {
            std::vector<size_t> indices;
            std::vector<size_t> position(tree_.size(), absent_);
            for (size_t i = 0; i < tree_.size(); ++i) {
                if (tree_[i].isLeaf()) {
                    tree_[i].cell = absent_;
                    position[i] = indices.size();
                    indices.push_back(i);
                }
            }
            std::vector<std::vector<Constraint>> dependencies(indices.size());
            std::vector<std::vector<size_t>> dependents(indices.size());
            std::vector<size_t> degree(indices.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                std::vector<size_t> sources;
                for (size_t j = 0; j < 4; ++j) {
                    Constraint const dependency = constraint(corner(tree_[indices[i]], j));
                    if (dependency.source == absent_) {
                        continue;
                    }
                    dependencies[i].push_back(dependency);
                    if (std::find(sources.begin(), sources.end(), dependency.source) == sources.end()) {
                        sources.push_back(dependency.source);
                        dependents[position[dependency.source]].push_back(i);
                        ++degree[i];
                    }
                }
            }

            // Anisotropic cells cannot be ordered by tree depth: a deep, narrow
            // cell can still own a coarse edge. Order their actual dependencies.
            std::vector<size_t> order;
            order.reserve(indices.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                if (degree[i] == 0) {
                    order.push_back(i);
                }
            }
            for (size_t next = 0; next < order.size(); ++next) {
                for (size_t dependent : dependents[order[next]]) {
                    if (--degree[dependent] == 0) {
                        order.push_back(dependent);
                    }
                }
            }
            if (order.size() != indices.size()) {
                // Crossed anisotropic hanging constraints can form a cycle.
                // Follow unresolved dependencies into that cycle, then bisect
                // one containing edge. Repeating this local closure eventually
                // turns the obstructing hanging point into an ordinary corner.
                // Every such split resolves an existing dyadic coordinate; it
                // need not introduce a globally uniform grid.
                size_t cursor = 0;
                while (degree[cursor] == 0) {
                    ++cursor;
                }
                std::vector<bool> visited(indices.size());
                while (!visited[cursor]) {
                    visited[cursor] = true;
                    auto const found = std::find_if(dependencies[cursor].begin(), dependencies[cursor].end(),
                        [&](Constraint const &dependency) { return degree[position[dependency.source]] != 0; });
                    cursor = position[found->source];
                }
                auto const found = std::find_if(dependencies[cursor].begin(), dependencies[cursor].end(),
                    [&](Constraint const &dependency) { return degree[position[dependency.source]] != 0; });
                refine({Refinement{found->source, found->axis}}, indices.size());
                continue;
            }

            leaves_.clear();
            leaves_.reserve(indices.size());
            constraints_.clear();
            constraints_.reserve(indices.size());
            maximumDepth_ = 0;
            std::map<Point, Node> sharedJets;
            std::vector<size_t> finalized;
            finalized.reserve(indices.size());
            for (size_t i : order) {
                size_t const index = indices[i];
                auto const &treeNode = tree_[index];
                typename Interpolator::Axes axes{
                    std::vector<Real>{treeNode.lower[0], treeNode.upper[0]},
                    std::vector<Real>{treeNode.lower[1], treeNode.upper[1]}};
                std::vector<Node> nodes;
                nodes.reserve(4);
                for (size_t j = 0; j < 4; ++j) {
                    Point const point = corner(treeNode, j);
                    auto found = sharedJets.find(point);
                    if (found == sharedJets.end()) {
                        size_t const source = constraint(point).source;
                        Node value;
                        if (source == absent_) {
                            value = sample(point, sampler);
                        } else {
                            if (tree_[source].cell == absent_) {
                                throw std::logic_error("Adaptive Hermite hanging-node dependency is not finalized");
                            }
                            auto const &coarse = leaves_[tree_[source].cell];
                            for (int k = 0; k < Node::size(); ++k) {
                                auto const derivative = Node::multiIndex(k);
                                value[k] = coarse(point, {size_t(derivative[0]), size_t(derivative[1])});
                            }
                        }
                        found = sharedJets.emplace(point, value).first;
                    }
                    nodes.push_back(found->second);
                }
                tree_[index].cell = leaves_.size();
                maximumDepth_ = std::max(maximumDepth_, treeNode.depth);
                leaves_.push_back(Cell{treeNode.lower, treeNode.upper, treeNode.depth,
                    Interpolator(std::move(axes), std::move(nodes))});
                constraints_.push_back(std::move(dependencies[i]));
                finalized.push_back(index);
            }
            pointCount_ = sharedJets.size();
            return finalized;
        }
    }

    [[noreturn]] void refinementFailure(char const *reason, Refinement const &request,
        size_t currentLeaves, size_t requestedSplits) const {
        auto const &node = tree_[request.node];
        std::ostringstream message;
        message.precision(std::numeric_limits<Real>::max_digits10);
        message << "Adaptive Hermite " << reason << " before the error tolerance was met"
                << ": leaves=" << currentLeaves << ", requestedSplits=" << requestedSplits
                << ", maxCells=" << options_.maxCells << ", maxDepth=" << options_.maxDepth
                << ", cellDepth=" << node.depth << ", lower=";
        detail::writeSequence(message, node.lower);
        message << ", upper=";
        detail::writeSequence(message, node.upper);
        message << ", splitAxis=" << request.axis << ", normalizedError=";
        if (request.error > Real(0)) {
            message << request.error;
            if (request.constrained) {
                message << " (observed in a dependent leaf)";
            }
        } else {
            message << "unavailable (constraint-cycle closure)";
        }
        throw std::runtime_error(message.str());
    }

    void refine(std::vector<Refinement> const &requests, size_t currentLeaves) {
        if (requests.size() > options_.maxCells - currentLeaves) {
            refinementFailure("cell limit reached", requests.front(), currentLeaves, requests.size());
        }
        for (auto const &request : requests) {
            auto const &node = tree_[request.node];
            if (node.depth >= options_.maxDepth) {
                refinementFailure("depth limit reached", request, currentLeaves, requests.size());
            }
            size_t const axis = request.axis;
            Real const middle = std::midpoint(node.lower[axis], node.upper[axis]);
            if (!(middle > node.lower[axis] && middle < node.upper[axis])) {
                refinementFailure("midpoint cannot be represented", request, currentLeaves, requests.size());
            }
        }
        for (auto const &request : requests) {
            // Copy bounds before growing tree_: push_back may move its storage.
            TreeNode const node = tree_[request.node];
            size_t const axis = request.axis;
            Real const middle = std::midpoint(node.lower[axis], node.upper[axis]);
            std::array<size_t, 2> children;
            for (size_t child = 0; child < 2; ++child) {
                Point lower = node.lower;
                Point upper = node.upper;
                (child == 0 ? upper : lower)[axis] = middle;
                children[child] = tree_.size();
                tree_.push_back(TreeNode{lower, upper, node.depth + 1});
            }
            tree_[request.node].children = children;
            tree_[request.node].splitAxis = axis;
            tree_[request.node].cell = absent_;
        }
    }

public:
    // error(point, cell) returns a finite, nonnegative normalized error. Values
    // <= 1 pass. The callback can test physical observables and derivatives with
    // separate dimensional scales; testing the interpolated value alone does
    // not bound errors in its derivatives. Four edge midpoints estimate error;
    // the cut through the cell center is perpendicular to the worst edge.
    // Hanging corners are checked separately because their jets are inherited.
    // These probes are not a rigorous bound between sample points.
    template <class Sampler, class Error>
        requires(std::invocable<Sampler &, Point const &> &&
            std::invocable<Error &, Point const &, Cell const &>)
    AdaptiveHermiteTable(Point lower, Point upper, Sampler &&sampler, Error &&error,
        AdaptiveHermiteOptions options = {})
        : lower_(lower), upper_(upper), options_(options) {
        if (options_.maxCells == 0) {
            throw std::invalid_argument("Adaptive Hermite interpolation needs at least one cell");
        }
        for (size_t axis = 0; axis < 2; ++axis) {
            Real const width = upper_[axis] - lower_[axis];
            if (!std::isfinite(lower_[axis]) || !std::isfinite(upper_[axis]) ||
                !(width > Real(0)) || !std::isfinite(width) || !std::isfinite(Real(1) / width)) {
                throw std::invalid_argument("Adaptive Hermite bounds need finite increasing representably spaced coordinates");
            }
        }
        tree_.push_back(TreeNode{lower_, upper_, 0});
        for (;;) {
            auto const indices = rebuild(sampler);
            std::vector<Refinement> marked;
            maximumEstimatedError_ = 0;
            for (size_t i = 0; i < leaves_.size(); ++i) {
                auto &cell = leaves_[i];
                auto estimate = [&](Point const &point) {
                    Real const value = Real(std::invoke(error, point, std::as_const(cell)));
                    if (!std::isfinite(value) || value < Real(0)) {
                        throw std::domain_error("Adaptive Hermite error estimates must be finite and nonnegative");
                    }
                    cell.estimatedError = std::max(cell.estimatedError, value);
                    return value;
                };
                Point const middle{std::midpoint(cell.lower[0], cell.upper[0]),
                    std::midpoint(cell.lower[1], cell.upper[1])};
                // Bottom, top, left, right. Ties retain the first edge.
                std::array<Point, 4> const probes{
                    Point{middle[0], cell.lower[1]}, Point{middle[0], cell.upper[1]},
                    Point{cell.lower[0], middle[1]}, Point{cell.upper[0], middle[1]}};
                Real worst = -1;
                size_t axis = 0;
                size_t worstEdge = 0;
                for (size_t edge = 0; edge < probes.size(); ++edge) {
                    Real const value = estimate(probes[edge]);
                    if (value > worst) {
                        worst = value;
                        axis = edge < 2 ? 0 : 1;
                        worstEdge = edge;
                    }
                }
                if (worst > Real(1)) {
                    bool inherited = false;
                    Point const &point = probes[worstEdge];
                    for (auto const &dependency : constraints_[i]) {
                        auto const &source = tree_[dependency.source];
                        size_t const normal = 1 - axis;
                        if (dependency.axis == axis && point[axis] > source.lower[axis] &&
                            point[axis] < source.upper[axis] &&
                            (point[normal] == source.lower[normal] || point[normal] == source.upper[normal])) {
                            // Refining the fine leaf cannot change this inherited
                            // trace. Split its source edge, then rebuild the jets.
                            marked.push_back(Refinement{dependency.source, dependency.axis, worst, true});
                            inherited = true;
                        }
                    }
                    if (!inherited && !constraints_[i].empty()) {
                        // A small inherited corner error can be amplified into
                        // large interior derivative errors as this leaf narrows.
                        // Compare at the same worst midpoint using exact corner
                        // jets. If that polynomial passes, refinement is blocked
                        // by the inherited data, not by this leaf's resolution.
                        std::vector<Node> exact;
                        exact.reserve(4);
                        for (size_t j = 0; j < 4; ++j) {
                            exact.push_back(sample(corner(tree_[indices[i]], j), sampler));
                        }
                        Cell const comparison{cell.lower, cell.upper, cell.depth,
                            Interpolator(cell.interpolation.axes(), std::move(exact))};
                        Real const unconstrained = Real(std::invoke(error, point, comparison));
                        if (!std::isfinite(unconstrained) || unconstrained < Real(0)) {
                            throw std::domain_error("Adaptive Hermite error estimates must be finite and nonnegative");
                        }
                        if (unconstrained <= Real(1)) {
                            for (auto const &dependency : constraints_[i]) {
                                marked.push_back(Refinement{dependency.source, dependency.axis, worst, true});
                            }
                            inherited = true;
                        }
                    }
                    if (!inherited) {
                        // An accurate hanging corner on another edge must not
                        // redirect this cell's ordinary worst-midpoint cut.
                        marked.push_back(Refinement{indices[i], axis, worst});
                    }
                }
                for (auto const &dependency : constraints_[i]) {
                    Real const value = estimate(dependency.point);
                    if (value > Real(1)) {
                        marked.push_back(Refinement{dependency.source, dependency.axis, value, true});
                    }
                }
                maximumEstimatedError_ = std::max(maximumEstimatedError_, cell.estimatedError);
            }
            if (marked.empty()) {
                break;
            }
            // A cell may receive incompatible requests from several neighbors.
            // Resolve one direction now, preferring an inherited-boundary repair
            // and then the largest observed error; the next pass rechecks both.
            std::sort(marked.begin(), marked.end(), [](Refinement const &left, Refinement const &right) {
                if (left.node != right.node) {
                    return left.node < right.node;
                }
                if (left.constrained != right.constrained) {
                    return left.constrained > right.constrained;
                }
                if (left.error != right.error) {
                    return left.error > right.error;
                }
                return left.axis < right.axis;
            });
            marked.erase(std::unique(marked.begin(), marked.end(), [](Refinement const &left, Refinement const &right) {
                return left.node == right.node;
            }), marked.end());
            refine(marked, leaves_.size());
        }
        // Runtime lookup needs only the tree and finalized leaf polynomials.
        // Release construction samples and hanging-node dependency storage.
        samples_.clear();
        std::vector<std::vector<Constraint>>{}.swap(constraints_);
    }

    Point const &lower() const { return lower_; }
    Point const &upper() const { return upper_; }
    size_t leafCount() const { return leaves_.size(); }
    size_t treeNodeCount() const { return tree_.size(); }
    size_t pointCount() const { return leaves_.empty() ? 0 : pointCount_; }
    size_t maxDepth() const { return maximumDepth_; }
    Real maximumEstimatedError() const { return maximumEstimatedError_; }
    std::vector<Cell> const &leaves() const { return leaves_; }

    bool contains(Point const &point) const {
        if (tree_.empty() || leaves_.empty()) {
            return false;
        }
        for (size_t axis = 0; axis < 2; ++axis) {
            if (!std::isfinite(point[axis]) || point[axis] < lower_[axis] || point[axis] > upper_[axis]) {
                return false;
            }
        }
        return true;
    }

    Cell const &leaf(Point const &point) const {
        if (!contains(point)) {
            throw std::out_of_range("Adaptive Hermite coordinate outside closed table domain");
        }
        size_t index = 0;
        while (!tree_[index].isLeaf()) {
            auto const &node = tree_[index];
            size_t const axis = node.splitAxis;
            size_t const child = size_t(point[axis] >= std::midpoint(node.lower[axis], node.upper[axis]));
            index = tree_[index].children[child];
        }
        return leaves_[tree_[index].cell];
    }

    Real operator()(Point const &point, Derivative const &derivative = {}) const {
        return leaf(point)(point, derivative);
    }

    friend std::ostream &operator<<(std::ostream &out, AdaptiveHermiteTable const &table) {
        out << "AdaptiveHermiteTable{dimensions=2, tree=kd, derivativeOrder=" << Order
            << ", degree=" << kDegree << ", lower=";
        detail::writeSequence(out, table.lower_);
        out << ", upper=";
        detail::writeSequence(out, table.upper_);
        return out << ", leafCount=" << table.leafCount() << ", treeNodeCount=" << table.treeNodeCount()
                   << ", pointCount=" << table.pointCount() << ", maxDepth=" << table.maxDepth()
                   << ", maximumEstimatedError=" << table.maximumEstimatedError() << '}';
    }
};

} // namespace mathlib
