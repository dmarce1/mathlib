#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <mathlib/autodiff.hpp>
#include <mathlib/format.hpp>

namespace mathlib {

using std::size_t;

// Piecewise tensor Hermite interpolation. Every node supplies physical mixed
// derivatives with 0 <= alpha[axis] <= DerivativeOrder, including cross terms.
template <std::floating_point Real, int Dimensions = 1, int DerivativeOrder = 1>
class HermiteInterpolator {
    static_assert(Dimensions > 0);
    static_assert(DerivativeOrder >= 0 && DerivativeOrder < std::numeric_limits<int>::max() / 2);

public:
    static constexpr int kDimensions = Dimensions;
    static constexpr int kDerivativeOrder = DerivativeOrder;
    static constexpr int kDegree = 2 * DerivativeOrder + 1;
    using Node = AutoExpand<Real, Dimensions, DerivativeOrder,
        AutoExpandDegree::Tensor, AutoExpandStorage::Derivatives>;
    using Point = std::array<Real, Dimensions>;
    using Shape = std::array<size_t, Dimensions>;
    using Derivative = std::array<size_t, Dimensions>;
    using Axes = std::array<std::vector<Real>, Dimensions>;

private:
    static constexpr size_t width_ = size_t(kDegree) + 1;
    static constexpr size_t jetWidth_ = size_t(DerivativeOrder) + 1;
    static constexpr size_t cellSize_ = [] {
        size_t result = 1;
        for (int axis = 0; axis < Dimensions; ++axis) {
            if (result > std::numeric_limits<size_t>::max() / width_) {
                return size_t(0);
            }
            result *= width_;
        }
        return result;
    }();
    static_assert(cellSize_ > 0, "Hermite cell coefficient count exceeds size_t");

    Axes axes_;
    Shape shape_{};
    Shape strides_{};
    std::vector<Node> nodes_;

    size_t validateAxes() {
        size_t count = 1;
        for (int axis = 0; axis < Dimensions; ++axis) {
            auto const &coordinates = axes_[axis];
            shape_[axis] = coordinates.size();
            strides_[axis] = count;
            if (coordinates.size() < 2) {
                throw std::invalid_argument("Hermite interpolation needs at least two nodes per axis");
            }
            for (size_t i = 0; i < coordinates.size(); ++i) {
                if (!std::isfinite(coordinates[i])) {
                    throw std::invalid_argument("Hermite axes must be finite");
                }
                if (i > 0) {
                    Real const step = coordinates[i] - coordinates[i - 1];
                    if (!(step > Real(0)) || !std::isfinite(step) || !std::isfinite(Real(1) / step)) {
                        throw std::invalid_argument("Hermite axes need increasing, representably spaced nodes");
                    }
                }
            }
            if (count > nodes_.max_size() / coordinates.size()) {
                throw std::length_error("Hermite sample grid is too large");
            }
            count *= coordinates.size();
        }
        return count;
    }

    static Node checkedNode(Node value) {
        for (int i = 0; i < Node::size(); ++i) {
            if (!std::isfinite(value[i])) {
                throw std::domain_error("Hermite node derivatives must be finite");
            }
        }
        return value;
    }

    template <class Value>
    static Node convertNode(Value const &value) {
        if constexpr (IsAutoExpand<Value>::value) {
            static_assert(Value::kVariables == Dimensions, "Hermite node variable count must match its grid");
            static_assert(Value::kDegree == AutoExpandDegree::Tensor ? Value::kOrder >= DerivativeOrder :
                Value::kOrder / Dimensions >= DerivativeOrder,
                "Hermite nodes must contain every required mixed derivative");
            Node result;
            for (int i = 0; i < Node::size(); ++i) {
                result[i] = Real(value.derivative(Node::multiIndex(i)));
            }
            return checkedNode(result);
        } else {
            return checkedNode(Node(Real(value)));
        }
    }

    template <class Value, size_t Count>
    static Node convertNode(std::array<Value, Count> const &value) {
        static_assert(Count == size_t(Node::size()), "Hermite derivative array has the wrong size");
        Node result;
        for (int i = 0; i < Node::size(); ++i) {
            result[i] = Real(value[size_t(i)]);
        }
        return checkedNode(result);
    }

    // Bernstein endpoint controls: b_i=sum_j binomial(i,j)/(degree)_j * h^j*f^(j).
    // Right endpoint derivatives acquire (-1)^j, with mirrored control indices.
    static auto const &controlWeights() {
        static auto const weights = [] {
            std::array<std::array<long double, jetWidth_>, jetWidth_> result{};
            for (size_t i = 0; i < jetWidth_; ++i) {
                result[i][0] = 1;
                for (size_t j = 1; j <= i; ++j) {
                    result[i][j] = result[i][j - 1] * (i - j + 1) / j / (width_ - j);
                }
            }
            return result;
        }();
        return weights;
    }

    template <class Scalar>
    static auto primal(Scalar const &value) {
        if constexpr (IsAutoExpand<Scalar>::value) {
            return value.value;
        } else {
            return value;
        }
    }

    template <class Scalar>
    Scalar evaluate(std::array<Scalar, Dimensions> const &point, Derivative const &derivative) const {
        using Coefficient = decltype(primal(point[0]));
        Shape cell{};
        std::array<Coefficient, Dimensions> steps{};
        std::array<Scalar, Dimensions> local{};
        std::array<bool, Dimensions> reflected{};
        bool zero = false;
        for (int axis = 0; axis < Dimensions; ++axis) {
            auto const coordinate = primal(point[axis]);
            auto const &grid = axes_[axis];
            if (grid.size() < 2 || nodes_.empty() || !std::isfinite(coordinate) ||
                coordinate < grid.front() || coordinate > grid.back()) {
                throw std::out_of_range("Hermite coordinate outside closed grid domain");
            }
            if constexpr (IsAutoExpand<Scalar>::value) {
                for (int i = 0; i < Scalar::size(); ++i) {
                    if (!std::isfinite(point[axis][i])) {
                        throw std::out_of_range("Hermite query expansion must be finite");
                    }
                }
            }
            auto const upper = std::upper_bound(grid.begin(), grid.end(), coordinate);
            cell[axis] = std::min(size_t(upper - grid.begin() - 1), grid.size() - 2);
            steps[axis] = Coefficient(grid[cell[axis] + 1]) - Coefficient(grid[cell[axis]]);
            local[axis] = (point[axis] - Coefficient(grid[cell[axis]])) / steps[axis];
            reflected[axis] = primal(local[axis]) > Coefficient(0.5);
            if (reflected[axis]) {
                local[axis] = (Coefficient(grid[cell[axis] + 1]) - point[axis]) / steps[axis];
            }
            zero = zero || derivative[axis] > size_t(kDegree);
        }
        if (zero) {
            return Scalar(0);
        }
        std::vector<Scalar> work(cellSize_);
        for (size_t flat = 0; flat < cellSize_; ++flat) {
            size_t index = flat;
            size_t nodeIndex = 0;
            size_t derivativeIndex = 0;
            size_t derivativeStride = 1;
            for (int axis = 0; axis < Dimensions; ++axis) {
                size_t const component = index % width_;
                index /= width_;
                nodeIndex += (cell[axis] + component / jetWidth_) * strides_[axis];
                derivativeIndex += (component % jetWidth_) * derivativeStride;
                derivativeStride *= jetWidth_;
            }
            work[flat] = Scalar(Coefficient(nodes_[nodeIndex][int(derivativeIndex)]));
        }
        auto const &weights = controlWeights();
        std::array<Coefficient, jetWidth_> inverseFactorial{};
        inverseFactorial[0] = 1;
        for (size_t j = 1; j < jetWidth_; ++j) {
            inverseFactorial[j] = inverseFactorial[j - 1] / Coefficient(j);
        }
        size_t count = cellSize_;
        for (int axis = 0; axis < Dimensions; ++axis) {
            // Keep the nearer endpoint's Taylor polynomial separate from the other
            // residuals. Adding tiny derivatives to a large value in a common
            // set of Bernstein controls would erase those derivatives.
            std::array<Scalar, jetWidth_> rightWeights{};
            size_t const q = derivative[axis];
            for (size_t j = 0; j < jetWidth_; ++j) {
                std::array<Coefficient, width_> control{};
                for (size_t i = j; i < jetWidth_; ++i) {
                    control[width_ - 1 - i] = Coefficient(j % 2 == 0 ? weights[i][j] : -weights[i][j]);
                }
                size_t degree = kDegree;
                for (size_t order = 0; order < q; ++order) {
                    for (size_t i = 0; i < degree; ++i) {
                        control[i] = (control[i + 1] - control[i]) * Coefficient(degree);
                    }
                    --degree;
                }
                std::array<Scalar, width_> basis{};
                for (size_t i = 0; i <= degree; ++i) {
                    basis[i] = Scalar(control[i]);
                }
                for (size_t level = degree; level > 0; --level) {
                    for (size_t i = 0; i < level; ++i) {
                        if constexpr (std::floating_point<Scalar>) {
                            basis[i] = std::lerp(basis[i], basis[i + 1], local[axis]);
                        } else {
                            basis[i] += local[axis] * (basis[i + 1] - basis[i]);
                        }
                    }
                }
                rightWeights[j] = basis[0];
            }
            count /= width_;
            for (size_t fiber = 0; fiber < count; ++fiber) {
                std::array<Scalar, width_> data{};
                for (size_t j = 0; j < jetWidth_; ++j) {
                    size_t const anchor = reflected[axis] ? jetWidth_ : 0;
                    size_t const opposite = reflected[axis] ? 0 : jetWidth_;
                    data[j] = work[fiber * width_ + anchor + j];
                    data[jetWidth_ + j] = work[fiber * width_ + opposite + j];
                    if (reflected[axis] && j % 2 != 0) {
                        data[j] = -data[j];
                        data[jetWidth_ + j] = -data[jetWidth_ + j];
                    }
                    for (size_t power = 0; power < j; ++power) {
                        data[j] *= steps[axis];
                        data[jetWidth_ + j] *= steps[axis];
                    }
                }
                if constexpr (std::floating_point<Scalar>) {
                    if (q < jetWidth_ && (local[axis] == 0 || local[axis] == 1)) {
                        work[fiber] = data[(local[axis] == 0 ? 0 : jetWidth_) + q];
                        continue;
                    }
                }
                Scalar value(0);
                for (size_t k = jetWidth_; k > q; --k) {
                    value = value * local[axis] + data[k - 1] * inverseFactorial[k - 1 - q];
                }
                for (size_t j = 0; j < jetWidth_; ++j) {
                    auto residual = data[jetWidth_ + j];
                    for (size_t k = j; k < jetWidth_; ++k) {
                        residual -= data[k] * inverseFactorial[k - j];
                    }
                    value += rightWeights[j] * residual;
                }
                work[fiber] = value;
            }
        }
        auto result = work[0];
        for (int axis = 0; axis < Dimensions; ++axis) {
            if (reflected[axis] && derivative[axis] % 2 != 0) {
                result = -result;
            }
            for (size_t q = 0; q < derivative[axis]; ++q) {
                result /= steps[axis];
            }
        }
        return result;
    }

public:
    HermiteInterpolator(Axes axes, std::vector<Node> nodes)
        : axes_(std::move(axes)), nodes_(std::move(nodes)) {
        if (validateAxes() != nodes_.size()) {
            throw std::invalid_argument("Hermite sample count does not match the grid");
        }
        for (auto const &value : nodes_) {
            checkedNode(value);
        }
    }

    template <class Function> requires std::invocable<Function &, Point const &>
    HermiteInterpolator(Axes axes, Function &&sampler) : axes_(std::move(axes)) {
        size_t const count = validateAxes();
        nodes_.reserve(count);
        for (size_t flat = 0; flat < count; ++flat) {
            Point point;
            for (int axis = 0; axis < Dimensions; ++axis) {
                point[axis] = axes_[axis][flat / strides_[axis] % shape_[axis]];
            }
            nodes_.push_back(convertNode(std::invoke(sampler, point)));
        }
    }

    HermiteInterpolator(std::vector<Real> axis, std::vector<Node> nodes) requires(Dimensions == 1)
        : HermiteInterpolator(Axes{std::move(axis)}, std::move(nodes)) {}

    template <class Function> requires(Dimensions == 1 && std::invocable<Function &, Real>)
    HermiteInterpolator(std::vector<Real> axis, Function &&sampler)
        : HermiteInterpolator(Axes{std::move(axis)}, [&](Point const &point) {
              return std::invoke(sampler, point[0]);
          }) {}

    static Axes uniformAxes(Point const &lower, Point const &upper, Shape const &shape) {
        Axes result;
        for (int axis = 0; axis < Dimensions; ++axis) {
            if (shape[axis] < 2 || !std::isfinite(lower[axis]) || !std::isfinite(upper[axis]) ||
                !(lower[axis] < upper[axis])) {
                throw std::invalid_argument("Hermite uniform grid needs finite increasing bounds and two nodes per axis");
            }
            result[axis].resize(shape[axis]);
            for (size_t i = 0; i < shape[axis]; ++i) {
                result[axis][i] = std::lerp(lower[axis], upper[axis], Real(i) / Real(shape[axis] - 1));
            }
        }
        return result;
    }

    template <class Function> requires std::invocable<Function &, Point const &>
    HermiteInterpolator(Function &&sampler, Point const &lower, Point const &upper, Shape const &shape)
        : HermiteInterpolator(uniformAxes(lower, upper, shape), std::forward<Function>(sampler)) {}

    template <class Function> requires(Dimensions == 1 && std::invocable<Function &, Real>)
    HermiteInterpolator(Function &&sampler, Real lower, Real upper, size_t count)
        : HermiteInterpolator(uniformAxes({lower}, {upper}, {count})[0], std::forward<Function>(sampler)) {}

    template <class Function>
    static HermiteInterpolator fromFunction(Axes axes, Function &&function) {
        return HermiteInterpolator(std::move(axes), [&](Point const &point) {
            std::array<Node, Dimensions> arguments;
            for (int axis = 0; axis < Dimensions; ++axis) {
                arguments[axis] = Node::variable(point[axis], axis);
            }
            return std::invoke(function, arguments);
        });
    }

    template <class Function>
    static HermiteInterpolator fromFunction(std::vector<Real> axis, Function &&function) requires(Dimensions == 1) {
        return fromFunction(Axes{std::move(axis)}, [&](std::array<Node, 1> const &arguments) {
            return std::invoke(function, arguments[0]);
        });
    }

    template <class Function>
    static HermiteInterpolator fromFunction(Function &&function, Point const &lower,
        Point const &upper, Shape const &shape) {
        return fromFunction(uniformAxes(lower, upper, shape), std::forward<Function>(function));
    }

    template <class Function>
    static HermiteInterpolator fromFunction(Function &&function, Real lower, Real upper, size_t count)
        requires(Dimensions == 1) {
        return fromFunction(uniformAxes({lower}, {upper}, {count})[0], std::forward<Function>(function));
    }

    Axes const &axes() const { return axes_; }
    Shape const &shape() const { return shape_; }
    size_t size() const { return nodes_.size(); }

    Node const &node(Shape const &index) const {
        size_t flat = 0;
        for (int axis = 0; axis < Dimensions; ++axis) {
            if (index[axis] >= shape_[axis]) {
                throw std::out_of_range("Hermite node index outside grid");
            }
            flat += index[axis] * strides_[axis];
        }
        if (flat >= nodes_.size()) {
            throw std::out_of_range("Hermite node index outside grid");
        }
        return nodes_[flat];
    }

    bool contains(Point const &point) const {
        for (int axis = 0; axis < Dimensions; ++axis) {
            if (axes_[axis].empty() || nodes_.empty() || !std::isfinite(point[axis]) ||
                point[axis] < axes_[axis].front() || point[axis] > axes_[axis].back()) {
                return false;
            }
        }
        return true;
    }

    bool contains(Real point) const requires(Dimensions == 1) { return contains(Point{point}); }

    Real operator()(Point const &point, Derivative const &derivative = {}) const {
        std::array<long double, Dimensions> work;
        for (int axis = 0; axis < Dimensions; ++axis) {
            work[axis] = point[axis];
        }
        return Real(evaluate(work, derivative));
    }

    Real operator()(Real point, size_t derivative = 0) const requires(Dimensions == 1) {
        return (*this)(Point{point}, Derivative{derivative});
    }

    template <class Expansion> requires(IsAutoExpand<Expansion>::value &&
        std::same_as<typename Expansion::ValueType, Real>)
    Expansion operator()(std::array<Expansion, Dimensions> const &point, Derivative const &derivative = {}) const {
        return evaluate(point, derivative);
    }

    template <class Expansion> requires(Dimensions == 1 && IsAutoExpand<Expansion>::value &&
        std::same_as<typename Expansion::ValueType, Real>)
    Expansion operator()(Expansion const &point, size_t derivative = 0) const {
        return (*this)(std::array<Expansion, 1>{point}, Derivative{derivative});
    }

    friend std::ostream &operator<<(std::ostream &stream, HermiteInterpolator const &table) {
        stream << "HermiteInterpolator{dimensions=" << Dimensions << ", derivativeOrder=" << DerivativeOrder
               << ", degree=" << kDegree << ", shape=";
        detail::writeSequence(stream, table.shape_);
        stream << ", axes=";
        detail::writeSequence(stream, table.axes_);
        stream << ", nodes=";
        detail::writeSequence(stream, table.nodes_);
        return stream << '}';
    }
};

} // namespace mathlib
