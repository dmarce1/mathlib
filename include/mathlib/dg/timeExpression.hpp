#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <ostream>
#include <stddef.h>
#include <stdexcept>
#include <vector>

#include "mathlib/dg/compiler.hpp"
#include "mathlib/dg/simdVector.hpp"

namespace mathlib::dg {

template <std::floating_point Scalar, int order, size_t batchSize = 1>
    requires(order >= 0)
class TimeExpression;

namespace detail {

// A graph coefficient keeps its public scalar lane storage. Evaluate full
// native packs in place, then only the remaining real lanes; no padded
// values can introduce a spurious division or elementary-function domain.
template <std::floating_point Scalar, size_t lanes, typename Function, typename... Inputs>
void transformTimeLanes(Scalar *output, Function const &function, Inputs... input) {
    size_t lane = 0;
    if constexpr ((std::same_as<Scalar, float> || std::same_as<Scalar, double>) && lanes > 1) {
        using Vector = SimdVector<Scalar>;
        for (; lane < lanes / Vector::size * Vector::size; lane += Vector::size) {
            function(Vector::load(input + lane)...).store(output + lane);
        }
    }
    MATHLIB_DG_IVDEP
    for (; lane < lanes; ++lane) {
        output[lane] = function(input[lane]...);
    }
}

enum class TimeOperation {
    constant,
    variable,
    add,
    subtract,
    multiply,
    divide,
    negate,
    scale,
    exponential,
    logarithm,
    sine,
    cosine,
    squareRoot,
    realPower
};

template <std::floating_point Scalar, int order, size_t batchSize = 1>
    requires(order >= 0)
class TaylorGraph;

struct TimeExpressionAccess;

} // namespace detail

/// A lightweight handle used to record a Taylor expression graph.
/// Scalar constants have no graph until used with a recorded variable.
/// Handles must not outlive their graph or survive moving it. Persist node IDs
/// after recording, allowing the graph itself to be copied or moved safely.
template <std::floating_point Scalar, int order, size_t batchSize>
    requires(order >= 0)
class TimeExpression {
  public:
    TimeExpression() = default;
    TimeExpression(Scalar value) : constantValue_(value) {}

    TimeExpression &operator+=(TimeExpression right) { return *this = *this + right; }
    TimeExpression &operator-=(TimeExpression right) { return *this = *this - right; }
    TimeExpression &operator*=(TimeExpression right) { return *this = *this * right; }
    TimeExpression &operator/=(TimeExpression right) { return *this = *this / right; }

    friend TimeExpression operator+(TimeExpression left, TimeExpression right) { return binary(detail::TimeOperation::add, left, right); }
    friend TimeExpression operator-(TimeExpression left, TimeExpression right) { return binary(detail::TimeOperation::subtract, left, right); }
    friend TimeExpression operator*(TimeExpression left, TimeExpression right) { return binary(detail::TimeOperation::multiply, left, right); }
    friend TimeExpression operator/(TimeExpression left, TimeExpression right) { return binary(detail::TimeOperation::divide, left, right); }
    friend TimeExpression operator-(TimeExpression argument) { return unary(detail::TimeOperation::negate, argument); }
    friend TimeExpression operator+(TimeExpression argument) { return argument; }

    friend std::ostream &operator<<(std::ostream &stream, TimeExpression const &expression) {
        if (expression.graph_ == nullptr) {
            return stream << "TimeExpression{constant=" << expression.constantValue_ << '}';
        }
        return stream << "TimeExpression{node=" << expression.nodeId_ << '}';
    }

  private:
    using Graph = detail::TaylorGraph<Scalar, order, batchSize>;
    Graph *graph_ = nullptr;
    size_t nodeId_ = 0;
    Scalar constantValue_ = Scalar(0);

    TimeExpression(Graph *graph, size_t nodeId) : graph_(graph), nodeId_(nodeId) {}
    static TimeExpression binary(detail::TimeOperation operation, TimeExpression left, TimeExpression right);
    static TimeExpression unary(detail::TimeOperation operation, TimeExpression argument, Scalar parameter = Scalar(0));

    friend Graph;
    friend struct detail::TimeExpressionAccess;
};

namespace detail {

/// A reusable topologically ordered tape. Every node stores normalized Taylor
/// coefficients a[n] = a^(n)(t0) / n!. Batched storage is reused between
/// evaluations. Internal callers supply valid node IDs and degrees in [0, order].
template <std::floating_point Scalar, int order, size_t batchSize>
    requires(order >= 0)
class TaylorGraph {
  public:
    using Expression = TimeExpression<Scalar, order, batchSize>;

    Expression variable() {
        auto const id = append(TimeOperation::variable);
        return Expression(this, id);
    }

    size_t importExpression(Expression expression) {
        if (expression.graph_ == nullptr) {
            return append(TimeOperation::constant, 0, 0, expression.constantValue_);
        }
        if (expression.graph_ != this) {
            throw std::invalid_argument("Taylor expressions belong to different graphs");
        }
        return expression.nodeId_;
    }

    // Fixed-size lane blocks are allocated with the graph at recording.
    // Repeated evaluation never resizes or allocates coefficient storage.
    void resetCoefficients() {
        for (auto &node : nodes_) {
            node.coefficients.fill(Scalar(0));
        }
        for (auto &companion : companions_) {
            companion.fill(Scalar(0));
        }
    }

    Scalar *coefficientData(size_t id, int degree) { return nodes_[id].coefficients.data() + degree * batchSize; }

    Scalar const *coefficientData(size_t id, int degree) const { return nodes_[id].coefficients.data() + degree * batchSize; }

    void setCoefficient(size_t id, int degree, Scalar value) { std::fill_n(coefficientData(id, degree), batchSize, value); }

    Scalar coefficient(size_t id, int degree) const { return *coefficientData(id, degree); }

    size_t nodeCount() const { return nodes_.size(); }

    /// Evaluate one coefficient for every lane in topological order. Advance
    /// consecutive degrees, assigning ODE state coefficients between sweeps.
    /// Lanes are independent, contiguous, and innermost in convolution loops.
    void evaluateCoefficient(int degree) {
        constexpr auto lanes = batchSize;
        auto const offset = static_cast<size_t>(degree) * lanes;
        for (size_t id = 0; id < nodes_.size(); ++id) {
            auto const &node = nodes_[id];
            using enum TimeOperation;
            if (node.operation == variable) {
                continue;
            }
            auto *result = coefficientData(id, 0);
            auto *current = result + offset;
            if (node.operation == constant) {
                std::fill_n(current, lanes, degree == 0 ? node.parameter : Scalar(0));
                continue;
            }
            auto const *left = coefficientData(node.left, 0);
            auto const *right = coefficientData(node.right, 0);
            switch (node.operation) {
            case add:
                transformTimeLanes<Scalar, lanes>(current, [](auto a, auto b) { return a + b; }, left + offset, right + offset);
                break;
            case subtract:
                transformTimeLanes<Scalar, lanes>(current, [](auto a, auto b) { return a - b; }, left + offset, right + offset);
                break;
            case negate:
                transformTimeLanes<Scalar, lanes>(current, [](auto value) { return -value; }, left + offset);
                break;
            case scale:
                transformTimeLanes<Scalar, lanes>(current, [&](auto value) { return node.parameter * value; }, left + offset);
                break;
            case multiply:
                std::fill_n(current, lanes, Scalar(0));
                for (int j = 0; j <= degree; ++j) {
                    transformTimeLanes<Scalar, lanes>(
                        current, [](auto sum, auto a, auto b) { return sum + a * b; }, current, left + j * lanes, right + (degree - j) * lanes);
                }
                break;
            case divide:
                if (degree == 0) {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        requireNonzero(right[lane]);
                    }
                }
                std::copy_n(left + offset, lanes, current);
                for (int j = 1; j <= degree; ++j) {
                    transformTimeLanes<Scalar, lanes>(
                        current, [](auto sum, auto a, auto b) { return sum - a * b; }, current, right + j * lanes, result + (degree - j) * lanes);
                }
                transformTimeLanes<Scalar, lanes>(current, [](auto value, auto divisor) { return value / divisor; }, current, right);
                break;
            case exponential:
                if (degree == 0) {
                    transformTimeLanes<Scalar, lanes>(
                        current,
                        [](auto value) {
                            using std::exp;
                            return exp(value);
                        },
                        left);
                } else {
                    std::fill_n(current, lanes, Scalar(0));
                    for (int j = 1; j <= degree; ++j) {
                        transformTimeLanes<Scalar, lanes>(
                            current, [&](auto sum, auto a, auto b) { return sum + Scalar(j) * a * b; }, current, left + j * lanes,
                            result + (degree - j) * lanes);
                    }
                    transformTimeLanes<Scalar, lanes>(current, [&](auto value) { return value / Scalar(degree); }, current);
                }
                break;
            case logarithm:
                if (degree == 0) {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        requirePositive(left[lane], "A real Taylor logarithm requires a positive constant term");
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current,
                        [](auto value) {
                            using std::log;
                            return log(value);
                        },
                        left);
                } else {
                    transformTimeLanes<Scalar, lanes>(current, [&](auto value) { return Scalar(degree) * value; }, left + offset);
                    for (int j = 1; j < degree; ++j) {
                        transformTimeLanes<Scalar, lanes>(
                            current, [&](auto sum, auto a, auto b) { return sum - Scalar(j) * a * b; }, current, result + j * lanes,
                            left + (degree - j) * lanes);
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current, [&](auto value, auto divisor) { return value / (Scalar(degree) * divisor); }, current, left);
                }
                break;
            case sine:
            case cosine: {
                auto *companion = companions_[node.companionIndex].data();
                auto *sineCoefficients = node.operation == sine ? result : companion;
                auto *cosineCoefficients = node.operation == cosine ? result : companion;
                if (degree == 0) {
                    transformTimeLanes<Scalar, lanes>(
                        sineCoefficients,
                        [](auto value) {
                            using std::sin;
                            return sin(value);
                        },
                        left);
                    transformTimeLanes<Scalar, lanes>(
                        cosineCoefficients,
                        [](auto value) {
                            using std::cos;
                            return cos(value);
                        },
                        left);
                } else {
                    std::fill_n(sineCoefficients + offset, lanes, Scalar(0));
                    std::fill_n(cosineCoefficients + offset, lanes, Scalar(0));
                    for (int j = 1; j <= degree; ++j) {
                        transformTimeLanes<Scalar, lanes>(
                            sineCoefficients + offset, [&](auto sum, auto a, auto b) { return sum + Scalar(j) * a * b; }, sineCoefficients + offset,
                            left + j * lanes, cosineCoefficients + (degree - j) * lanes);
                        transformTimeLanes<Scalar, lanes>(
                            cosineCoefficients + offset, [&](auto sum, auto a, auto b) { return sum - Scalar(j) * a * b; },
                            cosineCoefficients + offset, left + j * lanes, sineCoefficients + (degree - j) * lanes);
                    }
                    transformTimeLanes<Scalar, lanes>(
                        sineCoefficients + offset, [&](auto value) { return value / Scalar(degree); }, sineCoefficients + offset);
                    transformTimeLanes<Scalar, lanes>(
                        cosineCoefficients + offset, [&](auto value) { return value / Scalar(degree); }, cosineCoefficients + offset);
                }
                break;
            }
            case squareRoot:
                if (degree == 0) {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        if (!(left[lane] >= Scalar(0))) {
                            throw std::domain_error("A real Taylor square root requires a nonnegative constant term");
                        }
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current,
                        [](auto value) {
                            using std::sqrt;
                            return sqrt(value);
                        },
                        left);
                } else {
                    if (degree == 1) {
                        for (size_t lane = 0; lane < lanes; ++lane) {
                            if (result[lane] == Scalar(0)) {
                                throw std::domain_error("Taylor square-root derivatives require a positive constant term");
                            }
                        }
                    }
                    std::copy_n(left + offset, lanes, current);
                    for (int j = 1; j < degree; ++j) {
                        transformTimeLanes<Scalar, lanes>(
                            current, [](auto sum, auto a, auto b) { return sum - a * b; }, current, result + j * lanes,
                            result + (degree - j) * lanes);
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current, [](auto value, auto divisor) { return value / (Scalar(2) * divisor); }, current, result);
                }
                break;
            case realPower:
                if (degree == 0) {
                    for (size_t lane = 0; lane < lanes; ++lane) {
                        requirePositive(left[lane], "A real Taylor power requires a positive constant term");
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current,
                        [&](auto value) {
                            using std::pow;
                            return pow(value, node.parameter);
                        },
                        left);
                } else {
                    std::fill_n(current, lanes, Scalar(0));
                    for (int j = 1; j <= degree; ++j) {
                        Scalar const factor = (node.parameter + Scalar(1)) * Scalar(j) - Scalar(degree);
                        transformTimeLanes<Scalar, lanes>(
                            current, [&](auto sum, auto a, auto b) { return sum + factor * a * b; }, current, left + j * lanes,
                            result + (degree - j) * lanes);
                    }
                    transformTimeLanes<Scalar, lanes>(
                        current, [&](auto value, auto divisor) { return value / (Scalar(degree) * divisor); }, current, left);
                }
                break;
            case constant:
            case variable:
                break;
            }
        }
    }

  private:
    struct Node {
        TimeOperation operation;
        size_t left;
        size_t right;
        Scalar parameter;
        size_t companionIndex = 0;
        std::array<Scalar, (order + 1) * batchSize> coefficients{};
    };

    std::vector<Node> nodes_;
    std::vector<std::array<Scalar, (order + 1) * batchSize>> companions_;

    static void requireNonzero(Scalar value) {
        if (value == Scalar(0)) {
            throw std::domain_error("Taylor division requires a nonzero denominator constant term");
        }
    }

    static void requirePositive(Scalar value, char const *message) {
        if (!(value > Scalar(0))) {
            throw std::domain_error(message);
        }
    }

    size_t append(TimeOperation operation, size_t left = 0, size_t right = 0, Scalar parameter = Scalar(0)) {
        auto const id = nodes_.size();
        nodes_.push_back(Node{operation, left, right, parameter});
        if constexpr (batchSize > 0) {
            if (operation == TimeOperation::constant) {
                std::fill_n(nodes_.back().coefficients.data(), batchSize, parameter);
            }
        }
        if (operation == TimeOperation::sine || operation == TimeOperation::cosine) {
            nodes_.back().companionIndex = companions_.size();
            companions_.push_back({});
        }
        return id;
    }

    friend Expression;
};

struct TimeExpressionAccess {
    template <std::floating_point Scalar, int order, size_t batchSize>
    static TimeExpression<Scalar, order, batchSize> unary(TimeOperation operation, TimeExpression<Scalar, order, batchSize> argument,
                                                          Scalar parameter = Scalar(0)) {
        return TimeExpression<Scalar, order, batchSize>::unary(operation, argument, parameter);
    }
};

} // namespace detail

template <std::floating_point Scalar, int order, size_t batchSize>
    requires(order >= 0)
TimeExpression<Scalar, order, batchSize> TimeExpression<Scalar, order, batchSize>::binary(detail::TimeOperation operation, TimeExpression left,
                                                                                          TimeExpression right) {
    using enum detail::TimeOperation;
    if (left.graph_ == nullptr && right.graph_ == nullptr) {
        Scalar const a = left.constantValue_, b = right.constantValue_;
        switch (operation) {
        case add:
            return TimeExpression(a + b);
        case subtract:
            return TimeExpression(a - b);
        case multiply:
            return TimeExpression(a * b);
        case divide:
            Graph::requireNonzero(b);
            return TimeExpression(a / b);
        default:
            throw std::logic_error("Unsupported binary Taylor operation");
        }
    }
    auto *graph = left.graph_ != nullptr ? left.graph_ : right.graph_;
    if ((left.graph_ != nullptr && left.graph_ != graph) || (right.graph_ != nullptr && right.graph_ != graph)) {
        throw std::invalid_argument("Taylor expressions belong to different graphs");
    }
    if (operation == add) {
        if (left.graph_ == nullptr && left.constantValue_ == Scalar(0)) {
            return right;
        }
        if (right.graph_ == nullptr && right.constantValue_ == Scalar(0)) {
            return left;
        }
    }
    if (operation == subtract) {
        if (right.graph_ == nullptr && right.constantValue_ == Scalar(0)) {
            return left;
        }
        if (left.graph_ == nullptr && left.constantValue_ == Scalar(0)) {
            return -right;
        }
    }
    if (operation == multiply && (left.graph_ == nullptr || right.graph_ == nullptr)) {
        auto const expression = left.graph_ == nullptr ? right : left;
        Scalar const factor = left.graph_ == nullptr ? left.constantValue_ : right.constantValue_;
        if (factor == Scalar(1)) {
            return expression;
        }
        return TimeExpression(graph, graph->append(scale, expression.nodeId_, 0, factor));
    }
    if (operation == divide && right.graph_ == nullptr) {
        Graph::requireNonzero(right.constantValue_);
        if (right.constantValue_ == Scalar(1)) {
            return left;
        }
        return TimeExpression(graph, graph->append(scale, left.nodeId_, 0, Scalar(1) / right.constantValue_));
    }
    auto const leftId = graph->importExpression(left);
    auto const rightId = graph->importExpression(right);
    return TimeExpression(graph, graph->append(operation, leftId, rightId));
}

template <std::floating_point Scalar, int order, size_t batchSize>
    requires(order >= 0)
TimeExpression<Scalar, order, batchSize> TimeExpression<Scalar, order, batchSize>::unary(detail::TimeOperation operation, TimeExpression argument,
                                                                                         Scalar parameter) {
    using enum detail::TimeOperation;
    if (argument.graph_ == nullptr) {
        Scalar const value = argument.constantValue_;
        switch (operation) {
        case negate:
            return TimeExpression(-value);
        case exponential:
            return TimeExpression(std::exp(value));
        case logarithm:
            Graph::requirePositive(value, "A real Taylor logarithm requires a positive constant term");
            return TimeExpression(std::log(value));
        case sine:
            return TimeExpression(std::sin(value));
        case cosine:
            return TimeExpression(std::cos(value));
        case squareRoot:
            if (!(value >= Scalar(0))) {
                throw std::domain_error("A real Taylor square root requires a "
                                        "nonnegative constant term");
            }
            return TimeExpression(std::sqrt(value));
        case realPower:
            Graph::requirePositive(value, "A real Taylor power requires a positive constant term");
            return TimeExpression(std::pow(value, parameter));
        default:
            throw std::logic_error("Unsupported unary Taylor operation");
        }
    }
    return TimeExpression(argument.graph_, argument.graph_->append(operation, argument.nodeId_, 0, parameter));
}

template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> exp(TimeExpression<Scalar, order, batchSize> argument) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::exponential, argument);
}

template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> log(TimeExpression<Scalar, order, batchSize> argument) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::logarithm, argument);
}

template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> sin(TimeExpression<Scalar, order, batchSize> argument) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::sine, argument);
}

template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> cos(TimeExpression<Scalar, order, batchSize> argument) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::cosine, argument);
}

template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> sqrt(TimeExpression<Scalar, order, batchSize> argument) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::squareRoot, argument);
}

/// Integer powers use products, permitting zero and negative base values.
template <std::floating_point Scalar, int order, size_t batchSize>
TimeExpression<Scalar, order, batchSize> pow(TimeExpression<Scalar, order, batchSize> argument, int exponent) {
    using Expression = TimeExpression<Scalar, order, batchSize>;
    bool const negative = exponent < 0;
    unsigned int remaining = negative ? static_cast<unsigned int>(-(exponent + 1)) + 1u : static_cast<unsigned int>(exponent);
    Expression result(Scalar(1));
    while (remaining != 0) {
        if ((remaining & 1u) != 0) {
            result *= argument;
        }
        remaining >>= 1u;
        if (remaining != 0) {
            argument *= argument;
        }
    }
    return negative ? Expression(Scalar(1)) / result : result;
}

/// A real exponent uses the coefficient recurrence from a y' = exponent y a'.
/// Its real-valued expansion requires a positive base constant coefficient.
template <std::floating_point Scalar, int order, size_t batchSize, std::floating_point Exponent>
TimeExpression<Scalar, order, batchSize> pow(TimeExpression<Scalar, order, batchSize> argument, Exponent exponent) {
    return detail::TimeExpressionAccess::unary(detail::TimeOperation::realPower, argument, static_cast<Scalar>(exponent));
}

} // namespace mathlib::dg
