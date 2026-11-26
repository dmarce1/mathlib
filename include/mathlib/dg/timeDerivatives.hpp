#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <ostream>
#include <stddef.h>
#include <tuple>
#include <type_traits>
#include <utility>

#include "mathlib/dg/timeExpression.hpp"

namespace mathlib::dg {

namespace detail {

template <typename Pointer, typename Scalar>
concept TimePointer = std::same_as<std::remove_cvref_t<Pointer>, Scalar *> || std::same_as<std::remove_cvref_t<Pointer>, Scalar const *>;

} // namespace detail

/// Time derivatives of u'=rhs(u,t). The templated RHS is recorded once;
/// every evaluation reuses its graph, with independent states in contiguous lanes.
template <std::floating_point Scalar, int order, size_t stateSize, size_t batchSize = 1>
    requires(order >= 0 && stateSize > 0)
class TimeDerivativeOperator {
  public:
    using Expression = TimeExpression<Scalar, order, batchSize>;
    using State = std::array<Scalar, stateSize>;
    using DerivativeArray = std::array<State, order + 1>;

    template <typename Rhs>
        requires std::invocable<Rhs, std::array<Expression, stateSize> const &, Expression>
    explicit TimeDerivativeOperator(Rhs &&rhs) {
        std::array<Expression, stateSize> state{};
        for (size_t component = 0; component < stateSize; ++component) {
            state[component] = graph_.variable();
            stateNodes_[component] = graph_.importExpression(state[component]);
        }
        auto time = graph_.variable();
        timeNode_ = graph_.importExpression(time);
        auto result = std::invoke(std::forward<Rhs>(rhs), std::as_const(state), time);
        static_assert(std::tuple_size_v<decltype(result)> == stateSize, "The RHS must return one entry per state component");
        for (size_t component = 0; component < stateSize; ++component) {
            rhsNodes_[component] = graph_.importExpression(Expression(result[component]));
        }
    }

    /// Input[component*batchSize+lane]; output[(degree*stateSize+component)*
    /// batchSize+lane] = u_component^(degree)/degree!. Time is shared by all lanes.
    /// Input and output buffers must be disjoint.
    /// A zero batch permits null pointers and performs no work.
    void taylorCoefficients(Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Scalar time = Scalar(0)) {
        evaluate(initialState, output, nullptr, time);
    }

    /// Each lane has its own expansion time. Initial state, times, and output
    /// buffers must be disjoint. Pointer deduction keeps integer
    /// time literals, including zero, unambiguous with the shared-time overload.
    template <typename Times>
        requires detail::TimePointer<Times, Scalar>
    void taylorCoefficients(Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Times times) {
        evaluate(initialState, output, times, Scalar(0));
    }

    /// Same layout as taylorCoefficients(), returning raw derivatives.
    void operator()(Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Scalar time = Scalar(0)) {
        taylorCoefficients(initialState, output, time);
        multiplyFactorials(output);
    }

    template <typename Times>
        requires detail::TimePointer<Times, Scalar>
    void operator()(Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Times times) {
        taylorCoefficients(initialState, output, times);
        multiplyFactorials(output);
    }

    /// Single-state convenience; exactly the same pointer kernel with one lane.
    DerivativeArray taylorCoefficients(State const &initialState, Scalar time = Scalar(0))
        requires(batchSize == 1)
    {
        std::array<Scalar, (order + 1) * stateSize> output{};
        taylorCoefficients(initialState.data(), output.data(), time);
        return pack(output);
    }

    DerivativeArray operator()(State const &initialState, Scalar time = Scalar(0))
        requires(batchSize == 1)
    {
        std::array<Scalar, (order + 1) * stateSize> output{};
        (*this)(initialState.data(), output.data(), time);
        return pack(output);
    }

    size_t nodeCount() const { return graph_.nodeCount(); }

  private:
    detail::TaylorGraph<Scalar, order, batchSize> graph_;
    std::array<size_t, stateSize> stateNodes_{};
    std::array<size_t, stateSize> rhsNodes_{};
    size_t timeNode_{};

    void evaluate(Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Scalar const *times, Scalar sharedTime) {
        if constexpr (batchSize == 0) {
            return;
        }
        graph_.resetCoefficients();
        for (size_t component = 0; component < stateSize; ++component) {
            std::copy_n(initialState + component * batchSize, batchSize, graph_.coefficientData(stateNodes_[component], 0));
        }
        auto *timeCoefficients = graph_.coefficientData(timeNode_, 0);
        if (times != nullptr) {
            std::copy_n(times, batchSize, timeCoefficients);
        } else {
            std::fill_n(timeCoefficients, batchSize, sharedTime);
        }
        if constexpr (order > 0) {
            graph_.setCoefficient(timeNode_, 1, Scalar(1));
        }
        for (size_t component = 0; component < stateSize; ++component) {
            std::copy_n(graph_.coefficientData(stateNodes_[component], 0), batchSize, output + component * batchSize);
        }
        for (int degree = 0; degree < order; ++degree) {
            graph_.evaluateCoefficient(degree);
            // Finish every RHS component before assigning any next state coefficient.
            for (size_t component = 0; component < stateSize; ++component) {
                auto const *rhs = graph_.coefficientData(rhsNodes_[component], degree);
                auto *next = graph_.coefficientData(stateNodes_[component], degree + 1);
                auto *destination = output + ((degree + 1) * stateSize + component) * batchSize;
                detail::transformTimeLanes<Scalar, batchSize>(next, [&](auto value) { return value / Scalar(degree + 1); }, rhs);
                std::copy_n(next, batchSize, destination);
            }
        }
    }

    static void multiplyFactorials(Scalar *output) {
        if constexpr (batchSize == 0) {
            return;
        }
        Scalar factorial = Scalar(1);
        for (int degree = 2; degree <= order; ++degree) {
            factorial *= Scalar(degree);
            auto *destination = output + degree * stateSize * batchSize;
            for (size_t component = 0; component < stateSize; ++component) {
                auto *coefficient = destination + component * batchSize;
                detail::transformTimeLanes<Scalar, batchSize>(coefficient, [&](auto value) { return value * factorial; }, coefficient);
            }
        }
    }

    static DerivativeArray pack(std::array<Scalar, (order + 1) * stateSize> const &flat) {
        DerivativeArray result{};
        for (int degree = 0; degree <= order; ++degree) {
            for (size_t component = 0; component < stateSize; ++component) {
                result[degree][component] = flat[degree * stateSize + component];
            }
        }
        return result;
    }
};

template <std::floating_point Scalar, int order, size_t stateSize, size_t batchSize>
    requires(order >= 0 && stateSize > 0)
std::ostream &operator<<(std::ostream &stream, TimeDerivativeOperator<Scalar, order, stateSize, batchSize> const &operation) {
    return stream << "TimeDerivativeOperator{order=" << order << ", stateSize=" << stateSize << ", batchSize=" << batchSize
                  << ", nodeCount=" << operation.nodeCount() << '}';
}

/// Convenience evaluation for a vector ODE. Retain a TimeDerivativeOperator
/// instead when evaluating the same RHS at many states/times.
template <int order, typename Rhs, std::floating_point Scalar, size_t stateSize>
    requires(order >= 0 && stateSize > 0)
auto timeDerivatives(Rhs &&rhs, std::array<Scalar, stateSize> const &initialState, Scalar time = Scalar(0)) {
    TimeDerivativeOperator<Scalar, order, stateSize> operation{std::forward<Rhs>(rhs)};
    return operation(initialState, time);
}

/// Independent scalar ODEs with a common time: output[degree*batchSize+lane].
/// Input and output buffers must be disjoint.
template <int order, size_t batchSize = 1, typename Rhs, std::floating_point Scalar>
    requires(order >= 0)
void timeDerivatives(Rhs &&rhs, Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Scalar time = Scalar(0)) {
    if constexpr (batchSize == 0) {
        return;
    }
    auto vectorRhs = [&rhs](auto const &state, auto timeValue) { return std::array{std::invoke(rhs, state[0], timeValue)}; };
    TimeDerivativeOperator<Scalar, order, 1, batchSize> operation{vectorRhs};
    operation(initialState, output, time);
}

/// Per-lane times; initial state, times, and output buffers must be disjoint.
template <int order, size_t batchSize = 1, typename Rhs, std::floating_point Scalar, typename Times>
    requires(order >= 0 && detail::TimePointer<Times, Scalar>)
void timeDerivatives(Rhs &&rhs, Scalar const *MATHLIB_DG_RESTRICT initialState, Scalar *MATHLIB_DG_RESTRICT output, Times times) {
    if constexpr (batchSize == 0) {
        return;
    }
    auto vectorRhs = [&rhs](auto const &state, auto timeValue) { return std::array{std::invoke(rhs, state[0], timeValue)}; };
    TimeDerivativeOperator<Scalar, order, 1, batchSize> operation{vectorRhs};
    operation(initialState, output, times);
}

/// Scalar ODE convenience: rhs(value,time) -> value; result[n] = u^(n)(t).
template <int order, typename Rhs, std::floating_point Scalar>
    requires(order >= 0)
auto timeDerivatives(Rhs &&rhs, Scalar initialState, Scalar time = Scalar(0)) {
    std::array<Scalar, order + 1> result{};
    timeDerivatives<order>(std::forward<Rhs>(rhs), &initialState, result.data(), time);
    return result;
}

/// Raw derivatives of f(t) for each time. Output[degree*batchSize+lane].
/// Time and output buffers must be disjoint. Recording is shared across lanes.
/// A zero batch permits null pointers.
template <int order, size_t batchSize = 1, typename Function, std::floating_point Scalar>
    requires(order >= 0)
void derivatives(Function &&function, Scalar const *MATHLIB_DG_RESTRICT times, Scalar *MATHLIB_DG_RESTRICT output) {
    if constexpr (batchSize == 0) {
        return;
    }
    detail::TaylorGraph<Scalar, order, batchSize> graph;
    auto argument = graph.variable();
    auto argumentNode = graph.importExpression(argument);
    auto expression = std::invoke(std::forward<Function>(function), argument);
    auto outputNode = graph.importExpression(TimeExpression<Scalar, order, batchSize>(expression));
    graph.resetCoefficients();
    std::copy_n(times, batchSize, graph.coefficientData(argumentNode, 0));
    if constexpr (order > 0) {
        graph.setCoefficient(argumentNode, 1, Scalar(1));
    }
    Scalar factorial = Scalar(1);
    for (int degree = 0; degree <= order; ++degree) {
        graph.evaluateCoefficient(degree);
        if (degree > 0) {
            factorial *= Scalar(degree);
        }
        auto const *coefficient = graph.coefficientData(outputNode, degree);
        detail::transformTimeLanes<Scalar, batchSize>(output + degree * batchSize, [&](auto value) { return factorial * value; }, coefficient);
    }
}

/// Single-time convenience, using the same pointer kernel with one lane.
template <int order, typename Function, std::floating_point Scalar>
    requires(order >= 0)
auto derivatives(Function &&function, Scalar time) {
    std::array<Scalar, order + 1> result{};
    derivatives<order>(std::forward<Function>(function), &time, result.data());
    return result;
}

} // namespace mathlib::dg
