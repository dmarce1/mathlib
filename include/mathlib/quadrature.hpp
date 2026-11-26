// Adapted from Dominic Marcello's neural-network-fun/quadrature.hpp.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <numbers>
#include <ostream>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mathlib/dg/legendre.hpp>
#include <mathlib/dg/quadrature.hpp>
#include <mathlib/format.hpp>

namespace mathlib {

using std::size_t;

template <std::floating_point Real, size_t NodeCount>
using QuadratureRule = dg::QuadratureRule<Real, NodeCount>;

// Canonical alias: DG transforms and public quadrature share exactly one rule.
using dg::gaussLegendre;

template <std::floating_point Real, size_t N, typename Function>
auto applyQuadrature(QuadratureRule<Real, N> const &rule, Function &&function) {
    auto result = rule.weights[0] * std::invoke(function, rule.points[0]);
    for (size_t i = 1; i < N; ++i) {
        result += rule.weights[i] * std::invoke(function, rule.points[i]);
    }
    return result;
}

namespace numeric_detail {

// Implicit shifted QL on a symmetric tridiagonal Jacobi matrix. Propagate only
// Q^T e_0, whose squared entries determine the Gaussian quadrature weights.
// This avoids polynomial coefficient root finding and Vandermonde inversion.
template <std::floating_point Real, size_t N>
QuadratureRule<Real, N> gaussianFromRecurrence(std::array<long double, N> diagonal,
                                              std::array<long double, N> offDiagonal, long double zerothMoment) {
    static_assert(N > 0);
    if (!std::isfinite(zerothMoment) || !(zerothMoment > 0)) {
        throw std::invalid_argument("Gaussian quadrature zeroth moment is not representable");
    }
    std::array<long double, N> firstRow{};
    firstRow[0] = std::sqrt(zerothMoment);
    offDiagonal[N - 1] = 0;
    constexpr long double epsilon = std::numeric_limits<long double>::epsilon();
    for (size_t l = 0; l < N; ++l) {
        size_t iterations = 0;
        for (;;) {
            size_t m = l;
            while (m + 1 < N) {
                if (std::abs(offDiagonal[m]) <= epsilon * (std::abs(diagonal[m]) + std::abs(diagonal[m + 1]))) {
                    break;
                }
                ++m;
            }
            if (m == l) {
                break;
            }
            if (++iterations > 100) {
                throw std::runtime_error("Gaussian quadrature tridiagonal iteration did not converge");
            }
            long double g = (diagonal[l + 1] - diagonal[l]) / (2 * offDiagonal[l]);
            long double const shift = std::hypot(g, 1.0L);
            g = diagonal[m] - diagonal[l] + offDiagonal[l] / (g + std::copysign(shift, g));
            long double sine = 1;
            long double cosine = 1;
            long double correction = 0;
            bool restart = false;
            for (size_t k = m; k > l; --k) {
                size_t const i = k - 1;
                long double const f = sine * offDiagonal[i];
                long double const b = cosine * offDiagonal[i];
                long double const radius = std::hypot(f, g);
                offDiagonal[i + 1] = radius;
                if (radius == 0) {
                    diagonal[i + 1] -= correction;
                    offDiagonal[m] = 0;
                    restart = true;
                    break;
                }
                sine = f / radius;
                cosine = g / radius;
                g = diagonal[i + 1] - correction;
                long double const r = (diagonal[i] - g) * sine + 2 * cosine * b;
                correction = sine * r;
                diagonal[i + 1] = g + correction;
                g = cosine * r - b;
                long double const z = firstRow[i + 1];
                firstRow[i + 1] = sine * firstRow[i] + cosine * z;
                firstRow[i] = cosine * firstRow[i] - sine * z;
            }
            if (restart) {
                continue;
            }
            diagonal[l] -= correction;
            offDiagonal[l] = g;
            offDiagonal[m] = 0;
        }
    }
    std::array<std::pair<long double, long double>, N> pairs{};
    for (size_t i = 0; i < N; ++i) {
        pairs[i] = {diagonal[i], firstRow[i] * firstRow[i]};
    }
    std::sort(pairs.begin(), pairs.end());
    QuadratureRule<Real, N> rule;
    for (size_t i = 0; i < N; ++i) {
        rule.points[i] = Real(pairs[i].first);
        rule.weights[i] = Real(pairs[i].second);
        if (!std::isfinite(rule.points[i]) || !std::isfinite(rule.weights[i]) || !(rule.weights[i] > Real(0)) ||
            (i > 0 && !(rule.points[i] > rule.points[i - 1]))) {
            throw std::runtime_error("Gaussian quadrature nodes or positive weights are not representable");
        }
    }
    return rule;
}

} // namespace numeric_detail

// Integral exp(-x*x) f(x) dx over the real line (physicists' convention).
template <std::floating_point Real, size_t N>
QuadratureRule<Real, N> const &gaussHermite() {
    static auto const rule = [] {
        std::array<long double, N> diagonal{};
        std::array<long double, N> offDiagonal{};
        for (size_t i = 0; i + 1 < N; ++i) {
            offDiagonal[i] = std::sqrt(static_cast<long double>(i + 1) / 2);
        }
        return numeric_detail::gaussianFromRecurrence<Real, N>(diagonal, offDiagonal, std::sqrt(std::numbers::pi_v<long double>));
    }();
    return rule;
}

// Integral x^alpha exp(-x) f(x) dx over [0,infinity), alpha > -1.
template <std::floating_point Real, size_t N>
QuadratureRule<Real, N> gaussLaguerre(Real alpha = Real(0)) {
    if (!std::isfinite(alpha) || !(alpha > Real(-1))) {
        throw std::invalid_argument("Gauss-Laguerre requires finite alpha > -1");
    }
    long double const a = alpha;
    std::array<long double, N> diagonal{};
    std::array<long double, N> offDiagonal{};
    for (size_t i = 0; i < N; ++i) {
        long double const k = static_cast<long double>(i);
        diagonal[i] = 2 * k + a + 1;
        if (i + 1 < N) {
            offDiagonal[i] = std::sqrt((k + 1) * (k + 1 + a));
        }
    }
    return numeric_detail::gaussianFromRecurrence<Real, N>(diagonal, offDiagonal, std::tgamma(a + 1));
}

// Integral f(x) dx over [-1,1], including both endpoints; exact to degree 2N-3.
template <std::floating_point Real, size_t N>
QuadratureRule<Real, N> const &gaussLobatto() {
    static_assert(N >= 2, "Gauss-Lobatto requires at least two nodes");
    static auto const rule = [] {
        QuadratureRule<Real, N> result;
        long double const n = static_cast<long double>(N);
        result.points[0] = Real(-1);
        result.points[N - 1] = Real(1);
        result.weights[0] = result.weights[N - 1] = Real(2 / (n * (n - 1)));
        for (size_t i = 1; i < N - 1; ++i) {
            long double x = -std::cos(std::numbers::pi_v<long double> * static_cast<long double>(i) / (n - 1));
            bool converged = false;
            for (size_t iteration = 0; iteration < 100; ++iteration) {
                auto const values = dg::legendreDerivatives<long double, N, 2>(x);
                long double const correction = values[1][N - 1] / values[2][N - 1];
                long double const next = x - correction;
                if (!std::isfinite(next) || !(next > -1 && next < 1)) {
                    throw std::runtime_error("Gauss-Lobatto root left the reference interval");
                }
                if (next == x || std::abs(correction) <= 16 * std::numeric_limits<long double>::epsilon()) {
                    x = next;
                    converged = true;
                    break;
                }
                x = next;
            }
            if (!converged) {
                throw std::runtime_error("Gauss-Lobatto root iteration did not converge");
            }
            auto const values = dg::legendreValues<long double, N>(x);
            result.points[i] = Real(x);
            result.weights[i] = Real(2 / (n * (n - 1) * values[N - 1] * values[N - 1]));
            if (!(result.points[i] > result.points[i - 1]) || !(result.weights[i] > Real(0))) {
                throw std::runtime_error("Gauss-Lobatto nodes or weights are not representable");
            }
        }
        return result;
    }();
    return rule;
}

template <std::floating_point Real>
struct QuadratureOptions
{
    Real absoluteTolerance = Real{256} * std::numeric_limits<Real>::epsilon();
    Real relativeTolerance = Real{256} * std::numeric_limits<Real>::epsilon();
    int maxDepth = 20;
    size_t maxEvaluations = 262144;

    friend std::ostream &operator<<(std::ostream &os, QuadratureOptions const &options) {
        return os << "QuadratureOptions{absoluteTolerance=" << options.absoluteTolerance
                  << ", relativeTolerance=" << options.relativeTolerance << ", maxDepth=" << options.maxDepth
                  << ", maxEvaluations=" << options.maxEvaluations << '}';
    }
};

template <std::floating_point Real>
struct QuadratureResult
{
    Real value;
    Real errorEstimate;
    size_t evaluationCount;

    friend std::ostream &operator<<(std::ostream &os, QuadratureResult const &result) {
        return os << "QuadratureResult{value=" << result.value << ", errorEstimate=" << result.errorEstimate
                  << ", evaluationCount=" << result.evaluationCount << '}';
    }
};

namespace quadrature_detail {

template <std::floating_point Real>
struct CompensatedSum
{
    Real sum = Real{0};
    Real compensation = Real{0};

    void add(Real value) {
        Real const adjusted = value - compensation;
        Real const next = sum + adjusted;
        compensation = (next - sum) - adjusted;
        sum = next;
    }
};

template <std::floating_point Real>
struct Segment
{
    Real left;
    Real right;
    std::array<Real, 5> samples;
    Real value;
    Real error;
    int depth;

    bool operator<(Segment const &other) const {
        return error < other.error;
    }
};

}    // namespace quadrature_detail

// Adaptive Simpson estimates are useful for smooth integrands, but are not
// rigorous bounds: features missed by every sampled point can remain unseen.
template <std::floating_point Real, typename Function>
QuadratureResult<Real> adaptiveSimpson(Function &&function, Real a, Real b, QuadratureOptions<Real> const &options = {}) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        throw std::invalid_argument("Quadrature bounds must be finite");
    }
    if (!std::isfinite(options.absoluteTolerance) || options.absoluteTolerance < Real{0} || !std::isfinite(options.relativeTolerance) ||
        options.relativeTolerance < Real{0} || (options.absoluteTolerance == Real{0} && options.relativeTolerance == Real{0}) || options.maxDepth < 0 || options.maxEvaluations < 5) {
        throw std::invalid_argument("Quadrature requires finite nonnegative tolerances, at least one positive, nonnegative maxDepth, and maxEvaluations >= 5");
    }
    if (a == b) {
        return {Real{0}, Real{0}, 0};
    }
    Real const sign = a < b ? Real{1} : Real{-1};
    if (b < a) {
        std::swap(a, b);
    }
    size_t evaluationCount = 0;
    auto const evaluate = [&](Real x) {
        // Bound the work even if a difficult integrand exhausts many branches.
        if (evaluationCount >= options.maxEvaluations) {
            throw std::runtime_error("Quadrature did not converge within maxEvaluations");
        }
        ++evaluationCount;
        Real const value = static_cast<Real>(std::invoke(function, x));
        if (!std::isfinite(value)) {
            throw std::runtime_error("Quadrature integrand returned a nonfinite value");
        }
        return value;
    };
    auto const simpson = [](Real left, Real right, Real fLeft, Real fMiddle, Real fRight) {
        Real const width = right - left;
        Real const value = width * (fLeft / Real{6} + (Real{2} / Real{3}) * fMiddle + fRight / Real{6});
        if (!std::isfinite(width) || !std::isfinite(value)) {
            throw std::runtime_error("Quadrature arithmetic overflowed");
        }
        return value;
    };
    auto const makeSegment = [&](Real left, Real right, Real fLeft, Real fMiddle, Real fRight, int depth) {
        Real const middle = std::midpoint(left, right);
        Real const quarter = std::midpoint(left, middle);
        Real const threeQuarter = std::midpoint(middle, right);
        if (!(left < quarter && quarter < middle && middle < threeQuarter && threeQuarter < right)) {
            throw std::runtime_error("Quadrature exhausted floating-point interval resolution");
        }
        Real const fQuarter = evaluate(quarter);
        Real const fThreeQuarter = evaluate(threeQuarter);
        Real const coarse = simpson(left, right, fLeft, fMiddle, fRight);
        Real const refined = simpson(left, middle, fLeft, fQuarter, fMiddle) + simpson(middle, right, fMiddle, fThreeQuarter, fRight);
        Real const correction = (refined - coarse) / Real{15};
        Real const value = refined + correction;
        Real const error = std::abs(correction);
        if (!std::isfinite(value) || !std::isfinite(error)) {
            throw std::runtime_error("Quadrature arithmetic overflowed");
        }
        return quadrature_detail::Segment<Real>{left, right, {fLeft, fQuarter, fMiddle, fThreeQuarter, fRight}, value, error, depth};
    };

    Real const fLeft = evaluate(a);
    Real const fMiddle = evaluate(std::midpoint(a, b));
    Real const fRight = evaluate(b);
    auto const initial = makeSegment(a, b, fLeft, fMiddle, fRight, 0);
    quadrature_detail::CompensatedSum<Real> value;
    quadrature_detail::CompensatedSum<Real> error;
    value.add(initial.value);
    error.add(initial.error);
    std::priority_queue<quadrature_detail::Segment<Real>> pending;
    if (options.maxDepth > 0 && initial.error > Real{0}) {
        pending.push(initial);
    }
    for (;;) {
        Real const errorEstimate = std::max(Real{0}, error.sum);
        Real const tolerance = std::max(options.absoluteTolerance, options.relativeTolerance * std::abs(value.sum));
        if (!std::isfinite(value.sum) || !std::isfinite(error.sum) || !std::isfinite(tolerance)) {
            throw std::runtime_error("Quadrature accumulation or tolerance overflowed");
        }
        if (errorEstimate <= tolerance) {
            return {sign * value.sum, errorEstimate, evaluationCount};
        }
        if (pending.empty()) {
            throw std::runtime_error("Quadrature did not converge within maxDepth");
        }
        auto const parent = pending.top();
        pending.pop();
        Real const middle = std::midpoint(parent.left, parent.right);
        auto const left = makeSegment(parent.left, middle, parent.samples[0], parent.samples[1], parent.samples[2], parent.depth + 1);
        auto const right = makeSegment(middle, parent.right, parent.samples[2], parent.samples[3], parent.samples[4], parent.depth + 1);
        value.add(-parent.value);
        value.add(left.value);
        value.add(right.value);
        error.add(-parent.error);
        error.add(left.error);
        error.add(right.error);
        for (auto const &child : {left, right}) {
            if (child.depth < options.maxDepth && child.error > Real{0}) {
                pending.push(child);
            }
        }
    }
}

} // namespace mathlib
