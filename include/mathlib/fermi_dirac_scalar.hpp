#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mathlib/dg/quadrature.hpp>
#include <mathlib/format.hpp>

namespace mathlib {

using std::size_t;

template <std::floating_point Real> struct FermiDiracOptions {
    Real relativeTolerance = Real(64) * std::numeric_limits<Real>::epsilon();
    Real absoluteTolerance = Real(0);
    size_t maxPanels = 4096;
};

template <class Value> struct FermiDiracResult {
    std::array<Value, 4> values{};
    std::array<Value, 4> errorEstimates{};
    size_t evaluationCount = 0;
    size_t panelCount = 0;
    size_t directEvaluationCount = 0;
    size_t bulkEvaluationCount = 0;
    size_t surfaceEvaluationCount = 0;
};

template <std::floating_point Real>
std::ostream &operator<<(std::ostream &stream, FermiDiracOptions<Real> const &options) {
    return stream << "FermiDiracOptions{relativeTolerance=" << options.relativeTolerance
                  << ", absoluteTolerance=" << options.absoluteTolerance << ", maxPanels=" << options.maxPanels << '}';
}

template <class Value>
std::ostream &operator<<(std::ostream &stream, FermiDiracResult<Value> const &result) {
    stream << "FermiDiracResult{values=";
    detail::writeSequence(stream, result.values);
    stream << ", errorEstimates=";
    detail::writeSequence(stream, result.errorEstimates);
    return stream << ", evaluationCount=" << result.evaluationCount << ", panelCount=" << result.panelCount
                  << ", directEvaluationCount=" << result.directEvaluationCount
                  << ", bulkEvaluationCount=" << result.bulkEvaluationCount
                  << ", surfaceEvaluationCount=" << result.surfaceEvaluationCount << '}';
}

namespace fermi_detail {

enum class KernelKind { Direct, Bulk, Surface };

struct WorkStatistics {
    size_t evaluationCount = 0;
    size_t panelCount = 0;
    size_t directEvaluationCount = 0;
    size_t bulkEvaluationCount = 0;
    size_t surfaceEvaluationCount = 0;
};

template <size_t C> struct WorkIntegral {
    std::array<long double, C> values{};
    std::array<long double, C> errors{};
};

inline void compensatedAdd(long double value, long double &sum, long double &correction) {
    long double const adjusted = value - correction;
    long double const next = sum + adjusted;
    correction = (next - sum) - adjusted;
    sum = next;
}

template <size_t C, class Kernel>
WorkIntegral<C> integrate(Kernel const &kernel,
                          std::vector<std::pair<long double, long double>> const &intervals,
                          std::array<long double, C> const &absoluteTolerance, long double relativeTolerance,
                          std::array<long double, C> const &referenceScale, size_t maxPanels,
                          WorkStatistics &statistics, KernelKind kind) {
    struct Panel {
        long double lower;
        long double upper;
        WorkIntegral<C> integral;
    };
    auto panel = [&](long double lower, long double upper) {
        if (statistics.panelCount >= maxPanels) {
            throw std::runtime_error("Fermi-Dirac quadrature exceeded maxPanels");
        }
        ++statistics.panelCount;
        statistics.evaluationCount += 48;
        if (kind == KernelKind::Direct) {
            statistics.directEvaluationCount += 48;
        } else if (kind == KernelKind::Bulk) {
            statistics.bulkEvaluationCount += 48;
        } else {
            statistics.surfaceEvaluationCount += 48;
        }
        long double const center = lower + (upper - lower) / 2;
        long double const radius = (upper - lower) / 2;
        std::array<long double, C> fine{}, coarse{}, absoluteSum{}, compensation{};
        auto sampleRule = [&]<size_t N>(std::array<long double, C> &sum, bool accumulateAbsolute) {
            auto const &rule = dg::gaussLegendre<long double, N>();
            compensation.fill(0);
            for (size_t node = 0; node < N; ++node) {
                auto const sample = kernel(std::fma(radius, rule.points[node], center));
                for (size_t component = 0; component < C; ++component) {
                    if (!std::isfinite(sample[component])) {
                        throw std::runtime_error("Fermi-Dirac quadrature encountered a nonfinite integrand");
                    }
                    long double const value = rule.weights[node] * sample[component];
                    compensatedAdd(value, sum[component], compensation[component]);
                    if (accumulateAbsolute) {
                        absoluteSum[component] += std::abs(value);
                    }
                }
            }
        };
        sampleRule.template operator()<16>(coarse, false);
        sampleRule.template operator()<32>(fine, true);
        WorkIntegral<C> result;
        for (size_t component = 0; component < C; ++component) {
            result.values[component] = radius * fine[component];
            result.errors[component] = radius * (std::abs(fine[component] - coarse[component]) +
                8 * std::numeric_limits<long double>::epsilon() * absoluteSum[component]);
        }
        return Panel{lower, upper, result};
    };
    std::vector<Panel> panels;
    panels.reserve(intervals.size() + 16);
    for (auto const &[lower, upper] : intervals) {
        if (lower < upper) {
            panels.push_back(panel(lower, upper));
        }
    }
    for (;;) {
        WorkIntegral<C> total;
        std::array<long double, C> valueCompensation{}, errorCompensation{}, tolerance{};
        for (auto const &entry : panels) {
            for (size_t component = 0; component < C; ++component) {
                compensatedAdd(entry.integral.values[component], total.values[component], valueCompensation[component]);
                compensatedAdd(entry.integral.errors[component], total.errors[component], errorCompensation[component]);
            }
        }
        bool converged = true;
        for (size_t component = 0; component < C; ++component) {
            tolerance[component] = std::max(absoluteTolerance[component], relativeTolerance *
                std::max(std::abs(total.values[component]), referenceScale[component]));
            converged = converged && total.errors[component] <= tolerance[component];
        }
        if (converged) {
            return total;
        }
        size_t worst = 0;
        long double worstScore = -1;
        for (size_t index = 0; index < panels.size(); ++index) {
            long double score = 0;
            for (size_t component = 0; component < C; ++component) {
                long double const error = panels[index].integral.errors[component];
                long double const ratio = tolerance[component] > 0 ? error / tolerance[component] :
                    (error > 0 ? std::numeric_limits<long double>::infinity() : 0);
                score = std::max(score, ratio);
            }
            if (score > worstScore) {
                worst = index;
                worstScore = score;
            }
        }
        auto const old = panels[worst];
        long double const middle = old.lower + (old.upper - old.lower) / 2;
        if (!(old.lower < middle && middle < old.upper)) {
            throw std::runtime_error("Fermi-Dirac quadrature exhausted coordinate precision");
        }
        auto const left = panel(old.lower, middle);
        auto const right = panel(middle, old.upper);
        panels[worst] = left;
        panels.push_back(right);
    }
}

// A binary scale prevents representable final answers from being lost through
// intermediate overflow (large beta) or underflow (negative eta).
struct Scaled {
    long double mantissa = 1;
    int exponent = 0;

    static Scaled from(long double value) {
        Scaled result;
        result.mantissa = std::frexp(value, &result.exponent);
        return result;
    }

    void multiply(Scaled const &other) {
        mantissa *= other.mantissa;
        exponent += other.exponent;
        int shift = 0;
        mantissa = std::frexp(mantissa, &shift);
        exponent += shift;
    }

    void multiply(long double value) { multiply(from(value)); }

    Scaled squareRoot() const {
        auto result = *this;
        if (result.exponent % 2 != 0) {
            result.mantissa *= 2;
            --result.exponent;
        }
        result.mantissa = std::sqrt(result.mantissa);
        result.exponent /= 2;
        return result;
    }

    void multiplyExponential(long double value) {
        // Splitting ln(2) keeps range reduction accurate for subnormal answers.
        constexpr long double high = 0x1.62e42fefa39efp-1L;
        constexpr long double low = 2.31904681384629961549485546387547865e-17L;
        int const shift = static_cast<int>(std::floor(value / std::numbers::ln2_v<long double>));
        long double const reduced = std::fma(-static_cast<long double>(shift), high, value) -
                                    static_cast<long double>(shift) * low;
        exponent += shift;
        multiply(std::exp(reduced));
    }

    template <std::floating_point Real> Real value(long double factor = 1) const {
        auto result = *this;
        result.multiply(factor);
        if (result.mantissa == 0) {
            return std::copysign(Real(0), static_cast<Real>(result.mantissa));
        }
        if (result.exponent > std::numeric_limits<Real>::max_exponent) {
            return std::copysign(std::numeric_limits<Real>::infinity(), static_cast<Real>(result.mantissa));
        }
        if (result.exponent < std::numeric_limits<Real>::min_exponent - std::numeric_limits<Real>::digits - 1) {
            return std::copysign(Real(0), static_cast<Real>(result.mantissa));
        }
        return static_cast<Real>(std::ldexp(result.mantissa, result.exponent));
    }

    long double divide(long double value) const {
        if (value == 0) {
            return 0;
        }
        return std::ldexp(value / mantissa, -exponent);
    }
};

template <std::floating_point Real>
void validate(long double eta, long double beta, FermiDiracOptions<Real> const &options) {
    if (!std::isfinite(eta) || !std::isfinite(beta) || beta < 0) {
        throw std::invalid_argument("Fermi-Dirac requires finite eta and finite beta >= 0");
    }
    if (!std::isfinite(options.relativeTolerance) || options.relativeTolerance < 0 ||
        !std::isfinite(options.absoluteTolerance) || options.absoluteTolerance < 0 ||
        (options.relativeTolerance == 0 && options.absoluteTolerance == 0) || options.maxPanels == 0) {
        throw std::invalid_argument("Fermi-Dirac requires finite nonnegative tolerances, a positive tolerance, and maxPanels > 0");
    }
}

} // namespace fermi_detail

// Unnormalized F_n(eta,beta), in order n=1/2,3/2,5/2,7/2.
template <std::floating_point Real>
FermiDiracResult<Real> relativisticFermiDirac(Real eta, Real beta, FermiDiracOptions<Real> options = {}) {
    using namespace fermi_detail;
    long double const e = eta;
    long double const b = beta;
    validate(e, b, options);
    FermiDiracResult<Real> result;
    // Even the largest finite beta cannot rescue exp(eta) this far below the
    // smallest subnormal. This also bounds the integer exponential reduction.
    if (e < -4 * std::numeric_limits<long double>::max_exponent * std::numbers::ln2_v<long double>) {
        return result;
    }
    WorkStatistics statistics;
    std::array<Scaled, 4> scales;
    WorkIntegral<4> integral;
    std::array<long double, 4> absoluteTolerance{}, reference{};
    long double const relativeTolerance = static_cast<long double>(options.relativeTolerance) / 4;
    long double const tailDistance = -2 * std::log(std::numeric_limits<long double>::epsilon()) + 16;
    if (e <= 32) {
        long double const a = b > 2 ? 2 / b : 1;
        long double const c = b > 2 ? 1 : b / 2;
        auto scale = b > 2 ? Scaled::from(b).squareRoot() : Scaled::from(1);
        if (b > 2) {
            scale.multiply(std::sqrt(0.5L));
        }
        if (e <= 0) {
            scale.multiplyExponential(e);
        }
        scales.fill(scale);
        for (size_t order = 0; order < 4; ++order) {
            absoluteTolerance[order] = scale.divide(static_cast<long double>(options.absoluteTolerance) / 4);
        }
        long double const fugacity = e <= 0 ? std::exp(e) : 0;
        auto const kernel = [&](long double t) {
            long double const x = t * t;
            long double const decay = std::exp(e <= 0 ? -x : -std::abs(x - e));
            long double const occupation = e <= 0 ? decay / (1 + fugacity * decay) :
                (x >= e ? decay / (1 + decay) : 1 / (1 + decay));
            long double const value = 2 * x * std::sqrt(a + c * x) * occupation;
            std::array<long double, 4> values;
            values[0] = value;
            for (size_t order = 1; order < 4; ++order) {
                values[order] = values[order - 1] * x;
            }
            return values;
        };
        long double const upper = std::max(e, 0.0L) + tailDistance;
        std::vector<std::pair<long double, long double>> intervals{{0, 1}};
        if (e > 1) {
            intervals.emplace_back(1, std::sqrt(e));
            intervals.emplace_back(std::sqrt(e), std::sqrt(upper));
        } else {
            intervals.emplace_back(1, std::sqrt(upper));
        }
        integral = integrate<4>(kernel, intervals, absoluteTolerance, relativeTolerance, reference,
                                options.maxPanels, statistics, KernelKind::Direct);
        long double tail = std::exp(-tailDistance) * std::sqrt(upper) * std::sqrt(a + c * upper);
        for (size_t order = 0; order < 4; ++order) {
            integral.errors[order] += tail / (1 - static_cast<long double>(order + 1) / upper);
            tail *= upper;
        }
    } else {
        Scaled z = Scaled::from(b);
        z.multiply(e);
        z.multiply(0.5L);
        long double a = 1;
        long double c = 0;
        Scaled root = Scaled::from(1);
        if (b != 0) {
            if (z.exponent > std::numeric_limits<long double>::digits + 3) {
                a = 0;
                c = 1;
                root = z.squareRoot();
            } else {
                long double const product = z.value<long double>();
                if (product > 1) {
                    a = 1 / (1 + product);
                    c = 1 - a;
                } else {
                    c = product / (1 + product);
                    a = 1 - c;
                }
                root = Scaled::from(1 + product).squareRoot();
            }
        }
        auto scale = Scaled::from(e);
        scale.multiply(Scaled::from(e).squareRoot());
        scale.multiply(root);
        for (size_t order = 0; order < 4; ++order) {
            scales[order] = scale;
            absoluteTolerance[order] = scale.divide(static_cast<long double>(options.absoluteTolerance) / 4);
            scale.multiply(e);
        }
        auto const bulkKernel = [&](long double u) {
            long double const x = u * u;
            long double const value = 2 * x * std::sqrt(a + c * x);
            std::array<long double, 4> values;
            values[0] = value;
            for (size_t order = 1; order < 4; ++order) {
                values[order] = values[order - 1] * x;
            }
            return values;
        };
        integral = integrate<4>(bulkKernel, {{0, 1}}, absoluteTolerance, relativeTolerance, reference,
                                options.maxPanels, statistics, KernelKind::Bulk);
        auto const surfaceKernel = [&](long double t) {
            long double const r = t / e;
            long double const twiceR = 2 * r;
            long double const plus = 1 + r;
            long double const minus = std::max(0.0L, 1 - r);
            long double const upperRoot = std::sqrt(plus * (a + c * plus));
            long double lowerRoot = std::sqrt(minus * (a + c * minus));
            long double delta = r < 1 ? twiceR * (a + 2 * c) / (upperRoot + lowerRoot) : upperRoot;
            long double const decay = std::exp(-t);
            long double const weight = (decay / (1 + decay)) / e;
            std::array<long double, 4> values;
            values[0] = delta * weight;
            for (size_t order = 1; order < 4; ++order) {
                delta = plus * delta + twiceR * lowerRoot;
                if (order < 3) {
                    lowerRoot *= minus;
                }
                values[order] = delta * weight;
            }
            return values;
        };
        std::vector<std::pair<long double, long double>> intervals{{0, std::min(e, tailDistance)}};
        if (e < tailDistance) {
            intervals.emplace_back(e, tailDistance);
        }
        auto const surface = integrate<4>(surfaceKernel, intervals, absoluteTolerance, relativeTolerance,
            integral.values, options.maxPanels, statistics, KernelKind::Surface);
        long double const plus = 1 + tailDistance / e;
        long double tail = std::exp(-tailDistance) * std::sqrt(plus * (a + c * plus)) / e;
        for (size_t order = 0; order < 4; ++order) {
            integral.values[order] += surface.values[order];
            integral.errors[order] += surface.errors[order] +
                tail / (1 - static_cast<long double>(order + 1) / (e + tailDistance));
            tail *= plus;
        }
    }
    for (size_t order = 0; order < 4; ++order) {
        result.values[order] = scales[order].template value<Real>(integral.values[order]);
        result.errorEstimates[order] = scales[order].template value<Real>(integral.errors[order] +
            8 * std::numeric_limits<Real>::epsilon() * integral.values[order]);
    }
    result.evaluationCount = statistics.evaluationCount;
    result.panelCount = statistics.panelCount;
    result.directEvaluationCount = statistics.directEvaluationCount;
    result.bulkEvaluationCount = statistics.bulkEvaluationCount;
    result.surfaceEvaluationCount = statistics.surfaceEvaluationCount;
    return result;
}

template <int TwiceOrder, std::floating_point Real>
Real relativisticFermiDirac(Real eta, Real beta, FermiDiracOptions<Real> options = {}) {
    static_assert(TwiceOrder == 1 || TwiceOrder == 3 || TwiceOrder == 5 || TwiceOrder == 7,
                  "Fermi-Dirac TwiceOrder must be 1, 3, 5, or 7");
    return relativisticFermiDirac(eta, beta, options).values[(TwiceOrder - 1) / 2];
}

} // namespace mathlib
