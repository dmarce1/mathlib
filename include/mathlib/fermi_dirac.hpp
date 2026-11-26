#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <mathlib/autodiff.hpp>
#include <mathlib/detail/fermi_dirac_phi.hpp>
#include <mathlib/fermi_dirac_scalar.hpp>

namespace mathlib {

namespace fermi_detail {

// Normalized eta derivatives of 1/(1+exp(x-eta)). Expanding the small
// exponential avoids subtracting two nearly equal numbers in the occupied sea.
template <int P>
std::array<long double, P + 1> occupationCoefficients(long double xMinusEta) {
    std::array<long double, P + 1> exponential{}, inverse{}, result{};
    exponential[0] = std::exp(-std::abs(xMinusEta));
    inverse[0] = 1 / (1 + exponential[0]);
    result[0] = xMinusEta >= 0 ? exponential[0] * inverse[0] : inverse[0];
    for (int n = 1; n <= P; ++n) {
        exponential[n] = exponential[n - 1] * (xMinusEta >= 0 ? 1 : -1) / n;
        long double sum = 0;
        long double correction = 0;
        for (int j = 1; j <= n; ++j) {
            compensatedAdd(exponential[j] * inverse[n - j], sum, correction);
        }
        inverse[n] = -sum * inverse[0];
        result[n] = xMinusEta >= 0 ? -inverse[n] : inverse[n];
    }
    return result;
}

inline long double generalizedBinomial(long double exponent, int order) {
    long double result = 1;
    for (int i = 1; i <= order; ++i) {
        result *= (exponent - (i - 1)) / i;
    }
    return result;
}

template <class Output>
class ExpansionFermiKernel {
    static constexpr int variables_ = Output::kVariables;
    static constexpr int order_ = Output::kOrder;
    static_assert(Output::kDegree == AutoExpandDegree::Total ||
        order_ <= std::numeric_limits<int>::max() / variables_,
        "Fermi-Dirac maximum total derivative degree exceeds int");

public:
    static constexpr int P = Output::kDegree == AutoExpandDegree::Total ? order_ : variables_ * order_;
    using Work = AutoExpand<long double, variables_, order_, Output::kDegree, AutoExpandStorage::Taylor>;
    using Parameter = AutoExpand<long double, 2, P, AutoExpandDegree::Total, AutoExpandStorage::Taylor>;
    static constexpr size_t C = 4 * size_t(Work::size());
    // The second half integrates the absolute composition contributions. It is
    // used for a coefficientwise roundoff floor, not as a convergence target.
    using Samples = std::array<long double, 2 * C>;
    using Parameters = std::array<Parameter, 4>;
    std::vector<Work> composition;
    std::array<long double, Work::size()> tailWeight{};
    std::array<std::vector<std::vector<long double>>, 4> surfaceSeries;
    std::array<std::vector<long double>, 4> surfaceRemainder;
    long double eta;
    long double beta;

    ExpansionFermiKernel(Output const &etaInput, Output const &betaInput)
        : eta(etaInput.value), beta(betaInput.value) {
        Work e = autoExpandCast<Work>(etaInput);
        Work b = autoExpandCast<Work>(betaInput);
        long double minimum = 1;
        long double maximum = 1;
        for (int i = 0; i < Work::size(); ++i) {
            if (!std::isfinite(etaInput[i]) || !std::isfinite(betaInput[i]) ||
                !std::isfinite(e[i]) || !std::isfinite(b[i])) {
                throw std::invalid_argument("Fermi-Dirac requires finite expansion coefficients");
            }
            if ((etaInput[i] != 0 && e[i] == 0) || (betaInput[i] != 0 && b[i] == 0)) {
                throw std::range_error("Fermi-Dirac input normalization exceeds long-double range");
            }
            if (i > 0) {
                for (long double value : {std::abs(e[i]), std::abs(b[i])}) {
                    if (value > 0) {
                        minimum = std::min(minimum, value);
                        maximum = std::max(maximum, value);
                    }
                }
            }
        }
        if (P * std::log(minimum) < std::log(std::numeric_limits<long double>::min()) ||
            P * std::log(maximum) > std::log(std::numeric_limits<long double>::max()) / 2) {
            throw std::range_error("Fermi-Dirac composition exceeds long-double working range");
        }
        e.value = 0;
        b.value = 0;
        std::vector<Work> ePowers(size_t(P) + 1), bPowers(size_t(P) + 1);
        ePowers[0] = Work(1);
        bPowers[0] = Work(1);
        for (int p = 1; p <= P; ++p) {
            ePowers[p] = ePowers[p - 1] * e;
            bPowers[p] = bPowers[p - 1] * b;
        }
        composition.reserve(Parameter::size());
        for (int p = 0; p < Parameter::size(); ++p) {
            auto const alpha = Parameter::multiIndex(p);
            composition.push_back(ePowers[alpha[0]] * bPowers[alpha[1]]);
            long double bound = 1;
            for (int k = 0; k < 4; ++k) {
                long double sum = 0;
                for (int j = 0; j <= alpha[0]; ++j) {
                    sum += std::abs(generalizedBinomial(k + 0.5L + alpha[1], j) *
                        generalizedBinomial(0.5L - alpha[1], alpha[0] - j));
                }
                bound = std::max(bound, std::abs(generalizedBinomial(0.5L, alpha[1])) * sum);
            }
            for (int i = 0; i < Work::size(); ++i) {
                if (!std::isfinite(composition.back()[i])) {
                    throw std::range_error("Fermi-Dirac composition is not representable");
                }
                tailWeight[i] += bound * std::abs(composition.back()[i]);
            }
        }
    }

    // Expand the paired surface around its fixed center. The largest argument
    // is |t/eta|=1/2, so the odd series converges geometrically. Evaluating its
    // coefficients from exact high-x derivatives preserves the small remainder
    // after the leading ultrarelativistic polynomial disappears.
    void prepareSurface() {
        if (eta <= 4) {
            return;
        }
        long double const epsilon = std::numeric_limits<long double>::epsilon();
        for (int k = 0; k < 4; ++k) {
            surfaceSeries[k].resize(Parameter::size());
            surfaceRemainder[k].resize(Parameter::size());
            for (int p = 0; p < Parameter::size(); ++p) {
                auto const alpha = Parameter::multiIndex(p);
                int const a = alpha[0];
                int const b = alpha[1];
                auto choose = Scaled::from(a + 1);
                long double absoluteSum = 0;
                long double previous = std::numeric_limits<long double>::max();
                int decreasing = 0;
                for (int j = 1;; j += 2) {
                    if (j > std::numeric_limits<int>::max() - P - 2) {
                        throw std::range_error("Fermi-Dirac surface series order exceeds int");
                    }
                    auto scaled = stablePhiCoefficientScaled(k, a + j, b, eta, beta, j);
                    scaled.multiply(choose);
                    scaled.multiply(2);
                    long double const coefficient = scaled.value<long double>();
                    if (!std::isfinite(coefficient)) {
                        throw std::range_error("Fermi-Dirac surface series coefficient is not representable");
                    }
                    surfaceSeries[k][p].push_back(coefficient);
                    long double const term = std::abs(std::ldexp(coefficient, -j));
                    absoluteSum += term;
                    bool const small = term <= epsilon * absoluteSum / 1024;
                    decreasing = small && term <= previous * 0.75L ? decreasing + 1 : 0;
                    if (j >= 2 * (P + 4) + std::numeric_limits<long double>::digits && decreasing >= 8) {
                        surfaceRemainder[k][p] = 4 * term;
                        break;
                    }
                    previous = term;
                    choose.multiply(static_cast<long double>(a + j + 1) / (j + 1));
                    choose.multiply(static_cast<long double>(a + j + 2) / (j + 2));
                }
            }
        }
    }

    Samples compose(Parameters const &parameters) const {
        Samples values{};
        std::array<long double, C> correction{};
        for (int k = 0; k < 4; ++k) {
            for (int p = 0; p < Parameter::size(); ++p) {
                long double const coefficient = parameters[k][p];
                for (int i = 0; i < Work::size(); ++i) {
                    size_t const index = size_t(k) * Work::size() + i;
                    long double const contribution = coefficient * composition[p][i];
                    compensatedAdd(contribution, values[index], correction[index]);
                    values[C + index] += std::abs(contribution);
                }
            }
        }
        return values;
    }

    // Fixed x=t*t removes the half-power endpoint. All parameter dependence
    // remains in the occupation and relativistic square root.
    Samples direct(long double t) const {
        long double const x = t * t;
        auto const occupation = occupationCoefficients<P>(x - eta);
        std::array<long double, P + 1> root{};
        root[0] = std::sqrt(x) * std::sqrt(1 + beta * x / 2);
        long double const ratio = x / (2 + beta * x);
        for (int b = 1; b <= P; ++b) {
            root[b] = root[b - 1] * (1.5L - b) / b * ratio;
        }
        Parameters values;
        for (int p = 0; p < Parameter::size(); ++p) {
            auto const alpha = Parameter::multiIndex(p);
            long double value = (2 * t * root[alpha[1]]) * occupation[alpha[0]];
            for (int k = 0; k < 4; ++k) {
                values[k][p] = value;
                value *= x;
            }
        }
        return compose(values);
    }

    Parameters phi(long double x) const {
        return stablePhiCoefficients<P>(x, beta);
    }

    Samples upper(long double t) const {
        auto values = phi(t * t);
        long double const z = t * t - eta;
        long double const decay = std::exp(-std::abs(z));
        long double const occupation = z >= 0 ? decay / (1 + decay) : 1 / (1 + decay);
        for (auto &value : values) {
            value *= 2 * t * occupation;
        }
        return compose(values);
    }

    Samples bulk(long double t) const {
        auto values = phi(t * t);
        for (int p = 0; p < Parameter::size(); ++p) {
            bool const keep = Parameter::multiIndex(p)[0] == 0;
            for (int k = 0; k < 4; ++k) {
                values[k][p] = keep ? 2 * t * values[k][p] : 0;
            }
        }
        return compose(values);
    }

    Samples surface(long double t, long double cutoff) const {
        Parameters difference;
        Parameters rounding;
        if (t < eta / 2) {
            long double const z = t / eta;
            long double const z2 = z * z;
            for (int k = 0; k < 4; ++k) {
                for (int p = 0; p < Parameter::size(); ++p) {
                    auto const alpha = Parameter::multiIndex(p);
                    long double power = z;
                    long double sum = 0;
                    long double correction = 0;
                    long double weightedAbsolute = 0;
                    int j = 1;
                    for (long double coefficient : surfaceSeries[k][p]) {
                        long double const term = coefficient * power;
                        compensatedAdd(term, sum, correction);
                        weightedAbsolute += (2 * j + alpha[0] + alpha[1] + 8) * std::abs(term);
                        power *= z2;
                        j += 2;
                    }
                    difference[k][p] = sum;
                    rounding[k][p] = weightedAbsolute + surfaceRemainder[k][p] * std::ldexp(power, j) /
                        (8 * std::numeric_limits<long double>::epsilon());
                }
            }
        } else if (t < eta - cutoff) {
            auto const upper = phi(eta + t);
            auto const lower = phi(eta - t);
            for (int k = 0; k < 4; ++k) {
                for (int p = 0; p < Parameter::size(); ++p) {
                    difference[k][p] = upper[k][p] - lower[k][p];
                    rounding[k][p] = std::abs(upper[k][p]) + std::abs(lower[k][p]);
                }
            }
        } else {
            difference = phi(eta + t);
        }
        long double const decay = std::exp(-t);
        long double const occupation = decay / (1 + decay);
        for (int k = 0; k < 4; ++k) {
            difference[k] *= occupation;
            rounding[k] *= occupation;
        }
        auto values = compose(difference);
        for (int k = 0; k < 4; ++k) {
            for (int p = 0; p < Parameter::size(); ++p) {
                for (int i = 0; i < Work::size(); ++i) {
                    values[C + size_t(k) * Work::size() + i] +=
                        rounding[k][p] * std::abs(composition[p][i]);
                }
            }
        }
        return values;
    }

    Samples boundary(long double cutoff, bool occupied = true) const {
        auto const center = occupied ? phi(eta) : Parameters{};
        auto const lower = phi(cutoff);
        auto occupation = occupationCoefficients<P>(cutoff - eta);
        long double const decay = std::exp(cutoff - eta);
        if (occupied) {
            occupation[0] = -decay / (1 + decay); // f(c)-1, without cancellation.
        }
        Parameters values;
        for (int p = 0; p < Parameter::size(); ++p) {
            auto const alpha = Parameter::multiIndex(p);
            int const a = alpha[0];
            int const b = alpha[1];
            if (a == 0) {
                continue;
            }
            for (int k = 0; k < 4; ++k) {
                long double value = center[k].coefficient({a - 1, b}) / a;
                long double binomial = 1;
                for (int j = 0; j < a; ++j) {
                    value += lower[k].coefficient({j, b}) * occupation[a - 1 - j] / (a * binomial);
                    binomial *= static_cast<long double>(a - 1 - j) / (j + 1);
                }
                values[k][p] = value;
            }
        }
        return compose(values);
    }
};

template <class Output>
FermiDiracResult<Output> expansionFermiDirac(Output const &eta, Output const &beta,
    FermiDiracOptions<typename Output::ValueType> const &options) {
    using Real = typename Output::ValueType;
    using Kernel = ExpansionFermiKernel<Output>;
    using Work = typename Kernel::Work;
    constexpr size_t C = Kernel::C;
    validate(eta.value, beta.value, options);
    Kernel kernel(eta, beta);
    // The scalar API has a wider scaled range. The coefficient integration uses
    // long-double arithmetic and rejects inputs outside its working exponent range.
    if (kernel.eta < std::log(std::numeric_limits<long double>::min()) / 2) {
        throw std::range_error("Fermi-Dirac expansion eta exceeds long-double working range");
    }
    long double const relative = options.relativeTolerance;
    long double const absolute = options.absoluteTolerance;
    long double const target = relative > 0 ? (absolute > 0 ? std::min(relative, absolute) : relative) : absolute;
    long double largestWeight = 1;
    for (auto value : kernel.tailWeight) {
        largestWeight = std::max(largestWeight, value);
    }
    long double const exponent = Kernel::P + 4.0L;
    long double upper = std::max({1.0L, 2 * exponent + 4, kernel.eta + 32});
    long double logTail = 0;
    long double const logTarget = std::log(target) + std::min(kernel.eta, 0.0L) -
        std::log(128 * largestWeight) - (Kernel::P + 4.0L) * std::log1p(std::abs(kernel.eta)) -
        Kernel::P * std::log1p(kernel.beta);
    for (;;) {
        logTail = std::log(4.0L) + std::log1p(kernel.beta / 2) / 2 + kernel.eta +
            exponent * std::log(upper) - upper - std::log1p(-exponent / upper);
        if (logTail <= logTarget) {
            break;
        }
        long double const next = upper + std::max(16.0L, logTail - logTarget);
        if (!std::isfinite(next) || next == upper) {
            throw std::range_error("Fermi-Dirac derivative tail cutoff is not representable");
        }
        upper = next;
    }
    std::array<long double, 2 * C> absTolerance{}, reference{};
    for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < Work::size(); ++i) {
            long double tolerance = absolute / 16;
            if constexpr (Output::kStorage == AutoExpandStorage::Derivatives) {
                auto const alpha = Work::multiIndex(i);
                for (int axis = 0; axis < Output::kVariables; ++axis) {
                    for (int n = 2; n <= alpha[axis]; ++n) {
                        tolerance /= n;
                    }
                }
            }
            absTolerance[size_t(k) * Work::size() + i] = tolerance;
        }
    }
    for (size_t i = C; i < 2 * C; ++i) {
        absTolerance[i] = std::numeric_limits<long double>::max();
    }
    kernel.prepareSurface();
    WorkStatistics statistics;
    WorkIntegral<2 * C> total;
    auto add = [&](WorkIntegral<2 * C> const &part) {
        for (size_t i = 0; i < 2 * C; ++i) {
            total.values[i] += part.values[i];
            total.errors[i] += part.errors[i];
            reference[i] = std::abs(total.values[i]);
        }
    };
    if (kernel.eta <= 4) {
        total.values = kernel.boundary(1, false);
        for (size_t i = 0; i < 2 * C; ++i) {
            reference[i] = std::abs(total.values[i]);
        }
        add(integrate<2 * C>([&](long double t) { return kernel.direct(t); }, {{0, 1}},
            absTolerance, relative / 4, reference, options.maxPanels, statistics, KernelKind::Direct));
        add(integrate<2 * C>([&](long double t) { return kernel.upper(t); }, {{1, std::sqrt(upper)}},
            absTolerance, relative / 4, reference, options.maxPanels, statistics, KernelKind::Direct));
    } else {
        long double const cutoff = 1;
        auto const base = kernel.boundary(cutoff);
        total.values = base;
        for (size_t i = 0; i < 2 * C; ++i) {
            reference[i] = std::abs(base[i]);
        }
        long double const rootCutoff = std::sqrt(cutoff);
        std::vector<std::pair<long double, long double>> lowerIntervals{{0, std::min(1.0L, rootCutoff)}};
        if (rootCutoff > 1) {
            lowerIntervals.emplace_back(1, rootCutoff);
        }
        add(integrate<2 * C>([&](long double t) { return kernel.direct(t); }, lowerIntervals,
            absTolerance, relative / 4, reference, options.maxPanels, statistics, KernelKind::Direct));
        add(integrate<2 * C>([&](long double t) { return kernel.bulk(t); },
            {{rootCutoff, std::sqrt(kernel.eta)}}, absTolerance, relative / 4, reference,
            options.maxPanels, statistics, KernelKind::Bulk));
        long double const length = upper - kernel.eta;
        std::vector<std::pair<long double, long double>> intervals;
        long double left = 0;
        for (long double right : {kernel.eta / 2, kernel.eta - cutoff, length}) {
            right = std::min(right, length);
            if (left < right) {
                intervals.emplace_back(left, right);
                left = right;
            }
        }
        add(integrate<2 * C>([&](long double t) { return kernel.surface(t, cutoff); }, intervals,
            absTolerance, relative / 4, reference, options.maxPanels, statistics, KernelKind::Surface));
    }
    // Recheck the truncation against the actual retained coefficients. This
    // matters for small derivatives and for composed parameters that cancel.
    for (;;) {
        long double requestedTail = logTail;
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < Work::size(); ++i) {
                size_t const index = size_t(k) * Work::size() + i;
                long double const tolerance = std::max(absTolerance[index] * 16,
                    relative * std::abs(total.values[index]));
                if (kernel.tailWeight[i] > 0 && tolerance > 0) {
                    requestedTail = std::min(requestedTail,
                        std::log(tolerance) - std::log(64 * kernel.tailWeight[i]));
                }
            }
        }
        if (requestedTail >= logTail) {
            break;
        }
        long double const oldUpper = upper;
        do {
            long double const next = upper + std::max(16.0L, logTail - requestedTail);
            if (!std::isfinite(next) || next == upper) {
                throw std::range_error("Fermi-Dirac coefficient tail cutoff is not representable");
            }
            upper = next;
            logTail = std::log(4.0L) + std::log1p(kernel.beta / 2) / 2 + kernel.eta +
                exponent * std::log(upper) - upper - std::log1p(-exponent / upper);
        } while (logTail > requestedTail);
        if (kernel.eta <= 4) {
            add(integrate<2 * C>([&](long double t) { return kernel.upper(t); },
                {{std::sqrt(oldUpper), std::sqrt(upper)}}, absTolerance, relative / 4, reference,
                options.maxPanels, statistics, KernelKind::Direct));
        } else {
            long double const cutoff = 1;
            long double const lower = oldUpper - kernel.eta;
            long double const end = upper - kernel.eta;
            std::vector<std::pair<long double, long double>> intervals;
            long double left = lower;
            for (long double right : {kernel.eta / 2, kernel.eta - cutoff, end}) {
                right = std::min(right, end);
                if (left < right) {
                    intervals.emplace_back(left, right);
                    left = right;
                }
            }
            add(integrate<2 * C>([&](long double t) { return kernel.surface(t, cutoff); }, intervals,
                absTolerance, relative / 4, reference, options.maxPanels, statistics, KernelKind::Surface));
        }
    }
    FermiDiracResult<Output> result;
    for (int k = 0; k < 4; ++k) {
        Work value;
        Work error;
        for (int i = 0; i < Work::size(); ++i) {
            size_t const index = size_t(k) * Work::size() + i;
            long double const tail = kernel.tailWeight[i] == 0 ? 0 :
                std::exp(logTail + std::log(kernel.tailWeight[i]));
            value[i] = total.values[index];
            error[i] = total.errors[index] + tail +
                (8 * std::numeric_limits<long double>::epsilon()) * total.values[C + index] +
                2 * std::numeric_limits<Real>::epsilon() * std::abs(value[i]);
            long double const tolerance = std::max(absTolerance[index] * 16, relative * std::abs(value[i]));
            if (!std::isfinite(value[i]) || !std::isfinite(error[i]) || error[i] > tolerance) {
                std::ostringstream message;
                message << "Fermi-Dirac expansion cannot meet coefficientwise tolerance (order " << (2 * k + 1)
                    << "/2, coefficient " << i << ", value " << value[i] << ", estimated error " << error[i]
                    << ", tolerance " << tolerance << ")";
                throw std::runtime_error(message.str());
            }
        }
        result.values[k] = autoExpandCast<Output>(value);
        result.errorEstimates[k] = autoExpandCast<Output>(error);
        for (int i = 0; i < Output::size(); ++i) {
            if (!std::isfinite(result.values[k][i]) || !std::isfinite(result.errorEstimates[k][i])) {
                throw std::range_error("Fermi-Dirac expansion result coefficient is not representable");
            }
        }
    }
    result.evaluationCount = statistics.evaluationCount;
    result.panelCount = statistics.panelCount;
    result.directEvaluationCount = statistics.directEvaluationCount;
    result.bulkEvaluationCount = statistics.bulkEvaluationCount;
    result.surfaceEvaluationCount = statistics.surfaceEvaluationCount;
    return result;
}

} // namespace fermi_detail

template <std::floating_point Real, int variables, int etaOrder, int betaOrder,
    AutoExpandDegree degree, AutoExpandStorage storage>
auto relativisticFermiDirac(AutoExpand<Real, variables, etaOrder, degree, storage> const &eta,
    AutoExpand<Real, variables, betaOrder, degree, storage> const &beta,
    FermiDiracOptions<Real> options = {}) {
    using Output = AutoExpand<Real, variables, (etaOrder > betaOrder ? etaOrder : betaOrder), degree, storage>;
    return fermi_detail::expansionFermiDirac(autoExpandCast<Output>(eta), autoExpandCast<Output>(beta), options);
}

template <std::floating_point Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
auto relativisticFermiDirac(AutoExpand<Real, variables, order, degree, storage> const &eta,
    std::type_identity_t<Real> beta, FermiDiracOptions<Real> options = {}) {
    return relativisticFermiDirac(eta, AutoExpand<Real, variables, order, degree, storage>(beta), options);
}

template <std::floating_point Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
auto relativisticFermiDirac(std::type_identity_t<Real> eta,
    AutoExpand<Real, variables, order, degree, storage> const &beta, FermiDiracOptions<Real> options = {}) {
    return relativisticFermiDirac(AutoExpand<Real, variables, order, degree, storage>(eta), beta, options);
}

template <int TwiceOrder, class Eta, class Beta, class Real>
    requires(IsAutoExpand<std::remove_cvref_t<Eta>>::value || IsAutoExpand<std::remove_cvref_t<Beta>>::value)
auto relativisticFermiDirac(Eta const &eta, Beta const &beta, FermiDiracOptions<Real> options) {
    static_assert(TwiceOrder == 1 || TwiceOrder == 3 || TwiceOrder == 5 || TwiceOrder == 7);
    return relativisticFermiDirac(eta, beta, options).values[(TwiceOrder - 1) / 2];
}

template <int TwiceOrder, class Eta, class Beta>
    requires(IsAutoExpand<std::remove_cvref_t<Eta>>::value || IsAutoExpand<std::remove_cvref_t<Beta>>::value)
auto relativisticFermiDirac(Eta const &eta, Beta const &beta) {
    using Expansion = std::conditional_t<IsAutoExpand<std::remove_cvref_t<Eta>>::value,
        std::remove_cvref_t<Eta>, std::remove_cvref_t<Beta>>;
    return relativisticFermiDirac<TwiceOrder>(eta, beta, FermiDiracOptions<typename Expansion::ValueType>{});
}

} // namespace mathlib
