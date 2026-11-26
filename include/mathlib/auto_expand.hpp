// Arbitrary-order forward differentiation of host/device scalar formulas.
#pragma once

#include <cassert>
#include <limits>
#include <type_traits>

#include <mathlib/portability.hpp>
#include <mathlib/vector.hpp>

namespace mathlib {

// Total bounds the sum of exponents; Tensor bounds every exponent separately.
enum class AutoExpandDegree { Total, Tensor };
// Store Dᵅf directly, or the Taylor coefficient Dᵅf/α!.
enum class AutoExpandStorage { Derivatives, Taylor };

namespace detail {
    // Size arithmetic saturates one past INT_MAX, the fixed Vector index limit.
    constexpr size_t kDualSizeLimit = size_t(std::numeric_limits<int>::max());

    MATHLIB_HD constexpr size_t dualBinomialSize(size_t n, size_t k) {
        if (k > n) {
            return 0;
        }
        k = k < n - k ? k : n - k;
        unsigned long long result = 1;
        for (size_t j = 1; j <= k; ++j) {
            result = result * (n - k + j) / j;
            if (result > kDualSizeLimit) {
                return kDualSizeLimit + 1;
            }
        }
        return size_t(result);
    }

    template <int variables, int order, AutoExpandDegree degree>
    constexpr size_t dualSize() {
        if constexpr (variables <= 0 || order < 0) {
            return 1;
        } else if constexpr (degree == AutoExpandDegree::Total) {
            return dualBinomialSize(size_t(variables) + size_t(order), size_t(variables));
        } else {
            size_t result = 1;
            for (int axis = 0; axis < variables; ++axis) {
                if (result > kDualSizeLimit / (size_t(order) + 1)) {
                    return kDualSizeLimit + 1;
                }
                result *= size_t(order) + 1;
            }
            return result;
        }
    }

    template <typename Real, int variables, int count>
    struct DualData {
        Real value = Real(0);                      // Function value f.
        Vector<Real, variables> gradient{Real(0)}; // First derivatives ∂f/∂xᵢ.

    protected:
        Vector<Real, count - variables - 1> higher_{Real(0)};
    };

    // Preserve the original first-order storage without an empty-array overhead.
    template <typename Real, int variables>
    struct DualData<Real, variables, variables + 1> {
        Real value = Real(0);
        Vector<Real, variables> gradient{Real(0)};
    };

    template <typename Real, int variables>
    struct DualData<Real, variables, 1> {
        Real value = Real(0);
    };

    // Enumerate the componentwise subindices 0 ≤ β ≤ α, first axis fastest.
    // Symbol directory: α → upper index; β → current subindex.
    // Code names: upper → α; current → β.
    template <int variables>
    MATHLIB_HD constexpr bool dualNextSubindex(
        Vector<int, variables>& current, Vector<int, variables> const& upper) {
        for (int axis = 0; axis < variables; ++axis) {
            if (current[axis] < upper[axis]) {
                ++current[axis];
                return true;
            }
            current[axis] = 0;
        }
        return false;
    }

} // namespace detail

// Derived truncated multivariate algebra:
// f(x+h) = Σα (Dᵅf/α!) hᵅ, α! = ∏ᵢ αᵢ!.
// Total keeps |α| ≤ order, Tensor keeps 0 ≤ αᵢ ≤ order. Both sets are downward
// closed, so truncated products and analytic compositions retain exact derivatives
// up to floating-point roundoff. Comparisons use only the function value.
// Symbol directory: α → exponent vector; Dᵅ → mixed partial; h → displacement.
// Code names: MultiIndex → α; value → f; gradient[i] → ∂f/∂xᵢ.
// The two-argument template retains the original first-order value/gradient API.
template <typename Real, int variables, int order = 1, AutoExpandDegree degree = AutoExpandDegree::Total,
    AutoExpandStorage storage = AutoExpandStorage::Derivatives>
struct AutoExpand : detail::DualData<Real, variables,
                  int(detail::dualSize<variables, order, degree>() <= detail::kDualSizeLimit
                          ? detail::dualSize<variables, order, degree>()
                          : 1)> {
    static_assert(variables > 0);
    static_assert(order >= 0);
    static_assert(degree == AutoExpandDegree::Total || degree == AutoExpandDegree::Tensor);
    static_assert(storage == AutoExpandStorage::Derivatives || storage == AutoExpandStorage::Taylor);
    static_assert(detail::dualSize<variables, order, degree>() <= detail::kDualSizeLimit,
        "AutoExpand coefficient count exceeds the fixed Vector index range");

    using ValueType = Real;
    using MultiIndex = Vector<int, variables>;
    static constexpr int kVariables = variables;
    static constexpr int kOrder = order;
    static constexpr AutoExpandDegree kDegree = degree;
    static constexpr AutoExpandStorage kStorage = storage;
    static constexpr int kSize =
        int(detail::dualSize<variables, order, degree>() <= detail::kDualSizeLimit
                ? detail::dualSize<variables, order, degree>()
                : 1);
    using Data = detail::DualData<Real, variables, kSize>;
    using Data::value;

    MATHLIB_HD constexpr AutoExpand() = default;
    MATHLIB_HD constexpr explicit AutoExpand(Real a) {
        value = a;
    }
    MATHLIB_HD constexpr AutoExpand(Real a, Vector<Real, variables> const& gradientValue)
        requires(order > 0)
        : AutoExpand(a) {
        this->gradient = gradientValue;
    }

    MATHLIB_HD static constexpr int size() {
        return kSize;
    }
    MATHLIB_HD static constexpr bool contains(MultiIndex const& alpha) {
        int remaining = order;
        for (int axis = 0; axis < variables; ++axis) {
            if (alpha[axis] < 0 || alpha[axis] > order) {
                return false;
            }
            if constexpr (degree == AutoExpandDegree::Total) {
                if (alpha[axis] > remaining) {
                    return false;
                }
                remaining -= alpha[axis];
            }
        }
        return true;
    }

    // Total: increasing total degree, then descending lexicographic exponents.
    // Tensor: mixed-radix order, first axis fastest. In both layouts every proper
    // componentwise subindex precedes its parent, permitting triangular recurrences.
    MATHLIB_HD static constexpr int index(MultiIndex const& alpha) {
        if (!contains(alpha)) {
            return -1;
        }
        if constexpr (degree == AutoExpandDegree::Tensor) {
            int result = 0;
            int stride = 1;
            for (int axis = 0; axis < variables; ++axis) {
                result += alpha[axis] * stride;
                stride *= order + 1;
            }
            return result;
        } else {
            int remaining = 0;
            for (int axis = 0; axis < variables; ++axis) {
                remaining += alpha[axis];
            }
            int result =
                int(detail::dualBinomialSize(size_t(remaining) + variables - 1, variables));
            for (int axis = 0; axis < variables - 1; ++axis) {
                for (int power = remaining; power > alpha[axis]; --power) {
                    result += exactDegreeCount(remaining - power, variables - axis - 1);
                }
                remaining -= alpha[axis];
            }
            return result;
        }
    }
    MATHLIB_HD static constexpr MultiIndex multiIndex(int flat) {
        assert(flat >= 0 && flat < kSize);
        MultiIndex alpha{0};
        if constexpr (degree == AutoExpandDegree::Tensor) {
            for (int axis = 0; axis < variables; ++axis) {
                alpha[axis] = flat % (order + 1);
                flat /= order + 1;
            }
        } else {
            int remaining = 0;
            while (flat >= exactDegreeCount(remaining, variables)) {
                flat -= exactDegreeCount(remaining, variables);
                ++remaining;
            }
            for (int axis = 0; axis < variables - 1; ++axis) {
                int power = remaining;
                while (flat >= exactDegreeCount(remaining - power, variables - axis - 1)) {
                    flat -= exactDegreeCount(remaining - power, variables - axis - 1);
                    --power;
                }
                alpha[axis] = power;
                remaining -= power;
            }
            alpha[variables - 1] = remaining;
        }
        return alpha;
    }

    // Raw storage access. Indices must be present; use contains/index to query bounds.
    MATHLIB_HD constexpr Real& operator[](int flat) {
        assert(flat >= 0 && flat < kSize);
        if (flat == 0) {
            return value;
        }
        if constexpr (order > 0) {
            if constexpr (degree == AutoExpandDegree::Total) {
                if (flat <= variables) {
                    return this->gradient[flat - 1];
                }
                if constexpr (kSize > variables + 1) {
                    return this->higher_[flat - variables - 1];
                }
            } else {
                int stride = 1;
                int precedingGradients = 0;
                for (int axis = 0; axis < variables; ++axis) {
                    if (flat == stride) {
                        return this->gradient[axis];
                    }
                    precedingGradients += stride < flat ? 1 : 0;
                    stride *= order + 1;
                }
                if constexpr (kSize > variables + 1) {
                    return this->higher_[flat - precedingGradients - 1];
                }
            }
        }
        assert(false);
        return value;
    }
    MATHLIB_HD constexpr Real const& operator[](int flat) const {
        return const_cast<AutoExpand&>(*this)[flat];
    }
    MATHLIB_HD constexpr Real& coefficient(MultiIndex const& alpha) {
        return (*this)[index(alpha)];
    }
    MATHLIB_HD constexpr Real const& coefficient(MultiIndex const& alpha) const {
        return (*this)[index(alpha)];
    }

    // Derived normalization: Dᵅf = α! cᵅ. Apply factors successively, avoiding
    // an integer factorial and the spurious 0·∞ from a separately overflowing α!.
    // Symbol directory: cᵅ → Taylor coefficient; α! → multi-index factorial.
    // Code names: alpha → α; result → converted coefficient.
    MATHLIB_HD constexpr Real derivative(MultiIndex const& alpha) const {
        Real result = coefficient(alpha);
        if constexpr (storage == AutoExpandStorage::Taylor) {
            result = scaleFactorial<true>(result, alpha);
        }
        return result;
    }
    MATHLIB_HD constexpr Real taylorCoefficient(MultiIndex const& alpha) const {
        Real result = coefficient(alpha);
        if constexpr (storage == AutoExpandStorage::Derivatives) {
            result = scaleFactorial<false>(result, alpha);
        }
        return result;
    }
    MATHLIB_HD constexpr void setDerivative(MultiIndex const& alpha, Real derivativeValue) {
        if constexpr (storage == AutoExpandStorage::Taylor) {
            derivativeValue = scaleFactorial<false>(derivativeValue, alpha);
        }
        coefficient(alpha) = derivativeValue;
    }
    MATHLIB_HD constexpr void setTaylorCoefficient(MultiIndex const& alpha, Real taylorValue) {
        if constexpr (storage == AutoExpandStorage::Derivatives) {
            taylorValue = scaleFactorial<true>(taylorValue, alpha);
        }
        coefficient(alpha) = taylorValue;
    }

    // Seed xₖ: D⁰xₖ = x and Dᵉᵏxₖ = 1; all other coefficients vanish.
    // Symbol directory: eₖ → unit multi-index; x → expansion point.
    // Code names: k → independent-variable axis.
    MATHLIB_HD static constexpr AutoExpand variable(Real x, int k) {
        assert(k >= 0 && k < variables);
        AutoExpand result(x);
        if constexpr (order > 0) {
            result.gradient[k] = Real(1);
        }
        return result;
    }

    MATHLIB_HD constexpr AutoExpand& operator+=(AutoExpand const& other) {
        for (int i = 0; i < kSize; ++i) {
            (*this)[i] += other[i];
        }
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator-=(AutoExpand const& other) {
        for (int i = 0; i < kSize; ++i) {
            (*this)[i] -= other[i];
        }
        return *this;
    }
    template <int otherOrder>
        requires(otherOrder != order)
    MATHLIB_HD constexpr AutoExpand& operator+=(
        AutoExpand<Real, variables, otherOrder, degree, storage> const& other) {
        for (int i = 0; i < kSize; ++i) {
            MultiIndex const alpha = multiIndex(i);
            if (other.contains(alpha)) {
                (*this)[i] += other.coefficient(alpha);
            }
        }
        return *this;
    }
    template <int otherOrder>
        requires(otherOrder != order)
    MATHLIB_HD constexpr AutoExpand& operator-=(
        AutoExpand<Real, variables, otherOrder, degree, storage> const& other) {
        for (int i = 0; i < kSize; ++i) {
            MultiIndex const alpha = multiIndex(i);
            if (other.contains(alpha)) {
                (*this)[i] -= other.coefficient(alpha);
            }
        }
        return *this;
    }
    template <int otherOrder>
        requires(otherOrder != order)
    MATHLIB_HD constexpr AutoExpand& operator*=(
        AutoExpand<Real, variables, otherOrder, degree, storage> const& other) {
        AutoExpand converted;
        for (int i = 0; i < kSize; ++i) {
            MultiIndex const alpha = multiIndex(i);
            if (other.contains(alpha)) {
                converted[i] = other.coefficient(alpha);
            }
        }
        return *this *= converted;
    }
    MATHLIB_HD constexpr AutoExpand& operator*=(AutoExpand const& other) {
        if constexpr (order == 1 && (degree == AutoExpandDegree::Total || variables == 1)) {
            // Derived product rule: ∂(ab) = a∂b + b∂a.
            // Symbol directory: a,b → factors; ∂ → gradient.
            // Code names: value → a; other → b; gradient → ∂a.
            this->gradient = other.value * this->gradient + value * other.gradient;
            value *= other.value;
        } else {
            // Derived convolution: (ab)ᵅ = Σβ≤α w(α,β) aᵝ bᵅ⁻ᵝ.
            // Symbol directory: w → (α choose β) for derivatives, 1 for Taylor.
            // Code names: alpha → α; beta → β; result → ab.
            AutoExpand result;
            for (int i = 0; i < kSize; ++i) {
                MultiIndex const alpha = multiIndex(i);
                MultiIndex beta{0};
                do {
                    result[i] += weightedProduct(
                        alpha, beta, coefficient(beta), other.coefficient(alpha - beta));
                } while (detail::dualNextSubindex(beta, alpha));
            }
            *this = result;
        }
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator/=(AutoExpand const& other) {
        if constexpr (order == 1 && (degree == AutoExpandDegree::Total || variables == 1)) {
            // Derived quotient rule: ∂(a/b) = (∂a − (a/b)∂b)/b.
            // Symbol directory: a → numerator; b → denominator; ∂ → gradient.
            // Code names: ratio → a/b; other → b.
            Real const ratio = value / other.value;
            this->gradient = (this->gradient - ratio * other.gradient) * (Real(1) / other.value);
            value = ratio;
        } else {
            // Derived triangular solve from a = bq, requiring b⁰ ≠ 0:
            // q⁰ = a⁰/b⁰; qᵅ = (aᵅ − Σ₀<β≤α w(α,β)bᵝqᵅ⁻ᵝ)/b⁰.
            // Symbol directory: w → Leibniz weight (1 in Taylor storage).
            // Code names: result → q; other → b; alpha → α; beta → β.
            AutoExpand result(value / other.value);
            for (int i = 1; i < kSize; ++i) {
                MultiIndex const alpha = multiIndex(i);
                MultiIndex beta{0};
                Real remainder = (*this)[i];
                while (detail::dualNextSubindex(beta, alpha)) {
                    remainder -= weightedProduct(
                        alpha, beta, other.coefficient(beta), result.coefficient(alpha - beta));
                }
                result[i] = remainder / other.value;
            }
            *this = result;
        }
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator+=(Real other) {
        value += other;
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator-=(Real other) {
        value -= other;
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator*=(Real other) {
        for (int i = 0; i < kSize; ++i) {
            (*this)[i] *= other;
        }
        return *this;
    }
    MATHLIB_HD constexpr AutoExpand& operator/=(Real other) {
        value /= other;
        Real const inverse = Real(1) / other;
        for (int i = 1; i < kSize; ++i) {
            (*this)[i] *= inverse;
        }
        return *this;
    }

    friend MATHLIB_HD constexpr AutoExpand operator-(AutoExpand a) {
        for (int i = 0; i < kSize; ++i) {
            a[i] = -a[i];
        }
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator+(AutoExpand a, AutoExpand const& b) {
        a += b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator-(AutoExpand a, AutoExpand const& b) {
        a -= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator*(AutoExpand a, AutoExpand const& b) {
        a *= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator/(AutoExpand a, AutoExpand const& b) {
        a /= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator+(AutoExpand a, Real b) {
        a += b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator+(Real a, AutoExpand b) {
        b += a;
        return b;
    }
    friend MATHLIB_HD constexpr AutoExpand operator-(AutoExpand a, Real b) {
        a -= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator-(Real a, AutoExpand const& b) {
        return -b + a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator*(AutoExpand a, Real b) {
        a *= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator*(Real a, AutoExpand b) {
        b *= a;
        return b;
    }
    friend MATHLIB_HD constexpr AutoExpand operator/(AutoExpand a, Real b) {
        a /= b;
        return a;
    }
    friend MATHLIB_HD constexpr AutoExpand operator/(Real a, AutoExpand const& b) {
        return AutoExpand(a) / b;
    }
    friend MATHLIB_HD constexpr bool operator<(AutoExpand const& a, AutoExpand const& b) {
        return a.value < b.value;
    }
    friend MATHLIB_HD constexpr bool operator>(AutoExpand const& a, AutoExpand const& b) {
        return a.value > b.value;
    }
    friend MATHLIB_HD constexpr bool operator<(AutoExpand const& a, Real b) {
        return a.value < b;
    }
    friend MATHLIB_HD constexpr bool operator>(AutoExpand const& a, Real b) {
        return a.value > b;
    }
    friend MATHLIB_HD constexpr bool operator<=(AutoExpand const& a, Real b) {
        return a.value <= b;
    }
    friend MATHLIB_HD constexpr bool operator>=(AutoExpand const& a, Real b) {
        return a.value >= b;
    }
    friend MATHLIB_HD constexpr bool operator==(AutoExpand const& a, Real b) {
        return a.value == b;
    }

    // Derived Leibniz term: w aᵝ bᵅ⁻ᵝ, w = ∏ᵢ (αᵢ choose βᵢ) for derivatives,
    // w = 1 for Taylor. Each binomial factor is ≥ 1. Grow the smaller operand
    // before multiplying them to avoid an overflowing weight or underflowing
    // unweighted product when the weighted term itself remains representable.
    // Symbol directory: α → output index; β → left factor's index; w → weight.
    // Code names: alpha → α; beta → β; left → aᵝ; right → bᵅ⁻ᵝ.
    MATHLIB_HD static constexpr Real weightedProduct(
        MultiIndex const& alpha, MultiIndex const& beta, Real left, Real right) {
        if constexpr (storage == AutoExpandStorage::Derivatives) {
            if (left != Real(0) && right != Real(0)) {
                for (int axis = 0; axis < variables; ++axis) {
                    int const k = beta[axis] < alpha[axis] - beta[axis] ? beta[axis]
                                                                        : alpha[axis] - beta[axis];
                    for (int j = 1; j <= k; ++j) {
                        Real const factor = Real(alpha[axis] - k + j) / Real(j);
                        Real const leftMagnitude = left < Real(0) ? -left : left;
                        Real const rightMagnitude = right < Real(0) ? -right : right;
                        if (leftMagnitude < rightMagnitude) {
                            left *= factor;
                        } else {
                            right *= factor;
                        }
                    }
                }
            }
        }
        return left * right;
    }

private:
    MATHLIB_HD static constexpr int exactDegreeCount(int total, int axes) {
        return int(detail::dualBinomialSize(size_t(total) + axes - 1, axes - 1));
    }
    template <bool multiply>
    MATHLIB_HD static constexpr Real scaleFactorial(Real result, MultiIndex const& alpha) {
        for (int axis = 0; axis < variables; ++axis) {
            for (int j = 2; j <= alpha[axis]; ++j) {
                if constexpr (multiply) {
                    result *= Real(j);
                } else {
                    result /= Real(j);
                }
            }
        }
        return result;
    }
};

// Mixed orders operate on zero-extended polynomials, truncated to the higher order.
template <typename Real, int variables, int leftOrder, int rightOrder, AutoExpandDegree degree,
    AutoExpandStorage storage>
    requires(leftOrder != rightOrder)
MATHLIB_HD constexpr auto operator+(AutoExpand<Real, variables, leftOrder, degree, storage> const& a,
    AutoExpand<Real, variables, rightOrder, degree, storage> const& b) {
    if constexpr (leftOrder > rightOrder) {
        auto result = a;
        result += b;
        return result;
    } else {
        auto result = b;
        result += a;
        return result;
    }
}

template <typename Real, int variables, int leftOrder, int rightOrder, AutoExpandDegree degree,
    AutoExpandStorage storage>
    requires(leftOrder != rightOrder)
MATHLIB_HD constexpr auto operator-(AutoExpand<Real, variables, leftOrder, degree, storage> const& a,
    AutoExpand<Real, variables, rightOrder, degree, storage> const& b) {
    if constexpr (leftOrder > rightOrder) {
        auto result = a;
        result -= b;
        return result;
    } else {
        auto result = -b;
        result += a;
        return result;
    }
}

template <typename Real, int variables, int leftOrder, int rightOrder, AutoExpandDegree degree,
    AutoExpandStorage storage>
    requires(leftOrder != rightOrder)
MATHLIB_HD constexpr auto operator*(AutoExpand<Real, variables, leftOrder, degree, storage> const& a,
    AutoExpand<Real, variables, rightOrder, degree, storage> const& b) {
    if constexpr (leftOrder > rightOrder) {
        auto result = a;
        result *= b;
        return result;
    } else {
        auto result = b;
        result *= a;
        return result;
    }
}

// Scalar accessors let generic formulas read the value of either a Real or a AutoExpand.
template <typename Real>
MATHLIB_HD constexpr Real scalarValue(Real a) {
    return a;
}
template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD constexpr Real scalarValue(AutoExpand<Real, variables, order, degree, storage> const& a) {
    return a.value;
}

// Derived triangular solve from s² = a, valid for a⁰ > 0:
// s⁰ = √a⁰; sᵅ = (aᵅ − Σβ≤α,β≠0,α w(α,β)sᵝsᵅ⁻ᵝ)/(2s⁰).
// Symbol directory: α,β → multi-indices; w → Leibniz weight (1 for Taylor).
// Code names: root → s⁰; result → s; alpha → α; beta → β.
// Preserve the original convention: a nonpositive/NaN root has zero higher
// coefficients. This convention does not assert differentiability at a⁰ = 0.
template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
MATHLIB_HD inline AutoExpand<Real, variables, order, degree, storage> sqrt(
    AutoExpand<Real, variables, order, degree, storage> const& a) {
    using D = AutoExpand<Real, variables, order, degree, storage>;
    using MultiIndex = typename D::MultiIndex;
    Real const root = mathlib::sqrt(a.value);
    if constexpr (order == 1 && (degree == AutoExpandDegree::Total || variables == 1)) {
        Real const scale = root > Real(0) ? Real(0.5) / root : Real(0);
        return D(root, scale * a.gradient);
    } else {
        D result(root);
        if (root > Real(0)) {
            for (int i = 1; i < D::size(); ++i) {
                MultiIndex const alpha = D::multiIndex(i);
                MultiIndex beta{0};
                Real remainder = a[i];
                while (detail::dualNextSubindex(beta, alpha)) {
                    if (beta == alpha) {
                        break;
                    }
                    remainder -= D::weightedProduct(
                        alpha, beta, result.coefficient(beta), result.coefficient(alpha - beta));
                }
                result[i] = (remainder / root) * Real(0.5);
            }
        }
        return result;
    }
}

template <typename T>
struct IsAutoExpand : std::false_type {};
template <typename Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
struct IsAutoExpand<AutoExpand<Real, variables, order, degree, storage>> : std::true_type {};

inline std::ostream& operator<<(std::ostream& out, AutoExpandDegree degree) {
    switch (degree) {
    case AutoExpandDegree::Total: return out << "Total";
    case AutoExpandDegree::Tensor: return out << "Tensor";
    }
    return out << "AutoExpandDegree(" << static_cast<int>(degree) << ')';
}

inline std::ostream& operator<<(std::ostream& out, AutoExpandStorage storage) {
    switch (storage) {
    case AutoExpandStorage::Derivatives: return out << "Derivatives";
    case AutoExpandStorage::Taylor: return out << "Taylor";
    }
    return out << "AutoExpandStorage(" << static_cast<int>(storage) << ')';
}

namespace detail {
    template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
    struct CoefficientFormat<AutoExpand<Real, variables, order, degree, storage>> {
        using D = AutoExpand<Real, variables, order, degree, storage>;
        static constexpr int size = D::size();

        static std::ostream& describe(std::ostream& out) {
            return out << "AutoExpand(variables=" << variables << ", order=" << order
                << ", degree=" << degree << ", storage=" << storage << ')';
        }

        static std::ostream& label(std::ostream& out, int index) {
            if (index == 0) {
                return out << "value";
            }
            out << (storage == AutoExpandStorage::Derivatives ? 'd' : 'c');
            return out << D::multiIndex(index);
        }
    };
} // namespace detail

template <class Real, int variables, int order, AutoExpandDegree degree, AutoExpandStorage storage>
std::ostream& operator<<(std::ostream& out, AutoExpand<Real, variables, order, degree, storage> const& value) {
    using Format = detail::CoefficientFormat<AutoExpand<Real, variables, order, degree, storage>>;
    Format::describe(out) << '{';
    for (int i = 0; i < Format::size; ++i) {
        if (i != 0) {
            out << ", ";
        }
        Format::label(out, i) << '=';
        detail::writeValue(out, value[i]);
    }
    return out << '}';
}

// Compatibility names for code written before the AutoExpand rename.
using DualDegree = AutoExpandDegree;
using DualStorage = AutoExpandStorage;
template <typename Real, int variables, int order = 1,
    AutoExpandDegree degree = AutoExpandDegree::Total,
    AutoExpandStorage storage = AutoExpandStorage::Derivatives>
using Dual = AutoExpand<Real, variables, order, degree, storage>;
template <typename T>
using IsDual = IsAutoExpand<T>;

} // namespace mathlib
