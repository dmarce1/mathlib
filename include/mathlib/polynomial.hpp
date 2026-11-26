#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <span>
#include <stdexcept>
#include <utility>

#include <mathlib/format.hpp>

namespace mathlib {

using std::size_t;

// Adapted from Dominic Marcello's astrolib/math/Polynomial.hpp.
// Coefficients are ascending powers. Capacity counts coefficients, not degree.
template <typename T, size_t Capacity = 64>
class Polynomial {
    static_assert(Capacity > 0);
    std::array<T, Capacity> coefficients_{};
    size_t size_ = 0;

    constexpr void trim() {
        while (size_ > 0 && coefficients_[size_ - 1] == T(0)) {
            --size_;
        }
    }

public:
    using value_type = T;
    static constexpr size_t capacity = Capacity;

    constexpr Polynomial() = default;
    explicit constexpr Polynomial(size_t count) : size_(count) {
        if (count > Capacity) {
            throw std::length_error("Polynomial capacity exceeded");
        }
    }
    constexpr Polynomial(std::initializer_list<T> values) : Polynomial(values.size()) {
        std::copy(values.begin(), values.end(), coefficients_.begin());
        trim();
    }
    static constexpr Polynomial constant(T const &value) {
        return Polynomial{value};
    }
    static constexpr Polynomial monomial(size_t degree, T const &value = T(1)) {
        if (degree >= Capacity) {
            throw std::length_error("Polynomial capacity exceeded");
        }
        Polynomial result(degree + 1);
        result[degree] = value;
        return result;
    }
    constexpr size_t size() const {
        return size_;
    }
    // The zero polynomial has degree -1, including explicitly allocated zeros.
    constexpr int degree() const {
        size_t count = size_;
        while (count > 0 && coefficients_[count - 1] == T(0)) {
            --count;
        }
        return int(count) - 1;
    }
    constexpr T leading() const {
        int const d = degree();
        return d < 0 ? T(0) : coefficients_[size_t(d)];
    }
    constexpr T &operator[](size_t index) {
        if (index >= size_) {
            throw std::out_of_range("Polynomial coefficient index");
        }
        return coefficients_[index];
    }
    constexpr T const &operator[](size_t index) const {
        if (index >= size_) {
            throw std::out_of_range("Polynomial coefficient index");
        }
        return coefficients_[index];
    }
    constexpr T coefficient(size_t index) const {
        return index < size_ ? coefficients_[index] : T(0);
    }
    template <typename X>
    constexpr auto operator()(X const &x) const {
        using Result = decltype(T{} * x + T{});
        Result result(T(0));
        for (size_t i = size_; i > 0; --i) {
            result = result * x + coefficients_[i - 1];
        }
        return result;
    }
    constexpr Polynomial canonicalized() const {
        Polynomial result = *this;
        result.trim();
        return result;
    }
    constexpr Polynomial operator+() const {
        return *this;
    }
    constexpr Polynomial operator-() const {
        Polynomial result = *this;
        for (size_t i = 0; i < size_; ++i) {
            result[i] = -result[i];
        }
        return result;
    }
    constexpr Polynomial &operator+=(Polynomial const &other) {
        size_ = std::max(size_, other.size_);
        for (size_t i = 0; i < other.size_; ++i) {
            coefficients_[i] += other.coefficients_[i];
        }
        trim();
        return *this;
    }
    constexpr Polynomial &operator-=(Polynomial const &other) {
        return *this += -other;
    }
    constexpr Polynomial &operator*=(T const &scale) {
        T const scalar = scale;
        for (size_t i = 0; i < size_; ++i) {
            coefficients_[i] *= scalar;
        }
        trim();
        return *this;
    }
    constexpr Polynomial &operator/=(T const &scale) {
        T const scalar = scale;
        if (scalar == T(0)) {
            throw std::domain_error("Polynomial division by zero scalar");
        }
        for (size_t i = 0; i < size_; ++i) {
            coefficients_[i] /= scalar;
        }
        trim();
        return *this;
    }
    constexpr Polynomial &operator*=(Polynomial const &other) {
        return *this = *this * other;
    }
    friend constexpr Polynomial operator+(Polynomial a, Polynomial const &b) {
        return a += b;
    }
    friend constexpr Polynomial operator-(Polynomial a, Polynomial const &b) {
        return a -= b;
    }
    friend constexpr Polynomial operator*(Polynomial a, T const &b) {
        return a *= b;
    }
    friend constexpr Polynomial operator*(T const &a, Polynomial b) {
        return b *= a;
    }
    friend constexpr Polynomial operator/(Polynomial a, T const &b) {
        return a /= b;
    }
    friend constexpr Polynomial operator*(Polynomial const &a, Polynomial const &b) {
        int const da = a.degree();
        int const db = b.degree();
        if (da < 0 || db < 0) {
            return {};
        }
        Polynomial result(size_t(da) + size_t(db) + 1);
        for (int i = 0; i <= da; ++i) {
            for (int j = 0; j <= db; ++j) {
                result[size_t(i + j)] += a[size_t(i)] * b[size_t(j)];
            }
        }
        result.trim();
        return result;
    }
    // Field-valued coefficients are required for quotient/remainder.
    constexpr std::pair<Polynomial, Polynomial> divide(Polynomial const &divisor) const {
        int const dd = divisor.degree();
        int const dr = degree();
        if (dd < 0) {
            throw std::domain_error("Polynomial division by zero polynomial");
        }
        if (dr < dd) {
            return {{}, canonicalized()};
        }
        Polynomial remainder = canonicalized();
        Polynomial quotient(size_t(dr - dd) + 1);
        T const lead = divisor[size_t(dd)];
        for (int k = dr; k >= dd; --k) {
            T const c = remainder[size_t(k)] / lead;
            quotient[size_t(k - dd)] = c;
            for (int j = 0; j < dd; ++j) {
                remainder[size_t(j + k - dd)] -= c * divisor[size_t(j)];
            }
            // The eliminated coefficient is algebraically zero, not a residual.
            remainder[size_t(k)] = T(0);
        }
        quotient.trim();
        remainder.trim();
        return {quotient, remainder};
    }
    friend constexpr Polynomial operator/(Polynomial const &a, Polynomial const &b) {
        return a.divide(b).first;
    }
    friend constexpr Polynomial operator%(Polynomial const &a, Polynomial const &b) {
        return a.divide(b).second;
    }
    constexpr Polynomial &operator/=(Polynomial const &other) {
        return *this = *this / other;
    }
    constexpr Polynomial &operator%=(Polynomial const &other) {
        return *this = *this % other;
    }
    friend constexpr bool operator==(Polynomial const &a, Polynomial const &b) {
        for (size_t i = 0; i < std::max(a.size_, b.size_); ++i) {
            if (a.coefficient(i) != b.coefficient(i)) {
                return false;
            }
        }
        return true;
    }
    // composeAffine(a,b)(x) = p(a*x+b); shift/scale preserve astrolib semantics.
    constexpr Polynomial composeAffine(T const &a, T const &b) const {
        Polynomial result;
        for (int k = degree(); k >= 0; --k) {
            Polynomial next(size_t(degree() - k) + 1);
            for (size_t j = 0; j < result.size_; ++j) {
                next[j] += b * result[j];
                next[j + 1] += a * result[j];
            }
            next[0] += coefficients_[size_t(k)];
            result = next.canonicalized();
        }
        return result;
    }
    constexpr Polynomial shift(T const &dx) const {
        return composeAffine(T(1), -dx);
    }
    constexpr Polynomial scale(T const &a) const {
        if (a == T(0)) {
            throw std::domain_error("Polynomial coordinate scale must be nonzero");
        }
        return composeAffine(T(1) / a, T(0));
    }
    constexpr Polynomial derivative(size_t order = 1) const {
        Polynomial result = canonicalized();
        for (size_t k = 0; k < order && result.size_ > 0; ++k) {
            for (size_t n = 1; n < result.size_; ++n) {
                result.coefficients_[n - 1] = T(n) * result.coefficients_[n];
            }
            result.coefficients_[result.size_ - 1] = T(0);
            --result.size_;
        }
        return result;
    }
    constexpr Polynomial integral(T const &constant = T(0)) const {
        int const d = degree();
        Polynomial result(size_t(d + 2));
        result[0] = constant;
        for (int n = 0; n <= d; ++n) {
            result[size_t(n + 1)] = coefficients_[size_t(n)] / T(n + 1);
        }
        result.trim();
        return result;
    }
    friend std::ostream &operator<<(std::ostream &os, Polynomial const &polynomial) {
        os << "Polynomial{coefficients=";
        detail::writeSequence(os, std::span<T const>(polynomial.coefficients_.data(), polynomial.size_));
        return os << '}';
    }
};

template <typename T, size_t C>
constexpr Polynomial<T, C> derivative(Polynomial<T, C> const &p, size_t order = 1) {
    return p.derivative(order);
}

template <typename T, size_t C>
constexpr T integrate(Polynomial<T, C> const &p, T const &a, T const &b) {
    auto const q = p.integral();
    return q(b) - q(a);
}

template <typename T, size_t C>
constexpr Polynomial<T, C> pow(Polynomial<T, C> base, size_t exponent) {
    auto result = Polynomial<T, C>::constant(T(1));
    while (exponent > 0) {
        if ((exponent & 1) != 0) {
            result *= base;
        }
        exponent >>= 1;
        if (exponent > 0) {
            base *= base;
        }
    }
    return result;
}

template <typename T, size_t C = 64>
constexpr Polynomial<T, C> legendrePolynomial(size_t order) {
    using P = Polynomial<T, C>;
    if (order >= C) {
        throw std::length_error("Legendre polynomial capacity exceeded");
    }
    if (order == 0) {
        return P::constant(T(1));
    }
    auto previous = P::constant(T(1));
    auto current = P::monomial(1);
    auto const x = current;
    for (size_t n = 1; n < order; ++n) {
        auto next = (T(2 * n + 1) * x * current - T(n) * previous) / T(n + 1);
        previous = current;
        current = next;
    }
    return order == 0 ? previous : current;
}

template <typename T, size_t C = 64>
constexpr Polynomial<T, C> hermitePolynomial(size_t order) {
    using P = Polynomial<T, C>;
    if (order >= C) {
        throw std::length_error("Hermite polynomial capacity exceeded");
    }
    if (order == 0) {
        return P::constant(T(1));
    }
    auto previous = P::constant(T(1));
    auto const x = P::monomial(1);
    auto current = T(2) * x;
    for (size_t n = 1; n < order; ++n) {
        auto next = T(2) * (x * current - T(n) * previous);
        previous = current;
        current = next;
    }
    return order == 0 ? previous : current;
}

template <typename T, size_t C = 64>
constexpr Polynomial<T, C> laguerrePolynomial(size_t order, T const &alpha = T(0)) {
    using P = Polynomial<T, C>;
    if (order >= C) {
        throw std::length_error("Laguerre polynomial capacity exceeded");
    }
    if (order == 0) {
        return P::constant(T(1));
    }
    auto previous = P::constant(T(1));
    auto const x = P::monomial(1);
    auto current = P::constant(T(1) + alpha) - x;
    for (size_t n = 1; n < order; ++n) {
        auto next = ((P::constant(T(2 * n + 1) + alpha) - x) * current - (T(n) + alpha) * previous) / T(n + 1);
        previous = current;
        current = next;
    }
    return order == 0 ? previous : current;
}

} // namespace mathlib
