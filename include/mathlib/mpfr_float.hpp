// Adapted from hiprec_real in simd/include/hiprec.hpp.
// Original author: dmarce1, November 22, 2022.
#pragma once

#include <algorithm>
#include <compare>
#include <concepts>
#include <memory>
#include <stdint.h>
#include <stdexcept>
#include <string>

// Request MPFR's intmax_t conversions on platforms that do not expose them by default.
#ifdef MPFR_USE_INTMAX_T
#include <mpfr.h>
#else
#define MPFR_USE_INTMAX_T
#include <mpfr.h>
#undef MPFR_USE_INTMAX_T
#endif

namespace mathlib {

/// Host floating-point value with a runtime-selected binary precision.
class MpfrFloat {
    struct Uninitialized {};
    mpfr_t value_;

    MpfrFloat(Uninitialized, mpfr_prec_t bits) {
        if (bits < MPFR_PREC_MIN || bits > MPFR_PREC_MAX) {
            throw std::invalid_argument("MPFR precision is out of range");
        }
        mpfr_init2(value_, bits);
    }

    template <auto operation>
    static MpfrFloat unary(MpfrFloat const& operand) {
        MpfrFloat result(Uninitialized{}, operand.precision());
        operation(result.value_, operand.value_, MPFR_RNDN);
        return result;
    }

    template <auto operation>
    static MpfrFloat binary(MpfrFloat const& left, MpfrFloat const& right) {
        MpfrFloat result(Uninitialized{}, std::max(left.precision(), right.precision()));
        operation(result.value_, left.value_, right.value_, MPFR_RNDN);
        return result;
    }

public:
    using Precision = mpfr_prec_t;
    static constexpr Precision defaultPrecision = 1024;

    MpfrFloat() : MpfrFloat(0) {}

    template <std::integral Integer>
        requires(sizeof(Integer) <= sizeof(uintmax_t))
    explicit MpfrFloat(Integer value, Precision bits = defaultPrecision)
        : MpfrFloat(Uninitialized{}, bits) {
        if constexpr (std::signed_integral<Integer>) {
            mpfr_set_sj(value_, value, MPFR_RNDN);
        } else {
            mpfr_set_uj(value_, value, MPFR_RNDN);
        }
    }

    template <class Real>
        requires(std::same_as<Real, float> || std::same_as<Real, double> || std::same_as<Real, long double>)
    explicit MpfrFloat(Real value, Precision bits = defaultPrecision)
        : MpfrFloat(Uninitialized{}, bits) {
        if constexpr (std::same_as<Real, long double>) {
            mpfr_set_ld(value_, value, MPFR_RNDN);
        } else {
            mpfr_set_d(value_, value, MPFR_RNDN);
        }
    }

    /// Parse a null-terminated base-10 string directly at the requested precision.
    explicit MpfrFloat(char const* value, Precision bits = defaultPrecision)
        : MpfrFloat(Uninitialized{}, bits) {
        if (value == nullptr || mpfr_set_str(value_, value, 10, MPFR_RNDN) != 0) {
            throw std::invalid_argument("invalid MPFR decimal string");
        }
    }

    MpfrFloat(MpfrFloat const& other) : MpfrFloat(Uninitialized{}, other.precision()) {
        mpfr_set(value_, other.value_, MPFR_RNDN);
    }

    MpfrFloat(MpfrFloat&& other) noexcept {
        mpfr_init2(value_, MPFR_PREC_MIN);
        mpfr_swap(value_, other.value_);
    }

    ~MpfrFloat() {
        mpfr_clear(value_);
    }

    MpfrFloat& operator=(MpfrFloat const& other) {
        if (this != &other) {
            if (precision() != other.precision()) {
                mpfr_set_prec(value_, other.precision());
            }
            mpfr_set(value_, other.value_, MPFR_RNDN);
        }
        return *this;
    }

    MpfrFloat& operator=(MpfrFloat&& other) noexcept {
        mpfr_swap(value_, other.value_);
        return *this;
    }

    Precision precision() const noexcept { return mpfr_get_prec(value_); }

    explicit operator float() const { return mpfr_get_flt(value_, MPFR_RNDN); }
    explicit operator double() const { return mpfr_get_d(value_, MPFR_RNDN); }
    explicit operator long double() const { return mpfr_get_ld(value_, MPFR_RNDN); }

    /// Return a decimal string that round-trips at this precision.
    std::string toString() const {
        if (mpfr_nan_p(value_)) {
            return "nan";
        }
        if (mpfr_inf_p(value_)) {
            return mpfr_signbit(value_) ? "-inf" : "inf";
        }
        if (mpfr_zero_p(value_)) {
            return mpfr_signbit(value_) ? "-0" : "0";
        }
        mpfr_exp_t exponent;
        std::unique_ptr<char, decltype(&mpfr_free_str)> digits(
            mpfr_get_str(nullptr, &exponent, 10, 0, value_, MPFR_RNDN), &mpfr_free_str);
        char const* mantissa = digits.get();
        std::string result;
        if (*mantissa == '-') {
            result += '-';
            ++mantissa;
        }
        result += "0.";
        result += mantissa;
        result += 'e';
        result += std::to_string(exponent);
        return result;
    }

    friend MpfrFloat operator+(MpfrFloat const& left, MpfrFloat const& right) {
        return binary<mpfr_add>(left, right);
    }
    friend MpfrFloat operator-(MpfrFloat const& left, MpfrFloat const& right) {
        return binary<mpfr_sub>(left, right);
    }
    friend MpfrFloat operator*(MpfrFloat const& left, MpfrFloat const& right) {
        return binary<mpfr_mul>(left, right);
    }
    friend MpfrFloat operator/(MpfrFloat const& left, MpfrFloat const& right) {
        return binary<mpfr_div>(left, right);
    }
    MpfrFloat operator-() const { return unary<mpfr_neg>(*this); }

    MpfrFloat& operator+=(MpfrFloat const& other) {
        mpfr_add(value_, value_, other.value_, MPFR_RNDN);
        return *this;
    }
    MpfrFloat& operator-=(MpfrFloat const& other) {
        mpfr_sub(value_, value_, other.value_, MPFR_RNDN);
        return *this;
    }
    MpfrFloat& operator*=(MpfrFloat const& other) {
        mpfr_mul(value_, value_, other.value_, MPFR_RNDN);
        return *this;
    }
    MpfrFloat& operator/=(MpfrFloat const& other) {
        mpfr_div(value_, value_, other.value_, MPFR_RNDN);
        return *this;
    }

    friend bool operator==(MpfrFloat const& left, MpfrFloat const& right) {
        return mpfr_equal_p(left.value_, right.value_) != 0;
    }
    friend std::partial_ordering operator<=>(MpfrFloat const& left, MpfrFloat const& right) {
        if (mpfr_unordered_p(left.value_, right.value_)) {
            return std::partial_ordering::unordered;
        }
        int const order = mpfr_cmp(left.value_, right.value_);
        return order <=> 0;
    }

    friend MpfrFloat abs(MpfrFloat const& value);
    friend MpfrFloat sqrt(MpfrFloat const& value);
    friend MpfrFloat exp(MpfrFloat const& value);
    friend MpfrFloat exp2(MpfrFloat const& value);
    friend MpfrFloat log(MpfrFloat const& value);
    friend MpfrFloat log1p(MpfrFloat const& value);
    friend MpfrFloat log2(MpfrFloat const& value);
    friend MpfrFloat sin(MpfrFloat const& value);
    friend MpfrFloat cos(MpfrFloat const& value);
    friend MpfrFloat tan(MpfrFloat const& value);
    friend MpfrFloat asin(MpfrFloat const& value);
    friend MpfrFloat acos(MpfrFloat const& value);
    friend MpfrFloat atan(MpfrFloat const& value);
    friend MpfrFloat erf(MpfrFloat const& value);
    friend MpfrFloat erfc(MpfrFloat const& value);
    friend MpfrFloat gamma(MpfrFloat const& value);
    friend MpfrFloat digamma(MpfrFloat const& value);
    friend MpfrFloat zeta(MpfrFloat const& value);
    friend MpfrFloat pow(MpfrFloat const& base, MpfrFloat const& exponent);
    friend MpfrFloat copysign(MpfrFloat const& magnitude, MpfrFloat const& sign);
};

inline MpfrFloat abs(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_abs>(value); }
inline MpfrFloat sqrt(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_sqrt>(value); }
inline MpfrFloat exp(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_exp>(value); }
inline MpfrFloat exp2(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_exp2>(value); }
inline MpfrFloat log(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_log>(value); }
inline MpfrFloat log1p(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_log1p>(value); }
inline MpfrFloat log2(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_log2>(value); }
inline MpfrFloat sin(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_sin>(value); }
inline MpfrFloat cos(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_cos>(value); }
inline MpfrFloat tan(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_tan>(value); }
inline MpfrFloat asin(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_asin>(value); }
inline MpfrFloat acos(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_acos>(value); }
inline MpfrFloat atan(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_atan>(value); }
inline MpfrFloat erf(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_erf>(value); }
inline MpfrFloat erfc(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_erfc>(value); }
inline MpfrFloat gamma(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_gamma>(value); }
inline MpfrFloat digamma(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_digamma>(value); }
inline MpfrFloat zeta(MpfrFloat const& value) { return MpfrFloat::unary<mpfr_zeta>(value); }
inline MpfrFloat pow(MpfrFloat const& base, MpfrFloat const& exponent) {
    return MpfrFloat::binary<mpfr_pow>(base, exponent);
}
inline MpfrFloat copysign(MpfrFloat const& magnitude, MpfrFloat const& sign) {
    return MpfrFloat::binary<mpfr_copysign>(magnitude, sign);
}

} // namespace mathlib
