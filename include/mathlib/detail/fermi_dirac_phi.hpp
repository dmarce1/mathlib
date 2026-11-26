#pragma once

#include <array>
#include <cmath>

#include <mathlib/auto_expand.hpp>
#include <mathlib/fermi_dirac_scalar.hpp>

namespace mathlib::fermi_detail {

inline long double phiBinomial(long double exponent, int order) {
    long double result = 1;
    for (int i = 1; i <= order; ++i) {
        result *= (exponent - (i - 1)) / i;
    }
    return result;
}

// Coefficient of t^order in (1+t)^left * (1+y*t)^right.
inline long double phiConvolution(long double left, long double right,
    long double y, int order) {
    if (y == 0) {
        return phiBinomial(left, order);
    }
    if (y == 1) {
        return phiBinomial(left + right, order);
    }
    long double l = 1;
    long double r = phiBinomial(right, order);
    long double sum = r;
    for (int j = 1; j <= order; ++j) {
        l *= (left - (j - 1)) / j;
        r *= (order - j + 1) / (right - (order - j));
        sum = std::fma(sum, y, l * r);
    }
    return sum;
}

// Normalized x/beta derivative of x^k sqrt(x(1+beta*x/2)), optionally
// multiplied by x^xPower before conversion to the working scalar type.
inline Scaled stablePhiCoefficientScaled(int k, int a, int b,
    long double x, long double beta, int xPower = 0) {
    auto product = Scaled::from(beta);
    product.multiply(x);
    product.multiply(0.5L);
    long double const bx = product.value<long double>();
    Scaled z;
    long double y;
    if (std::isfinite(bx)) {
        z = Scaled::from(1 + bx);
        y = bx / (1 + bx);
    } else {
        z = product;
        y = 1;
    }
    auto inverseZ = Scaled::from(1 / z.mantissa);
    inverseZ.exponent -= z.exponent;
    auto q = Scaled::from(x);
    q.multiply(0.5L);
    q.multiply(inverseZ);
    auto root = Scaled::from(x);
    root.multiply(z);
    root = root.squareRoot();
    Scaled result;
    long double sum;
    int power;
    if (a <= k + 1) {
        result = root;
        power = k - a + xPower;
        for (int i = 1; i <= b; ++i) {
            result.multiply((1.5L - i) / i);
            result.multiply(q);
        }
        sum = phiConvolution(k + 0.5L + b, 0.5L - b, y, a);
    } else {
        // D_x^(k+2) phi_k = -C_k*x^(-3/2)*(1+beta*x/2)^(-k-3/2).
        // This exact identity preserves the small derivatives of the leading
        // ultrarelativistic polynomial instead of cancelling its large terms.
        constexpr std::array<long double, 4> constants{0.25L, 0.375L, 0.9375L, 3.28125L};
        auto inverseRoot = Scaled::from(1 / root.mantissa);
        inverseRoot.exponent -= root.exponent;
        result = Scaled::from(-constants[k]);
        for (int i = 0; i < 3; ++i) {
            result.multiply(inverseRoot);
        }
        for (int i = 0; i < k; ++i) {
            result.multiply(inverseZ);
        }
        for (int i = 1; i <= b; ++i) {
            result.multiply((-k - 0.5L - i) / i);
            result.multiply(q);
        }
        int const m = a - k - 2;
        power = xPower - m;
        for (int i = m + 1; i <= a; ++i) {
            result.multiply(1.L / i);
        }
        sum = phiConvolution(b - 1.5L, -k - 1.5L - b, y, m);
    }
    auto const xScale = Scaled::from(x);
    auto inverseX = Scaled::from(1 / xScale.mantissa);
    inverseX.exponent -= xScale.exponent;
    for (int i = 0; i < power; ++i) {
        result.multiply(xScale);
    }
    for (int i = 0; i < -power; ++i) {
        result.multiply(inverseX);
    }
    result.multiply(sum);
    return result;
}

inline long double stablePhiCoefficient(int k, int a, int b,
    long double x, long double beta, int xPower = 0) {
    return stablePhiCoefficientScaled(k, a, b, x, beta, xPower).value<long double>();
}

template <int P>
auto stablePhiCoefficients(long double x, long double beta) {
    using Parameter = AutoExpand<long double, 2, P,
        AutoExpandDegree::Total, AutoExpandStorage::Taylor>;
    std::array<Parameter, 4> result;
    for (int p = 0; p < Parameter::size(); ++p) {
        auto const alpha = Parameter::multiIndex(p);
        for (int k = 0; k < 4; ++k) {
            result[k][p] = stablePhiCoefficient(k, alpha[0], alpha[1], x, beta);
        }
    }
    return result;
}

} // namespace mathlib::fermi_detail
