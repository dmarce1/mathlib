// Independent analytic checks for arbitrary-order host automatic differentiation.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

#include <mathlib/autodiff.hpp>

namespace {

static_assert(std::is_same_v<mathlib::AutoExpand<double, 2, 3>, mathlib::Dual<double, 2, 3>>);
static_assert(std::is_same_v<mathlib::AutoExpandDegree, mathlib::DualDegree>);
static_assert(std::is_same_v<mathlib::AutoExpandStorage, mathlib::DualStorage>);
static_assert(mathlib::IsAutoExpand<mathlib::AutoExpand<double, 2>>::value);
static_assert(mathlib::IsDual<mathlib::AutoExpand<double, 2>>::value);
static_assert(mathlib::dualCast<mathlib::AutoExpand<double, 2, 3>>(
    mathlib::AutoExpand<double, 2>::variable(2.0, 1)).gradient[1] == 1.0);

void require(bool condition, std::string const& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        throw std::runtime_error(message);
    }
}

template <typename Real>
void near(Real actual, Real expected, std::string const& message) {
    Real const tolerance = std::is_same_v<Real, float> ? Real(3.0e-5) : Real(3.0e-13);
    require(std::isfinite(actual) &&
                std::abs(actual - expected) <= tolerance * std::max(Real(1), std::abs(expected)),
        message + ": actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected));
}

constexpr long double factorial(int n) {
    long double result = 1;
    for (int i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

constexpr long double power(long double x, int n) {
    long double result = 1;
    for (int i = 0; i < n; ++i) {
        result *= x;
    }
    return result;
}

constexpr long double falling(long double x, int n) {
    long double result = 1;
    for (int i = 0; i < n; ++i) {
        result *= x - i;
    }
    return result;
}

template <typename Real, int variables, int order, mathlib::AutoExpandDegree degree,
    mathlib::AutoExpandStorage storage>
void testIndexing() {
    using D = mathlib::AutoExpand<Real, variables, order, degree, storage>;
    static_assert(mathlib::IsAutoExpand<D>::value);
    static_assert(!mathlib::IsAutoExpand<Real>::value);
    std::array<bool, D::size()> seen{};
    int cubeSize = 1;
    for (int axis = 0; axis < variables; ++axis) {
        cubeSize *= order + 1;
    }
    int accepted = 0;
    for (int code = 0; code < cubeSize; ++code) {
        typename D::MultiIndex alpha(0);
        int remainder = code;
        int sum = 0;
        for (int axis = 0; axis < variables; ++axis) {
            alpha[axis] = remainder % (order + 1);
            remainder /= order + 1;
            sum += alpha[axis];
        }
        bool const expected = degree == mathlib::AutoExpandDegree::Tensor || sum <= order;
        require(D::contains(alpha) == expected, "multi-index domain");
        int const flat = D::index(alpha);
        if (expected) {
            require(flat >= 0 && flat < D::size(), "multi-index valid flat index");
            require(!seen[flat], "unique flat index");
            seen[flat] = true;
            require(D::multiIndex(flat) == alpha, "multi-index round trip");
            ++accepted;
        } else {
            require(flat == -1, "excluded total-degree multi-index");
        }
    }
    require(accepted == D::size(), "stored coefficient count");
    for (int axis = 0; axis < variables; ++axis) {
        typename D::MultiIndex alpha(0);
        alpha[axis] = -1;
        require(!D::contains(alpha) && D::index(alpha) == -1, "negative multi-index");
        alpha[axis] = order + 1;
        require(!D::contains(alpha) && D::index(alpha) == -1, "excessive multi-index");
    }
    D const zero;
    D const constant(Real(3));
    for (int flat = 0; flat < D::size(); ++flat) {
        near(zero[flat], Real(0), "default zero coefficient");
        near(constant[flat], flat == 0 ? Real(3) : Real(0), "constant coefficient");
    }
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testAnalyticFunctions() {
    using D = mathlib::AutoExpand<Real, 3, 3, degree, storage>;
    static_assert(D::size() == (degree == mathlib::AutoExpandDegree::Total ? 20 : 64));
    auto const x = D::variable(Real(0), 0);
    auto const y = D::variable(Real(0), 1);
    auto const z = D::variable(Real(0), 2);
    auto const reciprocal = Real(1) / (Real(1) - x + Real(2) * y - z / Real(2));
    auto const root = mathlib::sqrt(Real(1) + x - y / Real(2) + Real(2) * z);
    for (int flat = 0; flat < D::size(); ++flat) {
        auto const alpha = D::multiIndex(flat);
        int const n = alpha[0] + alpha[1] + alpha[2];
        long double const normalization =
            factorial(alpha[0]) * factorial(alpha[1]) * factorial(alpha[2]);
        // Derived: D^α(1−a·x)^−1|₀ = |α|! a^α;
        // D^α(1+b·x)^(1/2)|₀ = (1/2)_(|α|) b^α.
        // Symbol directory: α → multi-index; a=(1,−2,1/2); b=(1,−1/2,2);
        // (q)_(n) → falling factorial; α! → product of component factorials.
        long double const expectedReciprocal =
            factorial(n) * power(-2, alpha[1]) * power(0.5L, alpha[2]);
        long double const expectedRoot =
            falling(0.5L, n) * power(-0.5L, alpha[1]) * power(2, alpha[2]);
        near(reciprocal.derivative(alpha), Real(expectedReciprocal), "reciprocal derivative");
        near(root.derivative(alpha), Real(expectedRoot), "square-root derivative");
        near(reciprocal.taylorCoefficient(alpha), Real(expectedReciprocal / normalization),
            "reciprocal Taylor coefficient");
        near(root.taylorCoefficient(alpha), Real(expectedRoot / normalization),
            "square-root Taylor coefficient");
        long double const divisor = storage == mathlib::AutoExpandStorage::Taylor ? normalization : 1;
        near(reciprocal[flat], Real(expectedReciprocal / divisor), "reciprocal raw storage");
        near(root.coefficient(alpha), Real(expectedRoot / divisor), "square-root raw storage");
    }
    near(mathlib::scalarValue(reciprocal), Real(1), "scalarValue generalized dual");
    near(mathlib::scalarValue(Real(2)), Real(2), "scalarValue real");

    auto const original = (Real(2) + x + y * z) / (Real(1) - x / Real(2));
    auto squared = original;
    squared *= squared;
    auto divided = original;
    divided /= divided;
    auto doubled = original;
    doubled += doubled;
    auto subtracted = original;
    subtracted -= subtracted;
    auto scaled = original;
    scaled += Real(2);
    scaled -= Real(2);
    scaled *= Real(3);
    scaled /= Real(3);
    auto const expectedSquare = original * original;
    auto const negative = -original;
    auto const scalarDifference = Real(3) - original;
    for (int flat = 0; flat < D::size(); ++flat) {
        near(squared[flat], expectedSquare[flat], "aliased multiplication");
        near(divided[flat], flat == 0 ? Real(1) : Real(0), "aliased division");
        near(doubled[flat], Real(2) * original[flat], "aliased addition");
        near(subtracted[flat], Real(0), "aliased subtraction");
        near(scaled[flat], original[flat], "scalar compound arithmetic");
        near(negative[flat], -original[flat], "unary negation");
        near(scalarDifference[flat], (flat == 0 ? Real(3) : Real(0)) - original[flat],
            "scalar minus dual");
    }
    require(original < D(Real(3)) && original > D(Real(1)) && original < Real(3) &&
                original > Real(1) && original <= Real(2) && original >= Real(2) &&
                original == Real(2),
        "value-only comparisons");
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testPolynomialAndStorage() {
    using D = mathlib::AutoExpand<Real, 2, 4, degree, storage>;
    static_assert(D::size() == (degree == mathlib::AutoExpandDegree::Total ? 15 : 25));
    auto const x = D::variable(Real(2), 0);
    auto const y = D::variable(Real(3), 1);
    auto const f = x * x * x * x * x * y * y * y * y;
    for (int flat = 0; flat < D::size(); ++flat) {
        auto const alpha = D::multiIndex(flat);
        // Derived: D^(i,j)(x⁵y⁴) = (5)_(i)(4)_(j)x^(5−i)y^(4−j).
        // Symbol directory: (n)_(k) → falling factorial; (i,j) → derivative orders.
        Real const expected = Real(falling(5, alpha[0]) * falling(4, alpha[1]) *
                                   power(2, 5 - alpha[0]) * power(3, 4 - alpha[1]));
        near(f.derivative(alpha), expected, "polynomial derivative");
    }
    typename D::MultiIndex mixed(0);
    mixed[0] = 2;
    mixed[1] = 1;
    D coefficients;
    coefficients.setDerivative(mixed, Real(12));
    near(coefficients.derivative(mixed), Real(12), "set derivative");
    near(coefficients.taylorCoefficient(mixed), Real(6), "mixed multi-index factorial");
    near(coefficients.coefficient(mixed),
        storage == mathlib::AutoExpandStorage::Derivatives ? Real(12) : Real(6), "set derivative storage");
    coefficients.setTaylorCoefficient(mixed, Real(9));
    near(coefficients.derivative(mixed), Real(18), "set Taylor coefficient derivative");
    near(coefficients.taylorCoefficient(mixed), Real(9), "set Taylor coefficient");
    coefficients.coefficient(mixed) = Real(7);
    near(coefficients.derivative(mixed),
        storage == mathlib::AutoExpandStorage::Derivatives ? Real(7) : Real(14), "mutable raw coefficient");
    coefficients[D::index(mixed)] = Real(5);
    near(coefficients.coefficient(mixed), Real(5), "mutable flat coefficient");
    for (int axis = 0; axis < 2; ++axis) {
        typename D::MultiIndex unit(0);
        unit[axis] = 1;
        coefficients.gradient[axis] = Real(axis + 4);
        near(coefficients.derivative(unit), Real(axis + 4), "gradient writes coefficient");
        coefficients.coefficient(unit) = Real(axis + 7);
        near(coefficients.gradient[axis], Real(axis + 7), "coefficient writes gradient");
    }
    typename D::MultiIndex zero(0);
    coefficients.value = Real(11);
    near(coefficients.coefficient(zero), Real(11), "value writes coefficient");
    coefficients[0] = Real(13);
    near(coefficients.value, Real(13), "coefficient writes value");
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testHighOrderAndZeroOrder() {
    using D = mathlib::AutoExpand<Real, 1, 8, degree, storage>;
    static_assert(D::size() == 9);
    auto const x = D::variable(Real(0), 0);
    auto const f = Real(1) / (Real(1) - x);
    auto const g = mathlib::sqrt(Real(1) + x);
    for (int n = 0; n <= 8; ++n) {
        typename D::MultiIndex alpha(n);
        near(f.derivative(alpha), Real(factorial(n)), "eighth-order reciprocal derivative");
        near(f.taylorCoefficient(alpha), Real(1), "eighth-order reciprocal Taylor coefficient");
        near(g.derivative(alpha), Real(falling(0.5L, n)), "eighth-order square-root derivative");
    }
    using Z = mathlib::AutoExpand<Real, 3, 0, degree, storage>;
    static_assert(Z::size() == 1);
    auto const a = Z::variable(Real(3), 2);
    auto const result = mathlib::sqrt((a * a + Real(7)) / Real(4));
    near(result.value, Real(2), "zeroth-order arithmetic");
    near(result[0], Real(2), "zeroth-order coefficient");
    testIndexing<Real, 3, 0, degree, storage>();
}

template <mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
constexpr bool constexprArithmetic() {
    using D = mathlib::AutoExpand<double, 2, 3, degree, storage>;
    auto const x = D::variable(2.0, 0);
    auto const y = D::variable(3.0, 1);
    auto const f = (x * x * y + 2.0) / 2.0;
    typename D::MultiIndex alpha(0);
    alpha[0] = 2;
    alpha[1] = 1;
    return f.value == 7.0 && f.derivative(alpha) == 1.0 && f.taylorCoefficient(alpha) == 0.5 &&
           D::multiIndex(D::index(alpha)) == alpha;
}

static_assert(constexprArithmetic<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprArithmetic<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>());
static_assert(constexprArithmetic<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprArithmetic<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>());

template <class Left, class Right>
constexpr bool rejectsMixedArithmetic() {
    return !requires(Left a, Right b) { a + b; } &&
           !requires(Left a, Right b) { a - b; } &&
           !requires(Left a, Right b) { a * b; } &&
           !requires(Left a, Right b) { a += b; } &&
           !requires(Left a, Right b) { a -= b; } &&
           !requires(Left a, Right b) { a *= b; };
}

using MixedOrderBase = mathlib::AutoExpand<double, 2, 1>;
static_assert(rejectsMixedArithmetic<MixedOrderBase, mathlib::AutoExpand<float, 2, 3>>());
static_assert(rejectsMixedArithmetic<MixedOrderBase, mathlib::AutoExpand<double, 3, 3>>());
static_assert(rejectsMixedArithmetic<MixedOrderBase,
    mathlib::AutoExpand<double, 2, 3, mathlib::AutoExpandDegree::Tensor>>());
static_assert(rejectsMixedArithmetic<MixedOrderBase,
    mathlib::AutoExpand<double, 2, 3, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>>());

template <mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
constexpr bool constexprMixedArithmetic() {
    using Low = mathlib::AutoExpand<double, 2, 1, degree, storage>;
    using High = mathlib::AutoExpand<double, 2, 3, degree, storage>;
    Low low(2.0);
    low.gradient[0] = 3.0;
    low.gradient[1] = 5.0;
    High high(7.0);
    high.gradient[0] = 13.0;
    high.gradient[1] = 17.0;
    high.setTaylorCoefficient(typename High::MultiIndex{2, 0}, 19.0);
    static_assert(std::is_same_v<decltype(low + high), High>);
    static_assert(std::is_same_v<decltype(high + low), High>);
    static_assert(std::is_same_v<decltype(low - high), High>);
    static_assert(std::is_same_v<decltype(high - low), High>);
    static_assert(std::is_same_v<decltype(low * high), High>);
    static_assert(std::is_same_v<decltype(high * low), High>);
    static_assert(std::is_same_v<decltype(low += high), Low&>);
    static_assert(std::is_same_v<decltype(low -= high), Low&>);
    static_assert(std::is_same_v<decltype(low *= high), Low&>);
    auto const sum = low + high;
    auto const difference = low - high;
    auto const product = low * high;
    low *= high;
    high += Low(2.0);
    return sum.value == 9.0 && sum.gradient[1] == 22.0 &&
           difference.value == -5.0 && difference.gradient[1] == -12.0 &&
           product.value == 14.0 && product.gradient[1] == 69.0 &&
           product.taylorCoefficient(typename High::MultiIndex{2, 0}) == 77.0 &&
           product.taylorCoefficient(typename High::MultiIndex{1, 1}) == 116.0 &&
           low.value == 14.0 && low.gradient[1] == 69.0 && high.value == 9.0;
}

static_assert(constexprMixedArithmetic<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprMixedArithmetic<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>());
static_assert(constexprMixedArithmetic<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprMixedArithmetic<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>());

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testMixedArithmetic() {
    using Low = mathlib::AutoExpand<Real, 2, 1, degree, storage>;
    using High = mathlib::AutoExpand<Real, 2, 3, degree, storage>;
    // Tensor: a=1+2x+3y+5xy, b=7+11x²+13y³+17x²y².
    // Total: a=1+2x+3y, b=7+11x²+13y³+17x²y.
    Real a[4][4]{};
    Real b[4][4]{};
    Real product[4][4]{};
    a[0][0] = Real(1);
    a[1][0] = Real(2);
    a[0][1] = Real(3);
    b[0][0] = Real(7);
    b[2][0] = Real(11);
    b[0][3] = Real(13);
    product[0][0] = Real(7);
    product[1][0] = Real(14);
    product[0][1] = Real(21);
    product[2][0] = Real(11);
    product[3][0] = Real(22);
    product[0][3] = Real(13);
    if constexpr (degree == mathlib::AutoExpandDegree::Tensor) {
        a[1][1] = Real(5);
        b[2][2] = Real(17);
        product[1][1] = Real(35);
        product[2][1] = Real(33);
        product[3][1] = Real(55);
        product[1][3] = Real(26);
        product[2][2] = Real(17);
        product[3][2] = Real(34);
        product[2][3] = Real(51);
        product[3][3] = Real(85);
    } else {
        b[2][1] = Real(17);
        product[2][1] = Real(50);
    }
    Low low;
    High high;
    for (int i = 0; i < Low::size(); ++i) {
        auto const alpha = Low::multiIndex(i);
        low.setTaylorCoefficient(alpha, a[alpha[0]][alpha[1]]);
    }
    for (int i = 0; i < High::size(); ++i) {
        auto const alpha = High::multiIndex(i);
        high.setTaylorCoefficient(alpha, b[alpha[0]][alpha[1]]);
    }
    auto const check = [&](auto const& actual, auto const& expected, std::string const& message) {
        using D = std::remove_cvref_t<decltype(actual)>;
        for (int i = 0; i < D::size(); ++i) {
            auto const alpha = D::multiIndex(i);
            Real const coefficient = expected(alpha[0], alpha[1]);
            Real const normalization = Real(factorial(alpha[0]) * factorial(alpha[1]));
            near(actual.taylorCoefficient(alpha), coefficient, message + " Taylor coefficient");
            near(actual.derivative(alpha), coefficient * normalization, message + " derivative");
            near(actual[i], coefficient * (storage == mathlib::AutoExpandStorage::Derivatives ?
                normalization : Real(1)), message + " raw storage");
        }
    };
    auto const sum = [&](int i, int j) { return a[i][j] + b[i][j]; };
    auto const difference = [&](int i, int j) { return a[i][j] - b[i][j]; };
    auto const reverseDifference = [&](int i, int j) { return b[i][j] - a[i][j]; };
    auto const multiplied = [&](int i, int j) { return product[i][j]; };
    check(low + high, sum, "low plus high");
    check(high + low, sum, "high plus low");
    check(low - high, difference, "low minus high");
    check(high - low, reverseDifference, "high minus low");
    check(low * high, multiplied, "low times high");
    check(high * low, multiplied, "high times low");
    auto lowSum = low;
    auto lowDifference = low;
    auto lowProduct = low;
    auto highSum = high;
    auto highDifference = high;
    auto highProduct = high;
    check(lowSum += high, sum, "low compound sum");
    check(lowDifference -= high, difference, "low compound difference");
    check(lowProduct *= high, multiplied, "low compound product");
    check(highSum += low, sum, "high compound sum");
    check(highDifference -= low, reverseDifference, "high compound difference");
    check(highProduct *= low, multiplied, "high compound product");

    using Zero = mathlib::AutoExpand<Real, 2, 0, degree, storage>;
    Zero const zeroOrder(Real(3));
    static_assert(std::is_same_v<decltype(high + zeroOrder), High>);
    static_assert(std::is_same_v<decltype(zeroOrder + high), High>);
    static_assert(std::is_same_v<decltype(high - zeroOrder), High>);
    static_assert(std::is_same_v<decltype(zeroOrder - high), High>);
    static_assert(std::is_same_v<decltype(high * zeroOrder), High>);
    static_assert(std::is_same_v<decltype(zeroOrder * high), High>);
    auto const zeroSum = [&](int i, int j) { return b[i][j] + (i == 0 && j == 0 ? Real(3) : Real(0)); };
    auto const zeroDifference = [&](int i, int j) { return b[i][j] - (i == 0 && j == 0 ? Real(3) : Real(0)); };
    auto const reverseZeroDifference = [&](int i, int j) { return -zeroDifference(i, j); };
    auto const zeroProduct = [&](int i, int j) { return Real(3) * b[i][j]; };
    check(high + zeroOrder, zeroSum, "high plus zero order");
    check(zeroOrder + high, zeroSum, "zero order plus high");
    check(high - zeroOrder, zeroDifference, "high minus zero order");
    check(zeroOrder - high, reverseZeroDifference, "zero order minus high");
    check(high * zeroOrder, zeroProduct, "high times zero order");
    check(zeroOrder * high, zeroProduct, "zero order times high");
    auto zeroSumTarget = zeroOrder;
    auto zeroDifferenceTarget = zeroOrder;
    auto zeroProductTarget = zeroOrder;
    near((zeroSumTarget += high).value, Real(10), "zero order compound sum truncation");
    near((zeroDifferenceTarget -= high).value, Real(-4), "zero order compound difference truncation");
    near((zeroProductTarget *= high).value, Real(21), "zero order compound product truncation");
    auto highZeroSum = high;
    auto highZeroDifference = high;
    auto highZeroProduct = high;
    check(highZeroSum += zeroOrder, zeroSum, "high compound zero order sum");
    check(highZeroDifference -= zeroOrder, zeroDifference, "high compound zero order difference");
    check(highZeroProduct *= zeroOrder, zeroProduct, "high compound zero order product");
}

template <typename Real, mathlib::AutoExpandStorage storage>
void testFirstOrderTensor() {
    using D = mathlib::AutoExpand<Real, 2, 1, mathlib::AutoExpandDegree::Tensor, storage>;
    static_assert(D::size() == 4);
    auto const x = D::variable(Real(0), 0);
    auto const y = D::variable(Real(0), 1);
    auto const root = mathlib::sqrt(Real(1) + x + y);
    typename D::MultiIndex const mixed(1);
    near(root.derivative(mixed), Real(-0.25), "first-order tensor mixed square-root derivative");
    near(root.coefficient(mixed), Real(-0.25), "first-order tensor mixed square-root coefficient");
}

void testLargeOrders() {
    using D = mathlib::AutoExpand<double, 1, 68>;
    D sparse;
    sparse.setDerivative(D::MultiIndex(34), 1.0);
    auto const product = sparse * sparse;
    // Derived: D⁶⁸[(x³⁴/34!)²]|₀ = 68!/(34!)² > 2⁶⁴−1.
    // Symbol directory: D⁶⁸ → derivative of order 68; n! → factorial.
    long double const expected = factorial(68) / (factorial(34) * factorial(34));
    near(product.derivative(D::MultiIndex(68)), double(expected),
        "Leibniz weight larger than unsigned 64-bit range");
    for (int n = 0; n < 68; ++n) {
        near(product.derivative(D::MultiIndex(n)), 0.0,
            "sparse high-order product lower derivatives");
    }

    using T = mathlib::AutoExpand<double, 1, 171, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>;
    T zero;
    T::MultiIndex const highest(171);
    near(zero.derivative(highest), 0.0, "zero derivative despite factorial overflow");
    zero.setDerivative(highest, 0.0);
    near(zero.coefficient(highest), 0.0, "set zero derivative despite factorial overflow");
    zero.setTaylorCoefficient(highest, 0.0);
    near(zero.derivative(highest), 0.0, "set zero Taylor coefficient despite factorial overflow");

    using F = mathlib::AutoExpand<float, 1, 132>;
    auto const constantProduct = F(2.0F) * F(3.0F);
    auto const constantQuotient = F(2.0F) / F(3.0F);
    auto const constantRoot = mathlib::sqrt(F(9.0F));
    near(constantProduct.value, 6.0F, "high-order float constant product value");
    near(constantQuotient.value, 2.0F / 3.0F, "high-order float constant quotient value");
    near(constantRoot.value, 3.0F, "high-order float constant square-root value");
    for (int n = 1; n <= 132; ++n) {
        F::MultiIndex const alpha(n);
        require(constantProduct.derivative(alpha) == 0.0F,
            "high-order float constant product derivative");
        require(constantQuotient.derivative(alpha) == 0.0F,
            "high-order float constant quotient derivative");
        require(constantRoot.derivative(alpha) == 0.0F,
            "high-order float constant square-root derivative");
    }
    float const amplitude = 1.0e-30F;
    F tinySparse;
    tinySparse.setDerivative(F::MultiIndex(66), amplitude);
    auto const tinyProduct = tinySparse * tinySparse;
    // Derived: D¹³²[(a x⁶⁶/66!)²]|₀ = a² 132!/(66!)².
    // Symbol directory: a → amplitude; D¹³² → derivative of order 132; n! → factorial.
    // Neither the standalone binomial weight nor a² is representable as float.
    long double const tinyExpected = factorial(132) / (factorial(66) * factorial(66)) *
                                     static_cast<long double>(amplitude) * amplitude;
    float const tinyActual = tinyProduct.derivative(F::MultiIndex(132));
    require(std::isfinite(tinyActual) &&
                std::abs(static_cast<long double>(tinyActual) / tinyExpected - 1.0L) <= 1.0e-4L,
        "high-order float weighted product avoids intermediate overflow and underflow");
    for (int n = 0; n < 132; ++n) {
        require(tinyProduct.derivative(F::MultiIndex(n)) == 0.0F,
            "high-order float tiny sparse product lower derivatives");
    }
    using Low = mathlib::AutoExpand<float, 1, 66>;
    Low low;
    low.setDerivative(Low::MultiIndex(66), amplitude);
    auto const mixedProduct = low * tinySparse;
    auto const reverseMixedProduct = tinySparse * low;
    auto const mixedSum = low + tinySparse;
    auto const mixedDifference = low - tinySparse;
    auto highCompound = tinySparse;
    highCompound *= low;
    auto lowCompound = low;
    lowCompound *= tinySparse;
    for (int n = 0; n <= 132; ++n) {
        F::MultiIndex const alpha(n);
        if (n == 132) {
            for (float const actual : {mixedProduct.derivative(alpha),
                     reverseMixedProduct.derivative(alpha), highCompound.derivative(alpha)}) {
                require(std::isfinite(actual) && actual != 0.0F &&
                    std::abs(static_cast<long double>(actual) / tinyExpected - 1.0L) <= 1.0e-4L,
                    "mixed-order float product preserves Leibniz scaling range");
            }
        } else {
            require(mixedProduct.derivative(alpha) == 0.0F &&
                reverseMixedProduct.derivative(alpha) == 0.0F && highCompound.derivative(alpha) == 0.0F,
                "mixed-order sparse product lower derivatives vanish");
        }
        require(mixedSum.derivative(alpha) == (n == 66 ? 2.0F * amplitude : 0.0F),
            "mixed-order addition preserves raw high derivatives");
        require(mixedDifference.derivative(alpha) == 0.0F,
            "mixed-order subtraction preserves raw high derivatives");
        if (n <= 66) {
            require(lowCompound.derivative(Low::MultiIndex(n)) == 0.0F,
                "mixed-order compound product discards higher output orders");
        }
    }
}

template <typename Real>
void testLegacy() {
    using D = mathlib::AutoExpand<Real, 2>;
    static_assert(D::size() == 3);
    D const seeded(Real(4), mathlib::Vector<Real, 2>{Real(2), Real(-3)});
    auto const root = mathlib::sqrt(seeded);
    near(root.value, Real(2), "legacy constructor and sqrt value");
    near(root.gradient[0], Real(0.5), "legacy first gradient");
    near(root.gradient[1], Real(-0.75), "legacy second gradient");
    auto const x = D::variable(Real(2), 0);
    auto const y = D::variable(Real(3), 1);
    auto const f = x * y + x / y;
    near(f.value, Real(6) + Real(2) / Real(3), "legacy expression value");
    near(f.gradient[0], Real(3) + Real(1) / Real(3), "legacy expression x derivative");
    near(f.gradient[1], Real(2) - Real(2) / Real(9), "legacy expression y derivative");
    auto squared = seeded;
    squared *= squared;
    near(squared.value, Real(16), "legacy aliased multiplication value");
    near(squared.gradient[0], Real(16), "legacy aliased multiplication first gradient");
    near(squared.gradient[1], Real(-24), "legacy aliased multiplication second gradient");
    auto divided = seeded;
    divided /= divided;
    near(divided.value, Real(1), "legacy aliased division value");
    near(divided.gradient[0], Real(0), "legacy aliased division first gradient");
    near(divided.gradient[1], Real(0), "legacy aliased division second gradient");
    auto const zeroRoot = mathlib::sqrt(D(Real(0), seeded.gradient));
    near(zeroRoot.value, Real(0), "legacy zero square-root value");
    near(zeroRoot.gradient[0], Real(0), "legacy zero square-root first gradient");
    near(zeroRoot.gradient[1], Real(0), "legacy zero square-root second gradient");
    auto const negativeRoot = mathlib::sqrt(D(Real(-1), seeded.gradient));
    require(std::isnan(negativeRoot.value), "legacy negative square-root value");
    near(negativeRoot.gradient[0], Real(0), "legacy negative square-root first gradient");
    near(negativeRoot.gradient[1], Real(0), "legacy negative square-root second gradient");
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testElementaryAndUtilities() {
    using D = mathlib::AutoExpand<Real, 2, 3, degree, storage>;
    auto const x = D::variable(Real(0.2), 0);
    auto const y = D::variable(Real(0.3), 1);
    auto const u = x + Real(2) * y;
    auto const e = mathlib::exp(u);
    auto const s = mathlib::sin(u);
    auto const c = mathlib::cos(u);
    auto const l = mathlib::log(Real(2) + u);
    for (int i = 0; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        int const n = alpha[0] + alpha[1];
        Real const scale = Real(power(2, alpha[1]));
        near(e.derivative(alpha), scale * std::exp(u.value), "exp mixed derivative");
        Real const sineCycle[] = {std::sin(u.value), std::cos(u.value),
            -std::sin(u.value), -std::cos(u.value)};
        near(s.derivative(alpha), scale * sineCycle[n % 4], "sin mixed derivative");
        near(c.derivative(alpha), scale * sineCycle[(n + 1) % 4], "cos mixed derivative");
        Real const logExpected = n == 0 ? std::log(Real(2) + u.value) :
            scale * Real((n % 2 ? 1 : -1) * factorial(n - 1) /
                power(2 + static_cast<long double>(u.value), n));
        near(l.derivative(alpha), logExpected, "log mixed derivative");
    }
    auto const polynomial = x * x * y + x * y * y + x * y + Real(2);
    auto const composed = mathlib::exp(mathlib::log(polynomial));
    auto const identity = s * s + c * c;
    for (int i = 0; i < D::size(); ++i) {
        near(composed[i], polynomial[i], "nonlinear exp log composition");
        near(identity[i], i == 0 ? Real(1) : Real(0), "sin cos nonlinear identity");
    }
    mathlib::Vector<Real, 2> const offset{Real(0.1), Real(-0.15)};
    auto const shifted = mathlib::translate(polynomial, offset);
    auto const sx = x + offset[0];
    auto const sy = y + offset[1];
    auto const expectedShift = sx * sx * sy + sx * sy * sy + sx * sy + Real(2);
    auto const dx = mathlib::partial(polynomial, typename D::MultiIndex{1, 0});
    auto const expectedDx = Real(2) * x * y + y * y + y;
    for (int i = 0; i < D::size(); ++i) {
        near(shifted[i], expectedShift[i], "translation of finite polynomial");
        near(dx[i], expectedDx[i], "partial of finite polynomial");
    }
    near(mathlib::evaluate(polynomial, offset), expectedShift.value, "evaluate finite polynomial");
    using Other = mathlib::AutoExpand<Real, 2, 2, mathlib::AutoExpandDegree::Total,
        storage == mathlib::AutoExpandStorage::Taylor ? mathlib::AutoExpandStorage::Derivatives :
                                                mathlib::AutoExpandStorage::Taylor>;
    auto const converted = mathlib::autoExpandCast<Other>(polynomial);
    auto const truncated = mathlib::truncate<2>(polynomial);
    for (int i = 0; i < Other::size(); ++i) {
        auto const alpha = Other::multiIndex(i);
        near(converted.derivative(alpha), polynomial.derivative(alpha), "policy conversion");
        near(truncated.derivative(alpha), polynomial.derivative(alpha), "truncation");
    }
    auto const outputs = mathlib::differentiate<3, degree, storage>([](auto const& input) {
        using Jet = std::remove_cvref_t<decltype(input[0])>;
        return mathlib::Vector<Jet, 2>{input[0] * input[1], mathlib::exp(input[0] + input[1])};
    }, mathlib::Vector<Real, 2>{Real(0.2), Real(0.3)});
    near(outputs[0].derivative(typename D::MultiIndex{1, 1}), Real(1), "multiple outputs mixed");
    near(outputs[1].derivative(typename D::MultiIndex{2, 1}), std::exp(Real(0.5)),
        "multiple outputs arbitrary order");
    mathlib::Vector<D, 2> const vector{x, y};
    auto const magnitude = vector.norm();
    near(magnitude.value, std::sqrt(x.value * x.value + y.value * y.value), "AD vector norm");
    using Z = mathlib::AutoExpand<Real, 2, 0, degree, storage>;
    near(mathlib::exp(Z(Real(0.5))).value, std::exp(Real(0.5)), "zero order exp");
    near(mathlib::log(Z(Real(2))).value, std::log(Real(2)), "zero order log");
    near(mathlib::sin(Z(Real(0.5))).value, std::sin(Real(0.5)), "zero order sin");
}

template <class T, int dimensions>
struct JacobianTestVector : mathlib::Vector<T, dimensions, JacobianTestVector<T, dimensions>> {
    using Base = mathlib::Vector<T, dimensions, JacobianTestVector<T, dimensions>>;
    using Base::Base;
};

template <class V>
constexpr bool hasJacobian = requires(V const& values) { mathlib::jacobian(values); };

template <mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
constexpr bool constexprJacobian() {
    using D = mathlib::AutoExpand<double, 2, 3, degree, storage>;
    using J = mathlib::AutoExpand<double, 2, 2, degree, storage>;
    using H = mathlib::AutoExpand<double, 2, 1, degree, storage>;
    using Z = mathlib::AutoExpand<double, 2, 0, degree, storage>;
    static_assert(!hasJacobian<mathlib::Vector<Z, 3>>);
    static_assert(!hasJacobian<mathlib::Vector<double, 3>>);
    auto const x = D::variable(2.0, 0);
    auto const y = D::variable(3.0, 1);
    mathlib::Vector<D, 3> const values{x * x * y, x * y * y, x + y};
    auto const matrix = mathlib::jacobian(values);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(matrix)>, mathlib::Matrix<J, 3, 2>>);
    mathlib::Vector<J, 2> const gradient{matrix(0, 0), matrix(0, 1)};
    auto const hessian = mathlib::jacobian(gradient);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(hessian)>, mathlib::Matrix<H, 2, 2>>);
    return matrix(0, 0).value == 12.0 && matrix(0, 1).value == 4.0 &&
           matrix(1, 0).value == 9.0 && matrix(1, 1).value == 12.0 &&
           matrix(2, 0).value == 1.0 && matrix(2, 1).value == 1.0 &&
           matrix(0, 0).derivative(typename J::MultiIndex{1, 1}) == 2.0 &&
           hessian(0, 0).value == 6.0 && hessian(0, 1).value == 4.0 &&
           hessian(1, 0).value == 4.0 && hessian(1, 1).value == 0.0;
}

static_assert(constexprJacobian<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprJacobian<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>());
static_assert(constexprJacobian<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>());
static_assert(constexprJacobian<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>());

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testJacobian() {
    using D = mathlib::AutoExpand<Real, 2, 3, degree, storage>;
    using J = mathlib::AutoExpand<Real, 2, 2, degree, storage>;
    auto const x = D::variable(Real(0.5), 0);
    auto const y = D::variable(Real(-0.25), 1);
    mathlib::Vector<D, 3> const values{
        x * x * x * y * y + Real(2) * x + y,
        x * x * y * y * y + Real(4) * x * x - Real(3) * y,
        mathlib::exp(x + Real(2) * y)};
    auto const original = values;
    auto const matrix = mathlib::jacobian(values);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(matrix)>, mathlib::Matrix<J, 3, 2>>);
    JacobianTestVector<D, 3> derived;
    for (int row = 0; row < 3; ++row) {
        derived[row] = values[row];
    }
    auto const derivedMatrix = mathlib::jacobian(derived);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(derivedMatrix)>, mathlib::Matrix<J, 3, 2>>);
    auto const monomialDerivative = [](int px, int py, int dx, int dy) {
        return dx > px || dy > py ? 0.0L :
            falling(px, dx) * falling(py, dy) * power(0.5L, px - dx) * power(-0.25L, py - dy);
    };
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < J::size(); ++i) {
                auto const alpha = J::multiIndex(i);
                int const dx = alpha[0] + (column == 0 ? 1 : 0);
                int const dy = alpha[1] + (column == 1 ? 1 : 0);
                Real const expected = Real(row == 0 ?
                    monomialDerivative(3, 2, dx, dy) + 2 * monomialDerivative(1, 0, dx, dy) +
                        monomialDerivative(0, 1, dx, dy) :
                    row == 1 ? monomialDerivative(2, 3, dx, dy) +
                        4 * monomialDerivative(2, 0, dx, dy) - 3 * monomialDerivative(0, 1, dx, dy) :
                        power(2, dy));
                Real const normalization = Real(factorial(alpha[0]) * factorial(alpha[1]));
                near(matrix(row, column).derivative(alpha), expected, "Jacobian higher mixed derivative");
                near(matrix(row, column).taylorCoefficient(alpha), expected / normalization,
                    "Jacobian Taylor normalization");
                near(matrix(row, column)[i], storage == mathlib::AutoExpandStorage::Derivatives ? expected :
                    expected / normalization, "Jacobian raw storage");
                near(derivedMatrix(row, column)[i], matrix(row, column)[i], "CRTP vector Jacobian");
            }
        }
        for (int i = 0; i < D::size(); ++i) {
            require(values[row][i] == original[row][i] && derived[row][i] == original[row][i],
                "Jacobian leaves source coefficients unchanged");
        }
    }
    if constexpr (degree == mathlib::AutoExpandDegree::Tensor) {
        require(!J::contains(typename J::MultiIndex{3, 0}) &&
            !J::contains(typename J::MultiIndex{0, 3}), "Tensor Jacobian uniformly lowers each axis degree");
    }

    using First = mathlib::AutoExpand<Real, 2, 1, degree, storage>;
    using Zero = mathlib::AutoExpand<Real, 2, 0, degree, storage>;
    auto const firstX = First::variable(Real(0.5), 0);
    auto const firstY = First::variable(Real(-0.25), 1);
    mathlib::Vector<First, 3> const firstValues{
        firstX * firstY, firstX * firstX + Real(3) * firstY, mathlib::exp(firstX - firstY)};
    auto const firstMatrix = mathlib::jacobian(firstValues);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(firstMatrix)>, mathlib::Matrix<Zero, 3, 2>>);
    Real const expectedFirst[3][2] = {
        {Real(-0.25), Real(0.5)}, {Real(1), Real(3)}, {std::exp(Real(0.75)), -std::exp(Real(0.75))}};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 2; ++column) {
            near(firstMatrix(row, column).value, expectedFirst[row][column], "first-order Jacobian returns AutoExpand zero");
        }
    }

    using Second = mathlib::AutoExpand<Real, 2, 2, degree, storage>;
    auto const sx = Second::variable(Real(0.5), 0);
    auto const sy = Second::variable(Real(-0.25), 1);
    mathlib::Vector<Second, 2> const flux{sx * sx, sx * sy};
    mathlib::Vector<Second, 2> const direction{sx + Real(1), Real(2) * sy - Real(1)};
    auto const residual = mathlib::jacobian(flux) * direction - flux;
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(residual)>, mathlib::Vector<Second, 2>>);
    auto const residualJacobian = mathlib::jacobian(residual);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(residualJacobian)>, mathlib::Matrix<First, 2, 2>>);
    // Residual is (x²+2x, 2xy+y-x), hence its Jacobian is [[2x+2,0],[2y-1,2x+1]].
    Real const residualValues[2][2] = {{Real(3), Real(0)}, {Real(-1.5), Real(2)}};
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < First::size(); ++i) {
                auto const alpha = First::multiIndex(i);
                Real const expected = alpha[0] == 0 && alpha[1] == 0 ? residualValues[row][column] :
                    alpha[0] == 1 && alpha[1] == 0 && row == column ? Real(2) :
                    alpha[0] == 0 && alpha[1] == 1 && row == 1 && column == 0 ? Real(2) : Real(0);
                near(residualJacobian(row, column).derivative(alpha), expected,
                    "second Jacobian after mixed-order matrix-vector product");
            }
        }
    }
}

template <mathlib::AutoExpandStorage storage>
void testJacobianRange() {
    using D = mathlib::AutoExpand<float, 1, 132, mathlib::AutoExpandDegree::Total, storage>;
    using J = mathlib::AutoExpand<float, 1, 131, mathlib::AutoExpandDegree::Total, storage>;
    mathlib::Vector<D, 1> source;
    source[0].coefficient(typename D::MultiIndex(132)) = 1.0e-30F;
    auto const matrix = mathlib::jacobian(source);
    float const expected = storage == mathlib::AutoExpandStorage::Derivatives ? 1.0e-30F : 132.0F * 1.0e-30F;
    require(matrix(0, 0).coefficient(typename J::MultiIndex(131)) == expected,
        "high-order Jacobian avoids factorial range loss");
    for (int i = 0; i < 131; ++i) {
        require(matrix(0, 0).coefficient(typename J::MultiIndex(i)) == 0.0F,
            "high-order sparse Jacobian lower coefficients vanish");
    }
}

template <class A, class B, class X>
constexpr bool hasExplicitSolve = requires(A const& a, B const& b, X& x) {
    mathlib::trySolveExplicit(a, b, x);
};

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage,
    int matrixOrder, int rhsOrder>
void testDualSolveOrders() {
    using AEntry = mathlib::AutoExpand<Real, 3, matrixOrder, degree, storage>;
    using BEntry = mathlib::AutoExpand<Real, 3, rhsOrder, degree, storage>;
    using XEntry = mathlib::AutoExpand<Real, 3, (matrixOrder > rhsOrder ? matrixOrder : rhsOrder), degree, storage>;
    using A = mathlib::Matrix<AEntry, 3>;
    using B = mathlib::Vector<BEntry, 3>;
    using X = mathlib::Vector<XEntry, 3>;
    static_assert(hasExplicitSolve<A, B, X>);
    static_assert(!hasExplicitSolve<mathlib::Matrix<AEntry, 7>, mathlib::Vector<BEntry, 7>,
        mathlib::Vector<XEntry, 7>>);
    static_assert(hasExplicitSolve<mathlib::DiagonalMatrix<AEntry, 7>, mathlib::Vector<BEntry, 7>,
        mathlib::Vector<XEntry, 7>>);
    if constexpr (matrixOrder != rhsOrder) {
        using Wrong = mathlib::AutoExpand<Real, 3, (matrixOrder < rhsOrder ? matrixOrder : rhsOrder), degree, storage>;
        static_assert(!hasExplicitSolve<A, B, mathlib::Vector<Wrong, 3>>);
    }
    auto const x = AEntry::variable(Real(0), 0);
    auto const y = AEntry::variable(Real(0), 1);
    auto const z = AEntry::variable(Real(0), 2);
    A a;
    a(0, 1) = AEntry(Real(1));
    a(1, 0) = AEntry(Real(1));
    a(1, 1) = -x;
    a(2, 2) = Real(1) - y;
    if constexpr (matrixOrder == 2 && rhsOrder == 1) {
        a(2, 2) -= z * z;
    }
    B rhs{BEntry(Real(1)), BEntry(Real(0)), BEntry(Real(1))};
    if constexpr (rhsOrder == 2) {
        auto const rhsZ = BEntry::variable(Real(0), 2);
        rhs[2] += rhsZ * rhsZ;
    }
    auto const expected = [](int row, typename XEntry::MultiIndex const& alpha) {
        int const i = alpha[0];
        int const j = alpha[1];
        int const k = alpha[2];
        if (row == 0) {
            return i == 1 && j == 0 && k == 0 ? Real(1) : Real(0);
        }
        if (row == 1) {
            return i == 0 && j == 0 && k == 0 ? Real(1) : Real(0);
        }
        if (i != 0) {
            return Real(0);
        }
        if constexpr (matrixOrder == 2 && rhsOrder == 1) {
            // 1/(1-y-z²): coefficient of y^j z² is j+1.
            return k == 0 ? Real(1) : k == 2 ? Real(j + 1) : Real(0);
        } else {
            // (1+z²)/(1-y) when rhsOrder=2; otherwise 1/(1-y).
            return k == 0 || (rhsOrder == 2 && k == 2) ? Real(1) : Real(0);
        }
    };
    auto const check = [&](auto const& solution, Real scale) {
        for (int row = 0; row < 3; ++row) {
            for (int i = 0; i < XEntry::size(); ++i) {
                auto const alpha = XEntry::multiIndex(i);
                Real const coefficient = scale * expected(row, alpha);
                Real const normalization = Real(factorial(alpha[0]) * factorial(alpha[1]) * factorial(alpha[2]));
                near(solution[row].taylorCoefficient(alpha), coefficient, "AutoExpand solve analytic Taylor coefficient");
                near(solution[row].derivative(alpha), coefficient * normalization, "AutoExpand solve analytic derivative");
            }
        }
    };
    X solution;
    require(mathlib::trySolveExplicit(a, rhs, solution) == mathlib::MatrixStatus::Success, "AutoExpand vector solve status");
    check(solution, Real(1));
    if constexpr (matrixOrder == 1 && rhsOrder == 2) {
        auto aliased = rhs;
        require(mathlib::trySolveExplicit(a, aliased, aliased) == mathlib::MatrixStatus::Success,
            "AutoExpand solve permits RHS/output alias");
        check(aliased, Real(1));
        JacobianTestVector<BEntry, 3> derivedRhs;
        JacobianTestVector<XEntry, 3> derivedOut;
        mathlib::Matrix<BEntry, 3, 2> matrixRhs;
        mathlib::Matrix<XEntry, 3, 2> matrixOut;
        for (int row = 0; row < 3; ++row) {
            derivedRhs[row] = rhs[row];
            matrixRhs(row, 0) = rhs[row];
            matrixRhs(row, 1) = Real(2) * rhs[row];
        }
        require(mathlib::trySolveExplicit(a, derivedRhs, derivedOut) == mathlib::MatrixStatus::Success,
            "AutoExpand solve supports CRTP vectors");
        check(derivedOut, Real(1));
        require(mathlib::trySolveExplicit(a, matrixRhs, matrixOut) == mathlib::MatrixStatus::Success,
            "AutoExpand solve supports multiple RHS columns");
        for (int column = 0; column < 2; ++column) {
            X columnResult;
            for (int row = 0; row < 3; ++row) {
                columnResult[row] = matrixOut(row, column);
            }
            check(columnResult, Real(column + 1));
        }
    }
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testDualSolveStructures() {
    using D = mathlib::AutoExpand<Real, 2, 1, degree, storage>;
    auto const x = D::variable(Real(0), 0);
    mathlib::Matrix<D, 2> aliased;
    aliased(0, 1) = D(Real(1));
    aliased(1, 0) = D(Real(1));
    aliased(1, 1) = -x;
    mathlib::Matrix<D, 2> identity;
    identity(0, 0) = D(Real(1));
    identity(1, 1) = D(Real(1));
    require(mathlib::trySolveExplicit(aliased, identity, aliased) == mathlib::MatrixStatus::Success,
        "AutoExpand solve permits matrix/output alias");
    mathlib::Matrix<D, 2> inverse;
    inverse(0, 0) = x;
    inverse(0, 1) = D(Real(1));
    inverse(1, 0) = D(Real(1));
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < D::size(); ++i) {
                near(aliased(row, column)[i], inverse(row, column)[i], "aliased solve analytic inverse");
            }
        }
    }
    mathlib::SymmetricMatrix<D, 2> symmetric;
    mathlib::DiagonalMatrix<D, 2> diagonal;
    symmetric(0, 0) = diagonal.diagonal(0) = Real(1) - x;
    symmetric(1, 1) = diagonal.diagonal(1) = D(Real(2));
    mathlib::Vector<D, 2> const rhs{D(Real(1)), D(Real(2))};
    mathlib::Vector<D, 2> symmetricOut;
    mathlib::Vector<D, 2> diagonalOut;
    require(mathlib::trySolveExplicit(symmetric, rhs, symmetricOut) == mathlib::MatrixStatus::Success,
        "AutoExpand symmetric solve status");
    require(mathlib::trySolveExplicit(diagonal, rhs, diagonalOut) == mathlib::MatrixStatus::Success,
        "AutoExpand diagonal solve status");
    for (int row = 0; row < 2; ++row) {
        for (int i = 0; i < D::size(); ++i) {
            auto const alpha = D::multiIndex(i);
            Real const expected = alpha[1] == 0 && (row == 0 || alpha[0] == 0) ? Real(1) : Real(0);
            near(symmetricOut[row].derivative(alpha), expected, "AutoExpand symmetric analytic derivative");
            near(diagonalOut[row].derivative(alpha), expected, "AutoExpand diagonal analytic derivative");
        }
    }
}

template <mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testDualSolveFailures() {
    using D = mathlib::AutoExpand<double, 2, 2, degree, storage>;
    using A = mathlib::Matrix<D, 2>;
    using V = mathlib::Vector<D, 2>;
    A identity;
    identity(0, 0) = D(1.0);
    identity(1, 1) = D(1.0);
    V const rhs{D(1.0), D(1.0)};
    V sentinel{D(7.0), D(11.0)};
    sentinel[0].setDerivative(typename D::MultiIndex{1, 1}, 13.0);
    auto const failure = [&](A const& a, V const& b, mathlib::MatrixOptions<double> const& options,
                             mathlib::MatrixStatus expected) {
        auto out = sentinel;
        require(mathlib::trySolveExplicit(a, b, out, options) == expected, "AutoExpand solve failure status");
        for (int row = 0; row < 2; ++row) {
            for (int i = 0; i < D::size(); ++i) {
                require(out[row][i] == sentinel[row][i], "AutoExpand solve preserves output on failure");
            }
        }
    };
    auto singular = identity;
    singular(1, 1) = D::variable(0.0, 0);
    failure(singular, rhs, {}, mathlib::MatrixStatus::Singular);
    auto nonfinite = identity;
    nonfinite(0, 0).setDerivative(typename D::MultiIndex{2, 0}, std::numeric_limits<double>::infinity());
    failure(nonfinite, rhs, {}, mathlib::MatrixStatus::NonFinite);
    auto nonfiniteRhs = rhs;
    nonfiniteRhs[1].setDerivative(typename D::MultiIndex{0, 2}, std::numeric_limits<double>::quiet_NaN());
    failure(identity, nonfiniteRhs, {}, mathlib::MatrixStatus::NonFinite);
    mathlib::MatrixOptions<double> options;
    options.relativePivotTolerance = std::numeric_limits<double>::quiet_NaN();
    failure(identity, rhs, options, mathlib::MatrixStatus::NonFinite);
    options = {};
    options.absolutePivotTolerance = 2.0;
    failure(identity, rhs, options, mathlib::MatrixStatus::Singular);
    auto small = identity;
    small(0, 0) = D(1.0e-200);
    small(1, 1) = D(1.0e-200);
    auto largeRhs = rhs;
    largeRhs[0].setDerivative(typename D::MultiIndex{2, 0}, 1.0e200);
    failure(small, largeRhs, {}, mathlib::MatrixStatus::NonFinite);
    auto largeDerivative = identity;
    largeDerivative(0, 0).gradient[0] = 1.0e50;
    V out;
    options = {};
    options.relativePivotTolerance = 0.25;
    require(mathlib::trySolveExplicit(largeDerivative, rhs, out, options) == mathlib::MatrixStatus::Success,
        "AutoExpand solve pivot tolerances depend only on value matrix");
    near(out[0].derivative(typename D::MultiIndex{2, 0}), 2.0e100, "large finite matrix derivative solution");
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testDualInverseValue() {
    using D = mathlib::AutoExpand<Real, 2, 2, degree, storage>;
    using M = mathlib::Matrix<D, 2>;
    auto const x = D::variable(Real(0), 0);
    auto const y = D::variable(Real(0), 1);
    M input;
    input(0, 0) = Real(1) - x - y;
    input(0, 1) = -x;
    input(1, 1) = D(Real(1));
    auto const original = input;
    auto const result = mathlib::inverse(input);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(result)>, M>);
    // A^-1=[[1/(1-x-y), x/(1-x-y)],[0,1]], so coefficients are binomial numbers.
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < D::size(); ++i) {
                auto const alpha = D::multiIndex(i);
                int const dx = alpha[0];
                int const dy = alpha[1];
                long double const coefficient = row == 0 && column == 0 ?
                    factorial(dx + dy) / (factorial(dx) * factorial(dy)) :
                    row == 0 && column == 1 && dx > 0 ?
                        factorial(dx + dy - 1) / (factorial(dx - 1) * factorial(dy)) :
                    row == 1 && column == 1 && dx == 0 && dy == 0 ? 1.0L : 0.0L;
                near(result(row, column).taylorCoefficient(alpha), Real(coefficient), "AutoExpand inverse analytic coefficient");
                near(result(row, column).derivative(alpha), Real(coefficient * factorial(dx) * factorial(dy)),
                    "AutoExpand inverse analytic mixed derivative");
                require(input(row, column)[i] == original(row, column)[i], "AutoExpand inverse preserves input coefficients");
            }
        }
    }
    mathlib::SymmetricMatrix<D, 2> symmetric;
    mathlib::DiagonalMatrix<D, 2> diagonal;
    symmetric(0, 0) = diagonal.diagonal(0) = Real(1) - x - y;
    symmetric(1, 1) = diagonal.diagonal(1) = D(Real(2));
    auto const symmetricResult = mathlib::inverse(symmetric);
    auto const diagonalResult = mathlib::inverse(diagonal);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(symmetricResult)>, M>);
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(diagonalResult)>, M>);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < D::size(); ++i) {
                Real const expected = row == 0 && column == 0 ? result(0, 0)[i] :
                    row == 1 && column == 1 && i == 0 ? Real(0.5) : Real(0);
                near(symmetricResult(row, column)[i], expected, "AutoExpand symmetric inverse");
                near(diagonalResult(row, column)[i], expected, "AutoExpand diagonal inverse");
            }
        }
    }
    auto const allNaN = [](auto const& matrix) {
        using Matrix = std::remove_cvref_t<decltype(matrix)>;
        for (int row = 0; row < Matrix::rows(); ++row) {
            for (int column = 0; column < Matrix::cols(); ++column) {
                for (int i = 0; i < D::size(); ++i) {
                    require(std::isnan(matrix(row, column)[i]), "failed AutoExpand inverse poisons every coefficient and logical entry");
                }
            }
        }
    };
    auto singular = input;
    singular(0, 0).value = Real(0);
    allNaN(mathlib::inverse(singular));
    symmetric(0, 0).value = Real(0);
    diagonal.diagonal(0).value = Real(0);
    allNaN(mathlib::inverse(symmetric));
    allNaN(mathlib::inverse(diagonal));
    auto nonfinite = input;
    nonfinite(0, 0).setDerivative(typename D::MultiIndex{2, 0}, std::numeric_limits<Real>::infinity());
    allNaN(mathlib::inverse(nonfinite));
    mathlib::MatrixOptions<Real> options;
    options.relativePivotTolerance = Real(0.25);
    near(mathlib::inverse(input, options)(0, 0).value, Real(1), "AutoExpand inverse uses value-matrix tolerances");
    options.absolutePivotTolerance = Real(2);
    allNaN(mathlib::inverse(input, options));
    options = {};
    options.relativePivotTolerance = std::numeric_limits<Real>::quiet_NaN();
    allNaN(mathlib::inverse(input, options));
    auto overflowing = input;
    overflowing(0, 0).gradient[0] = std::numeric_limits<Real>::max() / Real(2);
    allNaN(mathlib::inverse(overflowing));
    using Z = mathlib::AutoExpand<Real, 2, 0, degree, storage>;
    auto const zeroOrder = mathlib::inverse(mathlib::Matrix<Z, 1>(Z(Real(4))));
    static_assert(std::is_same_v<std::remove_cvref_t<decltype(zeroOrder)>, mathlib::Matrix<Z, 1>>);
    near(zeroOrder(0, 0).value, Real(0.25), "zero-order scalar AutoExpand inverse");
}

void testHighElementaryOrder() {
    using D = mathlib::AutoExpand<float, 1, 132>;
    auto const x = D::variable(0.0F, 0);
    auto const e = mathlib::exp(x);
    auto const s = mathlib::sin(x);
    for (int n = 0; n <= 132; ++n) {
        near(e.derivative(D::MultiIndex(n)), 1.0F, "exp order132 avoids Taylor underflow");
        float const cycle[] = {0.0F, 1.0F, 0.0F, -1.0F};
        near(s.derivative(D::MultiIndex(n)), cycle[n % 4], "sin order132 avoids Taylor underflow");
    }
}

template <class FromReal, class ToReal, int order, mathlib::AutoExpandStorage sourceStorage>
void testConversionRange(FromReal coefficient) {
    using From = mathlib::AutoExpand<FromReal, 1, order, mathlib::AutoExpandDegree::Total, sourceStorage>;
    using To = mathlib::AutoExpand<ToReal, 1, order, mathlib::AutoExpandDegree::Total,
        sourceStorage == mathlib::AutoExpandStorage::Derivatives ? mathlib::AutoExpandStorage::Taylor :
                                                           mathlib::AutoExpandStorage::Derivatives>;
    typename From::MultiIndex const alpha(order);
    From source;
    source.coefficient(alpha) = coefficient;
    auto const destination = mathlib::autoExpandCast<To>(source);
    long double const expected = sourceStorage == mathlib::AutoExpandStorage::Derivatives ?
        static_cast<long double>(coefficient) / factorial(order) :
        static_cast<long double>(coefficient) * factorial(order);
    auto const actual = destination.coefficient(alpha);
    long double const tolerance = std::is_same_v<ToReal, float> ? 2.0e-6L : 2.0e-13L;
    require(std::isfinite(actual) && actual != ToReal(0) &&
        std::abs(static_cast<long double>(actual) / expected - 1) < tolerance,
        "storage normalization precedes scalar conversion without intermediate range loss");
    for (int i = 0; i < order; ++i) {
        require(destination.coefficient(typename To::MultiIndex(i)) == ToReal(0),
            "storage conversion retains zero coefficients");
    }
}

void testScalarAndStorageConversion() {
    testConversionRange<double, float, 40, mathlib::AutoExpandStorage::Derivatives>(1.0e40);
    testConversionRange<double, float, 40, mathlib::AutoExpandStorage::Taylor>(1.0e-50);
    testConversionRange<float, double, 132, mathlib::AutoExpandStorage::Derivatives>(1.0e30F);
    testConversionRange<float, double, 132, mathlib::AutoExpandStorage::Taylor>(1.0e-30F);
}

template <typename Real, mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void testPolicy() {
    testMixedArithmetic<Real, degree, storage>();
    testJacobian<Real, degree, storage>();
    testDualSolveOrders<Real, degree, storage, 1, 2>();
    testDualSolveOrders<Real, degree, storage, 2, 1>();
    testDualSolveOrders<Real, degree, storage, 1, 1>();
    testDualSolveOrders<Real, degree, storage, 0, 0>();
    testDualSolveStructures<Real, degree, storage>();
    testDualInverseValue<Real, degree, storage>();
    testElementaryAndUtilities<Real, degree, storage>();
    testIndexing<Real, 3, 3, degree, storage>();
    testAnalyticFunctions<Real, degree, storage>();
    testPolynomialAndStorage<Real, degree, storage>();
    testHighOrderAndZeroOrder<Real, degree, storage>();
}

template <typename Real>
void testPrecision() {
    testLegacy<Real>();
    testFirstOrderTensor<Real, mathlib::AutoExpandStorage::Derivatives>();
    testFirstOrderTensor<Real, mathlib::AutoExpandStorage::Taylor>();
    testPolicy<Real, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
    testPolicy<Real, mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
    testPolicy<Real, mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
    testPolicy<Real, mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
}

} // namespace

int main() {
    testPrecision<float>();
    testPrecision<double>();
    testLargeOrders();
    testHighElementaryOrder();
    testScalarAndStorageConversion();
    testJacobianRange<mathlib::AutoExpandStorage::Derivatives>();
    testJacobianRange<mathlib::AutoExpandStorage::Taylor>();
    testDualSolveFailures<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
    testDualSolveFailures<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
    testDualSolveFailures<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
    testDualSolveFailures<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
    std::cout
        << "Arbitrary-order AutoExpand checks passed for float/double and all degree/storage policies\n";
}
