#include <concepts>
#include <exception>
#include <iostream>
#include <type_traits>
#include <utility>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr TensorPrototype A{};
constexpr KroneckerDelta delta{};
constexpr auto down = Covariant;
constexpr auto up = Contravariant;
using UpperVector = Tensor<double, 3, Variances{up}>;
using Covector = Tensor<double, 3, Variances{down}>;
using Mixed = Tensor<double, 3, Variances{down, up}>;
using Lower = Tensor<double, 3, Variances{down, down}>;
using Upper = Tensor<double, 3, Variances{up, up}>;
using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
using Metric = Tensor<double, 3, Variances{down, down}, Symmetric>;
using InverseMetric = Tensor<double, 3, Variances{up, up}, Symmetric>;
using Cartesian = Tensor<double, 3, 1>;

template <class T, auto... Tags>
concept Accepts = requires(T &t) { t(Tags...); };
template <class X, class Y>
concept Product = requires(X x, Y y) { x * y; };
template <class X, class Y>
concept Sum = requires(X x, Y y) { x + y; };
template <auto Shape, class Symmetry>
concept Supports = requires { typename Tensor<double, 3, Shape, Symmetry>; };

using LowerIndex = decltype(std::declval<Covector &>()(i));
using UpperIndex = decltype(std::declval<UpperVector &>()(I));
using PlainIndex = decltype(std::declval<Cartesian &>()(i));
using UpperMatrix = decltype(std::declval<Upper &>()(I, J));
static_assert(Mixed::rank == 2 && Mixed::size == 9 && sizeof(Mixed) == 9 * sizeof(double));
static_assert(Mixed::valence.covariance == 1 && Mixed::valence.contravariance == 1);
static_assert(Metric::valence.covariance == 2 && InverseMetric::valence.contravariance == 2);
static_assert(sizeof(Metric) == 6 * sizeof(double));
static_assert(Accepts<Mixed, i, J> && Accepts<Mixed const, i, I> && !Accepts<Mixed, I, j>);
static_assert(!Accepts<Mixed const, i, j> && !Accepts<Lower, i, i> && !Accepts<Upper, I, I>);
static_assert(!Accepts<Metric, i, I> && !Accepts<Metric const, i, i>);
static_assert(!Accepts<Covector, I> && !Accepts<UpperVector, i>);
static_assert(Product<LowerIndex, UpperIndex> && !Product<LowerIndex, LowerIndex> &&
    !Product<UpperIndex, UpperIndex>);
static_assert(!Sum<LowerIndex, UpperIndex> && !std::is_assignable_v<LowerIndex, UpperIndex>);
static_assert(!Product<PlainIndex, LowerIndex> && !Sum<LowerIndex, PlainIndex>);
static_assert(!std::constructible_from<Covector, UpperIndex> &&
    !std::constructible_from<Cartesian, LowerIndex>);
static_assert(!std::constructible_from<Metric, UpperMatrix>);
static_assert(
    !std::constructible_from<Metric, decltype(enforceSymmetry(std::declval<UpperMatrix>()))>);
static_assert(
    !std::constructible_from<Metric, decltype(assumeSymmetry(std::declval<UpperMatrix>()))>);
static_assert(!Supports<Variances{down, up}, Symmetric>);
static_assert(!Supports<Variances{up, down, down, down}, RiemannSymmetry>);
static_assert(!Supports<Variances{up, down, down, down}, WeylSymmetry>);
static_assert(Supports<Variances{down, up, down}, TensorSymmetry<A(I, J, K) + A(K, J, I)>>);

constexpr bool constantContractions() {
    Covector a;
    UpperVector v;
    a[0] = 3;
    v[0] = 2;
    Tensor m = a(i) * v(J);
    static_assert(std::same_as<decltype(m), Mixed>);
    Tensor lower = m(i, J) * a(j);
    static_assert(std::same_as<decltype(lower), Covector>);
    m(i, J) = m(i, K) * m(k, J);
    return lower[0] == 18 && a(i) * v(I) == 6 && m(i, I) == 36;
}
static_assert(constantContractions());

constexpr bool scalarTensors() {
    using Scalar = Tensor<double, 3, Variances{}>;
    static_assert(sizeof(Scalar) == sizeof(double));
    static_assert(std::same_as<decltype(std::declval<Scalar &>()()), double &>);
    static_assert(std::same_as<decltype(std::declval<Scalar const &>()()), double const &>);
    static_assert(std::same_as<decltype(Scalar{}()), double>);
    static_assert(!std::is_convertible_v<Scalar const &, double &>);
    static_assert(!std::is_convertible_v<Scalar &&, double &>);
    static_assert(!std::is_assignable_v<Scalar &, LowerIndex>);
    static_assert(!std::is_assignable_v<Covector &, double>);
    Scalar a = 2.;
    Scalar const b = 4;
    double &ref = a;
    ++ref;
    a += 2;
    a -= 1.;
    a *= b;
    a /= 2;
    if (a != 8 || 1 / a != 0.125 || a + b != 12 || b() != 4) {
        return false;
    }
    a() = 2.;
    Covector x, y;
    x[0] = 6;
    y(i) = a * (x(i) + x(i) / b) - x(i) * a();
    Mixed m;
    m(i, J) = a * delta(i, J);
    a = m(i, I);
    Tensor<double, 3, 0> c = 1.;
    c() = m(i, I);
    c = a - 2 * b;
    c += m(i, I);
    return y[0] == 3 && m[2, 2] == 2 && a == 6 && c() == 4 && c[] == 4;
}
static_assert(scalarTensors());

void testTaggedAccess() {
    Mixed x;
    x[0, 1] = 5;
    x[1, 0] = 7;
    auto const view = std::as_const(x)(i, J);
    static_assert(std::same_as<decltype(view(TaggedInt<'i'>{}, TaggedInt<'J'>{})), double const &>);
    test::check(view(TaggedInt<'J'>{1}, TaggedInt<'i'>{0}) == 5, "permuted tagged coordinates");
    test::check(view.template operator()<TaggedValue<'i'>{1}, TaggedValue<'J'>{0}>() == 7,
        "constant tagged coordinates");
}

void testFreeSlots() {
    Mixed a, b;
    a[0, 1] = 2;
    a[1, 0] = 3;
    b(i, J) = a(i, J);
    b(i, J) += a(i, J);
    Tensor<double, 3, Variances{up, down}> transposed;
    transposed(J, i) = a(i, J);
    test::check(transposed(1, 0) == 2, "transposed mixed element");
    test::check(transposed(0, 1) == 3, "reflected mixed element");
    Tensor c = a(i, K) * b(k, L) * a(l, J);
    static_assert(std::same_as<decltype(c), Mixed>);
    test::check(c(0, 1) == 24, "mixed triple product");
    test::check(c(1, 0) == 36, "reflected triple product");
    a(i, J) = a(i, K) * a(k, J);
    test::check(double(a(i, I)) == 12, "trace of aliased product");
}

void testTraces() {
    Tensor<double, 2, Variances{down, up, down, up}> x;
    x[0, 1, 1, 0] = 7;
    x[0, 0, 1, 1] = 11;
    test::check(double(x(i, J, j, I)) == 7, "crossed trace");
    test::check(double(x(i, I, j, J)) == 11, "adjacent trace");
    Tensor<double, 2, Variances{}> s = x(i, J, j, I);
    test::check(double(s) == 7, "typed scalar");
}

void testExplicitMetric() {
    Metric g;
    g[0, 0] = 2;
    g[0, 1] = 1;
    g[1, 1] = 1;
    g[2, 2] = -4;
    InverseMetric expected;
    expected[0, 0] = 1;
    expected[0, 1] = -1;
    expected[1, 1] = 2;
    expected[2, 2] = -0.25;
    auto const h = inverse(g);
    static_assert(std::same_as<decltype(h), InverseMetric const>);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            test::check(h[row, col] == expected[row, col], "inverse metric");
        }
    }

    UpperVector v;
    v[0] = 1;
    v[1] = 3;
    v[2] = 2;
    Tensor a = g(i, j) * v(J);
    Tensor raised = h(I, J) * a(j);
    static_assert(
        std::same_as<decltype(a), Covector> && std::same_as<decltype(raised), UpperVector>);
    test::check(a[0] == 5, "first lowered component");
    test::check(a[1] == 4, "second lowered component");
    test::check(a[2] == -8, "third lowered component");
    for (int p = 0; p < 3; ++p) {
        test::check(raised[p] == v[p], "raise after lowering");
    }
    Metric const t = a(i) * a(j);
    double const trace = h(I, J) * t(i, j);
    test::check(trace == 1, "metric trace");
    Metric const tf = assumeSymmetry(t(i, j) - g(i, j) * (trace / 3.));
    test::near(double(h(I, J) * tf(i, j)), 0., 1e-13, "trace-free remainder");
}

void testCompactContractions() {
    using TraceFree = TensorSymmetry<A(I, J) - delta(I, J) * A(K, K) / 3>;
    Mixed a;
    a[0, 0] = 3;
    a[1, 0] = 7;
    Tensor<double, 3, Variances{down, up}, TraceFree> const t = enforceSymmetry(a(i, J));
    static_assert(t.size == 8);
    test::check(double(t(i, I)) == 0, "compact mixed trace");
    test::check(t(1, 0) == 7, "compact off-diagonal");
    Tensor<double, 3, Variances{down, down, down, down}, RiemannSymmetry> r;
    r[0, 1, 0, 1] = 4;
    InverseMetric h;
    h[0, 0] = -1;
    h[1, 1] = 1;
    Tensor ricci = h(I, K) * r(i, j, k, l);
    static_assert(std::same_as<decltype(ricci), Lower>);
    test::check(ricci(0, 0) == 4, "first Ricci component");
    test::check(ricci(1, 1) == -4, "second Ricci component");
}

void testCartesianLabels() {
    Cartesian a;
    a[1] = 3;
    Tensor outer = a(i) * a(I);
    static_assert(std::same_as<decltype(outer), Tensor<double, 3, 2>>);
    test::check(outer(1, 1) == 9, "case-sensitive Cartesian outer product");
    test::check(double(a(i) * a(i)) == 9, "Cartesian contraction");
}

} // namespace

int main() {
    try {
        testTaggedAccess();
        testFreeSlots();
        testTraces();
        testExplicitMetric();
        testCompactContractions();
        testCartesianLabels();
        std::cout << "tensor variance tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
