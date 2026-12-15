#include <concepts>
#include <limits>
#include <type_traits>
#include <utility>

#include <mathlib/tensor.hpp>

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr KroneckerDelta δ;
constexpr LevitaCita ε;
using U = Tensor<double, 3, Variances{Contravariant}>;
using L1 = Tensor<double, 3, Variances{Covariant}>;
using Mixed = Tensor<double, 3, Variances{Covariant, Contravariant}>;
using Upper = Tensor<double, 3, Variances{Contravariant, Contravariant}>;

template <class X, class Y>
concept Product = requires(X x, Y y) { x * y; };
using UpperJ = decltype(std::declval<U&>()(J));
static_assert(!Product<decltype(δ(i, J)), UpperJ>);
static_assert(!Product<decltype(δ(i, j)), UpperJ>);
static_assert(!Product<decltype(ε(i, j)), UpperJ>);
static_assert(!std::constructible_from<Mixed, decltype(δ(I, j))>);
static_assert(!std::invocable<KroneckerDelta, decltype(I), decltype(j), decltype(k)>);
static_assert(!std::invocable<LevitaCita, decltype(I), decltype(j), decltype(k)>);
static_assert(std::is_empty_v<KroneckerDelta> && std::is_empty_v<LevitaCita>);

constexpr bool identity() {
    U v;
    v[0] = 7;
    v[1] = std::numeric_limits<double>::quiet_NaN();
    L1 a;
    a[1] = 3;
    Tensor const w = δ(I, j) * v(J);
    Tensor const b = a(j) * δ(i, J);
    static_assert(std::same_as<decltype(w), U const> && std::same_as<decltype(b), L1 const>);
    Mixed m = δ(i, J);
    Mixed unit;
    unit(i, J) = δ(i, J);
    m[1, 2] = 5;
    Tensor const left = δ(i, J) * m(j, K);
    Tensor const right = m(j, K) * δ(i, J);
    Tensor const diff = m(i, J) - δ(i, J);
    Tensor const sum = δ(i, J) + m(i, J);
    double const trace = δ(I, j) * m(i, J);
    Tensor const scaled = δ(I, i) * a(j);
    return w[0] == 7 && b[1] == 3 && unit[1, 1] == 1 && unit[1, 2] == 0 && left[1, 2] == 5 &&
        right[2, 1] == 5 && diff[2, 2] == 0 && sum[1, 1] == 2 && trace == 3 && scaled[1] == 9;
}
static_assert(identity());

constexpr bool scaledDelta() {
    U a;
    a[0] = 3;
    a[1] = std::numeric_limits<double>::quiet_NaN();
    Mixed m = 0.5 * δ(i, J);
    m(i, J) += δ(i, J) * 2.;
    constexpr TensorPrototype T;
    using TraceFree = TensorSymmetry<T(I, J) - δ(I, J) * T(K, K) / 3>;
    Tensor<double, 3, Mixed::shape, TraceFree> t;
    t(i, J) += δ(i, J);
    t(i, J) -= 2. * δ(J, i);
    if (t[0, 0] != 0 || t[2, 2] != 0) {
        return false;
    }
    auto const left = 2. * δ(I, j) * a(J);
    auto const right = a(J) * (δ(I, j) * 2.);
    auto const traced = 0.5 * δ(I, i) * a(J);
    return m[0, 0] == 2.5 && m[0, 1] == 0 && left(TaggedInt<'I'>{0}) == 6 &&
        right(TaggedInt<'I'>{0}) == 6 && traced(TaggedInt<'J'>{0}) == 4.5;
}
static_assert(scaledDelta());
static_assert(!Product<decltype(0.5 * δ(i, J)), UpperJ>);

constexpr bool compoundAssignments() {
    using Dense = Tensor<double, 3, 2>;
    Dense a;
    a[0, 0] = 2;
    a[0, 1] = 3;
    a[1, 0] = 5;
    a(i, j) += a(i, k) * a(k, j);
    if (a[0, 0] != 21 || a[0, 1] != 9 || a[1, 0] != 15 || a[1, 1] != 15) {
        return false;
    }
    a *= a[0, 0];
    a /= a[0, 0];
    if (a[0, 0] != 1 || a[0, 1] != 9. / 21) {
        return false;
    }
    a -= a;
    Tensor<int, 3, 1> counts;
    counts[0] = 3;
    Tensor<double, 3, 0> half;
    half[] = 0.5;
    counts /= half;
    constexpr TensorPrototype T;
    Tensor<double, 3, 2, TensorSymmetry<T(I, J) - T(J, I)>> skew;
    skew[0, 1] = 4;
    skew[1, 0] += 2;
    skew[1, 0] -= 1;
    skew[0, 1] *= 2;
    skew[1, 0] /= 3;
    skew[0, 2] = 5;
    skew *= skew[0, 1];
    skew += skew;
    return a[0, 1] == 0 && counts[0] == 6 && skew[1, 0] == -8 && skew[0, 2] == 20;
}
static_assert(compoundAssignments());

template <class X, class Y>
concept CanWrite = requires(X &x, Y const &y) { x = y; } ||
    requires(X &x, Y const &y) { x += y; } || requires(X &x, Y const &y) { x -= y; };
using MixedView = decltype(std::declval<Mixed &>()(i, J));
static_assert(!CanWrite<U, UpperJ> && !CanWrite<Mixed, MixedView>);
static_assert(!CanWrite<Mixed, decltype(δ(i, J))>);
static_assert(!CanWrite<Mixed, decltype(2. * δ(i, J))>);
static_assert(!CanWrite<MixedView, decltype(δ(i, K))>);
static_assert(!CanWrite<MixedView, decltype(std::declval<Upper &>()(I, J))>);
static_assert(!CanWrite<MixedView, decltype(std::declval<Tensor<double, 3, 2> &>()(i, j))>);
static_assert(!CanWrite<decltype(std::declval<Mixed &>()(i, I)), decltype(δ(i, I))>);

constexpr bool mixedIncrements() {
    constexpr TensorPrototype T;
    constexpr auto shape = Variances{Contravariant, Covariant, Covariant};
    Tensor<double, 3, shape> dense;
    Tensor<double, 3, shape, TensorSymmetry<T(K, I, J) + T(K, J, I)>> λ;
    Tensor<double, 3, Variances{Covariant, Covariant, Covariant}> d;
    Upper g;
    L1 v;
    d[1, 2, 2] = 4;
    d[2, 1, 2] = 8;
    g[2, 0] = 3;
    v[2] = 5;
    dense(K, i, j) += d(i, j, l) * g(L, K);
    dense(K, i, j) -= δ(i, K) * v(j);
    Tensor<double, 3, shape> reversed;
    reversed(K, j, i) = d(i, j, l) * g(L, K);
    if (reversed[0, 2, 1] != 12 || reversed[0, 1, 2] != 24) {
        return false;
    }
    λ(K, i, j) = enforceSymmetry(d(i, j, l) * g(L, K));
    if (λ[0, 1, 2] != 18 || λ[1, 2, 0] != 0) {
        return false;
    }
    λ(K, i, j) -= d(i, j, l) * g(L, K);
    λ(K, i, j) -= enforceSymmetry(0.5 * (d(i, j, l) * g(L, K) - δ(K, i) * v(j)));
    λ(K, i, j) += d(i, j, l) * g(L, K);
    return dense[0, 1, 2] == 12 && dense[0, 2, 1] == 24 && dense[0, 0, 2] == -5 &&
        dense[0, 2, 0] == 0 && λ[0, 1, 2] == 9 && λ[0, 2, 0] == 1.25;
}
static_assert(mixedIncrements());

constexpr bool symmetricIncrements() {
    constexpr TensorPrototype T;
    using Pair = TensorSymmetry<T(K, I, J) + T(K, J, I)>;
    Tensor<double, 3, Variances{Contravariant, Covariant, Covariant}, Pair> λ;
    L1 a, b;
    for (int p = 0; p < 3; ++p) {
        a[p] = 4. + p;
        b[p] = 2. * p;
    }
    λ[0, 1, 2] = 7;
    λ(K, i, j) += 0.5 * δ(K, i) * a(j);
    λ(K, i, j) += 0.5 * δ(K, j) * a(i);
    λ(K, i, j) -= δ(K, i) * b(j);
    λ(K, i, j) -= δ(K, j) * b(i);
    for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) {
            for (int r = 0; r < 3; ++r) {
                double const base = p == 0 && q + r == 3 ? 7 : 0;
                double const expected = base + (p == q) * (0.5 * a[r] - b[r]) +
                    (p == r) * (0.5 * a[q] - b[q]);
                if (λ[p, q, r] != expected) {
                    return false;
                }
            }
        }
    }
    return true;
}
static_assert(symmetricIncrements());

constexpr bool generalized() {
    Upper x;
    x[0, 1] = 7;
    x[1, 0] = 2;
    Tensor const a = δ(I, J, k, l) * x(K, L);
    Tensor const b = x(K, L) * δ(k, I, l, J);
    Tensor<int, 3, Variances{Contravariant, Covariant}> const trace = δ(I, J, i, k);
    Tensor<int, 3, 0> const twice = δ(I, J, i, j);
    Tensor<int, 2, 0> const zero = δ(I, J, K, i, j, k);
    return a[0, 1] == 5 && a[1, 0] == -5 && a[1, 1] == 0 && b[0, 1] == 5 && trace[1, 1] == 2 &&
        trace[0, 1] == 0 && twice[] == 6 && zero[] == 0;
}
static_assert(generalized());
static_assert(δ(2, 2) == 1 && δ(2, 3) == 0);
static_assert(δ(1ULL << 32, 0) == 0 && δ(-1, -1) == 0);
static_assert(δ(3, 1, 1, 3) == -1 && δ(3, 1, 3, 2) == 0 && δ(1, 1, 1, 1) == 0);
static_assert(δ(0, 2, 4, 4, 0, 2) == 1 && δ(0, 2, 4, 2, 0, 4) == -1);

constexpr bool alternating() {
    U a, b;
    a[0] = 1;
    b[1] = 1;
    Tensor const cross = ε(i, j, k) * a(J) * b(K);
    Tensor const reversed = ε(i, j, k) * a(I) * b(K);
    Tensor const pair = ε(I, J, K) * ε(l, j, k);
    int const norm = ε(I, J, K) * ε(i, j, k);
    return cross[2] == 1 && reversed[2] == -1 && pair[0, 0] == 2 && pair[0, 1] == 0 && norm == 6;
}
static_assert(alternating());
static_assert(ε(0) == 1 && ε(1, 0) == -1 && ε(0, 1, 2) == 1);
static_assert(ε(1ULL << 32, 1) == 0 && ε(-1, 0) == 0);
static_assert(ε(2, 0, 3, 1) == -1 && ε(1, 0, 3, 2) == 1 && ε(2, 0, 2, 1) == 0);

}    // namespace

int main() {
    Tensor const four = ε(i, j, k, l);
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            for (int c = 0; c < 4; ++c) {
                for (int d = 0; d < 4; ++d) {
                    if (four[a, b, c, d] != δ(a, b, c, d, 0, 1, 2, 3)) {
                        return 1;
                    }
                }
            }
        }
    }
}
