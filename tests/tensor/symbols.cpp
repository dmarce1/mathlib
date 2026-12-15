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
