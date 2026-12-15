#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr TensorPrototype A{};
constexpr KroneckerDelta delta{};
using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
static_assert([] {
    TensorPrototype input;
    return std::is_same_v<Symmetric, TensorSymmetry<input(I, J) + input(J, I)>>;
}());
using Alternating = TensorSymmetry<A(I, J) - A(J, I)>;
using STF = TensorSymmetry<(A(I, J) + A(J, I)) / 2 - delta(I, J) * A(K, K) / 3>;
using TraceFree = TensorSymmetry<A(I, J) - delta(I, J) * A(K, K) / 3>;
using Hook = TensorSymmetry<A(I, J, K) + A(J, I, K) - A(K, J, I) - A(K, I, J)>;
using Dense = Tensor<double, 3, 2>;
using S = Tensor<double, 3, 2, Symmetric>;
using B = Tensor<double, 3, 2, Alternating>;
using Q = Tensor<double, 3, 2, STF>;
static_assert(S::size == 6 && B::size == 3 && Q::size == 5);
static_assert(sizeof(S) == 6 * sizeof(double) && sizeof(B) == 3 * sizeof(double) &&
    sizeof(Q) == 5 * sizeof(double));
static_assert(Tensor<double, 3, 2, TraceFree>::size == 8);
static_assert(Tensor<double, 1, 2, Alternating>::size == 0);
static_assert(std::is_convertible_v<decltype(std::declval<Dense &>()(i, j)), Q>);
using Source = decltype(std::declval<Dense &>()(i, j));
using Target = decltype(std::declval<S &>()(i, j));
using Projected = decltype(enforceSymmetry(std::declval<Source>()));
static_assert(!std::is_assignable_v<S &, Source> && !std::is_assignable_v<S &, Projected>);
static_assert(!std::is_assignable_v<S &, decltype(assumeSymmetry(std::declval<Source>()))>);
static_assert(std::is_assignable_v<Target, Projected>);
static_assert(!std::is_assignable_v<decltype(std::declval<S &>()(i, k)), Projected>);
static_assert(!std::is_assignable_v<decltype(std::declval<S const &>()(i, j)), Projected>);

static_assert(std::is_same_v<decltype(Q{}[0, 1]), double>);
static_assert(std::is_same_v<decltype(Q{}(0, 1)), double>);
using ZeroScalar = Tensor<double, 3, 0, TensorSymmetry<A() - A()>>;
static_assert(ZeroScalar::size == 0 && static_cast<double>(ZeroScalar{}) == 0);

constexpr Dense source() {
    Dense a;
    a[0, 0] = 2;
    a[1, 1] = 4;
    a[2, 2] = 9;
    a[0, 1] = 5;
    a[1, 0] = -3;
    a[2, 0] = 8;
    return a;
}
constexpr bool constantProjection() {
    auto const a = source();
    Q const q{enforceSymmetry(a(i, j))};
    return q[0, 0] == -3 && q[1, 1] == -1 && q[2, 2] == 4 && q[0, 1] == 1 && q[1, 0] == 1 &&
        q(i, i) == 0;
}
static_assert(constantProjection());

constexpr bool defaultSymmetry() {
    auto const a = source();
    Q const q = a(i, j);
    Q const assumed = assumeSymmetry(a(i, j));
    Q assigned;
    assigned(i, j) = a(i, j);
    for (size_t p = 0; p < Q::size; ++p) {
        if (q.begin()[p] != assumed.begin()[p] || assigned.begin()[p] != assumed.begin()[p]) {
            return false;
        }
    }
    S s = a(i, j);
    s(i, j) = s(i, k) * s(k, j);
    return q[1, 0] == 5 && q[2, 2] == -6 && s[0, 0] == 29 && s[0, 1] == 30;
}
static_assert(defaultSymmetry());

constexpr bool indexedSymmetry() {
    auto const a = source();
    S x, y;
    x(i, j) = assumeSymmetry(a(j, i));
    y(i, j) = x(i, j);
    if (y[0, 1] != -3 || y[1, 0] != -3) {
        return false;
    }
    y(i, j) += enforceSymmetry(a(i, j));
    y(i, j) -= assumeSymmetry(a(j, i));
    y(i, j) *= 6.;
    y(i, j) /= 3.;
    B b;
    b(j, i) = enforceSymmetry(a(i, j));
    return y[1, 0] == 2 && b[0, 1] == -4 && b[1, 0] == 4;
}
static_assert(indexedSymmetry());

void testDecomposition() {
    auto a = source();
    S const s{enforceSymmetry(a(i, j))};
    B const b{enforceSymmetry(a(i, j))};
    Q const q{enforceSymmetry(a(i, j))};
    Tensor<double, 3, 2, TraceFree> const f{enforceSymmetry(a(i, j))};
    Tensor recovered = s(i, j) + b(i, j);
    Tensor product = q(i, k) * b(k, j);
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            test::check(recovered(x, y) == a(x, y), "symmetric and alternating decomposition");
            test::check(s(x, y) == s(y, x), "symmetry");
            test::check(b(x, y) == -b(y, x), "antisymmetry");
            test::check(q(x, y) == s(x, y) - (x == y ? 5 : 0), "symmetric trace-free projection");
            test::check(f(x, y) == a(x, y) - (x == y ? 5 : 0), "trace-free projection");
            double sum = 0;
            for (int z = 0; z < 3; ++z) {
                sum += q(x, z) * b(z, y);
            }
            test::check(product(x, y) == sum, "compact product");
        }
    }
    test::check(double(f(i, i)) == 0, "trace-free contraction");
    test::check(double(b(i, i)) == 0, "alternating trace");
}

void testComponentWrites() {
    auto a = source();
    Q q{assumeSymmetry(a(i, j))};
    test::check(q(1, 0) == 5, "assumed symmetry");
    test::check(q(2, 2) == -6, "dependent diagonal");
    q(1, 0) = 11;
    test::check(q(0, 1) == 11, "reflected write");
    q(0, 0) = 3;
    test::check(q(2, 2) == -7, "reconstructed diagonal after write");
    test::throws<std::logic_error>([&] { q(2, 2) = 1; }, "write to dependent component");
    B b;
    b(2, 0) = 3;
    b(1, 2) = b(0, 2);
    test::check(b(0, 2) == -3, "reflected alternating write");
    test::check(b(2, 1) == 3, "alternating proxy assignment");
    test::throws<std::logic_error>([&] { b(1, 1) = 1; }, "write to zero component");
    b(i, j) = enforceSymmetry(-b(i, j));
    test::check(b(2, 0) == -3, "aliased projection");
}

void testRankThreeSymmetry() {
    using Triple =
        TensorSymmetry<A(I, J, K) + A(J, I, K) + A(I, K, J) + A(K, I, J) + A(J, K, I) + A(K, J, I)>;
    Tensor<double, 3, 3> a;
    a[0, 1, 2] = 42;
    a[1, 1, 0] = 3;
    Tensor<double, 3, 3, Triple> const result = enforceSymmetry(a(i, j, k));
    static_assert(result.size == 10);
    test::check(result(2, 0, 1) == 7., "three distinct indices");
    test::check(result(0, 1, 1) == 1., "two equal indices");
}

void testHookProjection() {
    Tensor<double, 3, 3> a;
    int v = 0;
    for (auto &x : a) {
        ++v;
        x = v * v;
    }
    using H = Tensor<double, 3, 3, Hook>;
    static_assert(H::size == 8);
    H const once{enforceSymmetry(a(i, j, k))};
    H const twice{enforceSymmetry(once(i, j, k))};
    test::check(std::abs(once(0, 1, 2)) > 1., "nonzero hook component");
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            for (int z = 0; z < 3; ++z) {
                test::check(std::abs(once(x, y, z) - twice(x, y, z)) <= 1e-12,
                    "idempotent hook projection");
                test::check(std::abs(once(x, y, z) - once(y, x, z)) <= 1e-12, "hook symmetry");
                test::near(
                    once(x, y, z) + once(y, z, x) + once(z, x, y), 0., 1e-12, "hook cyclic sum");
            }
        }
    }
}

void testCompoundAssignment() {
    Dense a = source(), b;
    b(i, j) = a(i, j);
    b(i, j) += a(i, j);
    b(i, j) *= 3.;
    b(i, j) /= 2.;
    b(i, j) -= a(i, j);
    test::check(b(1, 0) == -6., "scalar compound assignment");
    Tensor<double, 3, 1> x;
    x[1] = 1.;
    Tensor y = (a(i, j) * x(j)) * x(j);
    test::check(y(0, 1) == 5., "reuse of contracted label");
    test::check(y(0, 0) == 0., "zero product");
}

} // namespace

int main() {
    try {
        testDecomposition();
        testComponentWrites();
        testRankThreeSymmetry();
        testHookProjection();
        testCompoundAssignment();
        std::cout << "tensor symmetry tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
