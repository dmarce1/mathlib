#include <algorithm>
#include <cmath>
#include <concepts>
#include <exception>
#include <iostream>
#include <limits>
#include <type_traits>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr TensorPrototype A{};
constexpr KroneckerDelta delta{};
constexpr auto down = Covariant;
constexpr auto up = Contravariant;
using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
using Normalized = TensorSymmetry<(A(i, j) + A(j, i)) / 2>;
using Cartesian = Tensor<double, 3, 2>;
using Lower = Tensor<double, 3, Variances{down, down}>;
using Upper = Tensor<double, 3, Variances{up, up}>;
using Mixed = Tensor<double, 3, Variances{down, up}>;
using OtherMixed = Tensor<double, 3, Variances{up, down}>;
using Metric = Tensor<double, 3, Variances{down, down}, Normalized>;
using InverseMetric = Tensor<double, 3, Variances{up, up}, Normalized>;
using Covector = Tensor<double, 3, Variances{down}>;

template <class T>
concept HasInverse = requires(T const &a) { inverse(a); };
template <class T, class Out>
concept CanInvertInto = requires(T const &a, Out &out) { tryInverse(a, out); };

static_assert(std::same_as<decltype(inverse(Cartesian{})), Cartesian>);
static_assert(std::same_as<decltype(inverse(Lower{})), Upper>);
static_assert(std::same_as<decltype(inverse(Upper{})), Lower>);
static_assert(std::same_as<decltype(inverse(Mixed{})), Mixed>);
static_assert(std::same_as<decltype(inverse(OtherMixed{})), OtherMixed>);
static_assert(std::same_as<decltype(inverse(Metric{})), InverseMetric>);
static_assert(std::same_as<decltype(inverse(InverseMetric{})), Metric>);
static_assert(!HasInverse<Covector> && !HasInverse<Tensor<double, 3, 3>>);
static_assert(!HasInverse<Tensor<int, 3, 2>>);
static_assert(!CanInvertInto<Mixed, OtherMixed> && !CanInvertInto<Metric, Metric>);
static_assert(!std::constructible_from<Lower, Matrix<double, 3, 2>>);
static_assert(!std::constructible_from<Matrix<double, 2, 3>, Lower>);
static_assert(!std::constructible_from<Lower, Matrix<double, 4>>);
static_assert(!std::constructible_from<Matrix<double, 4>, Lower>);
static_assert(!std::constructible_from<Covector, Vector<double, 2>>);
static_assert(!std::constructible_from<Vector<double, 4>, Covector>);
static_assert(!std::constructible_from<Lower, Vector<double, 3>>);
static_assert(!std::constructible_from<Matrix<double, 3>, Covector>);
static_assert(!std::constructible_from<Metric, Matrix<double, 3>>);
static_assert(!std::constructible_from<SymmetricMatrix<double, 3>, Mixed>);
static_assert(!std::convertible_to<Lower, Matrix<double, 3>>);
static_assert(!std::convertible_to<Vector<double, 3>, Covector>);

constexpr Matrix<double, 3> values{{0, 2, 1}, {1, 0, 3}, {4, 1, 0}};

constexpr bool conversions() {
    Vector<double, 3> const v{2, 5, -3};
    Tensor cartesian(v);
    static_assert(std::same_as<decltype(cartesian), Tensor<double, 3, 1>>);
    Covector const a(v);
    Vector<double, 3> const back(a);
    Tensor matrix(values);
    static_assert(std::same_as<decltype(matrix), Cartesian>);
    Mixed const mixed(values);
    Matrix<double, 3> const dense(mixed);
    SymmetricMatrix<double, 3> const packed(values);
    Tensor symmetric(packed);
    static_assert(std::same_as<decltype(symmetric), Tensor<double, 3, 2, Symmetric>>);
    Metric const g(packed);
    SymmetricMatrix<double, 3> const restored(g);
    Matrix<double, 3> const expanded(g);
    Cartesian const full(packed);
    for (int row = 0; row < 3; ++row) {
        if (a[row] != v[row] || back[row] != v[row] || cartesian[row] != v[row]) {
            return false;
        }
        for (int col = 0; col < 3; ++col) {
            auto const x = values(row, col);
            auto const y = packed(row, col);
            if (mixed(row, col) != x || matrix(row, col) != x || dense(row, col) != x ||
                symmetric(row, col) != y || g(row, col) != y || restored(row, col) != y ||
                expanded(row, col) != y || full(row, col) != y) {
                return false;
            }
        }
    }
    return true;
}
static_assert(conversions());

template <class... Parts>
concept Composable = requires(Parts const &...parts) { composeTensor(parts...); };
template <class T>
concept Decomposable = requires(T const &input) { decomposeTensor(input); };

using UpperVector = Tensor<double, 3, Variances{up}>;
static_assert(Composable<double, UpperVector, Covector, Mixed>);
static_assert(!Composable<double, Covector, UpperVector, Mixed>);
static_assert(!Composable<double, Covector, Mixed>);
static_assert(!Composable<double, UpperVector, Metric>);
static_assert(!Composable<double, Covector, Cartesian>);
static_assert(!Composable<double, Tensor<double, 2, 1>, Cartesian>);
static_assert(!Composable<double, Cartesian, Cartesian>);
static_assert(!Composable<Covector, Covector, Metric>);
static_assert(!Decomposable<Tensor<double, 1, 1>> && !Decomposable<Tensor<double, 1, 2>>);
static_assert(!Decomposable<Tensor<double, 4, 0>> && !Decomposable<Tensor<double, 4, 3>>);

constexpr bool composition() {
    Tensor<double, 3, 0> corner;
    corner[] = -9;
    Tensor<double, 3, 1> const edge(Vector<double, 3>{7, 8, 9});
    Cartesian const block(values);
    auto const dense = composeTensor(corner, edge, block);
    static_assert(std::same_as<decltype(dense), Tensor<double, 4, 2> const>);
    Covector const v(Vector<double, 3>{1, 2, 3});
    UpperVector const w(Vector<double, 3>{4, 5, 6});
    auto const mixed = composeTensor(-9, w, v, Mixed(values));
    static_assert(std::same_as<decltype(mixed), Tensor<double, 4, Variances{down, up}> const>);
    Metric const g{SymmetricMatrix<double, 3>(values)};
    auto const metric = composeTensor(corner, v, g);
    static_assert(std::same_as<decltype(metric),
        Tensor<double, 4, Variances{down, down}, Symmetric> const>);
    static_assert(sizeof(metric) == 10 * sizeof(double));
    auto const four = composeTensor(corner, w);
    static_assert(std::same_as<decltype(four), Tensor<double, 4, Variances{up}> const>);
    if (dense[0, 0] != -9 || mixed[0, 0] != -9 || metric[0, 0] != -9 || four[0] != -9) {
        return false;
    }
    for (int p = 0; p < 3; ++p) {
        if (dense[0, p + 1] != edge[p] || dense[p + 1, 0] != edge[p] ||
            mixed[0, p + 1] != w[p] || mixed[p + 1, 0] != v[p] ||
            metric[0, p + 1] != v[p] || metric[p + 1, 0] != v[p] || four[p + 1] != w[p]) {
            return false;
        }
        for (int q = 0; q < 3; ++q) {
            if (dense[p + 1, q + 1] != block[p, q] || mixed[p + 1, q + 1] != block[p, q] ||
                metric[p + 1, q + 1] != g[p, q]) {
                return false;
            }
        }
    }
    return true;
}
static_assert(composition());

constexpr bool decomposition() {
    Tensor<double, 4, Variances{down, down}, Normalized> g;
    int value = -5;
    for (auto &component : g) {
        component = value++;
    }
    auto [g00, g0i, gij] = decomposeTensor(g);
    static_assert(std::same_as<decltype(g00), double>);
    static_assert(std::same_as<decltype(g0i), Covector>);
    static_assert(std::same_as<decltype(gij), Tensor<double, 3, Variances{down, down}, Symmetric>>);
    static_assert(gij.size == 6);
    auto const restored = composeTensor(g00, g0i, gij);
    if (g00 != g[0, 0] || !std::equal(g.begin(), g.end(), restored.begin())) {
        return false;
    }
    for (int p = 0; p < 3; ++p) {
        if (g0i[p] != g[0, p + 1]) {
            return false;
        }
        for (int q = 0; q < 3; ++q) {
            if (gij[p, q] != g[p + 1, q + 1]) {
                return false;
            }
        }
    }

    Covector const a(Vector<double, 3>{1, 2, 3});
    UpperVector const b(Vector<double, 3>{4, 5, 6});
    auto [corner, row, column, block] = decomposeTensor(composeTensor(-9, b, a, Mixed(values)));
    static_assert(std::same_as<decltype(row), UpperVector> && std::same_as<decltype(column), Covector>);
    static_assert(std::same_as<decltype(block), Mixed>);
    auto [first, tail] = decomposeTensor(composeTensor(7, b));
    static_assert(std::same_as<decltype(tail), UpperVector>);
    return corner == -9 && std::equal(row.begin(), row.end(), b.begin()) &&
        std::equal(column.begin(), column.end(), a.begin()) &&
        std::equal(block.begin(), block.end(), Mixed(values).begin()) && first == 7 &&
        std::equal(tail.begin(), tail.end(), b.begin());
}
static_assert(decomposition());

void checkIdentity(auto const &a) {
    for (int row = 0; row < a.dimension; ++row) {
        for (int col = 0; col < a.dimension; ++col) {
            test::near(a(row, col), row == col, 1.e-13, "inverse contraction");
        }
    }
}

void testOrderedSlots() {
    Cartesian const a(values);
    auto const b = inverse(a);
    test::near(b(0, 1), 1. / 25., 1.e-14, "inverse row 0, column 1");
    test::near(b(1, 0), 12. / 25., 1.e-14, "inverse row 1, column 0");
    checkIdentity(Tensor(a(i, k) * b(k, j)));
    checkIdentity(Tensor(b(i, k) * a(k, j)));

    Lower const t(values);
    auto const u = inverse(t);
    checkIdentity(Tensor(t(i, k) * u(K, J)));
    checkIdentity(Tensor(u(I, K) * t(k, j)));
    Mixed const x(values);
    auto const y = inverse(x);
    checkIdentity(Tensor(x(i, K) * y(k, J)));
    checkIdentity(Tensor(y(i, K) * x(k, J)));
    OtherMixed const p(values);
    auto const q = inverse(p);
    checkIdentity(Tensor(p(I, k) * q(K, j)));
    checkIdentity(Tensor(q(I, k) * p(K, j)));

    Mixed inPlace = x;
    test::check(tryInverse(inPlace, inPlace) == MatrixStatus::Success, "in-place inversion");
    checkIdentity(Tensor(x(i, K) * inPlace(k, J)));
}

void testComposition() {
    Tensor<double, 2, Variances{}> corner;
    corner[] = -1;
    Tensor<double, 2, Variances{down}> v;
    v[1] = 2;
    Tensor<double, 2, Variances{down, down}, Symmetric> spatial;
    spatial[0, 0] = 1;
    spatial[1, 1] = 1;
    auto const g = composeTensor(corner, v, spatial);
    auto const h = inverse(g);
    checkIdentity(Tensor(g(i, j) * h(J, K)));

    Tensor const column = -v(i);
    auto const distinct = composeTensor(corner, v, column, spatial);
    static_assert(distinct.size == 9);
    test::check(distinct[0, 2] == 2 && distinct[2, 0] == -2, "independent borders");
}

void testMatrixSizes() {
    Tensor<float, 1, 2, Symmetric> scalar;
    scalar[0, 0] = -4;
    test::check(inverse(scalar)[0, 0] == -0.25f, "one-dimensional symmetric inverse");

    // A weighted permutation forces row pivoting above the default cofactor threshold.
    Tensor<long double, 5, 2> a;
    for (int row = 0; row < 5; ++row) {
        a[row, (row + 1) % 5] = row + 1;
    }
    auto const b = inverse(a);
    checkIdentity(Tensor(a(i, k) * b(k, j)));
    checkIdentity(Tensor(b(i, k) * a(k, j)));
}

struct Pivoted : DefaultMatrixPolicy {
    static constexpr int kSymmetricInverseThreshold = 0;
    static constexpr int kGeneralInverseThreshold = 0;
};

void testCompactInverse() {
    SymmetricMatrix<double, 3> const m(Matrix<double, 3>{{0, 2, 1}, {2, 0, 3}, {1, 3, -4}});
    Metric const g(m);
    InverseMetric h;
    size_t operations = 0;
    test::check(tryInverse<Pivoted>(g, h, {}, &operations) == MatrixStatus::Success,
        "indefinite symmetric pivoted inverse");
    static_assert(sizeof(h) == 6 * sizeof(double));
    checkIdentity(Tensor(g(i, k) * h(K, J)));
    checkIdentity(Tensor(h(I, K) * g(k, j)));
    size_t expected = 0;
    SymmetricMatrix<double, 3> reference;
    test::check(tryInverse<Pivoted>(m, reference, {}, &expected) == MatrixStatus::Success &&
            expected == operations && operations > 0,
        "symmetric matrix policy and operation count");
    auto const roundTrip = inverse(h);
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            test::check(h(row, col) == reference(row, col), "symmetric inverse packing");
            test::near(roundTrip(row, col), m(row, col), 1.e-13, "metric round trip");
        }
    }
    Tensor const cartesian(m);
    auto const result = inverse(cartesian);
    static_assert(std::same_as<decltype(result), decltype(cartesian)>);
    checkIdentity(Tensor(cartesian(i, k) * result(k, j)));

    using STF = TensorSymmetry<(A(I, J) + A(J, I)) / 2 - delta(I, J) * A(K, K) / 3>;
    Tensor<double, 3, 2, STF> stf;
    stf(0, 0) = stf(1, 1) = 1;
    auto const extended = composeTensor(7, Tensor<double, 3, 1>{}, stf);
    static_assert(extended.size == 16);
    test::check(extended[3, 3] == -2 && extended(i, i) == 7, "expand spatial trace constraint");
    auto const unrestricted = inverse(stf);
    static_assert(std::same_as<decltype(unrestricted), Cartesian const>);
    test::near(double(unrestricted(i, i)), 1.5, 1.e-14, "inverse need not be trace-free");

    using TraceFree = TensorSymmetry<A(I, J) - delta(I, J) * A(K, K) / 2>;
    Tensor<double, 2, 2, TraceFree> f;
    static_assert(f.size == 3);
    f[0, 0] = 1;
    f[0, 1] = 2;
    f[1, 0] = 3;
    auto const [corner, row, column, block] = decomposeTensor(f);
    test::check(corner == 1 && row[0] == 2 && column[0] == 3 && block[0, 0] == -1,
        "split independent borders and reconstruct the dependent diagonal");
    auto const inv = inverse(f);
    static_assert(std::same_as<decltype(inv), Tensor<double, 2, 2> const>);
    checkIdentity(Tensor(f(i, k) * inv(k, j)));
}

void testFailure() {
    Mixed a;
    Mixed const initial(values);
    Mixed out = initial;
    auto const checkFailure = [&](MatrixStatus expected, MatrixOptions<double> options = {}) {
        test::check(tryInverse(a, out, options) == expected, "inversion failure status");
        test::check(std::equal(out.begin(), out.end(), initial.begin()), "output unchanged");
        for (auto x : inverse(a, options)) {
            test::check(std::isnan(x), "failed inverse NaN");
        }
    };
    checkFailure(MatrixStatus::Singular);
    a = Mixed(values);
    checkFailure(MatrixStatus::Singular, {.absolutePivotTolerance = 10.});
    a[0, 1] = std::numeric_limits<double>::infinity();
    checkFailure(MatrixStatus::NonFinite);
    Metric g;
    g[0, 0] = 1;
    InverseMetric h;
    h[0, 0] = 7;
    test::check(tryInverse(g, h) == MatrixStatus::Singular && h[0, 0] == 7,
        "singular metric preserves output");
    for (auto x : inverse(g)) {
        test::check(std::isnan(x), "failed compact inverse NaN");
    }
}

}    // namespace

int main() {
    try {
        testOrderedSlots();
        testComposition();
        testMatrixSizes();
        testCompactInverse();
        testFailure();
        std::cout << "tensor algebra tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
