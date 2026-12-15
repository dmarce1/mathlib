// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#include <cmath>
#include <concepts>
#include <exception>
#include <iostream>
#include <utility>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr TensorPrototype A{};
using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
using Jet = AutoExpand<double, 2, 2>;
using Lower = Tensor<Jet, 2, Variances{Covariant}>;
using Upper = Tensor<Jet, 2, Variances{Contravariant}>;
using Metric = Tensor<Jet, 2, Variances{Covariant, Covariant}, Symmetric>;

template <class T, auto Label, auto Axis>
concept HasPartial = requires(T const &t) { partial(t(Label), Axis); };
template <class T>
concept HasJacobian = requires(T const &t) { jacobian(t); };

static_assert(HasPartial<Lower, i, j> && HasPartial<Upper, I, i>);
static_assert(!HasPartial<Lower, i, i> && !HasPartial<Lower, i, J>);
static_assert(!HasPartial<Tensor<AutoExpand<double, 3>, 2, 1>, I, J>);
static_assert(!HasPartial<Tensor<AutoExpand<double, 2, 0>, 2, 1>, I, J>);
static_assert(!HasJacobian<Tensor<double, 2, 1>>);
static_assert(!HasJacobian<Tensor<AutoExpand<double, 3>, 2, 2>>);
static_assert(!HasJacobian<Tensor<AutoExpand<double, 2, 0>, 2, 2>>);

constexpr bool indexedProduct() {
    Upper x;
    x[0] = Jet::variable(2, 0);
    x[1] = Jet::variable(3, 1);
    Tensor const dt = partial(x(I) * x(J), k);
    static_assert(std::same_as<decltype(dt), Tensor<AutoExpand<double, 2>, 2,
        Variances{Contravariant, Contravariant, Covariant}> const>);
    Tensor const div = partial(x(I) * x(J), i);
    auto const trace = partial(x(I), i)();
    Tensor const dd = scalarValue(partial(partial(x(I) * x(J), k), l));
    Tensor<double, 2, Variances{Covariant, Contravariant, Contravariant}> permuted;
    permuted(k, J, I) = scalarValue(partial(x(I) * x(J), k));
    for (int a = 0; a < 2; ++a) {
        if (div[a].value != 3 * x[a].value || div[a].gradient[a] != 3) {
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 2; ++c) {
                double const expected = (a == c) * x[b].value + (b == c) * x[a].value;
                if (dt[a, b, c].value != expected || permuted[c, b, a] != expected) {
                    return false;
                }
                for (int d = 0; d < 2; ++d) {
                    if (dd[a, b, c, d] != (a == c) * (b == d) + (a == d) * (b == c)) {
                        return false;
                    }
                }
            }
        }
    }
    return trace.value == 2 && trace.gradient[1] == 0;
}
static_assert(indexedProduct());

void testSpacetime() {
    using S = AutoExpand<double, 4>;
    using Derivative = Tensor<double, 4, Variances{Covariant, Covariant, Covariant},
        TensorSymmetry<A(I, J, K) + A(J, I, K)>>;
    auto const g = differentiate([](auto const &coords) {
        Tensor<S, 4, Variances{Covariant}> const x(coords);
        return Tensor<S, 4, Variances{Covariant, Covariant}, Symmetric>(x(i) * x(j));
    }, Vector<double, 4>{1, 2, 3, 4});
    auto const dg = scalarValue(jacobian(g));
    Derivative direct;
    direct(i, j, k) = scalarValue(partial(g(i, j), k));
    static_assert(std::same_as<decltype(dg), Derivative const>);
    static_assert(sizeof(direct) == 40 * sizeof(double));
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            for (int c = 0; c < 4; ++c) {
                int const expected = (a == c) * (b + 1) + (b == c) * (a + 1);
                test::check(dg[a, b, c] == expected && direct[a, b, c] == expected,
                    "four-dimensional packed derivative");
            }
        }
    }
}

template <AutoExpandDegree Degree, AutoExpandStorage Storage>
void testPolicies() {
    using S = AutoExpand<double, 2, 3, Degree, Storage>;
    auto const x = S::variable(2, 0);
    auto const y = S::variable(3, 1);
    Tensor<S, 2, 2, Symmetric> t;
    t[0, 0] = x * x * y;
    t[0, 1] = y * y * y;
    t[1, 1] = x * x * x;
    auto const dt = jacobian(t);
    auto const ddt = jacobian(dt);
    auto const dddt = jacobian(ddt);
    static_assert(dt.rank == 3 && dt.size == 6 && ddt.rank == 4);
    static_assert(std::same_as<typename decltype(dt)::value_type,
        AutoExpand<double, 2, 2, Degree, Storage>>);
    static_assert(!HasJacobian<decltype(dddt)>);
    Tensor const lazy = partial(t(I, J), K);
    Tensor const divergence = partial(t(I, J), J);
    test::check(divergence[0].value == 39 && divergence[1].value == 0, "Cartesian divergence");
    test::check(dt[0, 0, 0].value == 12 && dt[0, 0, 1].value == 4 &&
        dt[1, 0, 1].value == 27 && dt[1, 1, 0].value == 12, "packed derivatives");
    test::check(ddt[1, 0, 1, 1].value == 18 && dddt[0, 0, 1, 0, 0].value == 2 &&
        dddt[1, 1, 0, 0, 0].value == 6, "repeated coordinate derivatives");
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            for (int c = 0; c < 2; ++c) {
                auto const entry = dt[a, b, c];
                for (int p = 0; p < entry.size(); ++p) {
                    test::check(lazy[a, b, c][p] == entry[p], "lazy and packed coefficients");
                }
            }
        }
    }
}

void testScalars() {
    auto const x = Jet::variable(2, 0);
    auto const y = Jet::variable(3, 1);
    Tensor<double, 2, Variances{Contravariant}> v;
    v[0] = 5;
    v[1] = 7;
    Tensor const product = partial((x * v(I) + v(I) * x) / y, j);
    test::near(product[0, 0].value, 10. / 3, 1e-14, "jet scaling");
    test::near(product[1, 1].value, -28. / 9, 1e-14, "jet division");
    auto const gradient = partial(sin(x * y), i);
    auto const directional = (gradient * v(I))();
    test::near(directional.value, 29 * std::cos(6.), 1e-14, "scalar differential");
    Lower w;
    w[0] = x * y;
    w[1] = x * x;
    Tensor const contracted = partial(w(i) * v(I), i);
    test::check(contracted[0].value == 43 && contracted[1].value == 10,
        "contract then differentiate");
    Tensor<Jet, 2, Variances{}> scalar = x * y;
    auto const df = jacobian(scalar);
    static_assert(df.valence.covariance == 1);
    test::check(df[0].value == 3 && df[1].value == 2, "rank-zero Jacobian");
    Tensor const weighted = scalar * v(I);
    Tensor const normalized = weighted(I) / scalar;
    test::check(weighted[0].gradient[0] == 15 && normalized[0].value == 5 &&
        normalized[0].gradient[1] == 0 && scalar().value == 6, "rank-zero jet scaling");
    auto const polynomial = partial(x * y, {1, 0});
    test::check(polynomial.gradient[1] == 1, "scalar multi-index overload");
    constexpr KroneckerDelta delta{};
    Upper scaled;
    scaled(I) += x * delta(I, j) * v(J);
    scaled *= y;
    scaled /= 2.;
    test::check(scaled[0].value == 15 && scaled[0].derivative({1, 1}) == 2.5,
        "compound assignment with jet-scaled delta");
    Metric metric;
    metric(i, j) += w(i) * w(j);
    metric(i, j) -= assumeSymmetry(w(i) * w(j) / 2.);
    test::check(std::as_const(metric)[1, 0].gradient[0] == 18, "compact jet increments");
    metric(1, i) = w(i);
    Tensor const rowDerivative = scalarValue(partial(std::as_const(metric)(1, i), j));
    test::check(rowDerivative[0, 0] == 3 && rowDerivative[0, 1] == 2 &&
        rowDerivative[1, 0] == 4, "differentiate a mixed-index slice");
}

void testMetric() {
    auto const r = Jet::variable(2, 0);
    Metric g;
    g[0, 0] = Jet(1);
    g[1, 1] = r * r;
    auto const h = inverse(g);
    auto const low = truncate<1>(h);
    static_assert(low.size == 3 && decltype(low)::value_type::kOrder == 1);
    test::check(low[1, 1].gradient[0] == -0.25, "truncate packed tensor");
    auto const dg = jacobian(g);
    static_assert(h.size == 3 && h.valence.contravariance == 2);
    static_assert(dg.size == 6 && dg.valence.covariance == 3);
    test::check(h[1, 1].value == 0.25 && h[1, 1].gradient[0] == -0.25 &&
        h[1, 1].derivative({2, 0}) == 0.375, "inverse derivatives");
    Tensor const gamma = truncate<1>(h(I, L)) *
        (partial(g(l, j), k) + partial(g(l, k), j) - partial(g(j, k), l)) / 2.;
    static_assert(decltype(gamma)::value_type::kOrder == 1);
    test::check(gamma[0, 1, 1].value == -2 && gamma[1, 0, 1].value == 0.5 &&
        gamma[1, 1, 0].value == 0.5, "polar connection");
    Tensor const dGamma = scalarValue(partial(gamma(I, j, k), l));
    test::check(dGamma[0, 1, 1, 0] == -1 && dGamma[1, 0, 1, 0] == -0.25,
        "polar connection derivatives");
    Tensor const identity = partial(g(i, j) * h(J, K), l);
    for (auto const &entry : identity) {
        test::check(entry.value == 0 && entry.gradient[0] == 0 && entry.gradient[1] == 0,
            "derivatives of the identity");
    }
    Tensor<Jet, 2, 2> dense;
    dense[0, 0] = dense[1, 1] = Jet(1);
    dense[1, 0] = r;
    auto const inv = inverse(dense);
    test::check(inv[1, 0].gradient[0] == -1 && inv[0, 1].value == 0, "dense inverse");
    auto const singular = inverse(Metric{});
    for (auto const &entry : singular) {
        for (int p = 0; p < entry.size(); ++p) {
            test::check(std::isnan(entry[p]), "singular inverse coefficient");
        }
    }
}

}    // namespace

int main() {
    try {
        testPolicies<AutoExpandDegree::Total, AutoExpandStorage::Derivatives>();
        testPolicies<AutoExpandDegree::Total, AutoExpandStorage::Taylor>();
        testPolicies<AutoExpandDegree::Tensor, AutoExpandStorage::Derivatives>();
        testPolicies<AutoExpandDegree::Tensor, AutoExpandStorage::Taylor>();
        testScalars();
        testSpacetime();
        testMetric();
        std::cout << "tensor autodiff tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
