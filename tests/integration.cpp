#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>

#include <mathlib/mathlib.hpp>

#include "test_support.hpp"

using std::size_t;

int main() {
    try {
        using D = mathlib::AutoExpand<double, 2, 3>;
        auto const x = D::variable(3.0, 0);
        auto const y = D::variable(4.0, 1);
        auto const magnitude = mathlib::Vector<D, 2>{x, y}.norm();
        test::near(magnitude.value, 5.0, 1e-13, "AD norm value");
        test::near(magnitude.derivative({1, 0}), 0.6, 1e-13, "AD norm x derivative");
        test::near(magnitude.derivative({0, 1}), 0.8, 1e-13, "AD norm y derivative");
        test::near(magnitude.derivative({2, 0}), 16.0 / 125.0, 1e-13, "AD norm xx derivative");
        test::near(magnitude.derivative({1, 1}), -12.0 / 125.0, 1e-13, "AD norm xy derivative");

        constexpr auto basis = mathlib::dg::BasisKind::totalDegree;
        constexpr auto indices = mathlib::dg::modalIndices<3, 2, basis>();
        using Indices = mathlib::MultiIndexSet<2, 2>;
        static_assert(indices.size() == Indices::size);
        std::array<D, indices.size()> coefficients;
        auto const amplitude = x * y;
        for (size_t i = 0; i < indices.size(); ++i) {
            auto const alpha = Indices::unrank(i);
            test::check(alpha[0] == static_cast<size_t>(indices[i][0])
                    && alpha[1] == static_cast<size_t>(indices[i][1]), "shared DG index order");
            coefficients[i] = double(i + 1) * amplitude;
        }
        auto const nodes = mathlib::dg::modalSynthesis<double, 2, 3, 4, basis>(coefficients);
        auto const recovered = mathlib::dg::modalAnalysis<double, 2, 3, 4, basis>(nodes);
        auto const &rule = mathlib::gaussLegendre<double, 4>();
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                double const px[] = {1, rule.points[i], (3 * rule.points[i] * rule.points[i] - 1) / 2};
                double const py[] = {1, rule.points[j], (3 * rule.points[j] * rule.points[j] - 1) / 2};
                double expected = 0;
                for (size_t k = 0; k < indices.size(); ++k) {
                    expected += double(k + 1) * px[indices[k][0]] * py[indices[k][1]];
                }
                test::near(nodes[4 * i + j].value, 12 * expected, 2e-13, "AutoExpand DG synthesis value");
                test::near(nodes[4 * i + j].derivative({1, 1}), expected, 2e-13,
                    "AutoExpand DG synthesis mixed derivative");
            }
        }
        for (size_t i = 0; i < indices.size(); ++i) {
            for (int derivative = 0; derivative < D::size(); ++derivative) {
                test::near(recovered[i][derivative], coefficients[i][derivative], 3e-13,
                    "AutoExpand DG analysis preserves derivatives");
            }
        }

        mathlib::Polynomial<double, 8> const polynomial{1.0, -2.0, 3.0, 0.0, 4.0};
        auto const jet = polynomial(D::variable(0.3, 0));
        test::near(jet.derivative({2, 0}), 6.0 + 48.0 * 0.3 * 0.3, 1e-13,
            "polynomial evaluation on AD scalar");
        auto const integral = mathlib::applyQuadrature(rule, polynomial);
        test::near(integral, 5.6, 1e-13, "polynomial and Gauss quadrature");
        std::cout << "cross-module integration tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
