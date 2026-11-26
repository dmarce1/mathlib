#include <array>
#include <iostream>
#include <type_traits>

#include <mathlib/mathlib.hpp>

int main() {
    auto const outputs = mathlib::differentiate<4>([](auto const &x) {
        using Jet = std::remove_cvref_t<decltype(x[0])>;
        return mathlib::Vector<Jet, 2>{x[0] * x[1], mathlib::exp(x[0] + x[1])};
    }, mathlib::Vector<double, 2>{0.2, 0.3});
    std::cout << "d_x d_y (x*y) = " << outputs[0].derivative({1, 1}) << '\n';
    std::cout << "d_x^2 d_y^2 exp(x+y) = " << outputs[1].derivative({2, 2}) << '\n';

    mathlib::Polynomial<double, 8> const polynomial{1.0, -2.0, 3.0};
    auto const &rule = mathlib::gaussLegendre<double, 4>();
    std::cout << "integral of 1-2x+3x^2 on [-1,1] = "
              << mathlib::applyQuadrature(rule, polynomial) << '\n';

    std::array<double, 3> const coefficients{1.0, 2.0, 0.5};
    auto const nodes = mathlib::dg::modalSynthesis<double, 1, 3>(coefficients);
    auto const recovered = mathlib::dg::modalAnalysis<double, 1, 3>(nodes);
    std::cout << "recovered Legendre P2 coefficient = " << recovered[2] << '\n';
}
