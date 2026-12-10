// Compile-only coverage for the host/device algebra and AD subset.
#include <mathlib/autodiff.hpp>
#include <mathlib/eigen.hpp>

struct Formula {
    template <class D>
    MATHLIB_HD auto operator()(mathlib::Vector<D, 2> const &x) const {
        return mathlib::Vector<D, 2>{mathlib::exp(x[0] + x[1]), mathlib::sin(x[0] * x[1])};
    }
};

__global__ void mathlibCompileProbe(double *output) {
    using D = mathlib::AutoExpand<double, 2, 4>;
    auto const result = mathlib::differentiate<4>(Formula{}, mathlib::Vector<double, 2>{0.2, 0.3});
    auto const jacobian = mathlib::jacobian(result);
    auto const dualInverse = mathlib::inverse(jacobian);
    mathlib::Vector<D, 2> dualSolution;
    auto const dualSolveStatus = mathlib::trySolveExplicit(jacobian, -result, dualSolution);
    auto const low = mathlib::AutoExpand<double, 2, 1>::variable(0.4, 0);
    auto mixed = (low + result[0]) * (result[1] - low);
    mixed += low;
    mixed -= low;
    mixed *= low;
    auto const shifted = mathlib::translate(mixed, mathlib::Vector<double, 2>{0.1, 0.1});
    auto const differentiated = mathlib::partial(shifted, D::MultiIndex{1, 1});
    auto const normalized = mathlib::autoExpandCast<mathlib::AutoExpand<float, 2, 4,
        mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>>(differentiated);
    constexpr mathlib::Matrix<double, 2> matrix{{2.0, 1.0}, {1.0, 2.0}};
    auto const inverse = mathlib::inverse(matrix);
    auto const kronecker = mathlib::kroneckerProduct(matrix, inverse, jacobian);
    mathlib::Vector<double, 2> solution{0.0};
    auto const solveStatus = mathlib::trySolve(matrix, mathlib::Vector<double, 2>{1.0, 2.0}, solution);
    constexpr mathlib::LUDecomposition lu(matrix);
    static_assert(lu.status() == mathlib::MatrixStatus::Success);
    auto luSolution = mathlib::Vector<double, 2>{1.0, 2.0};
    auto const luStatus = lu.trySolve(luSolution, luSolution);
    mathlib::EigenResult<double, 2> eigen;
    auto const eigenStatus = mathlib::tryEigen(matrix, eigen);
    output[0] = normalized.value + jacobian(0, 1).value + solution[0] + eigen.valuesReal[0]
        + inverse(0, 0) + dualInverse(0, 0).value + kronecker(0, 0).value
        + dualSolution[0].value + static_cast<int>(dualSolveStatus)
        + static_cast<int>(solveStatus) + static_cast<int>(eigenStatus)
        + luSolution[1] + static_cast<int>(luStatus);
}
