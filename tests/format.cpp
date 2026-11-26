#include <array>
#include <cctype>
#include <complex>
#include <iomanip>
#include <iostream>
#include <locale>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <mathlib/matrix.hpp>
#include <mathlib/auto_expand.hpp>
#include <mathlib/mathlib.hpp>

#include "test_support.hpp"

namespace {

template <class T>
std::string render(T const& value) {
    std::ostringstream stream;
    stream << value;
    return stream.str();
}

std::string compact(std::string const& value) {
    std::string result;
    for (unsigned char character : value) {
        if (!std::isspace(character)) {
            result += char(character);
        }
    }
    return result;
}

void contains(std::string const& value, std::string const& expected, std::string const& message) {
    test::check(value.find(expected) != std::string::npos, message + ": missing " + expected + " in " + value);
}

struct SpecializedVector : mathlib::Vector<int, 3, SpecializedVector> {
    using Vector::Vector;
};

void sequenceAndMatrixTests() {
    test::check(render(mathlib::Vector<int, 3>{1, 2, 3}) == "[1, 2, 3]", "vector sequence format");
    test::check(render(SpecializedVector{-1, 20, 3}) == "[-1, 20, 3]", "CRTP vector insertion");
    std::array<std::array<int, 2>, 2> const nested{{{1, 2}, {3, 4}}};
    test::check(render(mathlib::pretty(nested)) == "[[1, 2], [3, 4]]", "nested standard range wrapper");
    std::vector<std::string> const words{"left", "right"};
    test::check(render(mathlib::pretty(words)) == "[left, right]", "strings remain values in nested ranges");
    int const raw[2][2]{{1, 2}, {3, 4}};
    test::check(render(mathlib::pretty(raw)) == "[[1, 2], [3, 4]]", "numeric C arrays print values instead of addresses");
    test::check(render(mathlib::pretty("text")) == "text", "C strings retain text formatting");
    test::check(render(mathlib::pretty(std::array<int, 0>{})) == "[]", "empty standard range");
    auto const owned = mathlib::pretty(std::vector<int>{4, 5});
    test::check(render(owned) == "[4, 5]", "saved pretty wrapper owns a temporary range");
    std::array<int, 2> live{6, 7};
    auto const referenced = mathlib::pretty(live);
    live[1] = 8;
    test::check(render(referenced) == "[6, 8]", "pretty wrapper observes lvalue updates");
    mathlib::Vector<std::array<int, 2>, 2> const vectorOfArrays{nested[0], nested[1]};
    test::check(render(vectorOfArrays) == "[[1, 2], [3, 4]]", "range values inside math vectors");
    mathlib::Matrix<int, 2> const matrix{{1, 20}, {300, 4}};
    test::check(render(matrix) == "[\n  [   1, 20 ],\n  [ 300,  4 ]\n]", "aligned logical matrix rows");
    mathlib::SymmetricMatrix<int, 2> symmetric;
    symmetric(0, 0) = 1;
    symmetric(1, 0) = 2;
    symmetric(1, 1) = 3;
    test::check(compact(render(symmetric)) == "[[1,2],[2,3]]", "symmetric matrix expands both triangles");
    mathlib::DiagonalMatrix<int, 2> diagonal;
    diagonal.diagonal(0) = 5;
    diagonal.diagonal(1) = 6;
    test::check(compact(render(diagonal)) == "[[5,0],[0,6]]", "diagonal matrix expands logical zeros");
    mathlib::Matrix<std::complex<double>, 1, 2> const complex{{{1, 2}, {3, -4}}};
    test::check(compact(render(complex)) == "[[(1,2),(3,-4)]]", "complex matrix scalar ADL");
}

void standardContainerTests() {
    // These aliases belong to std, so direct insertion needs ordinary lookup.
    using namespace mathlib;
    std::ostringstream stream;
    std::array<std::vector<int>, 2> const nested{{{1, 2}, {3, 4}}};
    std::array<int, 2> const data{5, 6};
    stream << nested << ' ' << std::span(data) << ' ' << std::span<int const>(data)
           << ' ' << MultiIndex<2>{2, 3} << ' ' << HermiteInterpolator<double, 2>::Point{1.5, 2.5}
           << ' ' << std::array<int, 0>{} << ' ' << std::vector<std::string>{"left", "right"}
           << ' ' << std::boolalpha << std::vector<bool>{true, false};
    test::check(stream.str() ==
        "[[1, 2], [3, 4]] [5, 6] [5, 6] [2, 3] [1.5, 2.5] [] [left, right] [true, false]",
        "direct nested standard containers, aliases, spans and proxy values");
}

template <mathlib::AutoExpandDegree degree, mathlib::AutoExpandStorage storage>
void dualTests() {
    using D = mathlib::AutoExpand<double, 2, 2, degree, storage>;
    D value(3.0);
    value.setDerivative(typename D::MultiIndex{2, 0}, 12.0);
    value.setDerivative(typename D::MultiIndex{1, 1}, 7.0);
    auto const text = compact(render(value));
    contains(text, "variables=2,order=2", "AutoExpand order metadata");
    contains(text, degree == mathlib::AutoExpandDegree::Total ? "degree=Total" : "degree=Tensor", "AutoExpand degree metadata");
    contains(text, storage == mathlib::AutoExpandStorage::Derivatives ? "storage=Derivatives" : "storage=Taylor",
        "AutoExpand storage metadata");
    contains(text, "value=3", "AutoExpand function value");
    std::string const prefix = storage == mathlib::AutoExpandStorage::Derivatives ? "d" : "c";
    for (int i = 1; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        auto const label = prefix + '[' + std::to_string(alpha[0]) + ',' + std::to_string(alpha[1]) + "]=";
        double const expected = alpha[0] == 2 && alpha[1] == 0 ?
            (storage == mathlib::AutoExpandStorage::Derivatives ? 12.0 : 6.0) :
            alpha[0] == 1 && alpha[1] == 1 ? 7.0 : 0.0;
        contains(text, label + render(expected), "AutoExpand prints every raw coefficient including zeros");
    }
    mathlib::Matrix<D, 2, 2> matrix;
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            for (int i = 0; i < D::size(); ++i) {
                matrix(row, column)[i] = double(1000 * (i + 1) + 100 * row + 10 * column + 7);
            }
        }
    }
    auto const matrixText = compact(render(matrix));
    contains(matrixText, "matrix2x2", "AutoExpand matrix shape");
    for (int i = 0; i < D::size(); ++i) {
        auto const alpha = D::multiIndex(i);
        auto const label = i == 0 ? std::string("value:") :
            prefix + '[' + std::to_string(alpha[0]) + ',' + std::to_string(alpha[1]) + "]:";
        int const base = 1000 * (i + 1) + 7;
        auto const block = "[[" + std::to_string(base) + ',' + std::to_string(base + 10) + "],[" +
            std::to_string(base + 100) + ',' + std::to_string(base + 110) + "]]";
        contains(matrixText, label + block, "AutoExpand matrix coefficient block orientation and values");
    }
    mathlib::Vector<D, 2> const vector{value, value};
    contains(render(vector), "value=3", "nested AutoExpand vector ADL");
    using Zero = mathlib::AutoExpand<double, 2, 0, degree, storage>;
    auto const zeroText = render(Zero(4.0));
    contains(zeroText, "value=4", "zero-order AutoExpand value");
    test::check(zeroText.find("d[") == std::string::npos && zeroText.find("c[") == std::string::npos,
        "zero-order AutoExpand has no fictitious derivatives");
}

struct DecimalComma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

void streamStateTests() {
    std::ostringstream stream;
    stream.imbue(std::locale(std::locale::classic(), new DecimalComma));
    stream << std::scientific << std::setprecision(3) << std::showpos << std::boolalpha;
    stream.fill('#');
    auto const flags = stream.flags();
    auto const precision = stream.precision();
    auto const locale = stream.getloc();
    auto const fill = stream.fill();
    mathlib::Matrix<double, 1, 2> const matrix{{1.25, -2.5}};
    stream << matrix;
    contains(stream.str(), "+1,250e+00", "matrix honors scientific precision and locale");
    contains(stream.str(), "-2,500e+00", "matrix honors sign and scalar formatting");
    using D = mathlib::AutoExpand<double, 1, 1>;
    mathlib::Matrix<D, 1> dualMatrix;
    dualMatrix(0, 0) = D::variable(1.25, 0);
    stream << dualMatrix;
    mathlib::ElectronPositronGas<double> gas;
    gas.μ = -2.5;
    gas.electrons.numberDensity = 1.25;
    stream << gas << mathlib::ElectronPositronOptions<double>{};
    contains(stream.str(), "μ=-2,500e+00 erg", "gas honors scientific precision and locale");
    contains(stream.str(), "numberDensity=+1,250e+00 cm^-3", "nested gas species honors caller formatting");
    test::check(stream.flags() == flags && stream.precision() == precision && stream.getloc() == locale &&
        stream.fill() == fill, "pretty printing preserves persistent stream state");
    stream << true << ' ' << 0.5;
    contains(stream.str(), "true +5,000e-01", "subsequent insertions retain caller formatting");
    std::ostringstream hexadecimal;
    hexadecimal << std::hex << mathlib::Vector<int, 2>{15, 255} << ' ' << 16;
    test::check(hexadecimal.str() == "[f, ff] 10", "integer base formatting preserved");
}

void numericTests() {
    mathlib::Polynomial<double, 4> const polynomial{1.0, -2.0, 3.0};
    test::check(render(polynomial) == "Polynomial{coefficients=[1, -2, 3]}", "polynomial ascending coefficients");
    contains(render(mathlib::Polynomial<double, 4>{}), "coefficients=[]", "empty polynomial formatting");
    mathlib::QuadratureRule<double, 2> const rule{{-1.0, 1.0}, {1.0, 1.0}};
    test::check(render(rule) == "QuadratureRule{points=[-1, 1], weights=[1, 1]}", "quadrature data formatting");
    contains(render(mathlib::QuadratureOptions<double>{}), "maxEvaluations=", "quadrature options formatting");
    auto const result = render(mathlib::QuadratureResult<double>{2.0, 0.125, 9});
    contains(result, "value=2", "quadrature result value");
    contains(result, "errorEstimate=0.125", "quadrature result uncertainty");
    contains(result, "evaluationCount=9", "quadrature result work count");
    mathlib::CubicTable<double> const cubic(std::vector<double>{1, 2, 3, 4}, 0.0, 3.0);
    contains(render(cubic), "samples=[1, 2, 3, 4]", "cubic table samples");
    mathlib::BicubicTable<double> const bicubic([](double x, double y) { return x + 10 * y; },
        0.0, 3.0, 0.0, 3.0, 4, 4);
    contains(compact(render(bicubic)), "[[0,1,2,3],[10,11,12,13],[20,21,22,23],[30,31,32,33]]",
        "table prints y rows and x columns");
    mathlib::BiquinticTable<double> const biquintic([](double x, double y) { return x - y; },
        0.0, 5.0, 0.0, 5.0, 6, 6);
    contains(render(biquintic), "degree=5", "biquintic alias formatting");
    auto bicubicSource = bicubic;
    auto const bicubicMoved = std::move(bicubicSource);
    test::check(render(bicubicMoved) == render(bicubic), "moved bicubic target retains its samples");
    contains(render(bicubicSource), "UniformPolynomialTable2D", "moved-from bicubic remains printable");
    auto biquinticSource = biquintic;
    auto const biquinticMoved = std::move(biquinticSource);
    test::check(render(biquinticMoved) == render(biquintic), "moved biquintic target retains its samples");
    contains(render(biquinticSource), "UniformPolynomialTable2D", "moved-from biquintic remains printable");
    mathlib::LogCubicTable<double> const logarithmic(std::vector<double>{1, 2, 3, 4}, 1.0, 8.0);
    contains(render(logarithmic), "coordinate=log(x)", "logarithmic coordinate metadata");
    contains(render(logarithmic), "domain=[1, 8]", "logarithmic physical domain");
}

void dgTests() {
    using Backend = mathlib::dg::simd::Loop<4>;
    using Simd = mathlib::dg::SimdVector<int, Backend>;
    Simd lanes;
    for (size_t i = 0; i < Simd::size; ++i) {
        lanes.set(i, int(i + 1));
    }
    test::check(render(lanes) == "SimdVector[1, 2, 3, 4]", "SIMD logical lane order");
    test::check(render(Backend{}) == "Loop{lanes=4}" && render(mathlib::dg::simd::Avx{}) == "Avx" &&
        render(mathlib::dg::simd::Avx2{}) == "Avx2", "SIMD backend tags use ADL");
    auto const shifted = lanes << 1U;
    test::check(shifted.toArray() == std::array<int, 4>{2, 4, 6, 8}, "SIMD shift overload unaffected");
    std::ostringstream mask;
    mask << std::boolalpha << (lanes < Simd(3));
    test::check(mask.str() == "SimdMask[true, true, false, false]", "SIMD mask respects boolalpha");
    mathlib::dg::CompensatedSum<double> sum;
    sum.add(1.0e16);
    sum.add(1.0);
    sum.add(-1.0e16);
    test::check(render(sum) == "CompensatedSum{main=0, correction=1, value=1}", "compensated sum exposes both parts");
    test::check(render(mathlib::dg::Quadrature<double, 1, 0>{}) ==
        "Quadrature{dimensions=0, nodesPerAxis=1, points=[[]], weights=[1]}", "zero-dimensional quadrature");
    contains(render(mathlib::dg::ModalBasis<double, 2, 2, mathlib::dg::BasisKind::totalDegree>{}),
        "indices=[[0, 0], [0, 1], [1, 0]]", "modal basis multi-index order");
    for (auto const layout : {mathlib::dg::BatchLayout::aos, mathlib::dg::BatchLayout::soa,
             mathlib::dg::BatchLayout::blockedSoa}) {
        std::array<double, 6> data{};
        mathlib::dg::BatchView<double> view(data, 3, 2, layout, 2);
        for (size_t row = 0; row < 3; ++row) {
            for (size_t column = 0; column < 2; ++column) {
                view(row, column) = double(10 * (row + 1) + column + 1);
            }
        }
        contains(compact(render(view)), "[[11,12],[21,22],[31,32]]", "batch view prints logical state rows");
    }
    std::array<double, 9> stridedData{};
    auto const strided = mathlib::dg::BatchView<double>::strided(stridedData, 2, 2, 5, 2);
    strided(0, 0) = 1;
    strided(0, 1) = 2;
    strided(1, 0) = 3;
    strided(1, 1) = 4;
    contains(compact(render(strided)), "[[1,2],[3,4]]", "strided view ignores backing-storage gaps");
    test::check(render(mathlib::dg::TimeExpression<double, 2>(2.5)) == "TimeExpression{constant=2.5}",
        "constant time expression is printable without a graph");
    std::ostringstream recorded;
    mathlib::dg::TimeDerivativeOperator<double, 2, 1> operation(
        [&recorded](auto const &state, auto) { recorded << state[0]; return state; });
    contains(recorded.str(), "TimeExpression{node=", "recorded expression reports its handle");
    contains(render(operation), "order=2, stateSize=1, batchSize=1", "time derivative operator metadata");
    test::check(operation({2.0}) == std::array<std::array<double, 1>, 3>{{{2}, {2}, {2}}},
        "printing recorded expressions and operators preserves evaluation");
    mathlib::dg::TransformWorkspace<double, 2, 3, 4, 2> workspace;
    contains(render(workspace), "kind=tensorProduct, dimensions=2, modes=3, nodes=4, lanes=2",
        "workspace prints metadata without reading uninitialized scratch values");
}

void gasTests() {
    mathlib::ElectronPositronGas<double> const gas{
        1.5, 0.25, 2.5, 3.5, {7.0, 8.0, 9.0}, {4.0, 5.0, 6.0}, 3.0, -0.125, 4};
    auto const text = render(gas); // ADL works without importing mathlib's operators.
    contains(text, "η=1.5, β=0.25", "gas dimensionless parameters");
    contains(text, "μ=2.5 erg (excluding rest energy)", "kinetic chemical potential convention");
    contains(text, "μTotal=3.5 erg (including rest energy)", "total chemical potential convention");
    contains(text, "electrons=" + render(gas.electrons), "electron fields are associated with electrons");
    contains(text, "positrons=" + render(gas.positrons), "positron fields are associated with positrons");
    contains(text, "numberDensity=7 cm^-3, energyDensity=8 erg/cm^3, pressure=9 dyn/cm^2", "species CGS units");
    contains(text, "positron kinetic + 2 m_e c^2 n_p", "gas energy reference is explicit");
    contains(text, "netNumberDensity=3 cm^-3", "gas net density");
    contains(text, "numberDensityResidual=-0.125 cm^-3", "gas solve residual");
    contains(text, "iterations=4", "gas solve iterations");
    test::check(text.back() == '}', "gas printer leaves trailing newline to caller");
    auto const options = render(mathlib::ElectronPositronOptions<long double>{});
    contains(options, "relativeTolerance=", "gas options tolerance");
    contains(options, "absoluteTolerance=0 cm^-3", "gas options absolute tolerance units");
    contains(options, "maxIterations=100", "gas options work budget");
    contains(options, "fermiDirac=FermiDiracOptions{", "nested Fermi-Dirac options");
}

void resultAndIndexTests() {
    test::check(render(mathlib::MatrixStatus::Singular) == "Singular", "matrix status name");
    test::check(render(mathlib::EigenStatus::Defective) == "Defective", "eigen status name");
    contains(render(mathlib::MatrixOptions<double>{}), "relativePivotTolerance=", "matrix options named fields");
    contains(render(mathlib::DefaultMatrixPolicy{}), "generalInverseThreshold=", "matrix policy is printable");
    contains(render(mathlib::EigenOptions<double>{}), "maxIterations=", "eigen options named fields");
    mathlib::EigenResult<double, 2> result;
    result.valuesReal = mathlib::Vector<double, 2>{1, 2};
    result.valuesImag = mathlib::Vector<double, 2>{3, -3};
    result.vectorValid[0] = true;
    result.eigenvalueCount = 2;
    result.eigenvectorCount = 1;
    result.iterations = 4;
    auto const text = render(result);
    contains(text, "[1, 2]", "eigenvalue real parts");
    contains(text, "[3, -3]", "eigenvalue imaginary parts");
    contains(text, "eigenvalueCount=2", "eigen result count");
    contains(text, "eigenvectorCount=1", "eigen result valid-vector count");
    contains(text, "iterations=4", "eigen result iterations");
    contains(text, "vectorValid=[1, 0]", "eigenvector validity flags print values instead of an address");
    using Set = mathlib::MultiIndexSet<2, 1>;
    contains(render(Set{}), "[[0, 0], [0, 1], [1, 0]]", "multi-index set enumeration");
    test::check(render(mathlib::pretty(mathlib::MultiIndex<2>{2, 3})) == "[2, 3]", "multi-index alias range wrapper");
}

} // namespace

int main() {
    try {
        sequenceAndMatrixTests();
        standardContainerTests();
        dualTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>();
        dualTests<mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Taylor>();
        dualTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Derivatives>();
        dualTests<mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>();
        streamStateTests();
        numericTests();
        dgTests();
        gasTests();
        resultAndIndexTests();
        std::cout << "pretty-printing checks passed\n";
        return 0;
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
