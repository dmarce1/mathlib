#include <exception>
#include <iostream>

#include <mathlib/tensor.hpp>
#include "../test_support.hpp"

namespace {

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr int dimension = 4;

template <int rank>
using TestTensor = Tensor<double, dimension, rank>;

void fillRank1(TestTensor<1> &tensor, double offset = 0.0) {
    for (int a = 0; a < dimension; ++a) {
        tensor[a] = offset + double(a + 1);
    }
}

void fillRank2(TestTensor<2> &tensor, double offset = 0.0) {
    for (int a = 0; a < dimension; ++a) {
        for (int b = 0; b < dimension; ++b) {
            tensor[a, b] = offset + 10.0 * double(a) + double(b) + 1.0;
        }
    }
}

void fillRank3(TestTensor<3> &tensor, double offset = 0.0) {
    for (int a = 0; a < dimension; ++a) {
        for (int b = 0; b < dimension; ++b) {
            for (int c = 0; c < dimension; ++c) {
                tensor[a, b, c] = offset + 100.0 * double(a) + 10.0 * double(b) + double(c) + 1.0;
            }
        }
    }
}

void testRowMajorOrder() {
    TestTensor<2> tensor;

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            tensor[row, col] = double(dimension * row + col);
        }
    }

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            int const offset = dimension * row + col;
            test::check(tensor[row, col] == offset, "row-major element access");
            test::check(tensor.begin()[offset] == offset, "row-major storage");
        }
    }
}

void testConstAccess() {
    TestTensor<2> tensor;
    fillRank2(tensor);

    TestTensor<2> const &constTensor = tensor;

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(constTensor[row, col] == tensor[row, col], "const element access");
        }
    }
}

void testTranspose() {
    TestTensor<2> source;
    TestTensor<2> result;
    fillRank2(source);

    result(i, j) = source(j, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(result[row, col] == source[col, row], "transposed labels");
        }
    }
}

void testConstTranspose() {
    TestTensor<2> source;
    TestTensor<2> result;
    fillRank2(source);

    TestTensor<2> const &constSource = source;
    result(i, j) = constSource(j, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(result[row, col] == source[col, row], "transposed const source");
        }
    }
}

void testSelfTranspose() {
    TestTensor<2> tensor;
    TestTensor<2> original;
    fillRank2(tensor);
    fillRank2(original);

    tensor(i, j) = tensor(j, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(tensor[row, col] == original[col, row], "aliased transpose");
        }
    }
}

void testAddition() {
    TestTensor<2> a;
    TestTensor<2> b;
    TestTensor<2> result;
    fillRank2(a, 100.0);
    fillRank2(b, 200.0);

    result(i, j) = a(i, j) + b(j, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(result[row, col] == a[row, col] + b[col, row], "permuted addition");
        }
    }
}

void testSubtraction() {
    TestTensor<2> a;
    TestTensor<2> b;
    TestTensor<2> result;
    fillRank2(a, 100.0);
    fillRank2(b, 200.0);

    result(i, j) = a(i, j) - b(j, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(result[row, col] == a[row, col] - b[col, row], "permuted subtraction");
        }
    }
}

void testOuterProduct() {
    TestTensor<1> a;
    TestTensor<1> b;
    TestTensor<2> result;
    fillRank1(a, 10.0);
    fillRank1(b, 20.0);

    result(i, j) = a(i) * b(j);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            test::check(result[row, col] == a[row] * b[col], "outer product");
        }
    }
}

void testMatrixProduct() {
    TestTensor<2> b;
    TestTensor<2> c;
    TestTensor<2> result;
    fillRank2(b, 100.0);
    fillRank2(c, 200.0);

    result(k, j) = b(j, i) * c(k, i);

    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            double expected = 0.0;
            for (int contracted = 0; contracted < dimension; ++contracted) {
                expected += b[col, contracted] * c[row, contracted];
            }
            test::check(result[row, col] == expected, "matrix product with permuted free indices");
        }
    }
}

void testTrace() {
    TestTensor<2> source;
    TestTensor<0> result;
    fillRank2(source);

    result() = source(i, i);

    double expected = 0.0;
    for (int a = 0; a < dimension; ++a) {
        expected += source[a, a];
    }

    test::check(result.operator[]() == expected, "trace");
}

void testDoubleContraction() {
    TestTensor<2> a;
    TestTensor<2> b;
    TestTensor<0> result;
    fillRank2(a, 100.0);
    fillRank2(b, 200.0);

    result() = a(i, j) * b(i, j);

    double expected = 0.0;
    for (int row = 0; row < dimension; ++row) {
        for (int col = 0; col < dimension; ++col) {
            expected += a[row, col] * b[row, col];
        }
    }

    test::check(result.operator[]() == expected, "double contraction");
}

void testNonAdjacentSlots() {
    TestTensor<3> source;
    TestTensor<1> result;
    fillRank3(source);

    result(j) = source(i, j, i);

    for (int free = 0; free < dimension; ++free) {
        double expected = 0.0;
        for (int contracted = 0; contracted < dimension; ++contracted) {
            expected += source[contracted, free, contracted];
        }
        test::check(result[free] == expected, "nonadjacent contraction");
    }
}

} // namespace

int main() {
    try {
        testRowMajorOrder();
        testConstAccess();
        testTranspose();
        testConstTranspose();
        testSelfTranspose();
        testAddition();
        testSubtraction();
        testOuterProduct();
        testMatrixProduct();
        testTrace();
        testDoubleContraction();
        testNonAdjacentSlots();
        std::cout << "tensor expressions tests passed\n";
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
