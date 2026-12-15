# Vectors, matrices and eigensystems

The fixed-size algebra headers are extracted from Euler's current mathematical
headers, which derive their vector/matrix implementations from CosmicTiger.
They use namespace `mathlib`, C++23 and optional `MATHLIB_HD` annotations, without
requiring CUDA headers, a CUDA runtime, Eigen, GSL or any other dependency.

```cpp
#include <mathlib/eigen.hpp>

mathlib::Matrix<double, 3> const a{{0, 2, 1}, {1, 1, 0}, {2, 0, 3}};
mathlib::Vector<double, 3> const b{1, 2, 3};
mathlib::Vector<double, 3> x{0};
auto const status = mathlib::trySolve(a, b, x);

mathlib::EigenResult<double, 3> eig;
auto const eigenStatus = mathlib::tryEigen(a, eig);
```

`Vector<T,N>` has compile-time positive dimension, contiguous storage, scalar
broadcast and component constructors, arithmetic, dot product, squared norm and
norm. Default initialization of arithmetic vector elements is intentionally
unspecified; use `Vector<T,N>{T(0)}` to initialize them. `Vector<T,N,Derived>`
retains the donor's optional CRTP result type. Scalar multiplication supports an
argument that aliases a component.

`Matrix<T,R,C>` is rectangular, dense and row-major. `SymmetricMatrix<T,N>`
stores one triangle; `DiagonalMatrix<T,N>` stores only its diagonal. All matrix
default constructors initialize to zero. Use `(row,column)` for mathematical
entry access, `[i]` or `.diagonal(i)` to mutate a diagonal matrix. Construction
from another compatible matrix representation is explicit. Arithmetic,
transpose, trace, matrix/vector and matrix/matrix products, outer products and
Frobenius norms use the logical matrix entries.

The C++23 host header `<mathlib/tensor.hpp>` adds explicit
[conversions between vectors, square matrices and tensors](tensor.md#conversions).
Its rank-two `inverse` and `tryInverse` overloads use the same policies and tolerances.

`kroneckerProduct(a, b, ...)` takes two or more fixed-size matrices in argument
order. The dense result has the product of the input row counts and the product
of the input column counts. It is filled directly without intermediate matrices.

`trySolve`, `tryInverse` and `tryDeterminant` return `MatrixStatus::{Success,
Singular,NonFinite}`. Solve supports a vector or multiple matrix right-hand
sides. Output is published only on success. Small matrices use configurable
explicit formulas with guards and pivoted LU fallback; `try*Pivoted` explicitly
selects partial-pivoted LU, while diagonal input uses scalar division. The
`MATHLIB_MATRIX_*_THRESHOLD` macros retain the imported dispatch tuning knobs.
`MatrixOptions` controls pivot and determinant tolerances; defaults scale with
matrix dimension and machine epsilon. These are finite-precision singularity
judgments, not exact symbolic rank tests. These routines require built-in
floating-point scalar types. Including `mathlib/autodiff.hpp` additionally
provides [AutoExpand-valued explicit solves](autodiff.md#linear-solves-with-dual-entries),
including matrices and right-hand sides of different polynomial orders.

Use `LUDecomposition` to inspect the factors of a square floating-point matrix
or reuse them for several solves. Construction, factor access, and solves are
`constexpr`. On `Success`, `lower()` and `upper()` give the factors of
`P * A = L * U`, `permutation()[i]` gives the original row represented by row
`i` of `L * U`, and `parity()` gives the sign of `P`. `packed()` gives read-only
access to the shared storage, with the unit diagonal of `L` implicit. The
decomposition's `trySolve` accepts a vector or a matrix of right-hand sides and
writes the solution only on success.

```cpp
constexpr mathlib::Matrix<double, 2> coefficients{{0, 2}, {1, 1}};
constexpr mathlib::LUDecomposition lu(coefficients);
static_assert(lu.status() == mathlib::MatrixStatus::Success);
mathlib::Vector<double, 2> solution;
auto const luStatus = lu.trySolve(mathlib::Vector<double, 2>{4, 3}, solution);
```

`inverse(a,options={})` returns a dense `Matrix` directly, including for symmetric
or diagonal input. It uses the same automatic explicit/LU dispatch and tolerance
rules as `tryInverse`. If the matrix is judged singular, input/options are
nonfinite, or the inverse cannot be represented finitely, **every entry is a
quiet NaN**, including off-diagonal entries. The input is unchanged. Use
`tryInverse` when the failure reason is needed.

```cpp
auto const aInverse = mathlib::inverse(a);
auto const x = aInverse * b;
```

Including `mathlib/autodiff.hpp` also enables `inverse` for the AutoExpand matrix
types supported by its explicit solver. It retains the entry order and degree/
storage policies, solves against the identity, and sets every stored coefficient
of every output entry to NaN on failure.

`tryEigen` currently accepts real `float`/`double` matrices of dimensions 1–10.
Symmetric matrices use Jacobi rotations and return orthonormal real eigenvectors.
General matrices use the fixed-size complex QR implementation and return right
eigenvectors in separate real/imaginary matrices. `EigenResult` stores eigenvalue
real/imaginary vectors, column eigenvectors, per-column validity flags, counts
and iteration count. Eigenvalues are not guaranteed sorted.

`EigenStatus::Success` reports a complete numerical eigenvector basis.
`Defective` publishes the eigenvalues and available independent eigenvectors;
this is a tolerance-dependent numerical classification. `NoConvergence`,
`NonFinite` and `InvalidOptions` preserve the destination. `EigenOptions`
controls iteration count, convergence tolerance, eigenvalue grouping and
nullspace/rank tolerance. This first extraction does not provide general large
matrix, sparse, arbitrary-precision or complex-input eigensystems.

`tests/algebra.cpp` includes vector aliasing, rectangular products, explicit/LU
solve and inverse residuals, multiple RHS, packed symmetric and diagonal paths,
singular/nonfinite outputs, and the donor's independent host eigen regression.
The latter checks float/double sizes through 10, complex spectra, repeated
symmetric/general spectra, orthogonality, independent eigenvector rank,
Jordan defect, scale variation, iteration errors and a dense spectrum oracle.
Host tests do not establish CUDA runtime support.
