# Tensors

Include `<mathlib/tensor.hpp>` for the C++23 host API. Link `mathlib::mathlib`
when using CMake. The umbrella header `<mathlib/mathlib.hpp>` also includes
tensors when the compiler supports multidimensional subscripts. For Einstein
expressions and symmetry projections alone, `<mathlib/tensor/core.hpp>`
avoids loading the matrix algorithms.

The examples below share the following declarations.

```cpp
#include <mathlib/tensor.hpp>

using namespace mathlib;
using namespace mathlib::TensorIndices;

constexpr TensorPrototype A{};
constexpr KroneckerDelta delta{};
using Symmetric = TensorSymmetry<A(I, J) + A(J, I)>;
using Antisymmetric = TensorSymmetry<A(I, J) - A(J, I)>;
using TraceFree = TensorSymmetry<A(I, J) - delta(I, J) * A(K, K) / 3>;
using STF = TensorSymmetry<(A(I, J) + A(J, I)) / 2 - delta(I, J) * A(K, K) / 3>;

using Dense = Tensor<double, 3, 2>;
using Quadrupole = Tensor<double, 3, 2, STF>;
static_assert(sizeof(Quadrupole) == 5 * sizeof(double));

constexpr bool example() {
    Dense x;
    x[0, 1] = 4;
    x[2, 2] = 3;
    Quadrupole const q = enforceSymmetry(x(I, J));
    Dense y;
    y(I, J) = q(I, K) * x(K, J);
    return q[1, 0] == 2 && q[2, 2] == 2 && q(K, K) == 0 && y[2, 2] == 6;
}
static_assert(example());
```

## Index conventions

Choose one index convention for each expression. Both use zero-based numeric coordinates and allow a fourth argument for symmetry.

| Declaration | Interpretation | Contraction |
|---|---|---|
| `Tensor<double, 3, 2>` | Cartesian rank two | `x(i,i)` sums the diagonal. The labels `i` and `I` are distinct. |
| `Tensor<double, 3, Variances{Covariant, Contravariant}>` | One lower slot followed by one upper slot | `x(i,I)` sums the diagonal. The labels `i` and `I` refer to the same coordinate. |

The compiler checks each slot. For typed tensors lowercase means covariant and uppercase means contravariant, as in [SpECTRE's tensor index conventions](https://spectre-code.org/writing_tensorexpressions.html). Each letter may appear at most once in each case within a contraction. The compiler rejects same-variance contractions, sums with different free labels or variances, and products mixing Cartesian and typed free slots. Materializing with `Tensor result = ...` preserves the ordered variances of the free labels. Scalars have no slots.

```cpp
using UpperVector = Tensor<double, 3, Variances{Contravariant}>;
using Covector = Tensor<double, 3, Variances{Covariant}>;
using Mixed = Tensor<double, 3, Variances{Covariant, Contravariant}>;

constexpr bool varianceExample() {
    UpperVector v;
    Covector a;
    v[0] = 2;
    a[0] = 3;
    double const dot = a(i) * v(I);
    Mixed t = a(i) * v(J);
    t(i, J) = t(i, K) * t(k, J);
    return dot == 6 && t(i, I) == 36;
}
static_assert(varianceExample());
```

Free labels retain their variance under permutation. For example, `transpose(J,i) = t(i,J)` requires an upper slot followed by a lower slot. The static member `shape.slots` gives the ordered variances of a typed tensor, while `valence.covariance` and `valence.contravariance` give their counts.

## Rank-zero tensors

`Tensor<double, 3, Variances{}>` and `Tensor<double, 3, 0>` each store one
`double`. Use the tensor directly in arithmetic, as a scale factor, or as
the destination of a complete contraction. Both `a()` and `a[]` also give
access to the stored scalar. Use either spelling when a function template
needs to deduce the scalar type.

```cpp
constexpr bool scalarExample() {
    Tensor<double, 3, Variances{}> a = 2.;
    Covector x, y;
    UpperVector v;
    x[1] = 3.;
    v[1] = 4.;
    y(i) = a * x(i);
    a = y(i) * v(I);
    a /= 2.;
    a() += 1.;
    return a == 13.;
}
static_assert(scalarExample());
```

## Kronecker delta and Levi-Civita symbol

Declare your own names for the two stateless types. To migrate a symmetry
rule that previously used `TensorIndices::delta`, declare
`constexpr KroneckerDelta delta{};` as above.

```cpp
constexpr KroneckerDelta δ;
constexpr LevitaCita ε;

constexpr bool symbols() {
    UpperVector a, b;
    a[0] = 1;
    b[1] = 1;
    Mixed const identity = δ(i, J);
    Tensor const copy = δ(I, j) * a(J);
    Tensor const cross = ε(i, j, k) * a(J) * b(K);
    Tensor const wedge = δ(I, J, k, l) * a(K) * b(L);
    return identity[0, 0] == 1 && copy[0] == 1 && cross[2] == 1 &&
        wedge[0, 1] == 1 && wedge[1, 0] == -1;
}
static_assert(symbols());
```

For Einstein expressions, give `δ` equally many upper and lower labels.
The generalized delta is the determinant of the matrix of pairwise ordinary
deltas, without a factorial divisor. Upper and lower labels each keep their
order of appearance. Thus `δ(I, J, k, l)` is +1 on matching ordered pairs of
distinct coordinates, −1 on reversed pairs and 0 otherwise. A single
contraction with the ordinary delta substitutes the index directly.

A delta takes its dimension from a tensor expression or the destination.
For a standalone identity use a declared tensor type as above. For a trace
use e.g. `Tensor<int, 4, 0> const trace = δ(I, i);`. Inside a symmetry rule
the two arguments of `delta(I, J)` still name positions.

`ε` takes its dimension from its argument count. Use all lower or all upper
labels. Both give +1 on the ordered coordinates 0 through D−1, change sign
on odd permutations and vanish at repeated coordinates. This is the
alternating symbol. A metric volume tensor also needs determinant and
signature factors.

Integer arguments return individual components at compile time or runtime.
For the generalized delta, the first half and second half give the two lists
of coordinates. For example, `δ(0, 2, 2, 0)` and `ε(1, 0, 2)` both return −1.

## Conversions

Direct construction copies components at the same coordinates. The element
type and dimension must match. A vector becomes a rank-one tensor, a square
matrix becomes rank two, and a `SymmetricMatrix` deduces a compact symmetric
tensor. Type deduction chooses Cartesian slots. To give the slots variance,
name the destination type. Exporting to a vector or matrix drops the variance.

```cpp
constexpr bool conversions() {
    Vector<double, 3> const v{1, 3, 2};
    Tensor cartesian(v);
    UpperVector const u(v);
    Vector<double, 3> const back(u);

    Matrix<double, 3> const m{{2, 1, 0}, {1, 1, 0}, {0, 0, -4}};
    Mixed const t(m);
    Matrix<double, 3> const dense(t);
    SymmetricMatrix<double, 3> const packed(m);
    Tensor symmetric(packed);
    SymmetricMatrix<double, 3> const copy(symmetric);
    static_assert(decltype(symmetric)::size == 6);
    return back[1] == cartesian[1] && dense(2, 2) == -4 && copy(0, 1) == 1;
}
static_assert(conversions());
```

Any rank-two tensor can expand to a dense `Matrix`. A full symmetric tensor
can also convert directly to and from `SymmetricMatrix`. The two formats
pack different triangles. If your input is a dense matrix, constructing
`SymmetricMatrix` explicitly takes the lower triangle. To average both
triangles instead, construct a dense tensor and apply `enforceSymmetry`.

## Composing tensors in one more dimension

`composeTensor(s, v, B)` adds coordinate zero to a rank-two tensor of dimension
`D`. It puts the scalar `s` at `[0, 0]`, the vector `v` along both borders, and
the unchanged block `B` at `[1..D, 1..D]`. For example, build a spacetime
metric from its **components** `g00`, `g0i` and `gij`. If you have a lapse and
shift, first compute these components in your chosen convention.

```cpp
using SpatialMetric = Tensor<double, 3, Variances{Covariant, Covariant}, Symmetric>;

constexpr bool compositionExample() {
    Tensor<double, 3, 0> g00;
    g00[] = -1;
    Covector g0i;
    g0i[2] = 0.5;
    SpatialMetric gij;
    gij[0, 0] = 1;
    gij[1, 1] = 1;
    gij[2, 2] = 1;

    auto const g = composeTensor(g00, g0i, gij);
    static_assert(g.dimension == 4 && g.rank == 2 && g.size == 10);
    return g[0, 0] == -1 && g[0, 3] == 0.5 && g[3, 0] == 0.5 && g[3, 3] == 1;
}
static_assert(compositionExample());
```

The corner can also be a plain scalar. A fully symmetric compact block with
one shared border gives a compact symmetric result. Other blocks give dense
results, including when a spatial trace constraint only holds in `D` dimensions.

Use `composeTensor(s, row, column, B)` for independent borders. This always
returns a dense tensor, with `row[p]` at `[0, p+1]` and `column[p]` at
`[p+1, 0]`. For typed tensors the row matches the second slot of `B` and the
column matches its first. A mixed tensor therefore requires two vectors.
The vectors and block must agree in dimension, element type and index convention.
Use `composeTensor(s, v)` to prepend a single component to a vector.

## Decomposing a tensor

`decomposeTensor` splits off coordinate zero and returns a tuple of values
in the argument order of `composeTensor`. For a symmetric spacetime metric
the result is a scalar, a spatial covector and a compact spatial metric.

```cpp
using SpacetimeMetric = Tensor<double, 4, Variances{Covariant, Covariant}, Symmetric>;

constexpr SpacetimeMetric reassemble(SpacetimeMetric const &g) {
    auto const [g00, g0i, gij] = decomposeTensor(g);
    return composeTensor(g00, g0i, gij);
}
```

Here `g00` is a `double`, `g0i[p]` is `g[0, p+1]`, and `gij[p, q]` is
`g[p+1, q+1]`. The 3×3 block stores six independent components.

The input type determines how many values you get. For dense tensors and
other symmetry constraints, use `auto [s, row, column, block] = decomposeTensor(t);`.
The two borders retain their respective variances even when their values
happen to match. The block is dense because a constraint such as zero trace
may cease to hold after removing the first coordinate. For a vector, use
`auto [first, tail] = decomposeTensor(v);`. The input dimension must be at least two.

## Inverting a rank-two tensor

For a tensor with ordered slots `(a, b)`, the inverse has slots
`(dual(b), dual(a))`. The first slot indexes rows and the second indexes
columns. The components are exactly those of the matrix inverse. For example,
the inverse of `[[1, 2], [0, 1]]` is `[[1, -2], [0, 1]]`. This matches the
[SpECTRE convention for rank-two inversion](https://spectre-code.org/group__TensorGroup.html).

| Input slots | Inverse slots |
| --- | --- |
| Cartesian | Cartesian |
| lower, lower | upper, upper |
| upper, upper | lower, lower |
| lower, upper | lower, upper |
| upper, lower | upper, lower |

`inverse(t)` preserves full symmetric storage, including scaled or
normalized symmetry declarations. Other constraints give a dense inverse.
For example, the diagonal matrix with entries `1, 1, -2` is trace-free,
but its inverse has trace `3/2`.

The floating-point overloads use [mathlib's matrix algorithms](algebra.md), including the
small explicit formulas and pivoted LU fallback. They accept built-in
floating-point elements, an optional policy template argument and
`MatrixOptions`. Use `tryInverse(t, out, options, &operations)` for a
`MatrixStatus` and an optional arithmetic count. The last two arguments
are optional. Failure leaves `out` unchanged. The value-returning
`inverse(t, options)` fills the result with quiet NaNs on failure.

For tensors with `AutoExpand` entries, `inverse(t, options)` uses the
[coefficient-wise matrix solve](autodiff.md#linear-solves-with-autoexpand-entries)
for dimensions 1 through 6. Its `MatrixOptions` use the underlying floating-point
type. It preserves the same slot and symmetry rules. A failed solve fills
every coefficient with quiet NaNs.

## Coordinate derivatives

Open the [local tutorial and reference](tensor_autodiff.html) in a browser
for four complete programs and an interactive example. Include
`<mathlib/tensor.hpp>` to combine Einstein expressions with
[`AutoExpand` jets](autodiff.md).

```cpp
constexpr bool outerDerivative() {
    using Jet = AutoExpand<double, 2, 2>;
    Tensor<Jet, 2, Variances{Contravariant}> x;
    x[0] = Jet::variable(2., 0);
    x[1] = Jet::variable(3., 1);
    Tensor const t = x(I) * x(J);
    auto const dt = jacobian(t);
    Tensor const div = partial(t(I, J), i);
    Tensor const dd = scalarValue(partial(partial(t(I, J), k), l));
    return dt[0, 1, 0].value == 3 && div[1].value == 9 && dd[0, 1, 0, 1] == 1;
}
static_assert(outerDerivative());
```

The owning `jacobian(t)` appends the coordinate slot. For a fully symmetric
rank-two field it keeps the first two slots packed. Other layouts give dense
results. The lazy `partial(t(I, J), k)` also works on a whole expression and
contracts a repeated index immediately. A typed derivative label must be
lowercase. Cartesian expressions keep case-sensitive labels. A scalar jet or
an expression with no free labels gives a covector with `partial(s, i)`.

Use one independent variable per coordinate, in the same order. Each partial
consumes one derivative order and keeps the degree and storage policies.
Order-one inputs give order-zero jets. Use `scalarValue` to extract plain
values or `truncate<n>` to lower the order of a factor before combining it
with a derivative. Both accept a tensor or an indexed expression.

These are coordinate partials of components. A covariant derivative in
general coordinates also needs the [connection terms](https://ned.ipac.caltech.edu/level5/March01/Carroll3/Carroll3.html).

## Raising, lowering and traces

A lower metric and its inverse each store six components in three dimensions.
The following example lowers a vector, raises it again and computes a trace
with an explicit inverse metric. It works for indefinite metrics.

```cpp
using Metric = Tensor<double, 3, Variances{Covariant, Covariant}, Symmetric>;
using InverseMetric = Tensor<double, 3, Variances{Contravariant, Contravariant}, Symmetric>;

UpperVector roundTrip(Metric const &g, UpperVector const &v) {
    InverseMetric const h = inverse(g);
    Covector const a = g(i, j) * v(J);
    return h(I, J) * a(j);
}

Metric removeTrace(Metric const &g, InverseMetric const &h, Metric const &t) {
    double const trace = h(I, J) * t(i, j);
    return t(i, j) - g(i, j) * (trace / 3);
}
```

A mixed tensor admits a direct trace. A tensor with two lower slots requires an explicit inverse metric for a trace. The trace-free result above retains six stored components because the linear dependence is set by a runtime metric. The five-component `STF` and built-in `WeylSymmetry` use fixed Euclidean traces for same-variance slots.

Inside a `TensorSymmetry` declaration the symbolic labels on `A` name positions. The same `A(I,J) + A(J,I)` specification works for two lower or two upper slots. It cannot exchange a lower slot with an upper one. Riemann and Weyl storage require all four slots to have the same variance. Raise a slot by contracting with the inverse metric to obtain a mixed dense tensor.

## Indexed assignment

When assigning an expression with free indices to an existing tensor, write
each free label once on the left of `=`, `+=` or `-=`. This applies to dense
and compact tensors, including expressions wrapped in `assumeSymmetry` or
`enforceSymmetry`. The labels must match exactly, including case. Their order
on the left determines which component goes in each slot.

For example, `x(i, j) = y(j, i);` transposes a Cartesian matrix, while
`x(i, j) = y(i, j);` copies it. The compiler rejects `x = y(j, i);` and
`x(i, j) = y(i, k);`. A contraction can leave labels in any order.
`result(K, i, j) = d(i, j, l) * h(L, K);` puts the free upper index first
before applying the destination symmetry.

Construction still takes its slot order from the expression, as in
`Tensor result = y(j, i);`. This renames the axes. Whole-tensor copies,
`h = inverse(g);`, and scalar contractions have no free labels to align.
Expressions reference their operands, so keep the operands alive until
evaluation.

## Mixing fixed coordinates and symbolic indices

An integer fixes a slot and contributes no label to the expression. For a
mixed tensor with one lower and one upper slot, `b(0, I)` is the first row
and `b(i, 2)` is the third column. Each symbolic index still has the variance
of its original slot. The integer can be a runtime variable. Its value is
copied when the expression is formed.

```cpp
void setRow(Mixed &flux, int row, Mixed const &b, UpperVector const &beta,
    InverseMetric const &h, Covector const &q, double alpha) {
    flux(row, I) = -beta(L) * b(l, I) + alpha * h(I, N) * q(n);
}
```

Only `I` is free. The two contractions sum over `L,l` and `N,n` separately.
The inverse metric raises the index of `q`. A Kronecker delta needs one
upper and one lower label, so `delta(I, N)` cannot do that job.

Fixed coordinates work on either side of an assignment and in any slot.
For example, `t(i, 1, I)` traces two slots while holding the middle one
fixed. A contraction is read-only. A writable slice evaluates the right
side before changing the destination, including when the two slices overlap.

In compact storage, writing a row also changes its symmetry-related entries.
Projection averages signed aliases within the slice only. Plain assignment
takes the first representative in slice order. Forced zeros stay zero.
If a component depends on a linear combination of stored entries, the write
throws `std::logic_error` before changing any component.

## Compound assignments

Use indexed `+=` and `-=` for expressions. Whole tensors of the same type can
also be added or subtracted directly. Use `*=` and `/=` with a scalar. Each
stored entry is updated once. Expressions are evaluated before modifying
the destination, so contractions may read that same tensor. Numeric component
updates such as `g[0, 1] += 1.` obey the usual restrictions on dependent entries.

```cpp
using Flux = Tensor<double, 3, Variances{Contravariant, Covariant, Covariant},
    TensorSymmetry<A(K, I, J) + A(K, J, I)>>;

Flux deltaTerms(Covector const &a, Covector const &z) {
    Flux result;
    result(K, i, j) += 0.5 * delta(K, i) * a(j);
    result(K, i, j) += 0.5 * delta(K, j) * a(i);
    result(K, i, j) -= delta(K, i) * z(j);
    result(K, i, j) -= delta(K, j) * z(i);
    return result;
}
```

An individual increment can lack the symmetry of the final sum. For a compact
tensor with nonintegral elements, `+=` and `-=` project each bare expression
using `enforceSymmetry`. Here the two lower slots are averaged for each
increment. Together the two half-weighted terms yield
½(δᴷᵢ aⱼ + δᴷⱼ aᵢ). Equivalently, replace the two additions with
`result(K, i, j) += enforceSymmetry(delta(K, i) * a(j));`. The projection already
supplies the factor of ½. A scalar multiplying a delta is held until a
tensor supplies its dimension.

Use `result(K, i, j) += assumeSymmetry(expr)` to skip projection when the increment
already has the required symmetry. Plain `=` and construction still default
to assuming symmetry. For integral components, fractional projection is
unavailable, so supply increments that already have the declared symmetry.

## Declaring a symmetry

Declare the symbolic input yourself. Code that used the former built-in
`TensorIndices::A` can add `constexpr TensorPrototype A{};` before its rules.
You can choose any name, for example `TensorPrototype input;` followed by
`using Symmetric = TensorSymmetry<input(I, J) + input(J, I)>;`. The prototype
stores no components. Each call supplies the rank and index labels. All terms
in a rule act on the same input, even if spelled with different prototypes.

`A` is a symbolic input. Its first term sets output label order, using the non-repeated slots followed by any free delta pairs. Start with the identity term to make that order explicit. Each term may permute slots or replace a trace by a pair of free indices using a Kronecker delta. Integer scaling and division produce exact rational coefficients at compile time.

The declaration describes the **image** of a linear operator P. The compiler checks P² = cP for a common nonzero c and uses P/c for projection. This accepts unnormalized sums and differences, including Young symmetrizers. A zero image stores no scalar values.

The symmetric sum has trace twice the input trace. Divide it by two before subtracting δᵢⱼ tr(A)/D, or double the trace subtraction as well. The example uses D = 3. An inconsistent factor fails at compile time when the tensor type is instantiated.

| Type in three dimensions | Independent values |
|---|---:|
| Unrestricted matrix | 9 |
| Trace-free matrix | 8 |
| Symmetric | 6 |
| Symmetric and trace-free | 5 |
| Antisymmetric | 3 |
| Fully symmetric rank three | 10 |
| Rank-three Young shape (2,1) | 8 |

When constructing a compact tensor or using indexed `=`, a bare expression defaults to
`assumeSymmetry(expr)`. Only the independent components are evaluated. The
library trusts the declared symmetry without checking it. Use
`enforceSymmetry(expr)` to project arbitrary input. For example, if `x[0, 1]`
is 5 and `x[1, 0]` is −3, a symmetric destination takes 5 for both entries by
default. Explicit projection averages them to 1.

Compact tensors work directly in Einstein expressions. Write independent components or their signed equivalents with numeric indices. Assigning a forced zero or a linear combination of multiple components throws `std::logic_error`. For example, a 3D STF tensor stores xx, xy, xz, yy, yz and reconstructs zz as −xx−yy.

## Curvature

```cpp
using Riemann = Tensor<double, 4, 4, RiemannSymmetry>;
using Weyl = Tensor<double, 4, 4, WeylSymmetry>;
static_assert(Riemann::size == 20 && Weyl::size == 10);
```

Both policies first antisymmetrize each pair and symmetrize pair exchange. In four dimensions this gives a symmetric 6 × 6 matrix on bivectors with 21 independent entries. Only these 21 enter the remaining reduction. Removing the completely antisymmetric part enforces the first Bianchi identity. The resulting Riemann tensor can have a nonzero Ricci contraction. Weyl removes the Ricci and scalar contributions with the dimension-dependent coefficients in `<mathlib/tensor/symmetry.hpp>`. See [compile timings](tensor_compile.md).

For Lorentzian or general coordinates the trace requires a metric. The supplied Weyl policy uses the Euclidean delta. The permutation and Bianchi identities are independent of the metric.

## Build and test

Run the following commands from a mathlib source checkout.

```sh
cmake -S . -B build -DMATHLIB_BUILD_TESTS=ON
cmake --build build -j2
ctest --test-dir build -R mathlib.tensor_ --output-on-failure
```

The tests cover GCC 15 and Clang 21 on the CPU. Exact coefficient arithmetic uses signed 64-bit integers. Very large expressions can exceed integer or compiler constant-evaluation limits. Numeric bounds checks are enabled in debug builds. Use floating-point elements for projection.

## Background

- [Landry’s FTensor](https://gitlab.com/wlandry/ftensor) uses expression templates and classes specialized for particular index symmetries.
- [STENSOR](https://journals.iucr.org/j/issues/2026/02/00/in5111/) uses row reduction to derive independent tensor components. Here sparse elimination tracks how to reconstruct dependent entries from the original pivot values.
- [Young symmetrizers](https://arxiv.org/pdf/2002.12887#page=22) explain the normalization P² = cP. [Traceless projections via the Brauer algebra](https://arxiv.org/abs/2212.14496) use permutations and contractions to describe more general projections.
- [LeBrun’s curvature operator notes](https://www.math.stonybrook.edu/~claude/oxford-15.pdf#page=107) describe the four-dimensional bivector decomposition. The [Weyl formula](https://cvgmt.sns.it/media/doc/paper/3860/K-Weyl.pdf#page=4) fixes the trace subtraction coefficients.
- [deal.II](https://dealii.org/9.0.0/doxygen/deal.II/classFullMatrix.html) copies entries between matrices and rank-two tensors. [Eigen](https://libeigen.gitlab.io/eigen/docs-master/contrib/eigen_tensors.html) also supports mapping compatible dense layouts. Mathlib's explicit conversions own their results and handle packed symmetric layouts by coordinate.
- [LAPACK DGETRI](https://netlib.org/lapack/double/dgetri.f) computes inverses from pivoted LU factors. Mathlib's pivoted path solves for the columns of the identity.
