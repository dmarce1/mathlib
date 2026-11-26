# Polynomials, quadrature and interpolation

These headers are standalone host-side C++23 components in `mathlib`. They use
standard library storage and have no required third-party dependencies.

## Polynomials

`Polynomial<T, Capacity=64>` stores ascending-power coefficients in a fixed
`std::array`. Capacity is the maximum **number of coefficients**. Construction
from `{a0,a1,...}` specifies coefficients; `Polynomial(count)` allocates that
many zero coefficients for subsequent indexed assignment. The zero polynomial
has degree `-1`. Capacity overruns and invalid indexed accesses throw.

```cpp
mathlib::Polynomial<double, 16> p{1.0, -2.0, 3.0};
auto const value = p(0.25);
auto const dp = p.derivative();
auto const antiderivative = p.integral(7.0);
auto const [quotient, remainder] = p.divide(
    mathlib::Polynomial<double, 16>{1.0, 2.0});
```

Arithmetic includes addition, subtraction, convolution products, nonnegative
integer `pow`, scalar multiplication/division, polynomial quotient/remainder,
arbitrary-order derivatives, antiderivatives and definite integration. Division
and integration assume field-valued coefficients; using integer coefficients
performs ordinary integer division. Complex coefficients are supported.
`p(x)` also accepts an AD input with a different type from the coefficients.

The coordinate operations retain astrolib's conventions:

* `p.shift(dx)(x) = p(x-dx)`;
* `p.scale(a)(x) = p(x/a)`, with nonzero `a`;
* `p.composeAffine(a,b)(x) = p(a*x+b)`.

Trailing exact zeros are removed; small nonzero coefficients are never silently
discarded. Polynomial division returns the remainder in the original scale.
There is no implicit piecewise support interval or clipping of evaluation.
Root finding and piecewise polynomial containers are outside this extraction.

`legendrePolynomial<T,C>(n)`, `hermitePolynomial<T,C>(n)` and
`laguerrePolynomial<T,C>(n,alpha=0)` build coefficients by the donor three-term
recurrences. Hermite uses the physicists' convention, `H1(x)=2x`. For evaluation
at substantial orders, prefer recurrence-based `dg::legendreValues` over
forming monomial coefficients.

## Quadrature

All fixed rules expose `std::array` members `.points` and `.weights`.
`applyQuadrature(rule,f)` computes their weighted sum. Node counts are template
arguments and must be positive, or at least two for Lobatto.

| Factory | Integral represented | Polynomial exactness |
|---|---|---|
| `gaussLegendre<Real,N>()` | `integral[-1,1] f(x) dx` | degree `2N-1` |
| `gaussLobatto<Real,N>()` | `integral[-1,1] f(x) dx`, endpoints included | degree `2N-3` |
| `gaussHermite<Real,N>()` | `integral[-infinity,infinity] exp(-x*x) f(x) dx` | degree `2N-1` |
| `gaussLaguerre<Real,N>(alpha=0)` | `integral[0,infinity] x^alpha exp(-x) f(x) dx` | degree `2N-1` |

Here `Real` is `float`, `double` or `long double`, and Laguerre requires finite
`alpha > -1`. The weight is already included in `.weights`: do not multiply it
into the callback again. Legendre is the same cached rule used by DG. Hermite
and Lobatto also return cached const references; Laguerre returns a value
because alpha is a runtime parameter. Transform an ordinary integral over
`[a,b]` with `x=(a+b)/2+(b-a)*xi/2` and multiply the result by `(b-a)/2`.

Hermite and Laguerre use the symmetric tridiagonal Jacobi recurrence and
implicit shifted QL in long double, with weights from the squared first
eigenvector row. This replaces astrolib's monomial root finding and dense
Vandermonde inversion. Lobatto solves `P'_(N-1)=0` in long double. Computation
fails explicitly on nonconvergence, nonpositive/unrepresentable weights or
collapsed output nodes; extremely large orders and parameters may exceed the
chosen scalar type. This is not an arbitrary-precision quadrature generator.

`adaptiveSimpson(f,a,b,options={})` performs global error-prioritized adaptive
Simpson integration. `QuadratureOptions<Real>` holds `absoluteTolerance`,
`relativeTolerance`, `maxDepth` (default 20) and `maxEvaluations` (default
262144, minimum 5). The result has `.value`, `.errorEstimate` and
`.evaluationCount`. The stopping test is

```
errorEstimate <= max(absoluteTolerance, relativeTolerance*abs(value))
```

Bounds and sampled values must be finite. Reversed bounds change the result
sign, and equal bounds evaluate no samples. Invalid inputs, exhausted depth,
work or floating-point interval resolution throw; these are never returned as
successful integrations. Estimates use the Simpson/Richardson difference and
are not rigorous error bounds: unsampled narrow features or aliased oscillations
can be missed. This integrator targets smooth finite-interval functions.

## Interpolation

The sample tables use uniformly spaced coordinates with inclusive bounds.
Sample counts are **nodes, not cells**. Construct with a scalar-valued callable:

```cpp
mathlib::CubicTable<double> line(f, xmin, xmax, nx);
mathlib::BicubicTable<double> surface(g, xmin, xmax, ymin, ymax, nx, ny);
mathlib::BiquinticTable<double> higher(g, xmin, xmax, ymin, ymax, nx, ny);
auto const value = surface(x, y);
auto const mixedDerivative = surface(x, y, 1, 1);
```

Cubic tables require at least four samples per axis and biquintic tables at
least six. `UniformPolynomialTable1D<Real,Degree>` and
`UniformPolynomialTable2D<Real,Degree>` expose the same mechanism at other
degrees. The 1D class also accepts an owned sample vector and its bounds.
Callbacks are consumed during construction and are not retained.

Tables use local Lagrange interpolation on four/six neighboring nodes and a
complete end stencil at the boundaries. They are not Hermite tables or smooth
cubic splines: derivative continuity across changing stencils is not promised.
Derivative arguments select analytic derivatives of the local polynomial in
**physical coordinates**, including the appropriate inverse powers of grid
spacing. Derivative orders above the polynomial degree return zero.

`contains` checks the closed domain. Out-of-domain or nonfinite queries throw;
the exact upper endpoint is accepted. Construction checks finite increasing
bounds, representable spacing, sufficient samples and finite sample values.
No extrapolation, random accuracy estimates, automatic grid growth, file I/O,
diagnostic printing or aborts remain from libeos.

`LogCubicTable<Real>` samples uniformly in `log(x)`, retaining CosmicTiger's
four-point kernel. Bounds must be positive. Its derivative orders 0, 1 and 2
are with respect to physical `x`:

```
dF/dx = G'(log(x))/x
d2F/dx2 = (G''(log(x))-G'(log(x)))/x^2
```

## Hermite interpolation in one or more dimensions

`HermiteInterpolator<Real, Dimensions=1, DerivativeOrder=1>` in
`mathlib/hermite.hpp` constructs piecewise tensor-product Hermite polynomials on
rectilinear grids. It is also available from `mathlib/interpolation.hpp` and the
umbrella header. Axes can have nonuniform spacing and different node counts.

`DerivativeOrder=r` means derivatives through order **r per coordinate at each
node**. The polynomial degree in each cell is `2*r+1` per coordinate: zero gives
linear interpolation, one gives cubic, two gives quintic. This is tensor degree,
not total degree. In `D` dimensions there are `(r+1)^D` node quantities at each of
`2^D` corners, matching the `[2*(r+1)]^D` polynomial coefficients. Cross derivatives
are required; values and gradients alone are not enough in multiple dimensions.

| Default cubic case | Required data at each corner | Cell coefficient count |
| --- | --- | ---: |
| 1D | `f, fx` | 4 |
| 2D | `f, fx, fy, fxy` | 16 |
| 3D | `f, fx, fy, fxy, fz, fxz, fyz, fxyz` | 64 |

For 1D, supply a callback returning raw physical derivatives:

```cpp
#include <array>

#include <mathlib/hermite.hpp>

mathlib::HermiteInterpolator<double> line(
    [](double x) { return std::array{x*x*x, 3*x*x}; },
    -1.0, 2.0, 9); // inclusive bounds, nine nodes

double const value = line(0.25);
double const slope = line(0.25, 1);
double const curvature = line(0.25, 2);
```

Alternatively, `fromFunction` seeds `AutoExpand` arguments and computes all the
required mixed derivatives automatically. The function must support arithmetic
with `AutoExpand`; use `mathlib::exp`, `mathlib::sin`, etc. for elementary functions.
The 1D overload passes one expansion; the multidimensional overload passes an
array of expansions:

```cpp
using H = mathlib::HermiteInterpolator<double, 2, 1>;
H::Axes axes{{{-1.0, 0.0, 0.4, 2.0}, {0.0, 0.25, 1.0}}};
auto const surface = H::fromFunction(axes, [](auto const &x) {
    return mathlib::exp(x[0] + x[1]);
});

double const value = surface(H::Point{0.2, 0.6});
double const mixed = surface(H::Point{0.2, 0.6}, H::Derivative{1, 1});
```

The stored `Node` type is
`AutoExpand<Real,D,r,AutoExpandDegree::Tensor,AutoExpandStorage::Derivatives>`.
For manual sampling, a multidimensional callback receives `Point` and returns a
`Node`, an array of raw physical derivatives, or another `AutoExpand` containing
every required derivative. Higher-order tensor inputs and total-degree inputs
of order at least `D*r` are accepted, with either storage policy. Missing cross
derivatives in an expansion type are rejected at compile time. An explicitly
zero coefficient remains valid data; the interpolator cannot infer that a caller
forgot to supply it. Scalar callback results set all node derivatives to zero.

Construction options are:

* `H(axes, sampler)` or `H(axes, std::vector<H::Node>)` for an explicit grid.
* `H(sampler, lowerPoint, upperPoint, shape)` for a uniform grid.
* `H::fromFunction(axes, formula)` or
  `H::fromFunction(formula, lowerPoint, upperPoint, shape)` for AD sampling.
* In 1D, use a coordinate vector in place of `Axes`, or scalar bounds and count
  in place of points and shape. The sampler/formula receives a scalar argument.

Stored grid nodes and raw derivative arrays both use axis zero fastest. Thus
node `(i,j)` has flat index `i+nx*j`; a quintic 2D derivative array has flat index
`alpha_x+3*alpha_y`. Derivative arrays contain raw derivatives, not Taylor
coefficients. `axes()`, `shape()`, `size()` and `node(index)` provide const access
to the stored data. Sampling callbacks run during construction and are not kept.
Streaming a table prints its axes, shape and all node derivatives.

Evaluation accepts an optional multi-index of physical derivative orders. An
order above the polynomial degree in any coordinate returns zero. Query
coordinates may themselves be `AutoExpand` objects with the same underlying
real type: the resulting expansion differentiates the interpolating polynomial,
including any nonlinear coordinate mapping. Query variable count/order/storage
need not match the node expansions. At an interior grid face the cell on the
positive side is selected; at the upper boundary the last cell is selected.
Derivatives through order `r` in the face-normal coordinate agree across the
face, including their tangential derivatives. Higher normal derivatives can
jump, and AD at a face describes the selected cell's polynomial.

The implementation contracts one axis at a time. It keeps the nearer endpoint's
Taylor polynomial separate from the other endpoint's derivative residuals,
preserving tiny derivatives alongside large values. The residual cardinal
functions use Bernstein controls, scaled forward differences and de Casteljau
evaluation, without a dense monomial Vandermonde inverse. Physical scaling
normalizes each node derivative by the cell width and applies inverse query
scaling after contraction. Scalar queries accumulate in long double; expansion
queries use their own scalar precision. High derivatives amplify input rounding
and interpolation error, particularly on small cells. There is no automatic
derivative estimation, monotonicity limiter or error bound.

All axes need at least two finite, strictly increasing nodes with representable
spacing. Data must be finite and match the grid. `contains` checks the closed
domain, including both endpoints; nonfinite/outside queries and invalid node
indices throw. There is no extrapolation. Floating-point range still limits
intermediate normalization and output derivatives.

With `n=2*r+2`, a query gathers `n^D` local quantities, uses `O(n^D)` temporary
storage and takes `O(D*n^3+n^(D+1))` scalar arithmetic operations for basis
evaluation and axis contractions, plus one binary search per axis. A shared
`O(n^2)` cardinal-control table is cached per class specialization.
The class stores only node derivatives, not a
polynomial for every cell. AutoExpand query arithmetic adds its usual coefficient
convolution cost. Memory and evaluation grow exponentially with dimension, as
does the tensor polynomial space itself.

## Validation and provenance

`tests/numeric.cpp` exercises polynomial identities and nonmonic division,
capacity/domain errors, complex coefficients, quadrature polynomial moments,
independent erf/Fourier/Laplace/exp oracles, adaptive work/depth failures,
cubic and quintic tensor reproduction with derivatives at boundaries and
interiors, physical scaling, log-coordinate chain rules and nonpolynomial
refinement. `tests/integration.cpp` separately covers a polynomial evaluated
with the common AutoExpand type. These are mathematical regression tests, not a
performance campaign or a proof of accuracy for arbitrary input functions.

`tests/hermite.cpp` separately checks tensor polynomial reproduction, independent
mixed-derivative data, isolated corner constraints, physical scaling on
nonuniform grids, face continuity, AD sampling and coordinate composition,
multiple scalar types, closed-domain behavior and invalid inputs.

`provenance/numeric.json` records source revisions, exact hashes and adaptation
details. Donor repositories were read only.
