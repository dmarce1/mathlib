# Legendre bases, quadrature and DG operators

`#include <mathlib/dg.hpp>` imports the standalone mathematical portion of the
local DG project into `mathlib::dg`. It needs C++23 and the standard library.
Individual headers under `mathlib/dg/` can also be included. There is no HPX,
CUDA, mesh, hydrodynamics, Riemann solver or Silo dependency.

The implementation preserves the source's factorized transforms, compensated
projection sums, compile-time batching, checked layout views and expression
values. Scalar loops provide the portable backend. Consumer compiler flags can
enable the included AVX/AVX2 backends; mathlib does not impose an instruction set.
These operators are host code; no device-execution guarantee is made.

## Basis and indexing

`BasisKind::tensorProduct` is the default. With `modeCount = p + 1`, it retains
all multi-indices with `0 <= alpha[d] <= p`. Explicit
`BasisKind::totalDegree` retains `sum(alpha) <= p`. The unnormalized basis is

\[
\phi_\alpha(\xi)=\prod_{d=0}^{D-1}P_{\alpha_d}(\xi_d),\qquad \xi\in[-1,1]^D.
\]

`modalSize<modeCount, dimCount, basisKind>`, `modalIndices<...>()` and
`modalIndex<...>(index)` provide the count, enumeration and inverse ranking.
Coordinate zero is outermost, and the last coordinate varies fastest.
`nodalSize<nodeCount, dimCount>` is the tensor grid size. Counts use the common
checked `mathlib::binomial` and `mathlib::integerPower` implementations;
unrepresentable compile-time counts are rejected during constant evaluation.
Zero dimensions have one mode and one quadrature point.

`ModalBasis<Scalar, modeCount, dimCount, basisKind>` evaluates the basis and its
coordinate gradients. `massDiagonal()` and `inverseMassDiagonal()` return the
reference-cell diagonals, with

\[
M_{\alpha\alpha}=\prod_d\frac{2}{2\alpha_d+1}.
\]

`legendreValues<Scalar, modeCount>(x)` returns `P_0` through `P_p`.
`legendreDerivatives<Scalar, modeCount, derivativeCount>(x)` returns rows of
ordinary derivatives, including row zero. The differentiated recurrence remains
valid at both endpoints, and derivatives above a polynomial's degree are zero.

### Bernstein controls on one cell

`legendreToBernsteinMatrix<Scalar>(modeCount, matrix)` fills a caller-owned
square row-major array of exactly `modeCount * modeCount` elements. Given
Legendre coefficients `a[k]`, the dot product of row `j` with `a` gives
Bernstein control `b[j]` on the same cell, with `t = (x + 1)/2`.
The first and last controls equal the two face traces. The Bernstein basis is
nonnegative and sums to one, so the reconstructed scalar stays between the
smallest and largest controls. Vector reconstructions lie in the convex hull of
their control states. This gives DG limiters a sufficient whole-cell bound.

The routine builds the signed binomial controls of each Legendre mode and
elevates them to the common degree in place. Generate the matrix once per
order and reuse it across cells and fields. At high degree the transformation
is ill-conditioned and individual controls can be large. The routine reports
overflow if a native control exceeds the floating-point range.
[Farouki, *Legendre–Bernstein basis transformations* (2000)](https://doi.org/10.1016/S0377-0427(00)00376-9).

## Quadrature and transforms

`gaussLegendre<Scalar, nodeCount>()` returns a cached const `QuadratureRule`
containing `.points` and `.weights`. Roots and weights are computed in
`long double`, then converted to `Scalar`. Iteration, positivity, distinct nodes
and representability are checked. The symmetric nodes are ordered increasingly.
`Quadrature<Scalar, nodeCount, dimCount>` supplies the tensor product's `size()`,
`point(index)` and `weight(index)` on the reference cell.

```cpp
#include <array>

#include <mathlib/dg.hpp>

using namespace mathlib::dg;
std::array<double, modalSize<3, 2>> coefficients{}; // Q2: nine modes
coefficients[modalIndex<3, 2>({1, 0})] = 2.0;
auto const nodes = modalSynthesis<double, 2, 3, 4>(coefficients);
auto const recovered = modalAnalysis<double, 2, 3, 4>(nodes);
```

Both transform templates use the order
`<Scalar, dimCount, modeCount, nodeCount = modeCount, ...>`.
`nodeCount >= modeCount` is required. Synthesis evaluates modal coefficients at
tensor Gauss nodes. Analysis applies the quadrature-weighted L2 projection;
roundtripping a represented polynomial recovers its coefficients to rounding
error. Oversampling a general function still yields a quadrature approximation
to its projection.

Pointer overloads add `batchSize = 1` then `basisKind` as template arguments.
Their layout is `[node or mode][lane]`, so the flat offset is
`index * batchSize + lane`. `TransformWorkspace<Scalar, dimCount, modeCount,
nodeCount, batchSize, basisKind>` reuses storage. Each concurrent call requires
its own workspace. A separate final `Value` template parameter permits values
such as `TimeExpression` while retaining floating-point quadrature weights.

The pointer contracts are intentional:

- Tensor-product transforms permit overlapping input/output, including identical
  pointers. Storage must cover both extents, and must not overlap the workspace.
- Total-degree pointer transforms require disjoint input/output.
- Array overloads return separate arrays. Zero-sized pointer batches permit null
  pointers and access no storage.
- Pointer APIs do not infer or check allocation extents.

`BatchView<T>` and `BatchLayout::{aos, soa, blockedSoa, strided}` provide the
checked alternative. A view's first index denotes a node/mode and its second
index an independent field. Construct it from a backing `std::span`, count,
field count and layout, or use `BatchView<T>::strided(span, count, fields,
stateStride, fieldStride)`. Strides are in scalar elements. Blocked SoA packs the
last partial block without padding. Construction checks backing extents, integer
overflow and distinct-entry aliasing; `operator()` itself is unchecked.

The layout transform overloads add only `basisKind` after `nodeCount` and accept
`BatchView<Scalar const>` input plus `BatchView<Scalar>` output. All layout pairs
are supported. Both polynomial spaces permit overlapping backing storage,
including a layout-changing in-place operation. Inputs are snapshotted when
needed, padding is preserved, and extent/field-count mismatches are rejected
before modifying output. The generic view was extracted from `riemannBatch.hpp`;
physics-specific solver adapters were omitted.

## Reference-cell operators

Array-returning overloads of the following use
`<Scalar, dimCount, modeCount, basisKind>`. Pointer overloads insert `batchSize`
before `basisKind` and use mode-major batches. Their input/output must be
disjoint; zero batches perform no work.

| Operation | Meaning |
|---|---|
| `applyMass(c)`, `applyInverseMass(c)` | Multiply by the reference diagonal mass or its inverse |
| `modalDerivative(c, direction)` | Strong polynomial derivative `D c` |
| `weakDerivative(c, direction)` | `M^-1 D^T M c` |
| `modalTrace(c, direction, side)` | Evaluate the selected coordinate at `side = -1` or `+1` |
| `liftFace(f, direction, side)` | Unsigned lift `M^-1 T_side^T M_face f` |

Directions are zero-based; invalid directions and sides throw. Face coefficients
retain the other coordinate axes in their original order. A one-dimensional
face has one scalar coefficient. Neither the lift nor weak derivative supplies
an outward-normal sign or a physical-cell scale. For the same represented flux,

\[
D+M^{-1}D^TM=L_+T_+-L_-T_-.
\]

For a physical Cartesian cell, a derivative in coordinate `d` includes the
additional factor `2 / cellWidth[d]`.

## Nodal basis and operators

`NodalBasis<Scalar, nodeCount, dimCount>` is the tensor-product Lagrange basis
at the existing Gauss-Legendre points. With `nodeCount = p + 1`, its degrees of
freedom are point values in `Q_p`, ordered with the last coordinate varying
fastest. This is a square interpolation space; it has no total-degree or
oversampling parameter. `operator()(point)` and `gradient(direction, point)`
return basis values and coordinate derivatives. `size()`, `massDiagonal()` and
`inverseMassDiagonal()` give the tensor-grid count and reference mass factors.
The mass is diagonal, with entries equal to the tensor quadrature weights.

The following functions act directly on nodal values using cached one-dimensional
tables and coordinate contractions. They do not transform the input to modal
coefficients on each call.

| Operation | Meaning |
|---|---|
| `applyNodalMass(u)`, `applyNodalInverseMass(u)` | Multiply by the nodal mass or its inverse |
| `nodalDerivative(u, direction)` | Strong derivative `D_ij = l_j'(x_i)` |
| `nodalWeakDerivative(u, direction)` | `M^-1 D^T M u` |
| `nodalTrace(u, direction, side)` | Evaluate at `side = -1` or `+1`, retaining tangential Gauss nodes |
| `nodalLiftFace(f, direction, side)` | Unsigned lift `M^-1 T_side^T M_face f` |

Array overloads use `<Scalar, dimCount, nodeCount>` and return separate arrays.
Pointer overloads add `batchSize = 1` and use `[node][lane]`, with offset
`node * batchSize + lane`. Input and output buffers must be disjoint; extents
are the caller's responsibility. Zero batches allow null buffers. Invalid
directions or sides throw even for zero batches. Basis pointer overloads use
`basis.operator()<batchSize>(positions, values)` and
`basis.gradient<batchSize>(direction, positions, gradients)` with
coordinate-major positions and node-major outputs. The static mass-diagonal
pointer overloads repeat each weight across the batch lanes.

Face arrays have `nodalSize<nodeCount, dimCount - 1>` entries, keeping the
remaining axes in their original order; a 1D face has one value. The same
integration-by-parts identity, unsigned-lift convention and `2 / cellWidth[d]`
physical derivative factor described above apply. The zero-dimensional basis
and mass consist of the single value one.

```cpp
using namespace mathlib::dg;
auto const &rule = gaussLegendre<double, 3>();
std::array<double, 3> u{};
for (size_t i = 0; i < u.size(); ++i) {
    u[i] = rule.points[i] * rule.points[i];
}
auto const du = nodalDerivative<double, 1, 3>(u, 0); // 2*x at the Gauss nodes
auto const right = nodalTrace<double, 1, 3>(u, 0, +1); // {1}
```

`Scalar` selects floating-point weights. Array operator overloads also deduce
an arithmetic value type such as `TimeExpression`; pointer callers supply it
explicitly as the fifth template argument, after `batchSize`. Basis evaluation
itself uses floating-point values. As with the existing DG operators, these
are host APIs.

`tests/dg_nodal.cpp` checks polynomial reproduction and derivatives, cardinal
basis values, face orientation, weighted adjoints, integration by parts and
agreement with the modal representation in float/double and one to three
dimensions, including constants and batched calls. Additional checks exercise
16- and 32-point 1D bases and time-expression values through both array and
pointer operators.

## Composition and coupled ODE Taylor graphs

`composeDerivatives<Scalar, order>(outer, inner)` computes the ordinary
derivatives of `f(g(t))` using normalized Bell-polynomial composition. Arrays
have `order + 1` entries. `outer[k]` is evaluated at `g(t0)`; `inner[0]` is unused.
Pointer overloads support batched lanes and explicit reusable scratch storage.
All buffers must be disjoint. `compositionWorkspaceSize<order, batchSize>()`
reports the scratch extent.

`TimeDerivativeOperator<Scalar, order, stateSize, batchSize>` records the RHS of
`u' = rhs(u,t)` once and reuses its expression graph. The RHS takes an array of
expression handles and a time expression, and returns one expression per state
component. `operator()` returns raw time derivatives; `taylorCoefficients()`
returns derivatives divided by `n!`. Independent states occupy contiguous lanes.
`timeDerivatives<order>(rhs, state, time)` constructs this operator for a single
call, and `derivatives<order>(function, time)` differentiates an explicit scalar
function. Arithmetic, `exp`, `log`, `sin`, `cos`, `sqrt` and integer/real powers
are supported by the graph.

This graph complements the common multivariate `AutoExpand`: it recursively obtains
the solution jet of a coupled ODE with one independent time coordinate. It is
not a replacement for mixed partial derivatives with multiple independent
variables. Its raw-derivative conversion and the composition helper form scalar
factorials; extreme orders can exceed the scalar exponent range even when a
normalized coefficient is representable. The core `AutoExpand` has separate
high-order scaling protections. Graph domain errors are checked, and graph
handles must not outlive or survive movement of their owning graph.

`CompensatedSum<Value>` supplies Neumaier summation for scalar or SIMD values.
It improves summation accuracy, not exponent range. Avoid floating-point
reassociation/fast-math when relying on its correction.

## Extraction checks

`tests/dg.cpp` uses independent explicit Legendre polynomials and dense
quadrature evaluation/projection as references. It exercises both spaces in one,
two and three dimensions with float and double; batched and in-place transforms;
all layout pairs with and without overlap; unchanged padding; mass/derivative/
trace/lift identities; invalid extents/indices; zero dimensions/batches; exact
Gauss moments; Bell composition; and a coupled oscillator Taylor graph.

The original local files and their SHA-256 hashes are recorded in
`provenance/dg.json`. Source projects were read only during extraction.

## Bernstein basis values

`bernsteinValues(xi, output)` writes one row of Bernstein basis values for the
DG coordinate `xi` on `[-1,1]`. For an output span of length `p+1`, entry
`i` is $\binom{p}{i}t^i(1-t)^{p-i}$ with $t=(1+\xi)/2$.
The degree recurrence uses the output span as its workspace and handles both
endpoints directly. The fixed-order overload
`bernsteinValues<Scalar, modeCount>(xi)` returns a `std::array` and supports
constant evaluation. For instance, `bernsteinValues<double, 3>(0.0)`
returns `{0.25, 0.5, 0.25}` for the three quadratic basis functions at the
cell center.
