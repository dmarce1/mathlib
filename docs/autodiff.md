# Arbitrary-order automatic differentiation

`mathlib/auto_expand.hpp` provides a fixed-size, host/device forward autodifferentiator:

```cpp
mathlib::AutoExpand<Real, variables, order = 1,
    mathlib::AutoExpandDegree::Total, mathlib::AutoExpandStorage::Derivatives>
```

`AutoExpand` is the canonical name. The old `Dual`, `DualDegree`, `DualStorage`,
`IsDual` and `dualCast` names remain compatibility aliases/wrappers, and
`mathlib/dual.hpp` forwards to `mathlib/auto_expand.hpp`. New code should use
`AutoExpand`, `IsAutoExpand` and `autoExpandCast`.

`variables` is positive; `order` is nonnegative and chosen at compile time. There
is no fixed maximum derivative order in the implementation. Available memory,
the fixed container's `int` index range, compilation cost, and the scalar type's
floating-point range limit usable sizes. Excessive coefficient counts are rejected
at compile time. No heap allocation is used.

For a multi-index α = (α₀,…,αₙ₋₁), define |α| = Σᵢαᵢ and α! = ∏ᵢαᵢ!.
The expansion is f(x+h) = Σα (Dᵅf(x)/α!) hᵅ. The policies are independent:

| Policy | Meaning | Stored coefficient count |
| --- | --- | --- |
| `AutoExpandDegree::Total` | Keep \|α\| ≤ p | binomial(n+p,p) |
| `AutoExpandDegree::Tensor` | Keep every αᵢ ≤ p | (p+1)ⁿ |
| `AutoExpandStorage::Derivatives` | Store Dᵅf | Determined by degree policy |
| `AutoExpandStorage::Taylor` | Store Dᵅf/α! | Determined by degree policy |

Tensor degree p includes mixed derivatives of total order up to np. For example,
two-variable tensor degree 2 includes D⁽²,²⁾f; total degree 2 excludes it.

```cpp
#include <mathlib/auto_expand.hpp>

using D = mathlib::AutoExpand<double, 2, 4,
    mathlib::AutoExpandDegree::Tensor, mathlib::AutoExpandStorage::Taylor>;

auto const x = D::variable(2.0, 0);
auto const y = D::variable(3.0, 1);
auto const f = x * x * y;
D::MultiIndex const alpha{2, 1};

auto const d = f.derivative(alpha);        // 2: D^(2,1)f
auto const t = f.taylorCoefficient(alpha); // 1: D^(2,1)f / (2! 1!)
auto const c = f.coefficient(alpha);       // 1: raw Taylor storage
```

The existing `AutoExpand<Real, variables>` is first-order total-degree derivative
storage. Its `.value`, `.gradient`, scalar and value/gradient constructors,
`variable`, arithmetic, existing value-only comparisons, `mathlib::sqrt`,
`mathlib::scalarValue`, and `mathlib::IsAutoExpand` remain available. The first-order
product, quotient and square-root arithmetic paths are retained. Every positive
order exposes `.gradient`, backed by the actual first-order coefficients in both
storage modes. Order zero stores only `.value`; seeding a variable then produces
a constant with that value.

To initialize several independent variables, seed a distinct axis for each:

```cpp
using D = mathlib::AutoExpand<double, 3, 2>;
mathlib::Vector<D, 3> state{
    D::variable(1.0, 0), D::variable(-1.0, 1), D::variable(5.5, 2)};
```

`D(value)` sets only the value; `D::variable(value,axis)` additionally sets the
selected first derivative to one. All other derivatives start at zero. Before
computing a new Jacobian with respect to the current state in an iterative
method, reseed with `state[i] = D::variable(state[i].value,i)` for each component.
Arithmetic then produces the dependent functions' higher derivatives.

`derivative(alpha)` and `taylorCoefficient(alpha)` always return the named
quantity regardless of storage mode. `setDerivative(alpha, x)` and
`setTaylorCoefficient(alpha, x)` perform the corresponding normalization on
write. `coefficient(alpha)` and `operator[](flat)` provide mutable raw storage
access. `value` aliases the zero-index coefficient; no second copy is maintained.

`size()` gives the coefficient count. `multiIndex(flat)` and `index(alpha)` map
between flat indices and exponent vectors. `contains(alpha)` tests membership;
`index(alpha)` returns −1 for an excluded or negative exponent. Accessors and
`multiIndex` require valid indices, checked by assertions in debug builds. Total
degree uses increasing total degree, then descending lexicographic exponents.
Tensor degree uses mixed-radix order with the first axis varying fastest. Prefer
multi-index access unless explicitly iterating over all coefficients.

The base header supports `+`, `-`, unary `-`, `*`, `/`, their compound
assignments, and `mathlib::sqrt`; all operate at the selected order. Include
`mathlib/autodiff.hpp` for `exp`, `log`, `sin`, `cos`, and polynomial utilities. Arithmetic and
indexing support constant evaluation; square root follows the existing runtime
scalar adapter. Independent policy types are not implicitly converted or mixed.

## Derived recurrences

Let aᵅ denote the stored coefficient, with w(α,β) = 1 for Taylor storage and
w(α,β) = ∏ᵢ binomial(αᵢ,βᵢ) for derivative storage. Componentwise subindices
0 ≤ β ≤ α belong to either truncation set. The generalized Leibniz rule gives

```text
(ab)ᵅ = Σβ≤α w(α,β) aᵝ bᵅ⁻ᵝ.
```

Solving a = bq in increasing flat-index order gives

```text
q⁰ = a⁰/b⁰,
qᵅ = [aᵅ − Σ₀<β≤α w(α,β) bᵝ qᵅ⁻ᵝ] / b⁰,   α ≠ 0.
```

Solving s² = a similarly gives

```text
s⁰ = √a⁰,
sᵅ = [aᵅ − Σβ≤α,β≠0,α w(α,β) sᵝ sᵅ⁻ᵝ] / (2s⁰),   α ≠ 0.
```

Division requires a nonzero denominator value; analytic square-root derivatives
require a positive radicand value. The inherited square-root convention returns
zero higher coefficients for finite seeded inputs at zero or negative values
(the scalar value is NaN for a negative radicand). This convention does not make
the square root differentiable at zero.

Derivative weights are applied as successive real-valued binomial factors to
the smaller-magnitude operand before multiplying the operands. This avoids a
separately overflowing combinatorial weight and a prematurely underflowing
unweighted product. Factorial normalization likewise uses successive factors
rather than fixed-width integer factorials. Ordinary floating-point roundoff,
overflow of actual terms, underflow and cancellation still apply; Taylor storage
can have substantially more useful range at high orders.

## Arithmetic between different orders

`+`, `-` and `*` accept expansions with different polynomial orders when the scalar
type, number of variables, degree policy and storage policy match. Each binary
operation returns order `max(p,q)`, including multiplication. Coefficients absent
from the lower-order operand are zero; products are truncated to the result's
degree bound. Exponent vectors, rather than flat positions, match coefficients
between orders, including tensor layouts.

```cpp
#include <mathlib/auto_expand.hpp>

using Low = mathlib::AutoExpand<double, 2, 1>;
using High = mathlib::AutoExpand<double, 2, 3>;
auto const x = Low::variable(2.0, 0);
auto const y = High::variable(3.0, 1);
auto const sum = x + y;     // High
auto const difference = x - y; // High
auto const product = x * y; // High; d_x d_y = 1
```

`+=`, `-=` and `*=` also accept different orders, but retain the left-hand
type and truncate to its degree bound. Same-order and scalar arithmetic retain
their existing behavior. For changes in scalar type or degree/storage policy,
convert explicitly with `autoExpandCast` first.

Zero-extension operates on the represented finite polynomial. It does not
recover unknown higher derivatives of an underlying nonpolynomial function.

## Elementary functions and vector outputs

`exp`, `log`, `sin`, and `cos` propagate every retained mixed derivative. For
nonzero alpha, choose an axis k with alpha[k] > 0 and apply the Leibniz rule to
`D^(alpha-e_k)(f'(a) D^e_k a)`. `exp` uses the already computed coefficients of
itself, `log` uses `1/a`, and `sin`/`cos` use a coupled recurrence. Derivative
storage is propagated directly: it is never converted wholesale to tiny Taylor
coefficients. Real logarithm requires a positive value; divisions require a
nonzero denominator; ordinary floating-point domain/range behavior applies.

```cpp
#include <mathlib/autodiff.hpp>

// Two independent and two dependent variables, derivatives through total order 4.
auto const outputs = mathlib::differentiate<4>([](auto const& x) {
    using D = std::remove_cvref_t<decltype(x[0])>;
    return mathlib::Vector<D, 2>{x[0] * x[1], mathlib::exp(x[0] + x[1])};
}, mathlib::Vector<double, 2>{0.2, 0.3});

auto const mixed = outputs[1].derivative({2, 1}); // exp(0.5)
```

The function passed to `differentiate` accepts one vector of seeded scalar
values and may return a scalar, `Vector`, `std::array`, or another container of
AutoExpand values. There is no fixed number of dependent variables. Its optional
second and third template arguments select degree and storage policies.
`Vector<AutoExpand,...>::norm()` and `frobeniusNorm(Matrix<AutoExpand,...>)` use AD square
roots through argument-dependent lookup. Linear solve/eigensystem routines still
require the documented scalar floating-point types, except for the AutoExpand
`trySolveExplicit` overload described below.

## Jacobian matrices

`jacobian(values)` takes a `Vector` of order-n expansions and returns a rectangular
`Matrix` of order-(n-1) expansions, for n > 0:

```text
Vector<AutoExpand<Real, inputs, n, degree, storage>, outputs>
    -> Matrix<AutoExpand<Real, inputs, n-1, degree, storage>, outputs, inputs>
```

Rows identify dependent outputs and columns identify independent input variables:
`J(i,j) = partial f_i / partial x_j`. Each matrix entry remains a AutoExpand;
`J(i,j).value` is the ordinary Jacobian entry and its derivatives provide
higher partials of that entry. Order-one inputs return order-zero AutoExpand entries,
not plain scalars. Order-zero input is rejected at compile time. Scalar type,
degree policy and storage policy are preserved; the input vector is unchanged.

```cpp
#include <mathlib/autodiff.hpp>

using D = mathlib::AutoExpand<double, 2, 3>;
auto const x = D::variable(2.0, 0);
auto const y = D::variable(3.0, 1);
mathlib::Vector<D, 3> const f{x * y, x * x, y * y};
auto const J = mathlib::jacobian(f); // Matrix<AutoExpand<double,2,2>,3,2>
// J(0,0).value == 3; J(0,1).value == 2; J(0,0).gradient[1] == 1.
```

Inputs must already contain derivatives of the output functions with respect to
seeded independent variables. `AutoExpand(value)` creates a constant; use
`AutoExpand::variable(value,axis)` or `differentiate` to seed the inputs before
evaluating the functions. `jacobian` extracts and differentiates the existing
jets; it does not seed the dependent outputs.

For output exponent alpha in column j, raw derivative storage copies the input
coefficient at alpha+e_j. Taylor storage additionally multiplies by alpha_j+1.
This avoids factorial conversion. For tensor degree, the returned bound is n-1
on every axis, as specified by its AutoExpand type; additional available degree-n
terms on undifferentiated axes are discarded. The function is constexpr and
retains the host/device annotations of the other AD operations.

`std::cout << jacobian(values)` prints the value matrix and one matrix for each
retained derivative or Taylor coefficient, labeled by multi-index. Standalone
Expansions and vectors also support stream output. See the
[printing conventions](../README.md#printing-math-objects) for format details.

## Tensor outputs

Include `<mathlib/tensor.hpp>` for [indexed coordinate derivatives](tensor.md#coordinate-derivatives)
and [the local tutorial](tensor_autodiff.html). A tensor of jets can be the
owning result of a `differentiate` callback. Return a materialized tensor
when its expression refers to local operands.

For a field with one variable per coordinate, `jacobian(t)` appends a tensor
slot and uses the same order reduction and coefficient normalization as
the vector Jacobian. The lazy `partial(t(i,j), k)` accepts an Einstein label
and consumes one order. The existing scalar `partial(jet, alpha)` with a
multi-index keeps the polynomial layout and order.

## Linear solves with AutoExpand entries

Including `mathlib/autodiff.hpp` also enables `trySolveExplicit(A,b,x)` for
AutoExpand-valued matrices and right-hand sides. For example, this accepts an order-one
Jacobian and an order-two residual and solution:

```cpp
using Low = mathlib::AutoExpand<double, 3, 1>;
using High = mathlib::AutoExpand<double, 3, 2>;
mathlib::Matrix<Low, 3> A;
mathlib::Vector<High, 3> residual;
mathlib::Vector<High, 3> correction;
// Populate A and residual before solving.
auto const status = mathlib::trySolveExplicit(A, -residual, correction);
```

The output AutoExpand order must equal `max(A entry order, RHS entry order)`. Scalar
type, variable count, degree policy and storage policy must match. Absent input
coefficients are zero, as in mixed-order arithmetic; the solve cannot recover
missing derivatives of an underlying function. Dense and symmetric square
matrices support dimensions through six; diagonal matrices support any fixed
dimension. Both vector and multiple-column matrix right-hand sides are accepted.

The solve propagates all retained coefficients through the triangular recurrence

```text
A^0 x^alpha = b^alpha - sum_(0<beta<=alpha) w(alpha,beta) A^beta x^(alpha-beta),
```

where `w` is the multi-index binomial coefficient for derivative storage and one
for Taylor storage. Each coefficient uses the existing scalar explicit solver
on `A^0`, with no conversion between storage formats. Optional tolerances use
`MatrixOptions<Real>` and apply to the value matrix, not derivative magnitudes.
All input coefficients and computed results must be finite. `Singular` or
`NonFinite` leaves the entire output unchanged; `Success` replaces it with the
solution of `A*x=b`. Thus a Newton correction should be solved into a separate
vector and then added to the current state.

`inverse(A,options={})` solves against the identity and returns a dense matrix
with the same AutoExpand entry type as `A`. It supports the same dimensions and matrix
representations as `trySolveExplicit`. Singularity is determined by the value
matrix. On any failed solve, all coefficients of all returned entries are quiet
NaNs; the input remains unchanged.

## Finite Taylor polynomial utilities

These utilities reconcile the polynomial operations in FMMGR with Euler's
single configurable `AutoExpand` representation:

- `autoExpandCast<Destination>(source)` copies the intersection of multi-index sets,
  converting scalar/storage types and zero-filling absent coefficients. Same
  storage copies avoid factorial conversion. Changing storage normalizes in the
  common source/destination scalar type before the final scalar conversion.
  Increasing order only extends a
  finite polynomial with zeros; it cannot recover higher derivatives.
- `truncate<newOrder>(source)` reduces the order while keeping degree/storage.
- `partial(source, alpha)` differentiates the represented finite polynomial,
  preserving its layout and zero-filling terms outside the available derivative
  set. For a nonpolynomial function those zeros are truncation artifacts, not
  known higher derivatives. Truncate to a fully available derivative order when
  treating the result as a derivative jet.
- `evaluate(source, offset)` evaluates its Taylor polynomial at a displacement.
- `translate(source, offset)` returns a polynomial satisfying
  `evaluate(result,h) == evaluate(source,h+offset)` up to roundoff. Translation
  is exact for the retained polynomial; it is not a new full jet of an underlying
  nonpolynomial function at the displaced point.

Raw flat indices differ from FMMGR and older astrotiger coefficient layouts;
use exponent vectors and named coefficient access for interchange. General
reverse-mode tapes are not included. The DG expression/time-derivative graph
remains a separate module; it is not merged into the `AutoExpand` representation.
The legacy astrotiger normalized-coefficient gradient is not copied: `partial`
explicitly multiplies by the correct exponent factors in Taylor storage.

## Validation

`tests/autodiff.cpp` retains Euler's independent analytic float/double checks
for all four policy combinations, mixed tensor orders above p, zero order,
aliasing, normalization, large factorial/binomial orders, and first-order
compatibility. It adds analytic mixed derivatives of all four new elementary
functions, nonlinear compositions, vector-valued output, finite polynomial
translation/evaluation/differentiation, storage/degree conversion and truncation.
Jacobian tests cover rectangular outputs, higher mixed partials and repeated
differentiation. AutoExpand solve tests check analytic coefficients for mixed orders,
matrix and vector right-hand sides, aliasing and failure preservation.
Raw derivative `exp` and `sin` are checked through float order 132 without
Taylor coefficient underflow. The extracted library has no GPU runtime test;
`MATHLIB_HD` permits subsequent device compilation, but that alone is not a
claim of validated device execution.
