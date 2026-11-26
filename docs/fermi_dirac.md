# Relativistic Fermi–Dirac integrals

`mathlib/fermi_dirac.hpp` evaluates the unnormalized integrals

\[
F_n(\eta,\beta)=\int_0^\infty
\frac{x^n\sqrt{1+\beta x/2}}{1+\exp(x-\eta)}\,dx,
\qquad n=\tfrac12,\tfrac32,\tfrac52,\tfrac72.
\]

Here `eta` is the degeneracy parameter and `beta` is the nonnegative relativity
parameter. There is no division by `Gamma(n+1)`. This matches equation (1.2) in
[Gil, Segura and Temme](https://ir.cwi.nl/pub/31111/31111.pdf).
In particular, `beta=0` gives
`-Gamma(n+1)*Li_(n+1)(-exp(eta))`.

## Scalar calls

The scalar API is in `<mathlib/fermi_dirac_scalar.hpp>`, in namespace `mathlib`.
`<mathlib/fermi_dirac.hpp>` includes it and adds the expansion overloads.

```cpp
#include <mathlib/fermi_dirac.hpp>

auto const all = mathlib::relativisticFermiDirac(2.0, 0.1);
double const fHalf = all.values[0];
double const fThreeHalves = all.values[1];
double const fFiveHalves = all.values[2];
double const fSevenHalves = all.values[3];

// The template argument is twice the order: 1, 3, 5 or 7.
auto const f = mathlib::relativisticFermiDirac<3>(2.0L, 0.1L);
```

The batch shares quadrature nodes, square roots and Fermi occupation factors
between all four orders. A single-order call selects from the same batch and
has the same computational cost. The real types are `float`, `double` and
`long double`; integration uses `long double` internally. This is a floating
point implementation, not an arbitrary-precision backend.

`FermiDiracOptions<Real>` supplies `relativeTolerance` (default
`64*numeric_limits<Real>::epsilon()`), `absoluteTolerance` (default zero), and
`maxPanels` (default 4096). The result provides `.values`, `.errorEstimates`,
`.evaluationCount`, `.panelCount`, `.directEvaluationCount`, `.bulkEvaluationCount` and
`.surfaceEvaluationCount`. The error estimates describe numerical quadrature
and truncation errors; they are not rigorous interval enclosures.

Inputs must be finite, with `beta >= 0`. Invalid options and exhausted
quadrature work throw exceptions. Overflow is handled per output component
as positive infinity; underflow follows the output type's subnormal/zero
range. An overflowing higher-order integral does not prevent a finite
lower-order result from being returned.

The estimated-error floor includes working-precision roundoff. In particular,
requesting a relative tolerance below roughly 32 long-double epsilons can
exhaust the work budget even when the actual error is smaller. The default is
chosen to leave room for this conservative estimate.

## Expansion arguments

```cpp
#include <mathlib/fermi_dirac.hpp>

using A = mathlib::AutoExpand<double, 2, 4>;
auto const eta = A::variable(2.0, 0);
auto const beta = A::variable(0.1, 1);
auto const f = mathlib::relativisticFermiDirac<1>(eta, beta);

double const value = f.value;
double const dEta = f.derivative(A::MultiIndex{1, 0});
double const dBeta = f.derivative(A::MultiIndex{0, 1});
double const mixed = f.derivative(A::MultiIndex{2, 1});
```

Axes belong to the input expansions, so the inputs may themselves be functions
of any number of independent variables. The usual `AutoExpand` degree and
storage policies apply. At `beta=0`, beta derivatives are the finite
right-hand derivatives of the defining integral; a convergent Taylor series
through negative beta is not implied. Different input degrees produce the
maximum degree, and either argument may be a scalar constant. Expansion
arguments must share their real type, variable count, degree policy and storage
policy.

The batch overload returns four expansions and four coefficientwise error
estimates. Tolerances apply to each stored derivative/Taylor coefficient,
including mixed derivatives, rather than just the function value. Cancellation
can make a small derivative harder to certify than the value. For example,
long-double fourth-order expansions may need
`options.relativeTolerance = 1024 * std::numeric_limits<long double>::epsilon()`;
the default can report nonconvergence in such cases. A nonzero absolute
tolerance is useful near zero derivatives.

Expansion evaluation uses long-double intermediate coefficients and rejects
unrepresentable intermediate or output coefficients with an exception. It does
not have the scalar overload's full exponent range. Nonfinite input coefficients
are rejected. Compile-time order is unrestricted by this API, but coefficient
count, arithmetic range and conditioning impose practical limits.

## Numerical method

The scalar method uses paired 16- and 32-point Gauss–Legendre rules with
adaptive subdivision and compensated summation. For `eta <= 32`, substituting
`x=t*t` removes the square-root endpoint singularity. Negative degeneracy is
factored out before integration so tiny occupation numbers do not prematurely
underflow.

For `eta > 32`, write `w(x)=x^n*sqrt(1+beta*x/2)` for nonnegative `x` and zero
otherwise. The exact identity

\[
F_n=\int_0^\eta w(x)\,dx+
\int_0^\infty\frac{w(\eta+t)-w(\eta-t)}{1+e^t}\,dt
\]

separates the filled states from an exponentially localized thermal
correction. The difference is evaluated without subtracting nearly equal
square roots. Powers and final magnitudes use binary exponent scaling to
avoid intermediate overflow. This treatment does not use the fugacity
series outside its convergence region.

For expansion arguments, the algorithm first computes normalized eta/beta
partials and then composes them with the supplied expansions. Integration by
parts transfers eta derivatives from the oscillatory occupation derivatives to
the smooth weight away from the origin; the finite lower interval retains the
endpoint-regularizing substitution. A fixed cutoff at `x=1` keeps boundary
terms at their natural Boltzmann scale. For `eta > 4`, the filled-state/surface
decomposition is used above that cutoff. Boundary terms are included explicitly.

For `phi_k(x)=x^k*sqrt(x*(1+beta*x/2))`, the exact identity

\[
\phi_k^{(k+2)}(x)=-\frac{(2k+1)!!}{2^{k+2}}
 x^{-3/2}(1+\beta x/2)^{-k-3/2},\quad k=0,1,2,3
\]

preserves tiny higher derivatives when the leading relativistic polynomial
vanishes under differentiation. The paired surface uses an odd power series
with `|t/eta| <= 1/2`, built from these stable coefficients. Tail bounds are
rechecked against every retained coefficient. Quadrature, series truncation,
composition roundoff and output rounding contribute to the error estimates.

## Independent references

`tests/generate_fermi_dirac_reference.py` generates development-only reference
data using mpmath at two independently checked precisions. Production code and
CTest do not depend on Python or mpmath. The oracle uses direct tanh–sinh
quadrature, and the nonrelativistic cases also use the polylogarithm identity.
Mixed derivatives are obtained by analytic differentiation of the integrand,
using logistic derivative polynomials and the falling-factorial derivatives
of the square root, independently of `AutoExpand`.

The checked-in corpus has 144 scalar values and 256 derivative values.
Ordinary references agree between 100- and 130-digit calculations; the small
large-beta derivatives are checked at 150 and 180 digits. On this workstation,
the worst scalar relative errors were `4.07e-16` for double and `4.87e-19` for
long double. Worst tested derivative relative errors were `1.74e-16` and
`2.06e-18`, respectively. These are observed errors for the regression corpus,
not a uniform accuracy guarantee over all inputs and derivative orders.

## Scalar operation count

Count each floating addition, subtraction, multiplication and division as one
flop and an FMA as two. Count `exp` and `sqrt` separately: their cost depends on
the platform and cannot usefully be equated to one arithmetic operation.
The following counts describe source arithmetic, not measured CPU instructions.
All four integral orders are included in each count.

| Kernel | Basic flops per sample | Other calls per sample |
| --- | ---: | --- |
| Direct, either sign of `eta` | 12 | 1 `exp`, 1 `sqrt` |
| Filled-state bulk | 8 | 1 `sqrt` |
| Thermal surface, `t < eta` | 33 | 1 `exp`, 2 `sqrt` |
| Thermal surface, `t >= eta` | 28 | 1 `exp`, 2 `sqrt` |

Each evaluated panel uses 16+32=48 samples, including parent panels discarded
during refinement. Mapping nodes, compensated accumulation and the panel error
estimate cost approximately 1209 additional basic flops per panel for four
components. Thus, with the reported counts `Nd`, `Nb`, `Ns` and `P`, the main
scalar work is bounded above by

```
12*Nd + 8*Nb + 33*Ns + 1209*P basic flops,
Nd + Ns calls to exp,
Nd + Nb + 2*Ns calls to sqrt,
Nd + Nb + Ns = 48*P.
```

The upper bound overcounts surface nodes above `eta` by five flops each.
It excludes constant-size scaling/tail setup, comparisons, integer/index work,
memory traffic, and the once-per-process cached quadrature-rule construction.
The adaptive controller recomputes sums and scans the remaining panels at each
split: its additional arithmetic is `O(P^2)`, with `O(P)` storage. Kernel and
quadrature work are `O(P)`. This distinction matters for unusually difficult
inputs or very large work budgets.

Measured panel counts with default **double** tolerances on this workstation:

| eta | beta | Samples | Evaluated panels | Main basic flops, upper bound |
| ---: | ---: | ---: | ---: | ---: |
| -10 | 0.01 | 288 | 6 | 10,710 |
| 0 | 1 | 384 | 8 | 14,280 |
| 10 | 0.1 | 528 | 11 | 19,635 |
| 32 | 1 | 816 | 17 | 30,345 |
| 100 | 1 | 624 | 13 | 32,709 |
| 10,000 | 1 | 672 | 14 | 30,702 |

Including the controller adds about 300–1900 flops for these cases, before the
small setup cost. These are representative workloads, not a fixed cost or a
worst-case performance guarantee. Tighter tolerances generally require more
panels; the strongly degenerate split avoids a panel count proportional to
`eta`. Computation uses long-double arithmetic even for double outputs, so
these flop counts do not imply double-precision peak-throughput performance.

## Expansion operation count

Let `d` be the number of independent variables, `p` the retained order, and
`C` the number of coefficients in one output expansion:

* Total degree: `C = binomial(d+p,p)` and `D = p`.
* Tensor degree: `C = (p+1)^d` and `D = d*p`.

There are `Q = (D+1)*(D+2)/2` normalized eta/beta partials. The current dense
composition performs approximately `24*Q*C` basic flops per sample for all four
outputs: each contribution uses one multiplication, four compensated-summation
operations and one absolute-sum addition. The paired-surface rounding estimate
adds `8*Q*C` flops per sample. These counts exclude coefficient construction.

If `L` is the total number of stored odd-series terms across the four orders
and all `Q` partials, paired-surface evaluation adds approximately `8*L` basic
flops per sample. Direct coefficient construction costs `O(D^2)`; stable weight
coefficient construction on upper/bulk samples costs `O(D^3)`. Series setup is
`O(Q*J*(D+J))` for a maximum of `J` odd terms per partial. It is performed once
per call. The bound `|t/eta| <= 1/2` gives geometric convergence after the
order-dependent initial terms.

The integrator accumulates values and absolute contributions for all `4*C`
output coefficients, giving approximately `101+2216*C` quadrature flops per
evaluated panel. With `P` panels the adaptive controller adds `O(C*P^2)` work
and `O(C*P)` storage; composition and surface tables add `O(Q*C+L)` storage.
Building the composition map requires `2*D+Q` truncated polynomial products,
at most `O((D+Q)*C^2)` arithmetic operations.
The current tail-weight setup also costs `O(D^4+Q*C)` because it explicitly
forms generalized-binomial bounds; boundary terms cost `O(D^3)`.
Thus derivatives have an explicit coefficient-count cost and can require more
panels than scalar values. Scalar sample counts and the scalar flop table must
not be used as the cost of an expansion call. Exponent scaling, integer work,
`exp`, `sqrt`, and memory operations are excluded from these basic-flop counts.
For expansion calls, the direct evaluation counter includes both the lower
interval and the uncentered upper integral used when `eta <= 4`; those paths
have different coefficient-construction costs.

For `AutoExpand<double,2,4>` with independently seeded eta/beta, `C=Q=15`.
Composition alone uses about 5,400 basic flops per sample, and a panel's
quadrature accumulation costs about 33,341 flops. Observed default-tolerance
work at `beta=1` was:

| eta | Samples | Panels | Prepared odd terms `L` |
| ---: | ---: | ---: | ---: |
| 0 | 384 | 8 | 0 |
| 10 | 528 | 11 | 2,559 |
| 100 | 624 | 13 | 2,628 |

An odd-series surface sample in the latter two cases adds roughly 20,500–21,000
flops for the series and 1,800 for the rounding composition. Samples outside
the series interval instead evaluate the stable weight coefficients directly.
