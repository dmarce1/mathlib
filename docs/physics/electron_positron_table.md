# Adaptive Helmholtz electron–positron table

`mathlib/physics/electron_positron_table.hpp` tabulates the combined electron–positron
Helmholtz free-energy **density** in physical net number density `n` (cm⁻³) and
temperature `T` (K). It uses a binary k-d tree with septic Hermite leaves. Neither axis
is logarithmic. The constructor takes the finite rectangular domain and error
tolerances; it builds the table once. Queries only search and evaluate the
stored interpolation cells.

```cpp
#include <iostream>

#include <mathlib/physics/electron_positron_table.hpp>

using namespace mathlib;
ElectronPositronTableOptions<double> options;
options.relativeTolerance = 1e-5;
options.refinement.maxDepth = 30;
options.refinement.maxCells = 100000;

ElectronPositronTable<double> table({1e26, 8e8}, {2e26, 1.2e9}, options);
auto const state = table(1.5e26, 1e9);
double const P = state.pressure.value;
double const dP_dT = state.pressure.derivative({0, 1});
double const d2P_dn_dT = state.pressure.derivative({1, 1});
double const s = state.entropyDensity.value;
double const cV = state.energyDensity.derivative({0, 1}); // per volume
std::cout << table << '\n' << state << '\n';
```

All result fields are `AutoExpand` objects containing raw physical derivatives
through total order two, with independent variables ordered `(n,T)`:
`freeEnergyDensity`, `pressure`, `entropyDensity`, `energyDensity`, and
`chemicalPotential`. Entropy density has units erg/(cm³ K); `cV` above has the
same units. This table supplies the combined thermodynamics, not separate
electron and positron number densities or pressures. The scalar gas API still
provides the separate species.

The EOS table stores its corner data and evaluates its polynomials in
`long double`, then converts the completed result to the public `Real` type.
The sampled error test includes this output rounding. This working precision
helps retain small third derivatives beside a much larger total free energy;
its benefit depends on the platform's `long double` representation. Overflow
and underflow of nonzero output derivatives are reported as errors.

## One potential and two derivatives of the thermodynamics

The energy reference matches [the direct gas evaluator](electron_positron.md):
electron kinetic energy plus positron kinetic energy and pair rest energy. For
free-energy density \(f(n,T)\),

\[
\mu=f_n,\qquad P=nf_n-f,\qquad s=-f_T,\qquad u=f-Tf_T.
\]

Pressure is \(nf_n-f\) because the table stores free energy per volume.
The \(n^2\partial_n\) formula applies instead to free energy per net particle.
Adding the rest energy of the conserved net electrons changes the stored
potential by \(m_ec^2n\); it leaves pressure and entropy unchanged.

For \(a+b\le2\), the implementation uses Leibniz's rule:

\[
P_{n^aT^b}=n f_{n^{a+1}T^b}+(a-1)f_{n^aT^b},
\]
\[
s_{n^aT^b}=-f_{n^aT^{b+1}},\qquad
u_{n^aT^b}=(1-b)f_{n^aT^b}-T f_{n^aT^{b+1}}.
\]

These formulas derive every quantity from the same polynomial and preserve
Maxwell relations up to floating-point error. This is the free-energy
interpolation principle used by
[Timmes & Swesty (2000)](https://www.pas.rochester.edu/~yishengtu/research_files/EOS_reference/HELM_Timmes_2000_ApJS_126_501.pdf).

Quintic Hermite supplies a \(C^2\) free-energy surface and therefore continuous
first derivatives of pressure, entropy and energy. Their **second** derivatives
require a \(C^3\) free-energy surface, so this implementation uses degree seven
in each coordinate. Each of the four corners supplies
\(\partial_n^a\partial_T^b f\) for \(0\le a,b\le3\): 16 entries per corner,
64 constraints per cell. This includes the mixed sixth derivative
\(f_{nnnTTT}\). Degree seven is per coordinate, not total polynomial degree.

`electronPositronHelmholtzNode(n,T,gasOptions)` computes these corner jets.
It first solves the scalar neutrality equation, then implicitly differentiates
the density relation using Taylor-series composition. Derivatives containing
`n` use \(f_n=\mu\). Cold degenerate states use a zero-temperature sea plus a
separately integrated thermal correction, avoiding cancellation of the small
thermal derivatives against the much larger zero-temperature energy. The
internal squared-temperature coordinate in that branch is converted back to
physical `T` derivatives before storage. Near pair symmetry, paired occupation
functions avoid subtracting nearly equal species densities.

For a moment with kinetic-energy integrand \(g\), the cold split follows

\[
I(\mu,T)=\int_0^\mu g(\epsilon)\,d\epsilon
+k_BT\left[
\int_0^\infty\frac{g(\mu+k_BTx)}{e^x+1}\,dx
-\int_0^{\mu/(k_BT)}\frac{g(\mu-k_BTx)}{e^x+1}\,dx
\right].
\]

The filled-sea term is analytic. In the strongly degenerate branch, both
thermal integrals are truncated at the same exponentially suppressed tail,
below `mu/(k_B*T)`. Their paired integrands are algebraically combined into
expressions in `beta*beta` before numerical evaluation, avoiding a subtraction
of nearly equal moments. The sea is evaluated at the current finite-temperature
chemical potential; the implicit density solve supplies its dependence on
`n,T`. This split constructs accurate corner derivatives. The interpolation
table itself still stores the total potential, with the cold precision limit
described below.

At extreme relativistic states, differentiating a nearly polynomial moment can
also lose the small nonzero higher derivatives. The sampler extracts the exact
leading polynomial analytically and integrates only its rationalized remainder.
For hot pair-dominated states, with \(z=\mu_{\rm total}/(m_ec^2)\),
\(\beta=k_BT/(m_ec^2)\), and \(K=8\pi(m_ec/h)^3/3\), this split is

\[
\frac{n}{K}=z^3+\pi^2z\beta^2-\frac32z+R_n,
\]
\[
\frac{P}{Km_ec^2}=\frac{z^4}{4}+\frac{\pi^2z^2\beta^2}{2}
+\frac{7\pi^4\beta^4}{60}-\frac{3z^2}{4}-\frac{\pi^2\beta^2}{4}+R_P.
\]

The residual integrals retain the electron mass corrections; this is an
algebraic rearrangement, not a massless approximation. Cold relativistic
moments use the corresponding analytic polynomial extraction within the
sea/thermal split. Neither stabilization relaxes the requested quadrature
tolerance.

## Refinement and continuity

Construction starts with one four-corner cell. Each leaf is checked at the four
edge midpoints. The largest normalized error selects a cut through the cell
center **perpendicular to that edge**: a bottom/top edge error bisects `n`,
and a left/right edge error bisects `T`. Ties prefer the first edge in the order
bottom, top, left, right. Each split produces two rectangular children.
Shared direct-EOS samples are
cached while building; the sampling callbacks and caches are released after
construction. Each cell uses local normalized coordinates internally for
polynomial evaluation, with derivatives rescaled to physical units.

A fine cell meeting an unsplit coarse edge cannot simply use independent exact
derivatives at its hanging vertex: its boundary polynomial would differ from
the coarse neighbor. Hanging-node jets instead come from the finalized coarse
polynomial. A dependency ordering finalizes each source before the cells that
inherit its jets; tree depth alone cannot order anisotropic cells. This makes
the value and first three normal-derivative traces agree along the whole
shared edge. Cyclic dependencies trigger local splits of containing edges
until those constraints can be ordered. Hanging corners are checked against
the direct EOS as well as the four edge midpoints. If an inherited
coarse boundary prevents a fine cell from passing the error test, the coarse
source is refined too. These additional splits enforce continuity and boundary
accuracy; the ordinary error-driven split uses the worst midpoint above.
An unrelated hanging corner does not by itself redirect a local split. For an
off-edge failure, the builder compares a polynomial made from direct corner
jets at the same failing midpoint. If that polynomial passes and the constrained
one fails, the inherited data are preventing convergence and their sources are
refined. This comparison introduces no additional probe locations.
Thus adaptation preserves \(C^3\) free energy and
\(C^2\) thermodynamic quantities, up to roundoff.

For each result field and each derivative through total order two, acceptance
requires the sampled comparison

\[
|Q_{\mathrm{table}}-Q_{\mathrm{direct}}|
\le \mathrm{atol}_Q+\mathrm{rtol}|Q_{\mathrm{direct}}|.
\]

`options.relativeTolerance` is shared. `options.absoluteTolerance` has the same
fields and derivative layout as the result; all allowances default to zero.
Set dimensional absolute allowances for quantities or derivatives near zero,
for example:

```cpp
options.absoluteTolerance.pressure.value = 1e10; // dyn/cm^2
options.absoluteTolerance.pressure.setDerivative({0, 1}, 1e2); // dyn/(cm^2 K)
```

These are **sampled error estimates**, not rigorous global bounds. Unsampled
features may be missed; a small free-energy error alone would not establish
accurate derivatives. The checks compare against a finite-precision direct
derivative evaluator, whose quadrature and cancellation limits also apply.
Default interpolation tolerance is `1e-5`; high-order derivative accuracy at
intermediate degeneracy does not support arbitrary precision just by requesting
a smaller tolerance. Validate the desired physical domain and tolerances.
Positivity or convexity between probes is not guaranteed by polynomial degree.

Very cold, strongly degenerate tables have an additional limitation: tiny
thermal terms can fall below the representable spacing of the stored total
free energy. Accurate corner derivatives do not recover those lost terms
between corners, and subdivision alone need not fix this. For example, a
`double` cell near `n=1e30`, `T=1e3` fails the default relative derivative test.
Use physically justified absolute derivative allowances when appropriate;
strict relative accuracy for those terms would require a separately stored
thermal residual, which this table does not currently implement. The separate
[cold bridge](electron_positron_cold_bridge.md) provides that representation
for a restricted degenerate domain and includes T=0; it does not change this
class or automatically join its upper boundary to it.

A focused binary-refinement probe on `n=[1e30,1.01e30]`, `T=[1000,1010]`,
with `rtol=1e-5`, zero absolute allowances, depth limit 12 and leaf limit 512,
exhausted all 512 leaves. Its next requested split had normalized derivative
error approximately `2.49e26`. This is a measured failure of the current total-
potential representation in a cold subdomain; accurate analytic corner jets
alone do not establish a usable full-range interpolation table.

Physical-coordinate refinement is valid, and binary splits can refine one
coordinate without refining the other. A domain spanning many decades can
still require considerable depth: reaching the low-density end of a 27-decade
interval can take about 90 density bisections. `refinement.maxCells` limits the
leaf count and `maxDepth` counts binary splits from the root, regardless of axis.
Exhausting either limit or floating-point midpoint resolution
throws instead of returning an accepted table. Nonfinite samples, invalid
domains, failed direct solves and derivative quadrature failures also throw.
Bounds require `n >= 0` and `T > 0`; at zero net density the susceptibility must
remain representable. Out-of-domain queries throw; no extrapolation occurs.

`table.interpolation()` exposes the immutable `long double` working k-d tree,
its leaf metadata and maximum sampled normalized error.
`table.freeEnergyDensity(n,T,{a,b})` evaluates
a raw derivative of the selected polynomial. The separately reusable
`AdaptiveHermiteTable<Real,Order>` in `mathlib/adaptive_hermite.hpp` accepts a
corner-jet sampler and an application-specific normalized error callback.

## Timmes domain and reproducible size measurement

The [supplied Timmes table](https://cococubed.com/code_pages/eos.shtml) spans
\(10^3\le T\le10^{13}\) K and \(10^{-12}\le\rho Y_e\le10^{15}\)
g/cm³. The [reference code](https://raw.githubusercontent.com/jschwab/python-helmholtz/master/helmholtz.f90)
uses `din = ye*den` for its density coordinate. In its conventional numerical
CGS conversion, \(n=N_A\rho Y_e\), giving
\(6.02214076\times10^{11}\le n\le6.02214076\times10^{38}\) cm⁻³ with
the current exact Avogadro constant in `physical_constants.hpp`.
The distributed 20-points-per-decade grid has
[541 × 201 = 108,741 points](https://raw.githubusercontent.com/jschwab/python-helmholtz/master/helm_table_storage.dek).
Matching this domain does not imply matching its error criterion: this library
also checks first and second derivatives of the thermodynamic quantities.

Build the examples and run:

```sh
cmake --build build --target mathlib_helmholtz_table_size -j1
./build/mathlib_helmholtz_table_size timmes 1e-5 100000 256
./build/mathlib_helmholtz_table_size local 1e-5 100000 256
```

The arguments select the domain, relative tolerance, maximum leaves and maximum
binary depth. `local` selects the smaller domain in the example above. Both
use zero absolute allowances. Successful construction prints the number of
unique geometric corner points, leaf cells, total tree nodes, maximum depth,
maximum sampled normalized error and elapsed wall time. Corner count includes
constrained hanging vertices; it is not the number of direct EOS evaluations
(construction also evaluates error probes). Each corner contains 16 partials,
and leaf interpolators currently retain their own four corner jets. Failed
construction reports its exception and elapsed time without claiming a
converged point count.

For the `local` domain at `rtol=1e-5`, the binary table measured on this
workstation has **21 unique corners, 10 leaves, 19 tree nodes and maximum depth
4**. Its maximum sampled normalized error is 0.775878, and construction took
about 1.45 seconds on one CPU. A separate allocation-counting probe measured
16,624 requested bytes retained and 62,864 bytes at construction peak,
including the table object but excluding allocator bookkeeping. The earlier
quadtree measurement used a denser 5×5 probe stencil, so its cell count and
timing are not a controlled comparison of tree geometry alone.

The full Timmes-domain trial with `rtol=1e-5`, zero absolute allowances,
`maxCells=100000` and `maxDepth=256` did **not** produce an accepted table within
a 600-second external time limit (`timeout` exit status 124). There is therefore
no measured converged full-domain point count. Earlier attempts exposed a
hot-reference quadrature failure, which is now fixed and covered by regression
tests. The separate cold-region failure above remains a reason to change the
stored potential representation before interpreting larger point counts.
