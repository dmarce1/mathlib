# First-batch validation

Validated on 2026-11-21 on the local Linux workstation. Compilation used at
most two jobs across this extraction; test execution was serial. No GPU kernel
was launched and no remote compute account was used.

| Check | Result |
| --- | --- |
| GCC 15.2, C++23, Release | All 7 CTest executables passed |
| Clang 21.1.8, C++23, `-O1 -g1`, ASan + UBSan | All 7 CTest executables passed |
| Independent header translation units | All 30 headers compiled with both compilers |
| Installed CMake package | Separate consumer configured with `find_package(mathlib 0.1 CONFIG REQUIRED)`, built and ran |
| CUDA 13.1 + GCC 14, C++20 algebra/AD subset | `tests/cuda_compile.cu` compiled to an object; no device execution |
| Unrepresentable multi-index count | A tensor set with order `SIZE_MAX` was correctly rejected at compile time when calling `rank` |
| Local source provenance | All 30 local source hash records still matched their donor files at completion |

The seven executable checks cover combinatorics, algebra/eigensystems, AD,
numerics, DG, cross-module integration, and the example. In particular:

* Independent analytic mixed derivatives exercise every AD degree/storage
  combination in float/double, multiple outputs, high derivative orders,
  polynomial translations and raw/Taylor normalization. Conversion regressions
  cover narrowing and widening without premature overflow/underflow.
* Algebra tests compare known spectra, eigenpair residuals, eigenvector rank,
  orthogonality, matrix solves/inverses and failure/output-preservation paths.
* Quadrature is checked against exact moments and independent nonpolynomial
  integrals; interpolation against polynomial reproduction, physical
  derivatives, boundary cases and nonpolynomial refinement.
* DG checks compare dense independent evaluation/projection in one, two and
  three dimensions, both polynomial spaces, batched layouts/overlap, and
  mass/derivative/trace/lift identities. Coupled ODE Taylor graphs are tested.
* Integration checks pass common AutoExpand values through vector norms, polynomial
  evaluation and DG modal transforms; derivative coefficients survive the
  transform round trip. Common multi-index order is checked against DG order.

The installed consumer's compiler include path was exclusively the temporary
installation prefix, not the source include directory. It reproduced the
multiple-output mixed derivative, exact polynomial integral and DG example.

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure -j1

cmake -S . -B build_sanitize \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS_DEBUG='-O1 -g1' \
  -DMATHLIB_SANITIZERS=ON
cmake --build build_sanitize -j2
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build_sanitize --output-on-failure -j1

/usr/local/cuda/bin/nvcc -std=c++20 --expt-relaxed-constexpr \
  -ccbin /usr/bin/g++-14 -Iinclude -c tests/cuda_compile.cu \
  -o build/cuda_compile.o
```

LeakSanitizer was disabled for the sandbox/ptrace environment; AddressSanitizer
and UndefinedBehaviorSanitizer remained enabled. No leak-check result is claimed.

GCC's optimized build emits array-bound warnings in inherited eigensystem and
AutoExpand templates where the compiler cannot establish the runtime index
invariants. The QR accesses obey `lo <= k < hi <= N-1`; the derivative recurrence
uses componentwise subindices in a downward-closed index set. These paths were
reviewed and exercised by the tests and sanitizers; no warning suppression was
added. CUDA emits annotation warnings for explicitly defaulted constructors.
Neither diagnostic is presented as a warning-free build.

This validates the delivered mathematical regression cases and package
integration. It does not establish GPU runtime behavior, performance,
production solver migration, every possible derivative order or conditioning,
or accuracy outside the documented input domains.

## AutoExpand rename and Fermi–Dirac extension

Validated locally on 2026-11-21 after adding the Fermi–Dirac module and making
`AutoExpand` the canonical AD type. Compatibility assertions verify the former
`Dual` names and cast helper. All nine CTest executables pass in both the GCC
Release build and the Clang ASan/UBSan build; all 35 installed headers compile
independently. The renamed algebra/AD CUDA subset also compiles; no GPU runtime
claim is made. Local work used no more than five aggregate CPU jobs.

Fermi–Dirac tests use 144 scalar and 256 derivative reference values generated
independently with mpmath. They cover float/double/long double, all degree/storage
policies, mixed input degrees, nonlinear composition, independent seed axes,
eighth derivatives, beta zero, underflow/overflow, invalid input, nonconvergence,
and printing. Large-beta cases resolve eta derivatives down to approximately
`3.13e-38`. The independent reference generation and measured error/cost details
are documented in [Fermi–Dirac integrals](fermi_dirac.md).

The long-double derivative tests request `1024*epsilon` to accommodate
conservative coefficientwise error estimates while independently checking
actual relative errors against `256*epsilon`. Their worst observed relative
error is `2.06e-18` (19 epsilons); the double derivative maximum is `1.74e-16`.
The scalar tests retain tighter requests of 8 epsilons for float/double and
64 epsilons for long double. These results do not establish a uniform error
bound for all derivative orders or cancellation patterns.

## Tensor Hermite interpolation

Validated locally on 2026-11-21 after adding `HermiteInterpolator`. All ten
CTest executables pass in GCC Release and Clang ASan/UBSan builds, and all
36 installed headers compile independently. The new Hermite tests cover
complete cubic/quintic polynomial reproduction and physical mixed derivatives
through the full polynomial degree in 1D, 2D and 3D, nonuniform spacing,
isolated mixed-derivative corner constraints, face continuity, uniform-grid
construction, malformed data and queries, printing and moved-from safety.

AD tests cover automatic node sampling, sufficient-order total-degree/Taylor
input conversion, nonlinear query-coordinate composition with a different
independent-variable count, and all degree/storage policies. Normalized
dynamic-range regressions preserve `1e-40` slopes beside a unit value and
`1e-40` curvatures beside a unit affine function, and check endpoint slopes
spanning 140 orders of magnitude. The largest observed scaled polynomial
derivative error was approximately `1.37e-14` for the tested 3D quintic cases.
These tests do not establish an error bound for arbitrary functions, grids,
orders or poorly conditioned derivative data. Hermite tables are host-side;
no GPU execution support or performance measurement is claimed.

## Adaptive septic Helmholtz table

The GCC Release build passes all 13 CTest executables, and all 41 installed
headers compile independently. The two new adaptive-Hermite and electron–positron
table test executables also pass with Clang ASan/UBSan; LeakSanitizer remains
disabled for the sandbox environment. Local checks used at most three CPU jobs
and no GPU or remote compute.

The adaptive tests reproduce a full tensor degree-seven polynomial, check all
mixed derivatives through order three across actual equal-depth and coarse/fine
interfaces, exercise nonuniform refinement and independent off-stencil points,
and verify depth/cell limits, invalid samples, exhausted midpoint precision,
printing and moved-from safety.

The EOS tests compare free energy, pressure, energy and chemical potential with
the direct gas evaluator. Independent Sommerfeld formulas check every thermal
corner derivative through `f_nnnTTT` at `n=1e30`, `T=1e3`; exact pair symmetry is
checked at zero net density. The documented finite-temperature table domain
passes the default `1e-5` sampled tolerance and independent off-stencil checks
of values and first/second thermodynamic derivatives. Maxwell identities and
the thermodynamic derivative relations hold within floating-point rounding.
A cold raw-free-energy cell is explicitly rejected when its thermal derivative
error exceeds tolerance. These checks do not establish a global error bound or
accuracy for arbitrary domains, and accurate cold corner derivatives do not
establish accurate interpolation of unrepresentably small thermal terms.

## Binary k-d Helmholtz refinement

After replacing the quadtree with binary splits, all 13 GCC Release CTest
executables pass (8.30 seconds for the complete run), all 41 installed headers
compile independently, and the adaptive-Hermite and EOS-table tests pass with
Clang ASan/UBSan and LeakSanitizer disabled. Builds and tests used at most three
CPU jobs in aggregate.

The generic tests check the four edge-midpoint locations, perpendicular cut
direction, absence of unnecessary subdivision in a constant coordinate,
geometric ordering when a deeper leaf supplies a coarse edge, and all mixed
derivatives through order three across anisotropic interfaces. A controlled
hanging-corner case verifies that an unrelated failure refines locally; the
smooth-function case also exercises the exact-corner comparison that detects
amplification of inherited derivative errors. Counts are checked against
independent corner sets and the binary identity `tree_nodes = 2*leaves - 1`.
The tests explicitly demonstrate that midpoint acceptance is not a global
error guarantee: off-stencil derivative errors in the exponential example reach
about 2.3 times the requested tolerance.

The derivative sampler tests cover 36 states spanning the Timmes table limits,
plus the intermediate state that exposed inappropriate separate error tests
on two residual-integral pieces. These checks use a 256-panel budget and compare
the reconstructed energy with the independent scalar gas evaluator. The
Sommerfeld checks now include the maximum Timmes density at 1000 K. Independent
unsplit quadrature in an overlapping regime and the pressure-density derivative
identity validate the exact hot polynomial subtraction. These are node and
local-table validations; they do not certify a converged full-domain table.

The measured local k-d table has 21 unique corners and 10 leaves. The final
full Timmes-domain run was stopped by an external 600-second time limit, with
no accepted table and no converged point count. Independently, a cold subdomain
exhausted 512 leaves while its sampled derivative error remained far above
tolerance; details and reproduction parameters are in
[the table documentation](physics/electron_positron_table.md). These failed construction
experiments are not counted as passing accuracy or size measurements.

## Fixed Timmes grid

The GCC Release build passes all 14 CTest executables (5.13 seconds with two
test jobs), and all 42 installed headers compile independently. The complete
541-by-201 table contains 108,741 finite nodes in two blocks: nine free-energy
fields and four total-number fields. Separate pressure-derivative and
chemical-potential blocks were removed at the user's request. The complete
nodal audit checks positive pressure, energy, and heat capacity, plus total
number density at least as large as net density within rounding.

Tests cover classical, Sommerfeld, and ultrarelativistic limits; number-density
finite differences; the exact grid states that exposed quadrature cancellation;
and overlapping integral representations. A scalar occupation-derivative
oracle evaluated with 70 and 90 decimal digits independently checks four small
mixed density coefficients. The reproducible script is
`tests/physics/generate_timmes_reference.py`. Hot/cold overlap checks retain the
`1e-12` quadrature tolerance and a 256-panel budget. Accepted checkpoint samples
were reused only after comparing the mathematically equivalent formulations;
this is not a uniform `1e-12` certificate for every stored derivative.

The generated primary values closely match the distributed reference, while
some mixed derivatives differ substantially. At three dilute pair-onset states
covering the largest mixed-column discrepancies, an independent Bessel-K2
calculation with the leading Fermi correction agrees with all 13 generated
fields to `1.52e-14` relatively; its 70- and 90-digit evaluations agree in all
60 reported digits. `tests/physics/check_timmes_pair_onset.py` reproduces this limited
comparison. A cold off-grid test still shows inaccurate thermal interpolation of total free
energy, and pair-dominated combinations for susceptibility and chemical
potential can be unresolved in binary64 after removing the auxiliary tables.
These are documented limitations, not passing accuracy checks. See
[the generated-table measurements](physics/timmes_helmholtz.md) for the file hash,
comparison reports, cold interpolation values, and the separate thermal-remainder
extension. No full-grid interpolation accuracy bound is claimed.

## Cold Sommerfeld/Hermite bridge

On 2026-11-22, the GCC Release build passed all 15 CTest executables (5.15 s
with two workers), and all 44 installed headers compiled independently.
The new cold-bridge test also passed Clang ASan/UBSan, with LeakSanitizer
disabled in this sandbox. GCC emits array-bounds diagnostics from inlined
generic `AutoExpand` indexing in this new instantiation; the bounded
multi-index loops were inspected and the sanitizer run found no violation.

Checks cover the exact T=0 limits, order-three endpoint jets, all 30 returned
thermodynamic values and derivatives, C3 internal-cell traces, the 1005 K
heat-capacity regression, invalid inputs, and stream insertion. Eighty cold
coefficients/density derivatives agree with independent 150-digit references
to 6.05e-19 relative error. The fixture generator independently checks its
coefficient formulas with scalar complex-contour neutrality solves and
reproduces the checked-in fixture byte-for-byte. A separate scalar integral
at T/T_F=1e-3 checks the Sommerfeld truncation through f_TTT.

The former narrow cold region builds with one cell and four corners, including
T=0. A broader 135-state direct-EOS sweep found maximum relative error
2.25e-6 across the 30 returned field entries. Full measurements and the
restricted physical domain are in [the cold-bridge documentation](physics/electron_positron_cold_bridge.md).
The raw higher mixed partials with total order above three are outside this
interior accuracy criterion. The cold strip is not automatically joined to
the older Timmes or general adaptive tables; their existing limitations remain.

Logs: `build/cold_bridge_build.log`, `build/cold_bridge_ctest.log`,
`build/cold_bridge_sanitize_build.log`, `build/cold_bridge_sanitize_test.log`,
`build/cold_bridge_sweep.txt`, and `build/cold_bridge_reference.json`.

## Riemann solver section

Validated on 2026-11-22 using GCC 15.2 and Clang 21.1.8. Compilation used at
most two jobs; tests ran serially. The supplied Riemann project was not edited.

* GCC Release: the complete build succeeded, all 52 public headers compiled in
  isolation, and all 16 CTest executables passed. GCC emitted array-bounds
  warnings while instantiating existing, unchanged AutoExpand/vector templates.
* Clang `-O1 -g1` with ASan and UBSan: the Riemann test passed, with
  `ASAN_OPTIONS=detect_leaks=0` and `UBSAN_OPTIONS=halt_on_error=1`. This was a
  focused sanitizer run for the new section, not the entire library.
* A separate CMake consumer found the installed package and compiled and ran
  the documented HLLC example using only the installation's include directory.
* Float/double tests cover 1D–3D and every normal axis: state/flux consistency,
  all wave estimates, supersonic upwinding, stationary/moving contacts and shear,
  a stationary shock, fixed Sod reference values, reflected states, rarefaction
  fans, generated vacuum, HLLC fallback, and invalid state/axis/gamma rejection.
* Common density/pressure rescaling by `1e-25` and `1e25` for float, and
  `1e-200` and `1e200` for double, preserves normalized equal-state and jump
  fluxes for all four solvers.
* Serial 160-cell HLL and HLLC finite-volume Sod evolutions to `t=0.15` pass
  density/pressure positivity, conservation with boundary pressure impulse,
  and an L1 density-error threshold against the analytic profile. These short
  regressions do not establish multidimensional long-run stability or speed.

Reproduce the Release checks with:

```sh
cmake -S . -B build_riemann -DCMAKE_BUILD_TYPE=Release
cmake --build build_riemann -j2
ctest --test-dir build_riemann --output-on-failure -j1
```

The section API and method limitations are documented in [Riemann solvers](riemann.md).

## Debug expectations and initial GitHub publication

Validated on 2026-11-25, using at most two CPU workers:

* GCC 15.2 Release: complete build, all 55 public headers compiled in isolation,
  and 19/19 CTest tests passed. Existing algebra/AutoExpand template instantiations
  emitted array-bounds warnings; the expectation headers/tests emitted none.
* Clang 21.1.8, `-O1 -g1`, ASan and UBSan: both expectation tests passed with
  `ASAN_OPTIONS=detect_leaks=0` and `UBSAN_OPTIONS=halt_on_error=1`.
* Both macro modes are tested regardless of the CMake build configuration.
  Coverage includes all six checks, inclusive bounds, NaN/infinity, signed zero,
  `int`/`float`/`double`/`long double`, constexpr values, single evaluation,
  source diagnostics, and release value categories and omitted range bounds.
* An independent CMake `find_package` consumer used the installed umbrella header
  and successfully exercised constexpr checks and a runtime exception.
* CUDA 13.1 with GCC 14 compiled the existing algebra/AD device probe with
  `<mathlib/debug.hpp>` preincluded. The expectation debug tests also compiled
  as CUDA and passed on the host. Existing defaulted-constructor annotation
  warnings remain. No GPU kernel was run; debug checking is a host-only API.
* This project has no SYCL or Kokkos backend configuration to exercise.

Reproduce the full Release tests with:

```sh
cmake -S . -B build_expectations -DCMAKE_BUILD_TYPE=Release
cmake --build build_expectations -j2
ctest --test-dir build_expectations --output-on-failure -j1
```
