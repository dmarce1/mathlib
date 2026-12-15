# mathlib

A standalone, header-only C++23 library assembled from the reusable mathematics
in Euler, CosmicTiger, OctoTiger, DG, FMMGR, neural-network-fun, astrolib, libeos
and tensor. Mathlib is distributed under the [Boost Software License 1.0](LICENSE).

**AI assistants using mathlib in any project** should read the
[contribution memo](docs/contributing.md).

| Module | Included | Reference |
| --- | --- | --- |
| Debug expectations | Value-returning sign and inclusive-range checks with file/line diagnostics; disabled by `NDEBUG` | [Debug expectations](docs/debug.md) |
| Algebra | Fixed vectors; dense rectangular, symmetric and diagonal matrices; products, norms, determinant, inverse, pivoted solves; small real eigensystems with complex spectra | [Algebra](docs/algebra.md) |
| Tensors | Cartesian and variance-checked Einstein notation, compact symmetries, Riemann and Weyl tensors, rank-two inverses, matrix/vector conversions and coordinate derivatives | [Tensors](docs/tensor.md) · [Interactive AD tutorial](docs/tensor_autodiff.html) |
| Combinatorics | Checked factorials, binomial/multinomial coefficients, powers, multi-index enumeration and rank/unrank | [Combinatorics](docs/combinatorics.md) |
| FMM kernel generator | Cartesian particle and translation kernels, periodic Ewald operators, and directional plane-wave M2L for the free-space Laplace kernel | [Generating FMM kernels](docs/fmm.md) |
| Automatic differentiation | Euler's arbitrary-order multivariate `AutoExpand`; total/tensor degree; raw derivatives/Taylor coefficients; multiple outputs; elementary functions; polynomial evaluation, translation, differentiation and conversion | [AD](docs/autodiff.md) |
| Polynomials and quadrature | Polynomial algebra/calculus and orthogonal polynomials; Gauss-Legendre, Lobatto, Hermite and generalized Laguerre rules; adaptive Simpson integration | [Numerics](docs/numeric.md) |
| Fermi–Dirac integrals | Relativistic integrals of orders 1/2, 3/2, 5/2 and 7/2, evaluated together with error estimates | [Fermi–Dirac](docs/fermi_dirac.md) |
| Electron–positron gas | Ideal Fermi-gas number densities, energy densities and pressures in CGS; Newton–Raphson chemical potential from net electron density and temperature | [Electron–positron gas](docs/physics/electron_positron.md) |
| DG | Legendre values/derivatives, tensor and total-degree modal bases, Gauss nodal basis, nodal/modal transforms, modal and nodal mass, strong/weak derivatives, traces/lifts, batch views, coupled ODE Taylor graph | [DG](docs/dg.md) |
| Riemann solvers | Ideal-gas Euler states and directional exact, Roe, HLL and HLLC fluxes; configurable heat-capacity ratio and wave-speed estimates | [Riemann solvers](docs/riemann.md) |
| Interpolation | Cubic, bicubic and biquintic sample tables; log-coordinate cubic interpolation; arbitrary-order 1D/multidimensional tensor Hermite interpolation with mixed derivatives and AutoExpand sampling | [Numerics](docs/numeric.md) |
| Adaptive electron–positron EOS | Physical-coordinate k-d tree of septic Helmholtz cells; pressure, entropy and energy with continuous first and second derivatives | [Helmholtz tables](docs/physics/electron_positron_table.md) |
| Cold electron EOS bridge | Zero-temperature electron EOS plus a separately stored thermal Hermite strip, including entropy and heat-capacity derivatives | [Cold bridge](docs/physics/electron_positron_cold_bridge.md) |
| Timmes reference grid | Generate free-energy and total particle-density tables on the original 541 × 201 grid with its historical constants | [Timmes table](docs/physics/timmes_helmholtz.md) |

There are no mandatory external dependencies, CUDA runtime requirements, or
forced architecture/optimization flags. Include individual headers or
`<mathlib/mathlib.hpp>`. Physics headers live under `<mathlib/physics/...>`;
`<mathlib/physics.hpp>` includes the complete physics module. Its tests, examples,
and documentation also have `physics/` subdirectories. The optional FMM
generator emits order-specific headers under `mathlib::fmm`. Tensor labels live in
`mathlib::TensorIndices`.

## Build and use

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure -j1
./build/mathlib_example
```

For an existing CMake project:

```cmake
add_subdirectory(path/to/mathlib)
target_link_libraries(your_target PRIVATE mathlib::mathlib)
```

Or install and consume the exported package:

```sh
cmake --install build --prefix /your/install/prefix
```

```cmake
find_package(mathlib 0.1 CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE mathlib::mathlib)
```

Set `CMAKE_PREFIX_PATH` to the installation prefix when configuring the consumer.
Tests, examples, and compilation of every header in isolation are enabled for a
top-level build; disable them with `MATHLIB_BUILD_TESTS`,
`MATHLIB_BUILD_EXAMPLES`, and `MATHLIB_CHECK_HEADERS` when needed.
`MATHLIB_SANITIZERS=ON` enables ASan/UBSan on the test executables with GCC/Clang.

## Arbitrary-precision floating point

Enable `MATHLIB_ENABLE_MPFR=ON` when configuring mathlib to provide the
`mathlib::mpfr` CMake target. This host-only target requires the GNU MPFR
and GMP development packages and pkg-config. With an installed package, use
`find_package(mathlib CONFIG REQUIRED COMPONENTS mpfr)`. Link your target
to `mathlib::mpfr` and include the dedicated header.

```cpp
#include <mathlib/mpfr_float.hpp>

using mathlib::MpfrFloat;
MpfrFloat const one(1, 512);
MpfrFloat const small("1e-100", 512);
MpfrFloat const difference = (one + small) - one;
```

Precision is specified in bits and defaults to 1024. Decimal strings are
parsed directly at the requested precision, and `toString()` returns a decimal
representation that round-trips at that precision. Arithmetic rounds to
nearest, with halfway cases rounded to even. Binary operations use the larger
operand precision. Unary operations and compound assignments retain the
operand or destination precision, respectively. Copy and move assignment
adopt the source precision. Conversions to built-in floating-point types are
explicit. The class is available for standalone host arithmetic. Algorithms
whose templates require `std::floating_point` continue to accept built-in
floating-point types.

## Differentiating several inputs and outputs

```cpp
#include <type_traits>

#include <mathlib/autodiff.hpp>

auto const result = mathlib::differentiate<4>([](auto const &x) {
    using Jet = std::remove_cvref_t<decltype(x[0])>;
    return mathlib::Vector<Jet, 2>{x[0] * x[1], mathlib::exp(x[0] + x[1])};
}, mathlib::Vector<double, 2>{0.2, 0.3});

double const mixed = result[1].derivative({2, 2}); // d_x^2 d_y^2 exp(x+y)
```

The canonical type is
`AutoExpand<Real, variables, order, AutoExpandDegree, AutoExpandStorage>`. The defaults retain
Euler's first-order value/gradient interface, total-degree truncation and raw
derivative storage. Every dependent output carries its own jet. Arbitrary order
means a compile-time order rather than a hard-coded first/second derivative
limit; coefficient count, compile time, memory and floating-point range still
bound practical orders.

## Printing math objects

The public value types support `std::ostream` directly from their own headers:

```cpp
#include <iomanip>
#include <iostream>

#include <mathlib/autodiff.hpp>

using D = mathlib::AutoExpand<double, 2, 2>;
auto const x = D::variable(2.0, 0);
auto const y = D::variable(3.0, 1);
mathlib::Vector<D, 2> const f{x * y, x * x};
std::cout << std::setprecision(8) << mathlib::jacobian(f) << '\n';
```

Vectors use bracketed lists; matrices use aligned rows and columns. Symmetric
and diagonal matrices show the full mathematical matrix. A matrix of expansions
prints a `value` matrix followed by a labeled matrix for every stored derivative
or Taylor coefficient. `d[1, 0]` denotes the raw derivative with multi-index
`[1, 0]`; `c[1, 0]` denotes its Taylor coefficient. A standalone AutoExpand shows the
same labels in one record, including its order and storage policy. All stored
coefficients, including zeros, are printed.

Polynomial coefficients are listed in ascending powers. Quadrature rules and
results, eigensystems, interpolation tables, multi-index sets, DG bases, SIMD
lanes, compensated sums and batch views have labeled output. Interpolation
grids use y rows and x columns; batch views use state rows and field columns.
Solver status and policy enums print their names. Time expressions, derivative
operators and transform workspaces report their metadata; workspace output
does not read uninitialized scratch values.

Electron–positron gas output labels both species, chemical potentials and solver
diagnostics, including CGS units and the energy reference convention:

```cpp
#include <iostream>

#include <mathlib/physics/electron_positron.hpp>

using namespace mathlib;
auto const gas = electronPositronGas(1e30, 1e3);
std::cout << gas << '\n';
```

For `std::array`, `std::vector`, `std::span` and aliases such as `MultiIndex`,
include `<mathlib/format.hpp>` and bring the overloads into scope with
`using namespace mathlib;` or `using mathlib::operator<<;`. Then
`std::cout << value` also handles nested containers. These overloads live in
`mathlib`; no declarations are added to `std`. Alternatively,
`std::cout << mathlib::pretty(value)` handles ranges without a using declaration.
That wrapper references lvalues and owns rvalues. Scalar precision, locale, `std::fixed`,
`std::scientific` and `std::boolalpha` follow the destination stream; formatting
does not change those settings. Printing is a host operation and does not append
a newline or flush the stream. It prints complete objects, so large coefficient
sets and tables can produce substantial output.

## Extraction decisions

Euler's completed AD implementation is the common representation. FMMGR's
finite Taylor-polynomial evaluation, translation and differentiation operations
are reconciled into that representation, along with explicit storage/order
conversions. The separate DG time-expression graph solves coupled ODE Taylor
recurrences; it is not a second general-purpose multivariate AD scalar.

DG's quadrature is the single Gauss-Legendre implementation. Other Gaussian
families use recurrence-based construction rather than the old inverse
Vandermonde moment solve. Interpolation preserves the donor families while
making bounds and physical derivative scaling explicit. Extraction changes,
source revisions when available, and exact working-copy hashes are recorded in
[provenance](provenance/README.md). [NOTICE.md](NOTICE.md) records source
credits and the scope of the Boost Software License.

Flat coefficient order is deliberately not assumed interchangeable. DG and
the common multi-index utility use lexicographic order, with the final axis
fastest. AutoExpand retains Euler's ordering and differentiates raw derivatives from
Taylor coefficients. Use exponent-based conversion rather than copying arrays.

The first batch does not migrate applications to mathlib. Sparse/large
eigensystems, spherical-harmonic kernels and other
inventory items remain for later batches. Current eigensystems accept real
float/double matrices of dimensions 1–10. The extracted algebra and AD retain
host/device annotations; the other modules are host APIs. See
[validation](docs/validation.md) for what was actually compiled and exercised.
