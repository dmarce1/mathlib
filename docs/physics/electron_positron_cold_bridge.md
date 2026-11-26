# Cold electron Helmholtz bridge

`mathlib/physics/electron_positron_cold_bridge.hpp` supplies a low-temperature strip
from the analytic zero-temperature electron EOS to a finite-temperature
Sommerfeld endpoint. It uses net electron number density and temperature in
CGS, with modern constants and the same energy zero as `electronPositronGas`.
Positrons are exponentially negligible in its restricted domain.

```cpp
#include <iostream>

#include <mathlib/physics/electron_positron_cold_bridge.hpp>

mathlib::ElectronPositronColdBridge<double> const bridge(1e28, 1e32, 2000.);
auto const state = bridge(1e30, 1005.);
std::cout << state << '\n';
double const cv = state.energyDensity.derivative({0, 1}); // erg/(cm^3 K)
double const thermal = bridge.thermalFreeEnergyDensity(1e30, 1005.);
```

The density interval is closed and positive; the temperature interval is
`[0, upperTemperature]`, defaulting to 2000 K. Queries outside it throw.
The fourth constructor argument is `ElectronPositronTableOptions<Real>`:
relative/absolute thermodynamic derivative tolerances and refinement limits
have their usual meanings. Its `gas` quadrature options are unused because
construction uses an analytic expansion. The table refuses intervals with
`upperTemperature / T_F(lowerDensity) > 1e-3` or
`k_B*upperTemperature/(m_e*c*c) > 1e-3`. These restrictions keep both loss of
degeneracy and pair creation outside this first implementation's domain.
They are not rigorous bounds on the asymptotic expansion's error.

## Representation and endpoint conditions

At fixed net density, write the Sommerfeld expansion as

\[
f(n,T)=f_0(n)+f_2(n)T^2+f_4(n)T^4+f_6(n)T^6+f_8(n)T^8+O(T^{10}).
\]

All quantities here are per unit volume. In particular
\(f_2=-\pi^2k_B^2/[6f_0''(n)]\). The public
`electronPositronColdExpansion(n)` returns these five coefficients and their
first three physical density derivatives in `coefficients[k][a]`, together
with the kinetic Fermi temperature. Coefficients are obtained analytically
from the density-of-states derivatives and implicit charge-neutrality series;
no subtraction of two rounded total free energies is involved.

The temperature bridge is septic:

\[
f_{\rm bridge}=f_0+f_2T^2+T^4H,
\qquad
H=f_4+f_6T^2+f_8\bigl[T^4-(T-T_b)^4\bigr].
\]

The expression in brackets is a cubic polynomial. Thus the bridge matches
\(f,f_T,f_{TT},f_{TTT}\) of the order-eight endpoint expansion at \(T_b\),
and matches \(f_0,0,2f_2,0\) at zero. Before density interpolation, its exact
difference from that expansion is

\[
\delta f=-f_8T^4(T-T_b)^4.
\]

The analytic cold and quadratic terms are evaluated separately. Only `H` is
stored in the existing adaptive k-d tree of Hermite cells. This also preserves
the quartic term needed for the small third temperature derivative. The tree's
shared-edge constraints make `H`, and hence `f`, continuous through third
order internally. Pressure, entropy, energy, and chemical potential are
derived from this one potential and returned with their first and second
derivatives. At zero temperature entropy and heat capacity are exactly zero.

`bridge.interpolation()` exposes the immutable **H table**, not total free
energy. `bridge.freeEnergyDensity(n,T,{a,b})` evaluates the full potential's
physical derivatives for `a,b <= 3`; `thermalFreeEnergyDensity` returns only
the thermal part, so its value remains accessible even when adding it to the
cold energy would round it away. Stream insertion works for the bridge,
expansion coefficients, and returned thermodynamic state.

## Accuracy and joining to warmer tables

Refinement checks all returned thermodynamic fields and their first and
second derivatives against the order-eight expansion at the generic tree's
edge-midpoint and inherited-corner probes. It therefore includes the septic
temperature approximation, density interpolation, and output rounding.
It does not include the omitted Sommerfeld tail. These are sampled error
estimates, not rigorous bounds or a positivity proof between probes.
The raw mixed derivatives with total order above three are available for
Hermite data and inspection, but their interior accuracy is not part of the
30-entry thermodynamic tolerance check. Endpoint matching and internal
continuity do not establish relative accuracy for those extra derivatives.

This is a separate cold strip. It does **not** rewrite the generated Timmes
file, change the general `ElectronPositronTable`, or silently dispatch queries
outside its domain to another EOS. A warmer interpolator joined to it must
inherit the cold strip's upper-edge value and derivatives through third
order, including mixed density derivatives. Its interpolated edge agrees
with the analytic endpoint within the accepted tolerance, but independently
sampling a second table does not ensure an exactly shared polynomial trace.
No global C3 join to the existing Timmes biquintic table is claimed.

The 2000 K default includes the previously failing 1005 K state. A 1000 K
upper boundary is also supported, but it only covers temperatures at or
below 1000 K. This component models ideal electrons; it does not add ionic,
Coulomb, crystallization, or ionization physics.

Build and run the example with:

```sh
cmake --build build --target mathlib_cold_bridge -j1
./build/mathlib_cold_bridge
```

## Measured prototype results

At `relativeTolerance=1e-5` with zero absolute allowances, the example interval
`n=[1e28,1e32]`, `T=[0,2000]` built 27 cells and 56 unique corners in 0.078 s
on one CPU. The previously failing narrow density interval
`n=[1e30,1.01e30]` built **one cell with four corners**, now covering the full
temperature interval down to zero. These timings are individual measurements,
not performance guarantees.

An additional direct-EOS comparison sampled nine logarithmically spaced
densities and five temperatures (1, 333, 1005, 1751, and 2000 K) in each domain:

| Density interval [cm^-3] | Cells | Corners | Largest relative error across all 30 returned field entries |
| --- | ---: | ---: | ---: |
| `[1e30,1.01e30]` | 1 | 4 | `1.07e-16` |
| `[1e26,1e34]` | 46 | 94 | `2.25e-6` |
| `[1e38,6e38]` | 1 | 4 | `8.27e-7` |

Those builds allowed 96 binary refinement levels instead of the default 30.
The references used the independent
finite-temperature Helmholtz derivative sampler, not interpolation of the
generated Timmes text file. All results use modern constants. At `n=1e30`,
`T=1005 K`, the bridge gives `cv=2.5210017574274331e8 erg/(cm^3 K)`.
The comparison record is `build/cold_bridge_sweep.txt`.

The analytic coefficients and their density derivatives also agree with an
independent 150-digit symbolic/complex-contour calculation: maximum relative
error `6.05e-19` over 80 entries. At the limiting degeneracy ratio `T/T_F=1e-3`
and `T=2000 K`, a separate 100-digit scalar Fermi-surface integration and
neutrality solve gives an order-eight truncation error of `4.47e-14` in
`f_TTT`; the errors in the thermal potential, `f_T`, and `f_TT` are below
`3.4e-20`. This is a selected limiting-state check, not a domain-wide bound.
See `tests/physics/generate_cold_bridge_reference.py`, the checked-in reference
fixture, and `build/cold_bridge_finite_oracle.json` for reproducibility.
