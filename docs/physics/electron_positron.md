# Ideal electron–positron Fermi gas

`mathlib/physics/electron_positron.hpp` computes both species in thermal and pair
equilibrium. Inputs are net electron number density in cm⁻³ and temperature
in kelvin. Number densities are in cm⁻³, energy densities in erg/cm³, pressures
in dyn/cm², and chemical potentials in erg. Photons, ions, Coulomb corrections,
and inversion from energy to temperature are outside this module.

```cpp
#include <mathlib/physics/electron_positron.hpp>

auto const gas = mathlib::electronPositronGas(1.0e30, 1.0e9);
double const η = gas.η;
double const μ = gas.μ;           // excludes electron rest energy
double const μTotal = gas.μTotal; // includes electron rest energy
double const n = gas.electrons.numberDensity;
double const u = gas.electrons.energyDensity + gas.positrons.energyDensity;
double const P = gas.electrons.pressure + gas.positrons.pressure;

// Forward evaluation if η is already known; temperature is still in kelvin.
auto const specified = mathlib::electronPositronGasFromEta(η, 1.0e9);
```

The scalar types are `float`, `double`, and `long double`; calculations use
`long double` internally. Greek identifiers are UTF-8 C++ identifiers.
`ElectronPositronGas<Real>` contains the per-species `numberDensity`,
`energyDensity`, and `pressure`, together with `η`, `β`, `μ`, `μTotal`,
`netNumberDensity`, `numberDensityResidual`, and `iterations`.

The gas, either species, and solver options support ordinary stream insertion
from this header. `std::cout << gas << '\n';` prints both species, the chemical
potentials and solve diagnostics, with CGS units and the energy convention
labeled. Use `std::setprecision`, `std::scientific`, or other stream
manipulators to select numeric formatting; the printer preserves those settings.

For repeated thermodynamic queries, [adaptive Helmholtz tables](electron_positron_table.md)
interpolate one free-energy density in physical `(n,T)` coordinates and derive
pressure, entropy, energy and their first and second derivatives from it.

## Equations and the missing factor

Using the existing unnormalized [Fermi–Dirac integrals](../fermi_dirac.md), define

\[
\beta=\frac{k_B T}{m_e c^2},\qquad
\eta=\frac{\mu}{k_B T},\qquad
\eta_- = \eta,\qquad \eta_+=-\eta-\frac{2}{\beta},\qquad
A=8\pi\sqrt{2}\left(\frac{m_e c}{h}\right)^3.
\]

Here \(\mu\) excludes rest energy, so
\(\mu_{\rm total}=\mu+m_ec^2\). For either species \(s\),

\[
n_s=A\beta^{3/2}
\left[F_{1/2}(\eta_s,\beta)+\beta F_{3/2}(\eta_s,\beta)\right],
\]

\[
u_{{\rm kin},s}=Am_ec^2\beta^{5/2}
\left[F_{3/2}(\eta_s,\beta)+\beta F_{5/2}(\eta_s,\beta)\right],
\]

\[
P_s=\frac{2}{3}Am_ec^2\beta^{5/2}
\left[F_{3/2}(\eta_s,\beta)+\frac{\beta}{2}F_{5/2}(\eta_s,\beta)\right].
\]

The supplied electron number-density equation is missing the factor \(\beta\)
before \(F_{3/2}\). The change of variables from momentum supplies that factor;
[pynucastro's derivation](https://pynucastro.github.io/pynucastro/fermi-integrals.html)
also identifies this typo in Timmes & Arnett (1999).

The supplied energy equations divide by mass density \(\rho\), and therefore
give specific energies. This API returns energy **densities**, without that
division, and preserves their reference convention:

\[
u_-=u_{{\rm kin},-},\qquad
u_+=u_{{\rm kin},+}+2m_ec^2 n_+.
\]

The positron term accounts for pair rest energy. It is intentional, as also
seen in the [Timmes EOS implementation distributed with WinNet](https://nuc-astro.github.io/WinNet/eosfxt_8f_source.html).
Consequently the summed energy subtracts the rest energy of the conserved
net electrons. To recover physical total energy per species, add
\(m_ec^2n_-\) to the returned electron energy and subtract \(m_ec^2n_+\)
from the returned positron energy. To recover positron kinetic energy,
subtract \(2m_ec^2n_+\).

Constants in `<mathlib/physics/physical_constants.hpp>`, namespace
`mathlib::physical_constants`, are CGS conversions of
[CODATA 2022](https://physics.nist.gov/cuu/pdf/wall_2022.pdf):
`m_e = 9.1093837139e-28` g, `c = 2.99792458e10` cm/s,
`h = 6.62607015e-27` erg s, and `k_B = 1.380649e-16` erg/K.
`mc2` is the electron rest energy in erg.

## Chemical potential solve

At fixed temperature, Newton–Raphson solves

\[
R(\eta)=N(\eta,\beta)-N(-\eta-2/\beta,\beta)-n=0,
\]

\[
R'(\eta)=\partial_\eta N(\eta,\beta)
+\partial_\eta N(-\eta-2/\beta,\beta)>0,\qquad
\eta_{j+1}=\eta_j-\frac{R(\eta_j)}{R'(\eta_j)}.
\]

The derivative comes from first-order `AutoExpand` Fermi–Dirac evaluations.
For sufficiently negative \(\eta_s\) (below −48 on this workstation, with a
stricter epsilon-dependent cutoff for wider floating-point types), the scalar
integral's exponent-scaled path is used and
\(\partial_\eta N=N\) to working precision: its relative correction is bounded
by \(e^{\eta_s}<1.5\times10^{-21}\). A maintained bracket replaces a Newton
step that leaves the bracket with bisection. The initial estimate uses a
dilute-gas logarithm or the zero-temperature Fermi momentum.

Near equal pair populations the root coordinate is
\(\zeta=\mu_{\rm total}/(k_BT)=\eta+1/\beta\), and for \(|\zeta|<0.1\) the net
density uses

\[
N(-1/\beta+\zeta)-N(-1/\beta-\zeta)
=\zeta\int_{-1}^{1}N'(-1/\beta+\zeta t)\,dt.
\]

An eight-point Gauss–Legendre rule evaluates this integral using the same
Fermi–Dirac derivative function. Its relative quadrature truncation bound is
below \(4.9\times10^{-20}\) on this interval, excluding the underlying
Fermi–Dirac integration and floating-point errors. Platforms with more than 64
mantissa bits in `long double` use sixteen nodes instead. This avoids subtracting two
nearly equal populations. At zero net density, \(\mu_{\rm total}=0\) exactly.
Away from this regime the solver uses \(\eta\) directly, preserving accuracy
in cold electron-dominated gases.

`netNumberDensity` is evaluated independently near symmetry; subtracting
the rounded species densities need not reproduce it. Likewise, adding the
rest energy to the rounded `μ`, or forming `η + 1/β`, can lose a tiny
`μTotal`. Use the stored `μTotal` and `netNumberDensity` in that regime.

`ElectronPositronOptions<Real>` supplies:

- `relativeTolerance`: default `256*numeric_limits<Real>::epsilon()`.
- `absoluteTolerance`: default zero, in cm⁻³.
- `maxIterations`: default 100 Newton iterations; bracketing has the same
  independent maximum number of trials.
- `fermiDirac`: quadrature options; the solver tightens the relative tolerance
  internally when needed for the requested density residual.

Convergence requires
\( |R|\le\max(\text{absoluteTolerance},\text{relativeTolerance}\,n) \),
not merely a small chemical-potential update. `numberDensityResidual` records
the working-precision residual, rounded to the output type. Forward evaluation
has zero iterations and no requested-density residual.

The solve requires finite \(n\ge0\), finite \(T>0\), positive relative
tolerances, nonnegative absolute tolerances, and nonzero work budgets. The
forward function accepts any finite electron \(\eta\), including
positron-dominated states. Exactly zero temperature is not implemented.
Invalid inputs, nonconvergence, and unrepresentable intermediates or outputs
throw exceptions; tiny representable quantities may round to subnormal values
or zero in the selected output type. The Fermi–Dirac evaluator's documented
working-range and tolerance limitations still apply. Ordinary products in the
gas moments can also reach their range limits before the scaled Fermi–Dirac
integrals themselves do. Absolute-only Fermi–Dirac tolerances are accepted;
the Newton relative tolerance must be positive.

## Validation

`tests/physics/generate_electron_positron_reference.py` independently integrates number,
kinetic energy, and pressure in momentum space with mpmath at 50 and 75 decimal
digits. It generates fixed development-time references; mpmath is not a build
or runtime dependency. Tests cover dilute, degenerate, relativistic, and
pair-rich gases; inversion from net density; charge symmetry; small net
densities; classical and ultrarelativistic limits; and invalid inputs and
exhausted work budgets.
