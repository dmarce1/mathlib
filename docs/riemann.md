# Euler Riemann solvers

Include `<mathlib/riemann.hpp>` for the section, or an individual header under
`<mathlib/riemann/>`: `state.hpp`, `wave_speeds.hpp`, `exact.hpp`, `roe.hpp`,
`hll.hpp`, `hllc.hpp` or `relative_flux.hpp`. The main `<mathlib/mathlib.hpp>` header includes this
section. All its public names live in `mathlib::riemann`.

These are host functions for the Newtonian ideal-gas Euler equations. States
are templated on floating-point `Real` and positive integer `dimCount`.
The regression tests exercise `float` and `double` in one, two and three
dimensions, with each coordinate axis selected as the face normal.

## States and use

`PrimitiveState<Real, dimCount>` stores density `ρ`, velocity vector `u` and
pressure `p`. `ConservedState<Real, dimCount>` stores `ρ`, momentum vector `S`
and total energy density `E`. `FluxState<Real, dimCount>` uses the same fields
as the conserved state. Energy includes every velocity component:

\[
E=\frac{p}{\gamma-1}+\frac12\rho\lvert\boldsymbol u\rvert^2,
\qquad
F_n(U)=\begin{pmatrix}
\rho u_n\\
\rho u_n\boldsymbol u+p\boldsymbol e_n\\
u_n(E+p)
\end{pmatrix}.
\]

```cpp
#include <mathlib/riemann.hpp>

using namespace mathlib::riemann;
using Primitive = PrimitiveState<double, 3>;
using Conserved = ConservedState<double, 3>;

double const gamma = 1.4;
Primitive const left{1.0, {0.0, 0.2, 0.0}, 1.0};
Primitive const right{0.125, {0.0, -0.1, 0.0}, 0.1};
Conserved const UL(left, gamma);
Conserved const UR(right, gamma);
auto const flux = hllcRiemann(UL, UR, 0, gamma);
```

Every solver has the arguments `(UL, UR, dim = 0, gamma = 5/3)` and returns
the flux through a stationary interface normal to coordinate `dim`.
Conversions `ConservedState(V, gamma)` and `PrimitiveState(U, gamma)`, physical
flux construction `FluxState(V, dim, gamma)`, and `V.maxEigenvalue(dim, gamma)`
accept the same optional gas constant. States do not store `gamma`: use the
same value throughout conversion, wave-speed estimation and solving.
`ConservedState::ratioOfSpecificHeats()` returns the default, not per-state data.

The donor's state arithmetic is retained: conserved states support `+=` and
`-=`, fluxes support subtraction and right scalar multiplication, and
`ConservedState(flux)` copies components for conservative updates. All three
state types support stream output.

### Physical flux in a local velocity frame

`relativeEulerFlux(V, w, dim, gamma)` takes a positive ideal-gas primitive state
and a finite reference velocity vector. It returns the flux of mass, relative
momentum and relative total energy through a fixed face. With
\(\boldsymbol d=\boldsymbol u-\boldsymbol w\) and \(I=p/(\gamma-1)\), it computes

\[
 F_\rho=\rho u_n,\qquad
 F_{\boldsymbol m'}=F_\rho\boldsymbol d+p\boldsymbol e_n,\qquad
 F_{E'}=u_n(I+\tfrac12\rho\lvert\boldsymbol d\rvert^2)+p d_n.
\]

These expressions follow by expanding \(F_{\boldsymbol m'}=F_{\boldsymbol m}-
\boldsymbol w F_\rho\) and \(F_{E'}=F_E-\boldsymbol w\cdot F_{\boldsymbol m}+
\tfrac12\lvert\boldsymbol w\rvert^2 F_\rho\). Using primitive pressure and velocity
differences avoids subtracting large laboratory-frame energies. With
\(\boldsymbol w=\boldsymbol u\), internal energy still crosses the face at speed \(u_n\).
This routine evaluates a single physical state, including the supersonic upwind
branch of HLLC. HLLC star and HLL intermediate fluxes require their own jump terms.

## Solvers

| Function | Method and behavior |
| --- | --- |
| `exactRiemann` | Iterates the scalar star-pressure equation, then samples the shock/rarefaction/contact solution at `x/t=0`. Retains the sampled side's transverse velocities. Handles vacuum generated between initially positive states. |
| `roeRiemann` | Classic square-root-density Roe averages and characteristic dissipation, including contact and shear modes. No entropy fix or positivity fallback. |
| `hllRiemann` | Two-wave HLL flux. Contact and shear jumps are diffused. |
| `hllcRiemann` | Adds the middle contact wave and retains transverse velocity in each star state. Falls back to HLL when the contact or star states are invalid. |

For HLL, the intermediate flux is

\[
F_{\rm HLL}=\frac{S_R F_L-S_L F_R+S_LS_R(U_R-U_L)}{S_R-S_L}.
\]

HLLC uses

\[
S_* = \frac{p_R-p_L+\rho_Lu_L(S_L-u_L)-\rho_Ru_R(S_R-u_R)}
{\rho_L(S_L-u_L)-\rho_R(S_R-u_R)},\qquad
F_{*K}=F_K+S_K(U_{*K}-U_K).
\]

Here `uL` and `uR` in the scalar formulas mean normal velocity. Both methods
return the appropriate physical flux when all estimated waves travel in one
direction. Equations follow [Toro's HLLC lecture](https://prague-sum.com/download/2012/Toro_2-HLLC-RiemannSolver.pdf),
especially the HLL flux and HLLC Rankine–Hugoniot construction.

## Wave-speed policy

`waveSpeedEstimate<Real, dimCount, estimate>(VL, VR, dim, gamma)` returns
`std::pair<Real, Real>` containing `(SL, SR)`. Its default is `FullDavis`.
The same template parameter selects the policy for HLL and HLLC:

```cpp
auto const flux = hllRiemann<double, 3, WaveSpeedEstimate::SymmetricRusanov>(
    UL, UR, 0, gamma);
```

| Estimate | Speeds |
| --- | --- |
| `FullDavis` | `min(uL-cL,uR-cR)`, `max(uL+cL,uR+cR)` |
| `HalfDavis` | `uL-cL`, `uR+cR` |
| `SymmetricRusanov` | `-a`, `a`, where `a=max(abs(uL)+cL,abs(uR)+cR)` |
| `Roe` | Roe-averaged normal velocity minus/plus Roe sound speed |

HLL with `SymmetricRusanov` is the local Lax–Friedrichs/Rusanov flux.
HalfDavis and pure Roe estimates need not bound both physical wave fans.
The raw estimator returns the selected values; HLL/HLLC replace nonfinite,
coincident or reversed estimates with FullDavis before choosing a flux branch.

HLLC falls back to HLL with those same outer speeds if its middle wave is
not strictly inside them, either star pressure/density/internal energy is
nonpositive or nonfinite, or the resulting flux is nonfinite. It does not
clamp the pressure or claim positivity for every possible update or timestep.

## Input contract and limits

Solver inputs require positive finite density and pressure, finite velocity
and total energy, and finite `gamma > 1`. Violations throw `std::domain_error`;
an axis outside `[0, dimCount)` throws `std::out_of_range`. The exact solver
throws `std::runtime_error` if its pressure iteration fails within 100 steps
or its star pressure cannot be represented. HLL rejects unusable FullDavis
speeds, and Roe rejects an unrepresentable sound speed.

Initially empty or zero-pressure states are not accepted as solver inputs.
The exact solver can nevertheless generate a vacuum between positive inputs;
its flux is zero when the sampled interface lies inside that vacuum, and
otherwise comes from the appropriate fan or outer state. `FluxState` accepts
a primitive zero-density, zero-pressure vacuum and returns zero flux.

These functions do not provide reconstruction, time integration, a general
equation of state, an arbitrary geometric face normal, or a carbuncle cure.
Roe's transonic entropy issue and HLLC's grid-aligned shock sensitivity remain
method limitations. Extreme dynamic ranges can overflow floating-point
intermediates; positive inputs alone do not make every such flux representable.

The supplied source headers remain unchanged. Their exact hashes and the
adaptation details are in [the provenance manifest](../provenance/riemann.json).
