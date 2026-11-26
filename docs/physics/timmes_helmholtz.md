# Reproducing the distributed Timmes table

`mathlib_generate_timmes_table` evaluates the electron–positron gas on the
same grid as the distributed Helmholtz EOS. At the user's request, the separate
pressure-derivative and chemical-potential tables are omitted; those quantities
are obtained from free-energy derivatives. This is a fixed rectangular grid,
with no adaptive refinement:

\[
d_i=10^{-12+0.05i}\;\mathrm{g\,cm^{-3}},\quad i=0,\ldots,540,
\qquad T_j=10^{3+0.05j}\;\mathrm K,\quad j=0,\ldots,200.
\]

Here `d = rho*Ye`, and `n = N_A*d` in the original numerical CGS convention.
There are 108,741 points and 108,000 rectangular cells. Density varies fastest
in the file. Logarithms determine the grid spacing; stored derivatives are
with respect to physical `d,T`, as required by the original biquintic Hermite
interpolation.

## Build and generate

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mathlib_generate_timmes_table -j1
./build/mathlib_generate_timmes_table build/helm_table_mathlib.dat 6
```

The argument after the output path is the number of worker threads; choose it within the
shared workstation allocation. The default is one. Progress is printed every
ten seconds. Any failed evaluation aborts generation with its grid indices
and physical coordinates. The destination is replaced only after every
evaluation and the complete write succeed.

A failed run also saves accepted samples in `OUTPUT.checkpoint`. To reuse
them explicitly, pass `--resume` after the two row arguments, for example
`OUTPUT 6 0 201 --resume`. After changing the sampler, reuse a checkpoint only
if the already accepted samples remain valid. The checkpoint has a separate
format and cannot be mistaken for a complete EOS table.

For a short check, optional `FIRST_T_ROW T_ROWS` arguments select a contiguous
subset of the original temperature rows. Such a file is **not** a full table
and must not be loaded by the original fixed-size Fortran reader.

## File quantities

Our headerless ASCII file contains two consecutive blocks, each with 108,741
records:

| Block | Columns |
| --- | --- |
| Free energy | `F, F_d, F_T, F_dd, F_TT, F_dT, F_ddT, F_dTT, F_ddTT` |
| Total particle density | `N, N_d, N_T, N_dT`, where `N = n_electron + n_positron` |

These are the first and fourth blocks of the original file, retaining their
column order and numeric formatting. The reduced file is not a drop-in input
for the original Fortran reader, which expects all four blocks.

If `f(n,T)` denotes mathlib's Helmholtz free-energy density, the first block
stores `F(d,T) = f(N_A*d,T)/d`, in erg/g. At a physical electron fraction `Ye`,
the specific free energy is `Ye*F`. Thus

\[
P=d^2F_d,\qquad s=-Y_eF_T,\qquad u=Y_e(F-TF_T),
\qquad \mu=\frac{F+dF_d}{N_A}.
\]

The chemical potential and energy zero exclude the net-electron rest energy.
The electron energy is kinetic; the positron energy includes its kinetic
energy plus twice its rest energy. The degeneracy parameter is obtained as
`eta = mu_kinetic/(k_B*T)`.

## Matching the historical constants

The reference archive uses a historical constant set, preserved in
`physical_constants::timmes`. The general EOS retains the current constants.
The table sampler rescales inputs and outputs using the exact dimensional
scales `(m_e*c/h)^3`, `m_e*c^2`, and `k_B*T/(m_e*c^2)`. This evaluates the same
dimensionless gas with the reference constants, without duplicating the EOS
or changing the defaults of other callers. Derivatives include the associated
chain-rule factors.

The source constants are `N_A=6.0221417930e23`, `m_e=9.1093821545e-28`,
`c=2.99792458e10`, `h=6.6260689633e-27`, and `k_B=1.380650424e-16`, in CGS.

## Reference and interpretation

The reference is the [Helmholtz archive distributed by F. X. Timmes](https://cococubed.com/codes/eos/helmholtz.tbz),
linked from [his EOS page](https://cococubed.com/code_pages/eos.shtml).
Its `helm_table.dat` has 60,242,514 bytes and SHA-256
`c9a57c26c6fd2b2b378b9d5295ca1214022f6fec6289d038b47bf8c8938881a1`.
The related [analytic EOS archive](https://cococubed.com/codes/eos/timmes.tbz)
establishes the energy convention and historical constants.

The comparison distinguishes agreement in primary values from agreement in
small derivatives. Section 2.2 of [Timmes and Swesty (2000)](https://www.pas.rochester.edu/~yishengtu/research_files/EOS_reference/HELM_Timmes_2000_ApJS_126_501.pdf)
describes numerical differentiation for the mixed third and fourth
derivatives. The distributed file contains cancellation noise and exact
zeros in some of these entries. Reproducing its grid and definitions does not
mean reproducing numerical noise or guaranteeing identical floating-point
values. The mathlib sampler obtains derivatives analytically through
automatic differentiation and the implicit neutrality equation.

## Generated file and measured checks

The complete generated file is `build/helm_table_mathlib.dat`: 108,741 points,
217,482 records, and 37,189,422 bytes. Its SHA-256 is
`0cd5c2a85dae3725adebd9fc680d03faee951cd9ebe427a4e62c77a1fd61f32a`.
All 13 fields are finite at every point. Nodal pressure, energy, and heat
capacity are positive, and total particle density is at least net density
within binary64 rounding. This checks nodes, not interpolation between them.

The complete comparison is in `build/timmes_comparison.json` and its readable
companion `.txt`. Maximum relative differences from the distributed reference
are `1.90e-12` for F, `1.37e-13` for F_d, and `1.43e-13` for total particle
density. Some small thermal derivatives and mixed higher derivatives differ
substantially. Agreement with the historical file is not an accuracy test for
those entries; consult the independent limiting-case and scalar-quadrature
tests as well.

Three dilute pair-onset points independently check the largest mixed-column
disagreements. A relativistic Maxwell-Boltzmann calculation using the exact
Bessel K2 function, including the leading Fermi correction, agrees with the
generated table to `1.52e-14` relatively across all 13 fields at these points.
The 70- and 90-digit evaluations agree in all 60 reported digits. Maximum
occupation fugacity is `1.57e-13`, so omitted dilute-series terms are negligible
for this comparison. For example, at `d=1e-12`, `T=10^8.2`, both the independent
calculation and our table give `F_ddTT=-3.152694158068414e27`; the distributed
reference has `+2.08031909e28`. This verifies these selected discrepancies,
not every mixed entry. Reproduce with `tests/physics/check_timmes_pair_onset.py`;
the reports are `build/timmes_pair_onset_oracle70.json` and
`build/timmes_pair_onset_oracle90.json`.

Removing the auxiliary tables leaves a numerical limitation in the original
specific-free-energy representation. In the pair-dominated regime,
`P_d = 2*d*F_d + d*d*F_dd` and `mu = (F+d*F_d)/N_A` subtract large terms.
The full nodal audit finds 26,510 susceptibilities unresolved at a conservative
binary64 rounding scale. Negative reconstructed susceptibilities and total
chemical potentials all lie within that scale. These combinations must not be
treated as accurate merely because their individual inputs are accurate.
`build/timmes_nodal_audit.json` records the counts and rounding criterion.

A separate cold test uses `d=1660539.0671738468`, `T=1005`, `Ye=1`:

| Evaluation | Entropy (erg/g/K) | Heat capacity (erg/g/K) |
| --- | ---: | ---: |
| Direct gas | 151.818629 | 151.818629 |
| Generated coefficients, original binary64 Fortran interpolation | 153.873039 | 82.622314 |
| Same generated coefficients, independent 60-digit interpolation | 151.820872 | 152.681222 |

The high-precision evaluation isolates much of the arithmetic cancellation,
but its heat capacity still differs by 0.568%. The remaining discrepancy
includes stored-data and interpolation error; raising evaluation precision
cannot recover information already lost in the stored total free energy.
This is a single electron/positron-component probe, not a full-grid error
bound or a statement about the total stellar EOS. The original Fortran reader
was supplied a temporary compatibility fixture containing its two omitted
auxiliary blocks; all quantities above come exclusively from the generated
free-energy block. The public file remains two blocks.
Details are in `build/timmes_cold_fortran_comparison.json`.

## Extending to lower temperatures

The ideal electron/positron gas has a well-defined zero-temperature limit.
The 1000 K lower bound belongs to this particular grid, not to the gas model.
At fixed positive net density in the degenerate regime, the thermal free
energy is of order T squared. Its small size relative to the cold energy can
make interpolation of the total free energy inaccurate for entropy and heat
capacity, even when the tabulated derivatives themselves are accurate.

A cold extension can retain the analytic zero-temperature term
and interpolate a separately evaluated thermal remainder:

\[
f(n,T)=f_0(n)+T^2g(n,T),\qquad
s_V=-2Tg-T^2g_T,\qquad
c_V=-T\left(2g+4Tg_T+T^2g_{TT}\right).
\]

Here all three quantities are per unit volume, and the temperature derivatives
hold net density fixed. Evaluate the remainder directly with a Fermi-surface
integral or a controlled Sommerfeld expansion; subtracting two rounded total
energies and dividing by T squared would lose the precision we need to retain.
An explicit T=0 branch supplies the cold pressure and energy and zero entropy
and heat capacity. The transition to the finite-temperature representation
must preserve the derivatives required by the interpolation.

The separate [cold bridge](electron_positron_cold_bridge.md) now implements
this approach, additionally separating the quadratic term to preserve small
third thermal derivatives. It covers a restricted degenerate domain through
2000 K by default and does not modify or automatically join the generated
Timmes-grid file. Lower-temperature rows alone would not cure this numerical
conditioning problem. A complete stellar-matter EOS may also need ionic,
Coulomb, and ionization contributions in addition to this ideal gas component.
