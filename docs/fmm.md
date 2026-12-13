# Generating FMM kernels

Run the generator once per expansion degree. This example emits the Cartesian
operators and the directional plane-wave operators for local degree 6 and
multipole degree 5.

```sh
python3 tools/generate_fmm.py --degree 6 --plane-wave --no-format --output-dir build/fmm6
```

Add the output directory and mathlib's `include/` directory to the C++ include
path. The installed generator is under `share/mathlib/tools/`. Give each
configuration its own output directory and use the same generated headers in
all translation units of a program. The generated types encode the configuration
in their layout. Repeat the generating command with `--check` to verify the
files. Python 3.9 or newer suffices with `--no-format`. Formatted output also
uses `clang-format`. Degrees 2 through 8 are supported.

## Cartesian and plane-wave M2L

The Cartesian generator emits P2M, M2M, M2L, L2L, L2P, M2P and P2L, plus the
periodic Ewald operators. The optional plane-wave path implements the
Greengard–Rokhlin exponential translation for the three-dimensional
free-space Green function. Both paths use CosmicTiger's gravitational sign
convention, with potential `-mass/r` and acceleration equal to its negative
gradient. [Greengard and Rokhlin (1997), §7](https://doi.org/10.1017/S0962492900002725)

`cartesian_tracefree.hpp` exposes the free-space operators. Include
`cartesian_tracefree/ewald_green.hpp` and `cartesian_tracefree/ewald_m2l.hpp`
for the periodic correction in unit-box coordinates. A separate
`--target cosmictiger` mode emits the donor's split scalar, SIMD and CUDA
sources for use with CosmicTiger.

```cpp
#include "cartesian_tracefree.hpp"
#include "plane_wave.hpp"

namespace cart = mathlib::fmm::cartesian;
namespace pw = mathlib::fmm::plane_wave;

cart::Expansion<double> translate_box(cart::Multipole<double> const &source,
    cart::Vector3<double> const &target_minus_source, double source_scale,
    double target_scale, double wave_scale) {
    auto const direction = pw::choose_direction(target_minus_source);
    auto const outgoing = pw::multipole_to_wave(source, direction, source_scale, wave_scale);
    auto const diagonal = pw::translation(direction, target_minus_source, wave_scale);
    pw::Bands<double> incoming{};
    pw::translate_add(incoming, outgoing, diagonal);
    cart::Expansion<double> local{};
    pw::wave_to_local(local, incoming, direction, target_scale, wave_scale);
    return local;
}
```

For an interaction list, form the outgoing expansion once per source box and
signed direction. Reuse a diagonal for all pairs with the same center offset,
direction and wave scale. Accumulate into one incoming expansion per target
box and direction, then convert each occupied direction into the same local
expansion.

The input moments are moments of the dimensionless source offset
`(particle - source_center) / source_scale`. The output holds raw derivatives
of the potential multiplied by `target_scale` to the derivative's degree.
For ordinary physical coordinates set both scales to one. The wave scale is a
separate, positive length shared by all stages. A practical choice for
same-level interaction lists with axial offsets of two or three box widths
is three box widths. Choose the signed dominant axis of the center displacement
so the exponential decays in that direction.

For each radial node and azimuth the translation multiplies the outgoing
amplitude by `exp(q · (target_center - source_center))`. In the rotated frame,
`q = (i cos θ, i sin θ, -1) λ / wave_scale`. Opposite azimuths are conjugates
for real source data, so one half of the angular samples suffices. The radial
integral uses Gauss–Laguerre quadrature and the angular integral uses the
periodic trapezoidal rule. The options `--radial-nodes` and `--angular-nodes`
control these approximations independently. At degree `p` their defaults
are `32 + 4p` radial nodes and `64 + 8p` azimuths. Each wave buffer or
diagonal occupies `radial_nodes × angular_nodes × sizeof(Real)` bytes.
`operation_counts.json` records the number of stored modes and the arithmetic
count for applying a precomputed diagonal.
Accuracy depends on the degree, the displacement divided by the wave scale,
and the requested derivatives.
[Beatson and Greengard, §5.4](https://math.nyu.edu/~greengar/shortcourse_fmm.pdf)

At requested degree `p` the Cartesian M2L retains terms with source rank
`n < p` and local rank `k ≤ p - n`. The plane-wave translation retains the
full product `0 ≤ n < p`, `0 ≤ k ≤ p`. Coefficient comparisons between the
operators therefore agree to quadrature accuracy on their common terms.
