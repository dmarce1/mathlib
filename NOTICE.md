# Source and license notices

This first extraction preserves the source ownership and license information
that accompanied the imported material. It does not assign a new license to
all of mathlib or infer a license where a donor did not provide one.

`include/mathlib/vector.hpp` and `include/mathlib/matrix.hpp` derive from
CosmicTiger through Euler:

> Copyright (C) 2026 Dominic C. Marcello
>
> Distributed under the Boost Software License, Version 1.0.

The complete license is in [licenses/BOOST_1_0.txt](licenses/BOOST_1_0.txt).
The original CosmicTiger import was commit
`e6a2c1ed67986d1a5e2b50600d8335bb97677f4c`; mathlib uses the later Euler working
files identified in [provenance/algebra.json](provenance/algebra.json).
Original notices remain in the affected headers.

The log-coordinate interpolation component of `include/mathlib/interpolation.hpp`
also retains CosmicTiger's copyright (C) 2021 Dominic C. Marcello and Boost
Software License 1.0 notice. The libeos-derived tensor interpolation in that
header is identified separately in its source notice and numeric manifest.

The remaining mathematical modules are adapted from the user's source
projects or are integration work for this extraction. Their source records,
per-file notices and license findings are in the provenance manifests. The
absence of a per-file or repository license notice is recorded as such, not
treated as permission to relabel that material under the Boost license.

The Riemann state, exact/Roe solver and wave-speed headers derive from the
user-supplied `riemann/include/state.hpp` and `riemann/include/riemann.hpp`,
whose author notice is `dmarce1` (Dominic C. Marcello). The supplied files and
donor directory contain no license notice. Their hashes and the independently
implemented HLL/HLLC additions are recorded in [provenance/riemann.json](provenance/riemann.json).

External libraries, application runtimes, datasets, and vendored test frameworks
were not copied into this extraction. The numerical tests use standalone
executables instead of a bundled testing framework.

`include/mathlib/debug.hpp` adapts the expectation macros in OctoTiger's
`octotiger/math/Debug.hpp`, whose author notice is `dmarce1`. OctoTiger distributes
that source under the Boost Software License 1.0, retained in
[licenses/BOOST_1_0.txt](licenses/BOOST_1_0.txt). The source revision and adaptations
are recorded in [provenance/debug.json](provenance/debug.json).

`include/mathlib/constexpr_expression.hpp` imports the standalone C++20
adaptation of CosmicTiger's spherical FMM expression optimizer from December
8, 2026. It retains Dominic C. Marcello's 2026 copyright and the Boost Software
License 1.0. The CosmicTiger donor revision is
`33bb7063519bd33c4ec6e0207e472ec7cd232e05`. The standalone source header's
SHA-256 is `0c6999f555ddaebb344c7d08895351924c97a8ca40fc2116c9ac2c18945e9491`.
