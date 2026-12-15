# Source and license notices

Mathlib is distributed under the [Boost Software License, Version 1.0](LICENSE)
(SPDX identifier `BSL-1.0`). This covers the library, tests, examples, build
files and accompanying documentation. Existing copyright and attribution
notices are retained.

The [provenance manifests](provenance/README.md) record the sources as they
were found, including any missing per-file notices. The author's contributions
to mathlib, including adaptations of his own earlier work, are distributed
here under the Boost Software License.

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

The tensor headers, tests and compile probe adapt Dominic C. Marcello's
tensor implementation, including its astrolib index expressions. See
[provenance/tensor.json](provenance/tensor.json) for the working-file hashes.

The Riemann state, exact/Roe solver and wave-speed headers derive from the
user-supplied `riemann/include/state.hpp` and `riemann/include/riemann.hpp`,
whose author notice is `dmarce1` (Dominic C. Marcello). The supplied files and
donor directory contain no license notice. Their hashes and the independently
implemented HLL/HLLC additions are recorded in [provenance/riemann.json](provenance/riemann.json).

External libraries and data sources retain their own terms. The periodic
table header credits CIAAW and NUBASE2020 for atomic weights and isotope
mass numbers. The numerical tests use standalone executables.

`include/mathlib/debug.hpp` adapts the expectation macros in OctoTiger's
`octotiger/math/Debug.hpp`, whose author notice is `dmarce1`. OctoTiger distributes
that source under the Boost Software License 1.0, retained in
[licenses/BOOST_1_0.txt](licenses/BOOST_1_0.txt). The source revision and adaptations
are recorded in [provenance/debug.json](provenance/debug.json).

`include/mathlib/mpfr_float.hpp` adapts Dominic C. Marcello's `hiprec_real`
from [simd/include/hiprec.hpp](https://github.com/dmarce1/simd/blob/dc85446d2a7de89c366c54abb6a024aed13eafc5/include/hiprec.hpp).
The donor header identifies the author and contains no license notice.
GNU MPFR and GMP are external dependencies of this optional component.

The Cartesian FMM code generator in `tools/generate_fmm.py`, `tools/cartesian/`
and `tools/fmm/{constants,sources}.py` derives from Dominic C. Marcello's
CosmicTiger revision `62522bf3d9bdf7c77ceccef51226c3263fbb14a3`. The donor
identifies the earlier Cartesian generator revision in `dmarce1/experimental`
as `7ba8f1829fdede7348a1418b7cb36c0e7a955302`. The imported code retains the
Boost Software License 1.0 and the donor notice for generated kernels.
[CosmicTiger source](https://github.com/dmarce1/cosmictiger/tree/62522bf3d9bdf7c77ceccef51226c3263fbb14a3/tools)
· [License](licenses/BOOST_1_0.txt)
