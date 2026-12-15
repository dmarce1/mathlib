# Extraction provenance

The JSON manifests record source snapshots used by mathlib. The
[Boost Software License 1.0](../LICENSE) covers mathlib. Source notices
describe the original files at the time of extraction.

* [algebra.json](algebra.json): Euler scalar/vector/matrix/eigensystem/Dual and
  tests, CosmicTiger ancestry, and FMMGR Taylor operation reconciliation.
* [combinatorics.json](combinatorics.json): DG/FMMGR counting and common
  multi-index utilities, with checked integer arithmetic adaptations.
* [dg.json](dg.json): the standalone local DG mathematical kernels and ODE graph.
* [numeric.json](numeric.json): local adaptive integration and interpolation
  donors plus pinned GitHub astrolib/libeos source files.
* [riemann.json](riemann.json): supplied Euler state, exact/Roe solver and
  wave-speed headers, plus new HLL/HLLC implementations added after the first batch.
* [debug.json](debug.json): OctoTiger's six value-returning debug expectation
  macros, adapted to standalone standard C++.
* [tensor.json](tensor.json) records the tensor working files, their astrolib
  ancestry and the integration with fixed matrices and vectors.

A Git revision identifies a repository baseline, not necessarily an uncommitted
source file. File SHA256 values identify the working contents actually read.
Where no repository metadata was available, the revision is null with an
explanation. The completed Euler Dual implementation was untracked at
extraction time and is therefore identified by its file hashes.

Adaptations include namespace/include/macro isolation, removal of application
dependencies, explicit API contracts, and corrections supported by regression
tests. New common utilities and algorithms are identified as such. No donor
repository was edited or committed as part of this extraction.

`snapshot.json` records the final destination files and hashes of this batch.
These identify the delivered snapshot; later library changes naturally change
the hashes. The source hashes remain historical extraction evidence.
