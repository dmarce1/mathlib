# Tensor compile times

The [compile probe](../benchmarks/tensor_compile.cpp) uses
`<mathlib/tensor/core.hpp>` to measure the cost of the tensor expression and
symmetry machinery alone. Each case runs three fresh compiler processes on
Sagan, an AMD Ryzen 9 3900X, pinned to CPU 11. Values are the median elapsed
time and the largest peak resident set size, rounded to the nearest MiB.
Measurements were taken on December 14, 2026 with the default compiler
constant-evaluation limits.

| Four-dimensional case | Stored values | GCC 15.2 | Clang 21.1.8 |
| --- | ---: | ---: | ---: |
| Include header and declare a type | — | 0.37 s, 103 MiB | 0.64 s, 128 MiB |
| Riemann | 20 | 0.68 s, 150 MiB | 0.99 s, 136 MiB |
| Weyl | 10 | 0.85 s, 172 MiB | 1.39 s, 136 MiB |
| Antisymmetric in first pair only | 96 | 2.50 s, 368 MiB | 2.48 s, 138 MiB |

The three projections each instantiate the storage layout, project a dense
rank-four input, and read one component at runtime indices. The two curvature
layouts start with 21 independent entries of a symmetric matrix on bivectors.
The general single-pair case starts with 256 coordinates. This accounts for
the higher compile cost of that simpler identity. Larger dimensions, ranks
or custom sums can still reach the compiler's constant-evaluation limit.

## Reproduce

From the source root, run the following on a single available CPU. GNU time
prints seconds and peak resident memory in KiB. Each invocation stops after
object generation.

```sh
for rep in 1 2 3; do
    for compiler in g++ clang++-21; do
        for kind in HEADER RIEMANN WEYL PAIR; do
            /usr/bin/time -f "$compiler $kind %e %M" \
                "$compiler" -std=c++23 -O2 -DNDEBUG -DBENCH_"$kind" -Iinclude \
                -c benchmarks/tensor_compile.cpp -o /dev/null
        done
    done
done
```
