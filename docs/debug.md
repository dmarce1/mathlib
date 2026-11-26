# Debug expectations

Include `<mathlib/debug.hpp>` or `<mathlib/mathlib.hpp>`. These global macros
retain the names and behavior of the OctoTiger helpers:

| Macro | Debug condition |
| --- | --- |
| `expectPositive(v)` | `v > 0` |
| `expectNegative(v)` | `v < 0` |
| `expectNonPositive(v)` | `v <= 0` |
| `expectNonNegative(v)` | `v >= 0` |
| `expectNonZero(v)` | `v != 0` |
| `expectRange(a, v, b)` | `a <= v && v <= b` (inclusive) |

```cpp
#include <cmath>

#include <mathlib/debug.hpp>

double speed(double energy, double mass) {
    return std::sqrt(expectNonNegative(2.0 * energy / expectPositive(mass)));
}

constexpr int index = expectRange(0, 3, 7);
```

Without `NDEBUG`, each supplied argument is evaluated once. The macro returns
the checked value by value, or throws `std::runtime_error` with the failed
condition, values, and the caller's file and line. Range arguments follow normal
function-argument evaluation rules; their evaluation order is unspecified.
Successful checks can be used in constant expressions. Values must support the
corresponding comparisons, copying, and stream insertion for diagnostics.
Typical numeric inputs such as `int`, `unsigned`, `long long`, `float`, `double`,
and `long double` are supported.

With `NDEBUG` defined before inclusion, every macro expands to `(v)`, preserving
its type and value category. Range bounds are neither evaluated nor required to
be valid expressions. Avoid relying on bound side effects or on debug checks
for input validation that must also occur in release builds.

These checks enforce sign or range, not finiteness. NaNs fail the sign and range
checks but pass `expectNonZero`, matching the donor's `v == 0` failure test.
Infinities pass whenever the stated comparison allows them. Both signs of zero
fail the strictly positive, strictly negative, and nonzero checks.

Debug checking is a host API: diagnostics use C++ streams and exceptions. No
CUDA device checking is provided. Source and adaptations are recorded in
[provenance/debug.json](../provenance/debug.json).
