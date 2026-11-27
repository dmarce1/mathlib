# Periodic element data

`<mathlib/physics/periodic_table.hpp>` provides `mathlib::physics::Element` and
`mathlib::physics::PeriodicTable`. The header is also included by
`<mathlib/physics.hpp>`.

```cpp
using mathlib::physics::PeriodicTable;
constexpr auto carbon = PeriodicTable::find("CARBON");
static_assert(carbon->atomicNumber == 6);
static_assert(carbon == PeriodicTable::find("c"));
static_assert(carbon == PeriodicTable::find(6U));
```

`find` returns a pointer into immutable static storage, or `nullptr` for an
unknown element. Name and symbol matching is exact except for ASCII case;
whitespace and isotope suffixes are not accepted. The aliases `aluminum`,
`cesium`, and `sulphur` are also recognized. `elements()` returns a constexpr
array of all 118 elements in atomic-number order. Each element contains
`atomicNumber`, `symbol`, `name`, `atomicMass`, and `isMassNumber`.

For elements with standard atomic weights, `atomicMass` is the nominal mean
atomic mass in unified atomic mass units (u), numerically equal to the abridged
standard atomic weight. Values are from the
[CIAAW Abridged Standard Atomic Weights 2024](https://ciaaw.org/abridged-atomic-weights.htm),
including the 2024 updates. Uncertainties and natural isotopic variation are not
represented; this table does not describe an arbitrary isotope composition.

For the remaining 34 elements, `isMassNumber` is true and `atomicMass` contains
an integer representative isotope mass number. This is an approximation to an
atomic mass in u, not a standard atomic weight or measured isotope mass.
The representative is the first isotope listed in the
[CIAAW radioactive-element table](https://ciaaw.org/radioactive-elements.htm)
(updated 29 March 2022, based on NUBASE2020). Some elements have several listed
candidates; choosing the first is deterministic and does not assert that its
half-life is uniquely longest. For example, technetium uses 97. Applications
requiring isotope-resolved masses should supply those separately.
