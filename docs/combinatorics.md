# Combinatorics and multi-indices

`mathlib/combinatorics.hpp` exposes constexpr `factorial`, `doubleFactorial`,
`binomial`, `multinomial`, `integerPower` and `parity`. Counts use `size_t`;
unrepresentable results throw `std::overflow_error` (and therefore reject a
constant expression). `binomial(n,k)` returns zero for `k>n`. The conventions
are `0!=1`, `(-1)!!=0!!=1` and `0^0=1`. Negative double factorial arguments
below -1 throw `std::invalid_argument`. `multinomial` accepts an array of
nonnegative category counts.

The binomial recurrence comes from the DG/FMMGR counting utilities, with
integer cancellation before multiplication. It accepts representable results
whose naive multiplication intermediate overflows, such as C(67,33) on a
64-bit platform. These are exact integer utilities, not floating-point gamma
functions or arbitrary-precision integer arithmetic.

`mathlib/multi_index.hpp` supplies `MultiIndex<D>` (`std::array<size_t,D>`),
`totalDegree`, `multiFactorial`, `multiBinomial`, and
`MultiIndexSet<D,P,IndexDegree::Total>` or `IndexDegree::Tensor`:

* Total: sum of exponents <= P, with C(P+D,D) entries.
* Tensor: every exponent <= P, with (P+1)^D entries.
* `contains(alpha)`, `rank(alpha)`, `unrank(i)`, and `indices()` are constexpr.
* Rank is lexicographic, with the final axis fastest. Invalid ranks or exponent
  vectors throw `std::out_of_range`. Zero dimensions have one empty index.

The public set follows DG's ordering: its order P corresponds to DG
`modeCount=P+1`. Euler AD preserves its own coefficient layout: total-degree
jets are graded and tensor jets put axis zero fastest. FMMGR's old graded
order is different again. Transfer coefficients by exponent vector and by
their derivative/Taylor meaning, never by a blind flat copy. `AutoExpand::MultiIndex`
is a fixed `Vector<int,D>`; construct it component by component when bridging
to the array-based public utility. `autoExpandCast` handles transfers among AutoExpand
degree/order/storage policies directly.

These checked utilities are host constexpr APIs. The host/device AutoExpand kernels
retain their own bounded counting implementation to avoid device exceptions.
