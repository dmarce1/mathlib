#pragma once

#include <cmath>
#include <concepts>
#include <limits>
#include <ostream>

#include "mathlib/dg/simdVector.hpp"
#include <mathlib/format.hpp>

namespace mathlib::dg {

/// Neumaier compensated summation, independently in each SIMD lane when Value
/// is a SimdVector. Compensation improves addition accuracy, not exponent range;
/// scale terms first when their magnitudes could overflow the accumulator.
/// Compile without reassociation/fast-math, which can erase the correction.
template <typename Value> class CompensatedSum {
  public:
    constexpr void reset(Value value = Value(0)) {
        sum_ = value;
        correction_ = Value(0);
    }

    constexpr void add(Value const &value) {
        auto const next = sum_ + value;
        using std::abs;
        if constexpr (std::floating_point<Value>) {
            if (std::isfinite(next)) {
                correction_ += abs(sum_) >= abs(value) ? (sum_ - next) + value : (value - next) + sum_;
            } else {
                // Retain an overflow/nonfinite result for the caller's checks,
                // rather than creating NaN from inf-inf in the correction.
                correction_ = Value(0);
            }
        } else {
            using Scalar = typename Value::value_type;
            auto const finite = abs(next) <= Value(std::numeric_limits<Scalar>::max());
            auto const error = mathlib::dg::select(abs(sum_) >= abs(value), (sum_ - next) + value, (value - next) + sum_);
            correction_ = mathlib::dg::select(finite, correction_ + error, Value(0));
        }
        sum_ = next;
    }

    constexpr Value value() const { return sum_ + correction_; }

    /// Keep both parts when merging accumulators: rounding value() before a
    /// later cancellation could discard the very correction being preserved.
    constexpr Value mainSum() const { return sum_; }
    constexpr Value correction() const { return correction_; }

  private:
    Value sum_ = Value(0);
    Value correction_ = Value(0);
};

template <typename Value>
std::ostream &operator<<(std::ostream &stream, CompensatedSum<Value> const &sum) {
    stream << "CompensatedSum{main=";
    mathlib::detail::writeValue(stream, sum.mainSum());
    stream << ", correction=";
    mathlib::detail::writeValue(stream, sum.correction());
    stream << ", value=";
    mathlib::detail::writeValue(stream, sum.value());
    return stream << '}';
}

} // namespace mathlib::dg
