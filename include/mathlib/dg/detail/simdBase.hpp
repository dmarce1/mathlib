#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stddef.h>
#include <stdexcept>
#include <type_traits>

#include "mathlib/dg/compiler.hpp"

// These are advisory vectorization hints. Scalar libm calls, short batches,
// and sanitizer instrumentation may legitimately prevent the transformation.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace mathlib::dg {

template <typename T>
concept SimdElement =
    std::same_as<T, float> || std::same_as<T, double> ||
    (std::integral<T> && !std::same_as<T, bool> && (sizeof(T) == 4 || sizeof(T) == 8) && !std::is_const_v<T> && !std::is_volatile_v<T>);

namespace simd {

// Zero selects a compiler-target-sized chunk. A positive count provides an
// explicitly sized portable batch, independent of the physical SIMD width.
template <size_t lanes = 0> struct Loop {};
using Generic = Loop<>;
struct Avx {};
struct Avx2 {};

#if defined(__AVX2__)
using Native = Avx2;
#elif defined(__AVX__)
using Native = Avx;
#else
using Native = Generic;
#endif

namespace detail {

template <SimdElement T, typename Backend> struct Ops {
    static_assert(!std::same_as<T, T>, "SIMD backend unavailable: enable its ISA in compiler flags or use simd::Generic");
};

template <SimdElement T> using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <SimdElement T> constexpr T fromBits(Bits<T> value) { return std::bit_cast<T>(value); }

template <SimdElement T> constexpr Bits<T> toBits(T value) { return std::bit_cast<Bits<T>>(value); }

template <SimdElement T> constexpr T scalarAdd(T a, T b) {
    if constexpr (std::integral<T>) {
        return fromBits<T>(toBits(a) + toBits(b));
    } else {
        return a + b;
    }
}

template <SimdElement T> constexpr T scalarSub(T a, T b) {
    if constexpr (std::integral<T>) {
        return fromBits<T>(toBits(a) - toBits(b));
    } else {
        return a - b;
    }
}

template <SimdElement T> constexpr T scalarMul(T a, T b) {
    if constexpr (std::integral<T>) {
        return fromBits<T>(toBits(a) * toBits(b));
    } else {
        return a * b;
    }
}

template <SimdElement T>
inline constexpr size_t genericSize =
#if defined(__AVX2__)
    32 / sizeof(T);
#elif defined(__AVX__)
    (std::floating_point<T> ? 32 : 16) / sizeof(T);
#else
    16 / sizeof(T);
#endif

template <SimdElement T, size_t lanes> struct Ops<T, Loop<lanes>> {
    static constexpr size_t size = lanes == 0 ? genericSize<T> : lanes;
    static constexpr size_t alignment = alignof(T);
    using Storage = std::array<T, size>;

    template <typename Function> static Storage map(Storage const &a, Function function) {
        Storage result;
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < size; ++lane) {
            result[lane] = function(a[lane]);
        }
        return result;
    }

    template <typename Function> static Storage zip(Storage const &a, Storage const &b, Function function) {
        Storage result;
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < size; ++lane) {
            result[lane] = function(a[lane], b[lane]);
        }
        return result;
    }

    static Storage broadcast(T value) {
        Storage result;
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < size; ++lane) {
            result[lane] = value;
        }
        return result;
    }

    static Storage load(T const *source) {
        Storage result;
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < size; ++lane) {
            result[lane] = source[lane];
        }
        return result;
    }

    static void store(T *destination, Storage const &value) {
        // No alias promise: a source and destination may be identical.
        for (size_t lane = 0; lane < size; ++lane) {
            destination[lane] = value[lane];
        }
    }

    static Storage add(Storage const &a, Storage const &b) { return zip(a, b, scalarAdd<T>); }
    static Storage sub(Storage const &a, Storage const &b) { return zip(a, b, scalarSub<T>); }
    static Storage mul(Storage const &a, Storage const &b) { return zip(a, b, scalarMul<T>); }

    static Storage div(Storage const &a, Storage const &b) {
        if constexpr (std::integral<T>) {
            for (size_t lane = 0; lane < size; ++lane) {
                if (b[lane] == 0) {
                    throw std::domain_error("SIMD integer division by zero");
                }
            }
        }
        return zip(a, b, [](T x, T y) {
            if constexpr (std::signed_integral<T>) {
                if (x == std::numeric_limits<T>::min() && y == T(-1)) {
                    return x;
                }
            }
            return T(x / y);
        });
    }

    static Storage neg(Storage const &a) {
        return map(a, [](T x) {
            if constexpr (std::integral<T>) {
                return scalarSub(T(0), x);
            } else {
                return -x;
            }
        });
    }

    static Storage bitAnd(Storage const &a, Storage const &b) {
        return zip(a, b, [](T x, T y) { return fromBits<T>(toBits(x) & toBits(y)); });
    }
    static Storage bitOr(Storage const &a, Storage const &b) {
        return zip(a, b, [](T x, T y) { return fromBits<T>(toBits(x) | toBits(y)); });
    }
    static Storage bitXor(Storage const &a, Storage const &b) {
        return zip(a, b, [](T x, T y) { return fromBits<T>(toBits(x) ^ toBits(y)); });
    }
    static Storage bitNot(Storage const &a) {
        return map(a, [](T x) { return fromBits<T>(~toBits(x)); });
    }

    static T maskLane(bool value) { return fromBits<T>(value ? ~Bits<T>(0) : Bits<T>(0)); }
    static Storage mask(bool value) { return broadcast(maskLane(value)); }

    template <typename Predicate> static Storage compare(Storage const &a, Storage const &b, Predicate predicate) {
        return zip(a, b, [predicate](T x, T y) { return maskLane(predicate(x, y)); });
    }
    static Storage eq(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x == y; });
    }
    static Storage ne(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x != y; });
    }
    static Storage lt(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x < y; });
    }
    static Storage le(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x <= y; });
    }
    static Storage gt(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x > y; });
    }
    static Storage ge(Storage const &a, Storage const &b) {
        return compare(a, b, [](T x, T y) { return x >= y; });
    }

    static Storage select(Storage const &maskValue, Storage const &yes, Storage const &no) {
        Storage result;
        MATHLIB_DG_IVDEP
        for (size_t lane = 0; lane < size; ++lane) {
            result[lane] = toBits(maskValue[lane]) != 0 ? yes[lane] : no[lane];
        }
        return result;
    }

    static Storage shiftLeft(Storage const &a, unsigned count)
        requires std::integral<T>
    {
        return map(a, [count](T x) { return count >= sizeof(T) * 8 ? T(0) : fromBits<T>(toBits(x) << count); });
    }
    static Storage shiftRight(Storage const &a, unsigned count)
        requires std::integral<T>
    {
        return map(a, [count](T x) {
            if (count >= sizeof(T) * 8) {
                if constexpr (std::signed_integral<T>) {
                    return x < 0 ? T(-1) : T(0);
                } else {
                    return T(0);
                }
            }
            // C++20 defines arithmetic right shift of signed integers.
            return T(x >> count);
        });
    }

    static Storage sqrt(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::sqrt(x); });
    }
    static Storage exp(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::exp(x); });
    }
    static Storage log(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::log(x); });
    }
    static Storage log10(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::log10(x); });
    }
    static Storage sin(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::sin(x); });
    }
    static Storage cos(Storage const &a)
        requires std::floating_point<T>
    {
        return map(a, [](T x) { return std::cos(x); });
    }
    static Storage pow(Storage const &a, Storage const &b)
        requires std::floating_point<T>
    {
        return zip(a, b, [](T x, T y) { return std::pow(x, y); });
    }
    static Storage hypot(Storage const &a, Storage const &b)
        requires std::floating_point<T>
    {
        return zip(a, b, [](T x, T y) { return std::hypot(x, y); });
    }
};

} // namespace detail
} // namespace simd
} // namespace mathlib::dg

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
