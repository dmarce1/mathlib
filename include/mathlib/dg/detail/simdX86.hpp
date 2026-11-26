#pragma once

#include <bit>
#include <cstdint>
#include <limits>
#include <stddef.h>
#include <type_traits>

#if defined(__AVX__)
#include <immintrin.h>
#endif

#include "mathlib/dg/detail/simdBase.hpp"

#if defined(__AVX__)

namespace mathlib::dg::simd::detail {

template <> struct Ops<float, Avx> {
    using Storage = __m256;
    static constexpr size_t size = 8;
    static constexpr size_t alignment = 32;

    static Storage broadcast(float value) { return _mm256_set1_ps(value); }
    static Storage load(float const *values) { return _mm256_loadu_ps(values); }
    static void store(float *values, Storage value) { _mm256_storeu_ps(values, value); }
    static Storage add(Storage a, Storage b) { return _mm256_add_ps(a, b); }
    static Storage sub(Storage a, Storage b) { return _mm256_sub_ps(a, b); }
    static Storage mul(Storage a, Storage b) { return _mm256_mul_ps(a, b); }
#if defined(__FMA__)
    static Storage fma(Storage a, Storage b, Storage c) { return _mm256_fmadd_ps(a, b, c); }
#endif
    static Storage div(Storage a, Storage b) { return _mm256_div_ps(a, b); }
    static Storage neg(Storage value) { return _mm256_xor_ps(value, broadcast(-0.0F)); }
    static Storage bitAnd(Storage a, Storage b) { return _mm256_and_ps(a, b); }
    static Storage bitOr(Storage a, Storage b) { return _mm256_or_ps(a, b); }
    static Storage bitXor(Storage a, Storage b) { return _mm256_xor_ps(a, b); }
    static Storage bitNot(Storage value) { return bitXor(value, mask(true)); }
    static Storage eq(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
    static Storage ne(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_NEQ_UQ); }
    static Storage lt(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static Storage le(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
    static Storage gt(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static Storage ge(Storage a, Storage b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
    static Storage mask(bool value) {
        Storage zero = _mm256_setzero_ps();
        return value ? eq(zero, zero) : zero;
    }
    static unsigned maskBits(Storage value) { return static_cast<unsigned>(_mm256_movemask_ps(value)); }
    static Storage select(Storage condition, Storage yes, Storage no) { return bitOr(bitAnd(condition, yes), _mm256_andnot_ps(condition, no)); }
    static Storage sqrt(Storage value) { return _mm256_sqrt_ps(value); }
};

template <> struct Ops<double, Avx> {
    using Storage = __m256d;
    static constexpr size_t size = 4;
    static constexpr size_t alignment = 32;

    static Storage broadcast(double value) { return _mm256_set1_pd(value); }
    static Storage load(double const *values) { return _mm256_loadu_pd(values); }
    static void store(double *values, Storage value) { _mm256_storeu_pd(values, value); }
    static Storage add(Storage a, Storage b) { return _mm256_add_pd(a, b); }
    static Storage sub(Storage a, Storage b) { return _mm256_sub_pd(a, b); }
    static Storage mul(Storage a, Storage b) { return _mm256_mul_pd(a, b); }
#if defined(__FMA__)
    static Storage fma(Storage a, Storage b, Storage c) { return _mm256_fmadd_pd(a, b, c); }
#endif
    static Storage div(Storage a, Storage b) { return _mm256_div_pd(a, b); }
    static Storage neg(Storage value) { return _mm256_xor_pd(value, broadcast(-0.0)); }
    static Storage bitAnd(Storage a, Storage b) { return _mm256_and_pd(a, b); }
    static Storage bitOr(Storage a, Storage b) { return _mm256_or_pd(a, b); }
    static Storage bitXor(Storage a, Storage b) { return _mm256_xor_pd(a, b); }
    static Storage bitNot(Storage value) { return bitXor(value, mask(true)); }
    static Storage eq(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_EQ_OQ); }
    static Storage ne(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_NEQ_UQ); }
    static Storage lt(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static Storage le(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_LE_OQ); }
    static Storage gt(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static Storage ge(Storage a, Storage b) { return _mm256_cmp_pd(a, b, _CMP_GE_OQ); }
    static Storage mask(bool value) {
        Storage zero = _mm256_setzero_pd();
        return value ? eq(zero, zero) : zero;
    }
    static unsigned maskBits(Storage value) { return static_cast<unsigned>(_mm256_movemask_pd(value)); }
    static Storage select(Storage condition, Storage yes, Storage no) { return bitOr(bitAnd(condition, yes), _mm256_andnot_pd(condition, no)); }
    static Storage sqrt(Storage value) { return _mm256_sqrt_pd(value); }
};

// AVX has no 256-bit packed integer arithmetic. Its integer backend uses one
// native 128-bit register, using only instructions enabled by AVX.
template <SimdElement T>
    requires std::is_integral_v<T>
struct Integer128 {
    using Storage = __m128i;
    static constexpr size_t size = 16 / sizeof(T);
    static constexpr size_t alignment = 16;

    static Storage broadcast(T value) {
        if constexpr (sizeof(T) == 4) {
            return _mm_set1_epi32(std::bit_cast<int32_t>(value));
        } else {
            return _mm_set1_epi64x(std::bit_cast<int64_t>(value));
        }
    }
    static Storage load(T const *values) { return _mm_loadu_si128(reinterpret_cast<__m128i const *>(values)); }
    static void store(T *values, Storage value) { _mm_storeu_si128(reinterpret_cast<__m128i *>(values), value); }
    static Storage add(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm_add_epi32(a, b);
        } else {
            return _mm_add_epi64(a, b);
        }
    }
    static Storage sub(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm_sub_epi32(a, b);
        } else {
            return _mm_sub_epi64(a, b);
        }
    }
    static Storage mul(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm_mullo_epi32(a, b);
        } else {
            // a*b mod 2^64 = aLo*bLo + ((aHi*bLo + aLo*bHi) << 32).
            Storage cross = _mm_add_epi64(_mm_mul_epu32(_mm_srli_epi64(a, 32), b), _mm_mul_epu32(a, _mm_srli_epi64(b, 32)));
            return _mm_add_epi64(_mm_mul_epu32(a, b), _mm_slli_epi64(cross, 32));
        }
    }
    static Storage bitAnd(Storage a, Storage b) { return _mm_and_si128(a, b); }
    static Storage bitOr(Storage a, Storage b) { return _mm_or_si128(a, b); }
    static Storage bitXor(Storage a, Storage b) { return _mm_xor_si128(a, b); }
    static Storage eq(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm_cmpeq_epi32(a, b);
        } else {
            return _mm_cmpeq_epi64(a, b);
        }
    }
    static Storage gt(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_unsigned_v<T>) {
                Storage sign = _mm_set1_epi32(std::numeric_limits<int32_t>::min());
                a = bitXor(a, sign);
                b = bitXor(b, sign);
            }
            return _mm_cmpgt_epi32(a, b);
        } else {
            if constexpr (std::is_unsigned_v<T>) {
                Storage sign = _mm_set1_epi64x(std::numeric_limits<int64_t>::min());
                a = bitXor(a, sign);
                b = bitXor(b, sign);
            }
            return _mm_cmpgt_epi64(a, b);
        }
    }
    static unsigned maskBits(Storage value) {
        if constexpr (sizeof(T) == 4) {
            return static_cast<unsigned>(_mm_movemask_ps(_mm_castsi128_ps(value)));
        } else {
            return static_cast<unsigned>(_mm_movemask_pd(_mm_castsi128_pd(value)));
        }
    }
    static Storage shiftLeft(Storage value, unsigned amount) {
        Storage count = _mm_cvtsi64_si128(static_cast<long long>(amount));
        if constexpr (sizeof(T) == 4) {
            return _mm_sll_epi32(value, count);
        } else {
            return _mm_sll_epi64(value, count);
        }
    }
    static Storage shiftRight(Storage value, unsigned amount) {
        Storage count = _mm_cvtsi64_si128(static_cast<long long>(amount));
        if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>) {
                return _mm_sra_epi32(value, count);
            } else {
                return _mm_srl_epi32(value, count);
            }
        } else if constexpr (std::is_unsigned_v<T>) {
            return _mm_srl_epi64(value, count);
        } else {
            // AVX lacks packed arithmetic right shift for 64-bit lanes.
            Storage sign = _mm_cmpgt_epi64(_mm_setzero_si128(), value);
            if (amount >= 64) {
                return sign;
            }
            if (amount == 0) {
                return value;
            }
            return bitOr(_mm_srl_epi64(value, count), shiftLeft(sign, 64 - amount));
        }
    }
};

template <SimdElement T, class Lanes>
    requires std::is_integral_v<T>
struct X86IntegerOps : Lanes {
    using Storage = typename Lanes::Storage;
    using Lanes::bitAnd;
    using Lanes::bitOr;
    using Lanes::bitXor;
    using Lanes::broadcast;
    using Lanes::eq;
    using Lanes::gt;
    using Lanes::load;
    using Lanes::store;
    using Lanes::sub;

    static Storage neg(Storage value) { return sub(broadcast(T{}), value); }
    static Storage bitNot(Storage value) { return bitXor(value, mask(true)); }
    static Storage ne(Storage a, Storage b) { return bitNot(eq(a, b)); }
    static Storage lt(Storage a, Storage b) { return gt(b, a); }
    static Storage le(Storage a, Storage b) { return bitNot(gt(a, b)); }
    static Storage ge(Storage a, Storage b) { return bitNot(gt(b, a)); }
    static Storage mask(bool value) {
        using Unsigned = std::make_unsigned_t<T>;
        constexpr Unsigned allBits = std::numeric_limits<Unsigned>::max();
        return broadcast(value ? std::bit_cast<T>(allBits) : T{});
    }
    static Storage select(Storage condition, Storage yes, Storage no) { return bitOr(bitAnd(condition, yes), bitAnd(bitNot(condition), no)); }
    static Storage div(Storage a, Storage b) {
        // Neither AVX nor AVX2 has packed integer division. Reuse the generic
        // implementation's defined zero-divisor and signed-overflow behavior.
        using GenericOps = Ops<T, Loop<Lanes::size>>;
        typename GenericOps::Storage numerator;
        typename GenericOps::Storage denominator;
        store(numerator.data(), a);
        store(denominator.data(), b);
        auto quotient = GenericOps::div(numerator, denominator);
        return load(quotient.data());
    }
};

template <SimdElement T>
    requires std::is_integral_v<T>
struct Ops<T, Avx> : X86IntegerOps<T, Integer128<T>> {};

#if defined(__AVX2__)

template <> struct Ops<float, Avx2> : Ops<float, Avx> {};

template <> struct Ops<double, Avx2> : Ops<double, Avx> {};

template <SimdElement T>
    requires std::is_integral_v<T>
struct Avx2IntegerLanes {
    using Storage = __m256i;
    static constexpr size_t size = 32 / sizeof(T);
    static constexpr size_t alignment = 32;

    static Storage broadcast(T value) {
        if constexpr (sizeof(T) == 4) {
            return _mm256_set1_epi32(std::bit_cast<int32_t>(value));
        } else {
            return _mm256_set1_epi64x(std::bit_cast<int64_t>(value));
        }
    }
    static Storage load(T const *values) { return _mm256_loadu_si256(reinterpret_cast<__m256i const *>(values)); }
    static void store(T *values, Storage value) { _mm256_storeu_si256(reinterpret_cast<__m256i *>(values), value); }
    static Storage add(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm256_add_epi32(a, b);
        } else {
            return _mm256_add_epi64(a, b);
        }
    }
    static Storage sub(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm256_sub_epi32(a, b);
        } else {
            return _mm256_sub_epi64(a, b);
        }
    }
    static Storage mul(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm256_mullo_epi32(a, b);
        } else {
            Storage cross = _mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b), _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
            return _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64(cross, 32));
        }
    }
    static Storage bitAnd(Storage a, Storage b) { return _mm256_and_si256(a, b); }
    static Storage bitOr(Storage a, Storage b) { return _mm256_or_si256(a, b); }
    static Storage bitXor(Storage a, Storage b) { return _mm256_xor_si256(a, b); }
    static Storage eq(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            return _mm256_cmpeq_epi32(a, b);
        } else {
            return _mm256_cmpeq_epi64(a, b);
        }
    }
    static Storage gt(Storage a, Storage b) {
        if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_unsigned_v<T>) {
                Storage sign = _mm256_set1_epi32(std::numeric_limits<int32_t>::min());
                a = bitXor(a, sign);
                b = bitXor(b, sign);
            }
            return _mm256_cmpgt_epi32(a, b);
        } else {
            if constexpr (std::is_unsigned_v<T>) {
                Storage sign = _mm256_set1_epi64x(std::numeric_limits<int64_t>::min());
                a = bitXor(a, sign);
                b = bitXor(b, sign);
            }
            return _mm256_cmpgt_epi64(a, b);
        }
    }
    static unsigned maskBits(Storage value) {
        if constexpr (sizeof(T) == 4) {
            return static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(value)));
        } else {
            return static_cast<unsigned>(_mm256_movemask_pd(_mm256_castsi256_pd(value)));
        }
    }
    static Storage shiftLeft(Storage value, unsigned amount) {
        __m128i count = _mm_cvtsi64_si128(static_cast<long long>(amount));
        if constexpr (sizeof(T) == 4) {
            return _mm256_sll_epi32(value, count);
        } else {
            return _mm256_sll_epi64(value, count);
        }
    }
    static Storage shiftRight(Storage value, unsigned amount) {
        __m128i count = _mm_cvtsi64_si128(static_cast<long long>(amount));
        if constexpr (sizeof(T) == 4) {
            if constexpr (std::is_signed_v<T>) {
                return _mm256_sra_epi32(value, count);
            } else {
                return _mm256_srl_epi32(value, count);
            }
        } else if constexpr (std::is_unsigned_v<T>) {
            return _mm256_srl_epi64(value, count);
        } else {
            Storage sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), value);
            if (amount >= 64) {
                return sign;
            }
            if (amount == 0) {
                return value;
            }
            return bitOr(_mm256_srl_epi64(value, count), shiftLeft(sign, 64 - amount));
        }
    }
};

template <SimdElement T>
    requires std::is_integral_v<T>
struct Ops<T, Avx2> : X86IntegerOps<T, Avx2IntegerLanes<T>> {};

#endif // __AVX2__

} // namespace mathlib::dg::simd::detail

#endif // __AVX__
