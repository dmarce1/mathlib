#pragma once

#include <cassert>
#include <ostream>

#include "mathlib/dg/detail/simdBase.hpp"
#include "mathlib/dg/detail/simdX86.hpp"
#include <mathlib/format.hpp>

// Loop-backend hints can survive inlining into these wrappers. Failure to
// vectorize (for example under sanitizers) still gives correct scalar code.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace mathlib::dg {

namespace simd {

template <size_t lanes>
std::ostream &operator<<(std::ostream &out, Loop<lanes> const &) {
    return out << "Loop{lanes=" << lanes << '}';
}

inline std::ostream &operator<<(std::ostream &out, Avx const &) { return out << "Avx"; }
inline std::ostream &operator<<(std::ostream &out, Avx2 const &) { return out << "Avx2"; }

} // namespace simd

namespace simd::detail {
// Keep native register types out of the public interface.
struct Access {
    template <typename Vector> static auto const &storage(Vector const &value) { return value.value_; }

    template <typename Vector, typename Storage> static Vector make(Storage value) {
        Vector result;
        result.value_ = value;
        return result;
    }
};
} // namespace simd::detail

template <SimdElement T, typename Backend = simd::Native> class alignas(simd::detail::Ops<T, Backend>::alignment) SimdMask {
    using Operations = simd::detail::Ops<T, Backend>;
    friend struct simd::detail::Access;
    typename Operations::Storage value_ = Operations::mask(false);

  public:
    using value_type = bool;
    using backend_type = Backend;
    static constexpr size_t size = Operations::size;

    SimdMask() = default;
    explicit SimdMask(bool value) : value_(Operations::mask(value)) {}

    bool operator[](size_t lane) const {
        assert(lane < size);
        if constexpr (requires { Operations::maskBits(value_); }) {
            return ((Operations::maskBits(value_) >> lane) & 1U) != 0;
        } else {
            return simd::detail::toBits(value_[lane]) != 0;
        }
    }
    size_t count() const {
        if constexpr (requires { Operations::maskBits(value_); }) {
            return static_cast<size_t>(std::popcount(Operations::maskBits(value_)));
        } else {
            size_t result = 0;
            for (size_t lane = 0; lane < size; ++lane) {
                result += (*this)[lane];
            }
            return result;
        }
    }
    bool all() const { return count() == size; }
    bool any() const { return count() != 0; }
    bool none() const { return count() == 0; }

    friend SimdMask operator&(SimdMask const &a, SimdMask const &b) {
        return simd::detail::Access::make<SimdMask>(Operations::bitAnd(a.value_, b.value_));
    }
    friend SimdMask operator|(SimdMask const &a, SimdMask const &b) {
        return simd::detail::Access::make<SimdMask>(Operations::bitOr(a.value_, b.value_));
    }
    friend SimdMask operator^(SimdMask const &a, SimdMask const &b) {
        return simd::detail::Access::make<SimdMask>(Operations::bitXor(a.value_, b.value_));
    }
    friend SimdMask operator~(SimdMask const &a) { return simd::detail::Access::make<SimdMask>(Operations::bitNot(a.value_)); }
    friend SimdMask operator!(SimdMask const &a) { return ~a; }
    SimdMask &operator&=(SimdMask const &other) { return *this = *this & other; }
    SimdMask &operator|=(SimdMask const &other) { return *this = *this | other; }
    SimdMask &operator^=(SimdMask const &other) { return *this = *this ^ other; }
};

/// Explicit SIMD value. Width and alignment belong to the backend; callers
/// advance by size, never by a hard-coded register width. No runtime dispatch.
template <SimdElement T, typename Backend = simd::Native> class alignas(simd::detail::Ops<T, Backend>::alignment) SimdVector {
    using Operations = simd::detail::Ops<T, Backend>;
    friend struct simd::detail::Access;
    typename Operations::Storage value_ = Operations::broadcast(T(0));

  public:
    using value_type = T;
    using backend_type = Backend;
    using mask_type = SimdMask<T, Backend>;
    static constexpr size_t size = Operations::size;
    static constexpr size_t alignment = Operations::alignment;

    SimdVector() = default;
    // Implicit broadcast permits scalar/vector arithmetic on either side.
    SimdVector(T value) : value_(Operations::broadcast(value)) {}

    /// Loads/stores require size readable/writable elements, with no special
    /// pointer alignment requirement beyond the normal alignment for T.
    static SimdVector load(T const *source) { return simd::detail::Access::make<SimdVector>(Operations::load(source)); }
    void store(T *destination) const { Operations::store(destination, value_); }

    static SimdVector loadPartial(T const *source, size_t count, T fill = T(0)) {
        if (count > size) {
            throw std::out_of_range("SIMD partial load exceeds vector size");
        }
        std::array<T, size> values;
        values.fill(fill);
        for (size_t lane = 0; lane < count; ++lane) {
            values[lane] = source[lane];
        }
        return load(values.data());
    }
    void storePartial(T *destination, size_t count) const {
        if (count > size) {
            throw std::out_of_range("SIMD partial store exceeds vector size");
        }
        auto const values = toArray();
        for (size_t lane = 0; lane < count; ++lane) {
            destination[lane] = values[lane];
        }
    }
    std::array<T, size> toArray() const {
        std::array<T, size> result;
        store(result.data());
        return result;
    }
    // Lane inspection/editing may spill a register; use whole-vector operations
    // in hot loops. As with std::array::operator[], lane must be less than size.
    T operator[](size_t lane) const {
        assert(lane < size);
        return toArray()[lane];
    }
    void set(size_t lane, T value) {
        assert(lane < size);
        auto values = toArray();
        values[lane] = value;
        value_ = Operations::load(values.data());
    }

    friend SimdVector operator+(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<SimdVector>(Operations::add(a.value_, b.value_));
    }
    friend SimdVector operator-(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<SimdVector>(Operations::sub(a.value_, b.value_));
    }
    friend SimdVector operator*(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<SimdVector>(Operations::mul(a.value_, b.value_));
    }
    friend SimdVector operator/(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<SimdVector>(Operations::div(a.value_, b.value_));
    }
    friend SimdVector operator-(SimdVector const &a) { return simd::detail::Access::make<SimdVector>(Operations::neg(a.value_)); }
    friend SimdVector operator+(SimdVector const &a) { return a; }
    SimdVector &operator+=(SimdVector const &other) { return *this = *this + other; }
    SimdVector &operator-=(SimdVector const &other) { return *this = *this - other; }
    SimdVector &operator*=(SimdVector const &other) { return *this = *this * other; }
    SimdVector &operator/=(SimdVector const &other) { return *this = *this / other; }

    friend mask_type operator==(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::eq(a.value_, b.value_));
    }
    friend mask_type operator!=(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::ne(a.value_, b.value_));
    }
    friend mask_type operator<(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::lt(a.value_, b.value_));
    }
    friend mask_type operator<=(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::le(a.value_, b.value_));
    }
    friend mask_type operator>(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::gt(a.value_, b.value_));
    }
    friend mask_type operator>=(SimdVector const &a, SimdVector const &b) {
        return simd::detail::Access::make<mask_type>(Operations::ge(a.value_, b.value_));
    }

    friend SimdVector operator&(SimdVector const &a, SimdVector const &b)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::bitAnd(a.value_, b.value_));
    }
    friend SimdVector operator|(SimdVector const &a, SimdVector const &b)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::bitOr(a.value_, b.value_));
    }
    friend SimdVector operator^(SimdVector const &a, SimdVector const &b)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::bitXor(a.value_, b.value_));
    }
    friend SimdVector operator~(SimdVector const &a)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::bitNot(a.value_));
    }
    friend SimdVector operator<<(SimdVector const &a, unsigned count)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::shiftLeft(a.value_, count));
    }
    friend SimdVector operator>>(SimdVector const &a, unsigned count)
        requires std::integral<T>
    {
        return simd::detail::Access::make<SimdVector>(Operations::shiftRight(a.value_, count));
    }
    SimdVector &operator&=(SimdVector const &other)
        requires std::integral<T>
    {
        return *this = *this & other;
    }
    SimdVector &operator|=(SimdVector const &other)
        requires std::integral<T>
    {
        return *this = *this | other;
    }
    SimdVector &operator^=(SimdVector const &other)
        requires std::integral<T>
    {
        return *this = *this ^ other;
    }
    SimdVector &operator<<=(unsigned count)
        requires std::integral<T>
    {
        return *this = *this << count;
    }
    SimdVector &operator>>=(unsigned count)
        requires std::integral<T>
    {
        return *this = *this >> count;
    }
};

template <SimdElement T, typename Backend>
std::ostream &operator<<(std::ostream &stream, SimdVector<T, Backend> const &value) {
    stream << "SimdVector";
    return mathlib::detail::writeSequence(stream, value.toArray());
}

template <SimdElement T, typename Backend>
std::ostream &operator<<(std::ostream &stream, SimdMask<T, Backend> const &value) {
    std::array<bool, SimdMask<T, Backend>::size> lanes{};
    for (size_t lane = 0; lane < lanes.size(); ++lane) {
        lanes[lane] = value[lane];
    }
    stream << "SimdMask";
    return mathlib::detail::writeSequence(stream, lanes);
}

template <SimdElement T, typename Backend>
SimdVector<T, Backend> select(SimdMask<T, Backend> const &mask, SimdVector<T, Backend> const &yes, SimdVector<T, Backend> const &no) {
    using Access = simd::detail::Access;
    using Ops = simd::detail::Ops<T, Backend>;
    return Access::make<SimdVector<T, Backend>>(Ops::select(Access::storage(mask), Access::storage(yes), Access::storage(no)));
}

// The second operand wins on equality or unordered comparison (including NaN).
template <SimdElement T, typename Backend> SimdVector<T, Backend> min(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b) {
    return select(a < b, a, b);
}
template <SimdElement T, typename Backend> SimdVector<T, Backend> max(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b) {
    return select(a > b, a, b);
}

template <SimdElement T, typename Backend> SimdVector<T, Backend> abs(SimdVector<T, Backend> const &a) {
    using Vector = SimdVector<T, Backend>;
    if constexpr (std::floating_point<T>) {
        using Ops = simd::detail::Ops<T, Backend>;
        using Access = simd::detail::Access;
        auto const mask = Ops::broadcast(simd::detail::fromBits<T>(~(simd::detail::Bits<T>(1) << (sizeof(T) * 8 - 1))));
        return Access::make<Vector>(Ops::bitAnd(Access::storage(a), mask));
    } else if constexpr (std::signed_integral<T>) {
        return select(a < Vector(T(0)), -a, a);
    } else {
        return a;
    }
}

template <SimdElement T, typename Backend> T reduceSum(SimdVector<T, Backend> const &value) {
    T result = T(0);
    for (T lane : value.toArray()) {
        result = simd::detail::scalarAdd(result, lane);
    }
    return result;
}

template <std::floating_point T, typename Backend> SimdVector<T, Backend> sqrt(SimdVector<T, Backend> const &value) {
    using Access = simd::detail::Access;
    return Access::make<SimdVector<T, Backend>>(simd::detail::Ops<T, Backend>::sqrt(Access::storage(value)));
}

/// Fused rounding on every backend, including targets without hardware FMA.
template <std::floating_point T, typename Backend>
SimdVector<T, Backend> fma(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b, SimdVector<T, Backend> const &c) {
    using Access = simd::detail::Access;
    using Ops = simd::detail::Ops<T, Backend>;
    if constexpr (requires { Ops::fma(Access::storage(a), Access::storage(b), Access::storage(c)); }) {
        return Access::make<SimdVector<T, Backend>>(Ops::fma(Access::storage(a), Access::storage(b), Access::storage(c)));
    } else {
        auto values = a.toArray();
        auto const factors = b.toArray();
        auto const sums = c.toArray();
        for (size_t lane = 0; lane < values.size(); ++lane) {
            values[lane] = std::fma(values[lane], factors[lane], sums[lane]);
        }
        return SimdVector<T, Backend>::load(values.data());
    }
}

// Special functions deliberately use the loop backend on every architecture.
// This preserves standard-library behavior without promising vector math.
namespace simd::detail {
template <std::floating_point T, typename Backend, typename Function>
SimdVector<T, Backend> genericUnary(SimdVector<T, Backend> const &value, Function function) {
    auto const result = function(value.toArray());
    return SimdVector<T, Backend>::load(result.data());
}
template <std::floating_point T, typename Backend, typename Function>
SimdVector<T, Backend> genericBinary(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b, Function function) {
    auto const result = function(a.toArray(), b.toArray());
    return SimdVector<T, Backend>::load(result.data());
}
} // namespace simd::detail

template <std::floating_point T, typename Backend> SimdVector<T, Backend> exp(SimdVector<T, Backend> const &value) {
    return simd::detail::genericUnary(value, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::exp);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> log(SimdVector<T, Backend> const &value) {
    return simd::detail::genericUnary(value, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::log);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> log10(SimdVector<T, Backend> const &value) {
    return simd::detail::genericUnary(value, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::log10);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> sin(SimdVector<T, Backend> const &value) {
    return simd::detail::genericUnary(value, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::sin);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> cos(SimdVector<T, Backend> const &value) {
    return simd::detail::genericUnary(value, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::cos);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> pow(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b) {
    return simd::detail::genericBinary(a, b, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::pow);
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> pow(SimdVector<T, Backend> const &a, std::type_identity_t<T> exponent) {
    return pow(a, SimdVector<T, Backend>(exponent));
}
template <std::floating_point T, typename Backend> SimdVector<T, Backend> hypot(SimdVector<T, Backend> const &a, SimdVector<T, Backend> const &b) {
    return simd::detail::genericBinary(a, b, simd::detail::Ops<T, simd::Loop<SimdVector<T, Backend>::size>>::hypot);
}

} // namespace mathlib::dg

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
