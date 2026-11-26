#pragma once

#include <algorithm>
#include <array>
#include <concepts>
#include <functional>
#include <limits>
#include <numeric>
#include <ostream>
#include <span>
#include <stddef.h>
#include <stdexcept>
#include <type_traits>

#include <mathlib/format.hpp>

namespace mathlib::dg {

enum class BatchLayout { aos, soa, blockedSoa, strided };

inline std::ostream &operator<<(std::ostream &stream, BatchLayout layout) {
    switch (layout) {
    case BatchLayout::aos:
        return stream << "aos";
    case BatchLayout::soa:
        return stream << "soa";
    case BatchLayout::blockedSoa:
        return stream << "blockedSoa";
    case BatchLayout::strided:
        return stream << "strided";
    }
    return stream << "BatchLayout(" << static_cast<int>(layout) << ')';
}

namespace detail {

inline size_t batchProduct(size_t first, size_t second) {
    if (second != 0 && first > std::numeric_limits<size_t>::max() / second) {
        throw std::length_error("Batch extent overflows size_t");
    }
    return first * second;
}

template <typename First, typename Second> bool batchSpansOverlap(std::span<First> first, std::span<Second> second) {
    if (first.empty() || second.empty()) {
        return false;
    }
    std::less<void const *> less;
    return less(first.data(), second.data() + second.size()) && less(second.data(), first.data() + first.size());
}

} // namespace detail

/// Nonowning batched field storage.
/// Blocked SoA packs the final partial block without padding. Strided views can
/// describe slices of larger tensors; the backing span must include all slots.
template <typename T>
    requires std::floating_point<std::remove_const_t<T>>
class BatchView {
  public:
    using value_type = std::remove_const_t<T>;

    BatchView(std::span<T> storage, size_t count, size_t fields, BatchLayout layout = BatchLayout::soa, size_t blockSize = 1)
        : count_(count), fields_(fields), layout_(layout), blockSize_(blockSize) {
        if (fields == 0 || blockSize == 0) {
            throw std::invalid_argument("Batch fields and block size must be positive");
        }
        if (layout != BatchLayout::aos && layout != BatchLayout::soa && layout != BatchLayout::blockedSoa) {
            throw std::invalid_argument("Use BatchView::strided for affine storage");
        }
        auto const required = detail::batchProduct(count, fields);
        if (storage.size() < required) {
            throw std::invalid_argument("Batch storage is too small");
        }
        storage_ = storage.first(required);
        stateStride_ = layout == BatchLayout::aos ? fields : 1;
        fieldStride_ = layout == BatchLayout::aos ? 1 : count;
    }

    template <typename Other>
        requires(std::is_const_v<T> && std::same_as<Other, value_type>)
    BatchView(BatchView<Other> const &other)
        : storage_(other.storage_), count_(other.count_), fields_(other.fields_), layout_(other.layout_), blockSize_(other.blockSize_),
          stateStride_(other.stateStride_), fieldStride_(other.fieldStride_) {}

    static BatchView strided(std::span<T> storage, size_t count, size_t fields, size_t stateStride, size_t fieldStride) {
        BatchView result({}, 0, fields);
        if ((count > 1 && stateStride == 0) || (fields > 1 && fieldStride == 0)) {
            throw std::invalid_argument("Active Batch view strides must be positive");
        }
        if (count > 1 && fields > 1) {
            auto const divisor = std::gcd(stateStride, fieldStride);
            if (fieldStride / divisor < count && stateStride / divisor < fields) {
                throw std::invalid_argument("Batch view strides alias distinct values");
            }
        }
        size_t required = 0;
        if (count != 0) {
            auto const states = detail::batchProduct(count - 1, stateStride);
            auto const components = detail::batchProduct(fields - 1, fieldStride);
            if (states == std::numeric_limits<size_t>::max() || components > std::numeric_limits<size_t>::max() - states - 1) {
                throw std::length_error("Batch strided span overflows size_t");
            }
            required = states + components + 1;
        }
        if (storage.size() < required) {
            throw std::invalid_argument("Batch strided storage is too small");
        }
        result.storage_ = storage.first(required);
        result.count_ = count;
        result.layout_ = BatchLayout::strided;
        result.stateStride_ = stateStride;
        result.fieldStride_ = fieldStride;
        return result;
    }

    /// Unchecked indexing, as for span::operator[]. Construction validates the
    /// full address range and ensures that distinct logical entries do not alias.
    T &operator()(size_t state, size_t field) const noexcept {
        if (layout_ == BatchLayout::blockedSoa) {
            auto const first = state / blockSize_ * blockSize_;
            auto const width = std::min(blockSize_, count_ - first);
            return storage_[first * fields_ + field * width + state - first];
        }
        return storage_[state * stateStride_ + field * fieldStride_];
    }

    size_t size() const noexcept { return count_; }

    size_t fieldCount() const noexcept { return fields_; }

    std::span<T> storage() const noexcept { return storage_; }

    BatchLayout layout() const noexcept { return layout_; }

    size_t blockSize() const noexcept { return blockSize_; }

    /// Consecutive states of one field that are contiguous from this index.
    /// The caller supplies a valid state index, as for operator().
    size_t contiguousStates(size_t state) const noexcept {
        if (layout_ == BatchLayout::blockedSoa) {
            return std::min(blockSize_ - state % blockSize_, count_ - state);
        }
        return stateStride_ == 1 ? count_ - state : size_t{1};
    }

  private:
    template <typename Other>
        requires std::floating_point<std::remove_const_t<Other>>
    friend class BatchView;

    std::span<T> storage_;
    size_t count_;
    size_t fields_;
    BatchLayout layout_;
    size_t blockSize_;
    size_t stateStride_ = 0;
    size_t fieldStride_ = 0;
};

template <typename T>
    requires std::floating_point<std::remove_const_t<T>>
std::ostream &operator<<(std::ostream &stream, BatchView<T> const &view) {
    stream << "BatchView{layout=" << view.layout() << ", states=" << view.size() << ", fields=" << view.fieldCount();
    if (view.layout() == BatchLayout::blockedSoa) {
        stream << ", blockSize=" << view.blockSize();
    }
    stream << ", values=\n";
    mathlib::detail::writeMatrix(stream, view.size(), view.fieldCount(),
        [&](size_t state, size_t field) -> T const & { return view(state, field); });
    return stream << '}';
}

} // namespace mathlib::dg
