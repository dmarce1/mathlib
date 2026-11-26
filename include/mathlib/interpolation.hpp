/*
Four-point log-coordinate interpolation adapted from CosmicTiger.
Copyright (C) 2021 Dominic C. Marcello
Distributed under the Boost Software License, Version 1.0.
See https://www.boost.org/LICENSE_1_0.txt.

Tensor-product sample interpolation adapted from libeos bicubic.cpp and
biquintic.cpp, created May 2018 by dmarce1. See provenance/numeric.json.
*/
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <mathlib/format.hpp>
#include <mathlib/hermite.hpp>

namespace mathlib {

using std::size_t;

namespace numeric_detail {

template <std::floating_point Real>
class UniformAxis {
    Real lower_;
    Real upper_;
    Real step_;
    size_t size_;

public:
    UniformAxis(Real lower, Real upper, size_t count, size_t minimumCount)
        : lower_(lower), upper_(upper), size_(count) {
        if (!std::isfinite(lower) || !std::isfinite(upper) || !(upper > lower) || count < minimumCount) {
            throw std::invalid_argument("Interpolation needs increasing finite bounds and enough samples");
        }
        step_ = (upper - lower) / Real(count - 1);
        if (!std::isfinite(step_) || !(step_ > Real(0)) || !std::isfinite(Real(1) / step_) || lower + step_ == lower || upper - step_ == upper) {
            throw std::invalid_argument("Interpolation grid spacing is not representable");
        }
    }
    Real coordinate(size_t index) const {
        return std::lerp(lower_, upper_, Real(index) / Real(size_ - 1));
    }
    Real step() const {
        return step_;
    }
    size_t size() const {
        return size_;
    }
    bool contains(Real value) const {
        return std::isfinite(value) && lower_ <= value && value <= upper_;
    }
    std::pair<size_t, Real> stencil(Real value, size_t degree) const {
        if (!contains(value)) {
            throw std::out_of_range("Interpolation coordinate outside closed table domain");
        }
        Real const position = std::clamp((value - lower_) / step_, Real(0), Real(size_ - 1));
        size_t const cell = std::min(size_t(position), size_ - 1);
        size_t const start = std::min(cell > degree / 2 ? cell - degree / 2 : 0, size_ - degree - 1);
        return {start, position - Real(start)};
    }
};

// Local nodes 0,...,Degree. Exact small-degree cardinal polynomials replace the
// rounded, dense 16x16/36x36 tables in libeos, retaining their tensor product.
template <std::floating_point Real, size_t Degree>
std::array<Real, Degree + 1> lagrangeWeights(Real coordinate, size_t derivativeOrder, Real step) {
    std::array<Real, Degree + 1> weights{};
    if (derivativeOrder > Degree) {
        return weights;
    }
    for (size_t i = 0; i <= Degree; ++i) {
        std::array<Real, Degree + 1> coefficients{};
        coefficients[0] = Real(1);
        size_t count = 1;
        Real denominator = Real(1);
        for (size_t j = 0; j <= Degree; ++j) {
            if (i == j) {
                continue;
            }
            for (size_t k = count; k > 0; --k) {
                coefficients[k] = coefficients[k - 1] - Real(j) * coefficients[k];
            }
            coefficients[0] *= -Real(j);
            denominator *= Real(i) - Real(j);
            ++count;
        }
        Real value = Real(0);
        for (size_t k = Degree + 1; k > derivativeOrder; --k) {
            Real factor = Real(1);
            for (size_t d = 0; d < derivativeOrder; ++d) {
                factor *= Real(k - 1 - d) / step;
            }
            value = value * coordinate + factor * coefficients[k - 1];
        }
        weights[i] = value / denominator;
    }
    return weights;
}

template <std::floating_point Real>
Real finiteSample(Real value) {
    if (!std::isfinite(value)) {
        throw std::domain_error("Interpolation callback returned a nonfinite value");
    }
    return value;
}

} // namespace numeric_detail

template <std::floating_point Real, size_t Degree>
class UniformPolynomialTable1D {
    static_assert(Degree > 0);
    numeric_detail::UniformAxis<Real> axis_;
    std::vector<Real> values_;

public:
    template <typename Function>
    UniformPolynomialTable1D(Function &&function, Real lower, Real upper, size_t sampleCount)
        : axis_(lower, upper, sampleCount, Degree + 1), values_(sampleCount) {
        for (size_t i = 0; i < sampleCount; ++i) {
            values_[i] = numeric_detail::finiteSample<Real>(std::invoke(function, axis_.coordinate(i)));
        }
    }
    UniformPolynomialTable1D(std::vector<Real> values, Real lower, Real upper)
        : axis_(lower, upper, values.size(), Degree + 1), values_(std::move(values)) {
        for (Real const value : values_) {
            numeric_detail::finiteSample(value);
        }
    }
    bool contains(Real x) const {
        return axis_.contains(x);
    }
    size_t size() const {
        return values_.size();
    }
    Real operator()(Real x, size_t derivativeOrder = 0) const {
        auto const [start, coordinate] = axis_.stencil(x, Degree);
        auto const weights = numeric_detail::lagrangeWeights<Real, Degree>(coordinate, derivativeOrder, axis_.step());
        Real result = Real(0);
        for (size_t i = 0; i <= Degree; ++i) {
            result += weights[i] * values_[start + i];
        }
        return result;
    }
    friend std::ostream &operator<<(std::ostream &os, UniformPolynomialTable1D const &table) {
        os << "UniformPolynomialTable1D{degree=" << Degree << ", domain=[" << table.axis_.coordinate(0)
           << ", " << table.axis_.coordinate(table.axis_.size() - 1) << "], samples=";
        detail::writeSequence(os, table.values_);
        return os << '}';
    }
};

template <std::floating_point Real, size_t Degree>
class UniformPolynomialTable2D {
    static_assert(Degree > 0);
    numeric_detail::UniformAxis<Real> xAxis_;
    numeric_detail::UniformAxis<Real> yAxis_;
    std::vector<Real> values_;

public:
    template <typename Function>
    UniformPolynomialTable2D(Function &&function, Real xLower, Real xUpper, Real yLower, Real yUpper,
                            size_t xSampleCount, size_t ySampleCount)
        : xAxis_(xLower, xUpper, xSampleCount, Degree + 1), yAxis_(yLower, yUpper, ySampleCount, Degree + 1) {
        if (xSampleCount > values_.max_size() / ySampleCount) {
            throw std::length_error("Interpolation sample grid is too large");
        }
        values_.resize(xSampleCount * ySampleCount);
        for (size_t j = 0; j < ySampleCount; ++j) {
            for (size_t i = 0; i < xSampleCount; ++i) {
                values_[i + xSampleCount * j] = numeric_detail::finiteSample<Real>(
                    std::invoke(function, xAxis_.coordinate(i), yAxis_.coordinate(j)));
            }
        }
    }
    bool contains(Real x, Real y) const {
        return xAxis_.contains(x) && yAxis_.contains(y);
    }
    Real operator()(Real x, Real y, size_t xDerivativeOrder = 0, size_t yDerivativeOrder = 0) const {
        auto const [xStart, xCoordinate] = xAxis_.stencil(x, Degree);
        auto const [yStart, yCoordinate] = yAxis_.stencil(y, Degree);
        auto const wx = numeric_detail::lagrangeWeights<Real, Degree>(xCoordinate, xDerivativeOrder, xAxis_.step());
        auto const wy = numeric_detail::lagrangeWeights<Real, Degree>(yCoordinate, yDerivativeOrder, yAxis_.step());
        Real result = Real(0);
        for (size_t j = 0; j <= Degree; ++j) {
            Real row = Real(0);
            for (size_t i = 0; i <= Degree; ++i) {
                row += wx[i] * values_[xStart + i + xAxis_.size() * (yStart + j)];
            }
            result += wy[j] * row;
        }
        return result;
    }
    friend std::ostream &operator<<(std::ostream &os, UniformPolynomialTable2D const &table) {
        os << "UniformPolynomialTable2D{degree=" << Degree << ", xDomain=[" << table.xAxis_.coordinate(0)
           << ", " << table.xAxis_.coordinate(table.xAxis_.size() - 1) << "], yDomain=[" << table.yAxis_.coordinate(0)
           << ", " << table.yAxis_.coordinate(table.yAxis_.size() - 1) << "], samples=";
        if (table.values_.size() == table.xAxis_.size() * table.yAxis_.size()) {
            detail::writeMatrix(os, table.yAxis_.size(), table.xAxis_.size(), [&](size_t row, size_t column) {
                return table.values_[column + table.xAxis_.size() * row];
            });
        } else {
            detail::writeSequence(os, table.values_);
        }
        return os << '}';
    }
};

template <std::floating_point Real>
using CubicTable = UniformPolynomialTable1D<Real, 3>;

template <std::floating_point Real>
using BicubicTable = UniformPolynomialTable2D<Real, 3>;

template <std::floating_point Real>
using BiquinticTable = UniformPolynomialTable2D<Real, 5>;

template <std::floating_point Real>
class LogCubicTable {
    Real lower_;
    Real upper_;
    CubicTable<Real> table_;

    static Real logBound(Real value) {
        if (!std::isfinite(value) || !(value > Real(0))) {
            throw std::invalid_argument("Log interpolation requires finite positive bounds");
        }
        return std::log(value);
    }

public:
    template <typename Function>
    LogCubicTable(Function &&function, Real lower, Real upper, size_t sampleCount)
        : lower_(lower), upper_(upper), table_([&](Real y) {
              Real const x = y == std::log(lower) ? lower : (y == std::log(upper) ? upper : std::clamp(std::exp(y), lower, upper));
              return std::invoke(function, x);
          }, logBound(lower), logBound(upper), sampleCount) {}

    LogCubicTable(std::vector<Real> values, Real lower, Real upper)
        : lower_(lower), upper_(upper), table_(std::move(values), logBound(lower), logBound(upper)) {}

    bool contains(Real x) const {
        return std::isfinite(x) && lower_ <= x && x <= upper_;
    }
    // Derivatives here are with respect to physical x, not log(x).
    Real operator()(Real x, size_t derivativeOrder = 0) const {
        if (!contains(x)) {
            throw std::out_of_range("Log interpolation coordinate outside closed table domain");
        }
        if (derivativeOrder > 2) {
            throw std::invalid_argument("LogCubicTable supports derivative orders zero through two");
        }
        Real const y = std::log(x);
        if (derivativeOrder == 0) {
            return table_(y);
        }
        if (derivativeOrder == 1) {
            return table_(y, 1) / x;
        }
        return (table_(y, 2) - table_(y, 1)) / x / x;
    }
    friend std::ostream &operator<<(std::ostream &os, LogCubicTable const &table) {
        return os << "LogCubicTable{domain=[" << table.lower_ << ", " << table.upper_
                  << "], coordinate=log(x), table=" << table.table_ << '}';
    }
};

} // namespace mathlib
