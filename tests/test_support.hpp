#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace test {

inline void check(bool success, std::string const &message) {
    if (!success) {
        throw std::runtime_error(message);
    }
}

template <typename A, typename B, typename T>
void near(A actual, B expected, T tolerance, std::string const &message) {
    long double const a = static_cast<long double>(actual);
    long double const b = static_cast<long double>(expected);
    check(std::isfinite(a) && std::isfinite(b)
            && std::abs(a - b) <= static_cast<long double>(tolerance)
                * std::max(1.0L, std::abs(b)),
        message);
}

template <typename Exception, typename Function>
void throws(Function &&function, std::string const &message) {
    bool caught = false;
    try {
        function();
    } catch (Exception const &) {
        caught = true;
    }
    check(caught, message);
}

} // namespace test
