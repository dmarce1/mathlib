#pragma once

namespace mathlib::physical_constants {

// CGS; electron mass from CODATA 2022, other constants exact in SI.
inline constexpr long double m_e = 9.1093837139e-28L; // g
inline constexpr long double c = 2.99792458e10L; // cm/s
inline constexpr long double h = 6.62607015e-27L; // erg s
inline constexpr long double k_B = 1.380649e-16L; // erg/K
inline constexpr long double N_A = 6.02214076e23L; // mol^-1; exact
inline constexpr long double mc2 = m_e * c * c; // erg

// Constants used by Timmes' distributed Helmholtz table generator (CODATA 2006).
// Retain these separately so reproducing that table does not change the modern EOS.
namespace timmes {
inline constexpr long double m_e = 9.1093821545e-28L; // g
inline constexpr long double c = 2.99792458e10L; // cm/s
inline constexpr long double h = 6.6260689633e-27L; // erg s
inline constexpr long double k_B = 1.380650424e-16L; // erg/K
inline constexpr long double N_A = 6.0221417930e23L; // mol^-1
inline constexpr long double mc2 = m_e * c * c; // erg
} // namespace timmes

} // namespace mathlib::physical_constants
