#!/usr/bin/env python3
"""Independent CGS momentum-space oracle; development only, requires mpmath.

Integrate q=p/(m_e*c) directly with spin degeneracy two. This deliberately does
not use the generalized Fermi-Dirac integrals or their moment formulas.
Electron energy is kinetic; positron energy includes the pair-creation energy
2*m_e*c**2 per positron. Every result is checked at two decimal precisions.
"""

import argparse
from pathlib import Path

import mpmath as mp


CASES = [
    ("cold_dilute", "-10", "1e7"),
    ("classical", "-20", "1e8"),
    ("nonrelativistic_degenerate", "100", "1e7"),
    ("transition", "0", "1e9"),
    ("relativistic_degenerate", "20", "1e10"),
    ("pair_rich", "-0.5", "1e10"),
]


def direct(eta_text, temperature_text, digits):
    with mp.workdps(digits):
        m_e = mp.mpf("9.1093837139e-28")
        c = mp.mpf("2.99792458e10")
        h = mp.mpf("6.62607015e-27")
        k_B = mp.mpf("1.380649e-16")
        eta = mp.mpf(eta_text)
        temperature = mp.mpf(temperature_text)
        rest_energy = m_e * c**2
        beta = k_B * temperature / rest_energy
        density_scale = 8 * mp.pi * (m_e * c / h)**3
        values = []
        for species_eta, pair_energy in ((eta, 0), (-eta - 2 / beta, 2)):
            shift = min(species_eta, mp.mpf(0))

            def integrand(q, moment):
                gamma = mp.sqrt(1 + q*q)
                kinetic = q*q / (gamma + 1)
                z = kinetic / beta - species_eta
                if z >= 0:
                    occupation = mp.exp(-z - shift) / (1 + mp.exp(-z))
                else:
                    occupation = mp.exp(-shift) / (1 + mp.exp(z))
                weight = 1 if moment == 0 else kinetic if moment == 1 else q*q / (3 * gamma)
                return q*q * weight * occupation

            kinetic_points = {mp.mpf(x) for x in (0, 1, 4, 16, 64, 256)}
            if species_eta > 0:
                kinetic_points.update(species_eta + offset for offset in (-64, -16, -4, 0, 4, 16, 64)
                                      if species_eta + offset > 0)
                kinetic_points.add(species_eta / 2)
            points = [mp.sqrt(beta*x * (beta*x + 2)) for x in sorted(kinetic_points)]
            points.append(mp.inf)
            moments = [mp.quad(lambda q: integrand(q, moment), points, method="tanh-sinh")
                       * mp.exp(shift) * density_scale for moment in range(3)]
            values.extend((moments[0], rest_energy * (moments[1] + pair_energy * moments[0]),
                           rest_energy * moments[2]))
        return tuple(+value for value in values)


def literal(text):
    return text + ("L" if "." in text or "e" in text.lower() else ".0L")


def susceptibility(temperature_text, digits):
    """d(n_e-n_p)/dζ at ζ=μ_total/(k_B*T)=0, directly in momentum space."""
    with mp.workdps(digits):
        m_e = mp.mpf("9.1093837139e-28")
        c = mp.mpf("2.99792458e10")
        h = mp.mpf("6.62607015e-27")
        k_B = mp.mpf("1.380649e-16")
        beta = k_B * mp.mpf(temperature_text) / (m_e*c*c)

        def integrand(q):
            small = mp.exp(-mp.sqrt(1 + q*q) / beta)
            return q*q * small / (1 + small)**2

        value = 16 * mp.pi * (m_e*c/h)**3 * mp.quad(integrand,
            [0, mp.mpf("0.1"), mp.mpf("0.5"), 1, 2, 4, 8, 16, 32, 64, mp.inf], method="tanh-sinh")
        return +value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/electron_positron_reference.hpp")
    parser.add_argument("--digits", type=int, default=50)
    parser.add_argument("--verify-digits", type=int, default=75)
    args = parser.parse_args()
    if args.digits < 40 or args.verify_digits <= args.digits:
        parser.error("require at least 40 digits and a higher verification precision")
    mp.mp.dps = args.verify_digits
    rows = []
    maximum = mp.mpf(0)
    for name, eta, temperature in CASES:
        low = direct(eta, temperature, args.digits)
        high = direct(eta, temperature, args.verify_digits)
        disagreement = max(abs(a / b - 1) for a, b in zip(low, high))
        if disagreement >= mp.mpf(10) ** (10 - args.digits):
            raise RuntimeError(f"precision verification failed: {name}: {disagreement}")
        maximum = max(maximum, disagreement)
        rows.append((name, eta, temperature, high))
        print(f"verified {name}: maximum relative disagreement={mp.nstr(disagreement, 8)}", flush=True)
    low_susceptibility = susceptibility("1e10", args.digits)
    high_susceptibility = susceptibility("1e10", args.verify_digits)
    susceptibility_error = abs(low_susceptibility / high_susceptibility - 1)
    if susceptibility_error >= mp.mpf(10) ** (10 - args.digits):
        raise RuntimeError(f"susceptibility precision verification failed: {susceptibility_error}")
    maximum = max(maximum, susceptibility_error)
    print(f"verified pair susceptibility: relative disagreement={mp.nstr(susceptibility_error, 8)}", flush=True)
    lines = ["#pragma once", "", "#include <array>", "", "namespace electron_positron_reference {", "",
             f"// Independent momentum quadrature at {args.digits} and {args.verify_digits} decimal digits.",
             f"// Maximum relative disagreement: {mp.nstr(maximum, 8)}.",
             "// CGS values; positron energy includes 2*m_e*c^2 per positron.",
             "// Regenerate with tests/physics/generate_electron_positron_reference.py (development only).",
             "struct Case {", "    char const *name;", "    long double η;", "    long double T;",
             "    std::array<long double, 6> values;", "};", "",
             f"inline constexpr std::array<Case, {len(rows)}> cases{{{{"]
    for name, eta, temperature, values in rows:
        lines.append(f'    {{"{name}", {literal(eta)}, {literal(temperature)}, {{{{')
        lines.extend("        " + literal(mp.nstr(value, 40)) + ("," if i < 5 else "")
                     for i, value in enumerate(values))
        lines.append("    }}},")
    lines.extend(("}};", "", "// d(n_e-n_p)/dζ at T=1e10 K and ζ=μ_total/(k_B*T)=0.",
                  "inline constexpr long double pairSusceptibilityAt1e10 =",
                  "    " + literal(mp.nstr(high_susceptibility, 40)) + ";", "",
                  "} // namespace electron_positron_reference", ""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
