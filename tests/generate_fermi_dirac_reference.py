#!/usr/bin/env python3
"""Development-only high-precision oracle; requires mpmath, never used by CTest.

F_n(eta,beta) = integral_0^infinity x^n sqrt(1+beta*x/2)/(1+exp(x-eta)) dx.
Independent direct tanh-sinh quadrature uses x=t^2, with explicit subdivisions
around the Fermi surface and the relativistic crossover. Every value is checked
again at higher precision; beta=0 additionally uses the polylogarithm identity.
"""

import argparse
import json
from pathlib import Path

import mpmath as mp


CASES = [
    ("-100", "0"), ("-100", "1e12"),
    ("-10", "0"), ("-10", "0.001"), ("-10", "1000"),
    ("0", "0"), ("0", "1e-12"), ("0", "0.001"),
    ("0", "1"), ("0", "1000"), ("0", "1e12"),
    ("1", "0"), ("1", "1"), ("1", "1e12"),
    ("10", "0"), ("10", "0.001"), ("10", "0.2"), ("10", "1000"),
    ("40", "0"), ("40", "1"), ("40", "1e12"),
    ("100", "0"), ("100", "1e-12"), ("100", "1000"),
    ("10000", "0"), ("10000", "0.001"), ("10000", "1e12"),
    ("31.999", "0"), ("32", "0"), ("32.001", "0"),
    ("31.999", "1"), ("32", "1"), ("32.001", "1"),
    ("31.999", "1e12"), ("32", "1e12"), ("32.001", "1e12"),
]

DERIVATIVE_CASES = [
    (eta, beta, eta_order, beta_order)
    for eta, beta in (("1", "0"), ("0", "1"), ("10", "0.2"), ("40", "1"))
    for eta_order, beta_order in ((1, 0), (0, 1), (2, 0), (1, 1), (0, 2),
                                 (3, 0), (2, 1), (1, 2), (0, 3),
                                 (4, 0), (3, 1), (2, 2), (1, 3), (0, 4))
] + [("1", "0", 8, 0), ("1", "0", 0, 8)] + [
    (eta, beta, eta_order, 0)
    for eta, beta in (("40", "1e6"), ("40", "1e12"), ("100", "1e12"))
    for eta_order in (3, 4)
]


def direct(order, eta_text, beta_text, digits, eta_order=0, beta_order=0):
    with mp.workdps(digits):
        eta = mp.mpf(eta_text)
        beta = mp.mpf(beta_text)
        shift = min(eta, mp.mpf(0))
        logistic_coefficients = [0, 1]
        for _ in range(eta_order):
            next_coefficients = [0] * (len(logistic_coefficients) + 1)
            for k in range(1, len(logistic_coefficients)):
                next_coefficients[k] += k * logistic_coefficients[k]
                next_coefficients[k + 1] -= k * logistic_coefficients[k]
            logistic_coefficients = next_coefficients
        beta_factor = mp.fprod(mp.mpf("0.5") - k for k in range(beta_order)) / 2 ** beta_order

        def integrand(t):
            x = t * t
            z = x - eta
            if eta_order == 0:
                occupancy = mp.exp(-z - shift) / (1 + mp.exp(-z)) if z >= 0 else mp.exp(-shift) / (1 + mp.exp(z))
            else:
                small = mp.exp(-abs(z))
                small /= 1 + small
                occupancy = mp.polyval(list(reversed(logistic_coefficients)), small) * mp.exp(-shift)
                if z < 0 and eta_order % 2 == 0:
                    occupancy = -occupancy
            return (2 * beta_factor * t ** (2 * order + 2 + 2 * beta_order) *
                    (1 + beta * x / 2) ** (mp.mpf("0.5") - beta_order) * occupancy)

        split = {mp.mpf(0), mp.mpf(1), mp.mpf(4), mp.mpf(16), mp.mpf(64), mp.mpf(256)}
        if beta > 0:
            split.update(2 * mp.mpf(100) ** scale / beta for scale in range(-1, 8))
        if eta > 0:
            split.update(eta * fraction for fraction in (mp.mpf("0.25"), mp.mpf("0.5")))
            split.update(eta + offset for offset in (-256, -64, -16, -4, 0, 4, 16, 64, 256) if eta + offset > 0)
        # Subdivisions far beyond the relevant support are unnecessary, especially
        # for tiny beta whose crossover may be at x=2e12.
        ceiling = max(eta, mp.mpf(0)) + max(512, 4 * digits)
        points = [mp.sqrt(x) for x in sorted(split) if x < ceiling]
        points.extend((mp.sqrt(ceiling), mp.inf))
        value = mp.quad(integrand, points, method="tanh-sinh") * mp.exp(shift)
        return +value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("/tmp/mathlib_fermi_dirac_reference.json"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/fermi_dirac_reference.hpp")
    parser.add_argument("--digits", type=int, default=100)
    parser.add_argument("--verify-digits", type=int, default=130)
    args = parser.parse_args()
    mp.mp.dps = args.verify_digits
    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    maximum = mp.mpf(0)
    for eta, beta in CASES:
        for order in range(4):
            key = f"{eta},{beta},{order}"
            if key not in cache or cache[key].get("digits") != [args.digits, args.verify_digits]:
                low = direct(order, eta, beta, args.digits)
                high = direct(order, eta, beta, args.verify_digits)
                disagreement = abs(low / high - 1)
                if disagreement >= mp.mpf("1e-85"):
                    raise RuntimeError(f"precision verification failed: {key}: {disagreement}")
                if mp.mpf(beta) == 0:
                    index = mp.mpf(order) + mp.mpf("0.5")
                    polylog = -mp.gamma(index + 1) * mp.polylog(index + 1, -mp.exp(mp.mpf(eta)))
                    if abs(polylog / high - 1) >= mp.mpf("1e-110"):
                        raise RuntimeError(f"polylog cross-check failed: {key}")
                cache[key] = {"value": mp.nstr(high, 90), "relative_disagreement": mp.nstr(disagreement, 8),
                              "digits": [args.digits, args.verify_digits]}
                args.cache.write_text(json.dumps(cache, indent=2) + "\n")
                print(f"verified eta={eta} beta={beta} n={order}+1/2 error={mp.nstr(disagreement, 4)}", flush=True)
            maximum = max(maximum, mp.mpf(cache[key]["relative_disagreement"]))
    derivative_maximum = mp.mpf(0)
    for eta, beta, eta_order, beta_order in DERIVATIVE_CASES:
        extra_digits = 50 if mp.mpf(beta) >= mp.mpf("1e6") and eta_order >= 3 else 0
        precisions = [args.digits + extra_digits, args.verify_digits + extra_digits]
        for order in range(4):
            key = f"derivative:{eta},{beta},{order},{eta_order},{beta_order}"
            if key not in cache or cache[key].get("digits") != precisions:
                low = direct(order, eta, beta, precisions[0], eta_order, beta_order)
                high = direct(order, eta, beta, precisions[1], eta_order, beta_order)
                disagreement = abs(low / high - 1)
                if disagreement >= mp.mpf("1e-85"):
                    raise RuntimeError(f"derivative precision verification failed: {key}: {disagreement}")
                if mp.mpf(beta) == 0:
                    index = mp.mpf(order) + mp.mpf("0.5") + beta_order
                    factor = mp.fprod(mp.mpf("0.5") - k for k in range(beta_order)) / 2 ** beta_order
                    polylog = -factor * mp.gamma(index + 1) * mp.polylog(index + 1 - eta_order, -mp.exp(mp.mpf(eta)))
                    if abs(polylog / high - 1) >= mp.mpf("1e-110"):
                        raise RuntimeError(f"derivative polylog cross-check failed: {key}")
                cache[key] = {"value": mp.nstr(high, 90), "relative_disagreement": mp.nstr(disagreement, 8),
                              "digits": precisions}
                args.cache.write_text(json.dumps(cache, indent=2) + "\n")
                print(f"verified derivative eta={eta} beta={beta} n={order}+1/2 orders={eta_order},{beta_order} error={mp.nstr(disagreement, 4)}", flush=True)
            derivative_maximum = max(derivative_maximum, mp.mpf(cache[key]["relative_disagreement"]))
    lines = [
        "#pragma once", "", "#include <array>", "", "namespace fermi_dirac_reference {", "",
        f"// Independent mpmath direct quadrature at {args.digits} and {args.verify_digits} decimal digits.",
        "// beta=0 also checked against -Gamma(n+1) Li_(n+1)(-exp(eta)).",
        f"// Maximum relative disagreement between precisions: {mp.nstr(maximum, 8)}.",
        "// Regenerate with tests/generate_fermi_dirac_reference.py (development only).",
        "struct Case {", "    long double eta;", "    long double beta;", "    std::array<long double, 4> values;", "};", "",
        f"inline constexpr std::array<Case, {len(CASES)}> cases{{{{",
    ]
    for eta, beta in CASES:
        values = [cache[f"{eta},{beta},{order}"]["value"] for order in range(4)]
        lines.append(f"    {{{eta if '.' in eta or 'e' in eta else eta + '.0'}L, {beta if '.' in beta or 'e' in beta else beta + '.0'}L, {{{{")
        lines.extend("        " + value + "L" + ("," if i < 3 else "") for i, value in enumerate(values))
        lines.append("    }}},")
    lines.extend(("}};", "", "// Mixed partials differentiate the integrand analytically before direct quadrature.",
                  "// Strongly cancelling large-beta derivatives use 50 additional decimal digits.",
                  f"// Maximum relative disagreement between precisions: {mp.nstr(derivative_maximum, 8)}.",
                  "struct DerivativeCase {", "    long double eta;", "    long double beta;",
                  "    int etaOrder;", "    int betaOrder;", "    std::array<long double, 4> values;", "};", "",
                  f"inline constexpr std::array<DerivativeCase, {len(DERIVATIVE_CASES)}> derivatives{{{{"))
    for eta, beta, eta_order, beta_order in DERIVATIVE_CASES:
        values = [cache[f"derivative:{eta},{beta},{order},{eta_order},{beta_order}"]["value"] for order in range(4)]
        lines.append(f"    {{{eta if '.' in eta or 'e' in eta else eta + '.0'}L, {beta if '.' in beta or 'e' in beta else beta + '.0'}L, {eta_order}, {beta_order}, {{{{")
        lines.extend("        " + value + "L" + ("," if i < 3 else "") for i, value in enumerate(values))
        lines.append("    }}},")
    lines.extend(("}};", "", "} // namespace fermi_dirac_reference", ""))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines))
    print(f"wrote {args.output}; maximum relative disagreement={mp.nstr(maximum, 8)}, derivatives={mp.nstr(derivative_maximum, 8)}", flush=True)


if __name__ == "__main__":
    main()
