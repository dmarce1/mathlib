#!/usr/bin/env python3
"""Independent scalar-quadrature oracle for a small Timmes moment coefficient.

Requires mpmath. Run with --precision 70 and --precision 90 to reproduce the
reference values in timmes_helmholtz.cpp. This validates four selected moments,
not the complete generated table or its interpolation.
"""

import argparse

import mpmath as mp


def occupation_kernel(x):
    """Return 2 q''(x) + x q'''(x), for q(x) = 1/(1+exp(x))."""
    q = 1 / (1 + mp.exp(x))
    r = q * (1 - q)
    return 2 * r * (1 - 2 * q) - x * r * (1 - 6 * q + 6 * q * q)


def mixed_density_coefficient(beta, zeta):
    # N = 3 integral E sqrt(E²-1) (q((E-z)/beta)-q((E+z)/beta)) dE.
    # Differentiate twice in z and once in beta, holding E fixed, then apply
    # the normalized Taylor factor beta³/2 and x=(E-z)/beta. Unlike the C++
    # implementation, no Fermi-integral or polynomial/remainder decomposition
    # is used in this independent high-precision scalar integral.
    lower = 1 / beta - zeta

    def integrand(x):
        energy = beta * (x + zeta)
        weight = energy * mp.sqrt(max(mp.mpf(0), energy * energy - 1))
        return weight * (occupation_kernel(x) - occupation_kernel(x + 2 * zeta))

    intervals = [lower, lower + 1, -8, 0, 8, 24, 64, 128, 200, mp.inf]
    return -mp.mpf("1.5") * beta * mp.quad(integrand, intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", type=int, default=90)
    args = parser.parse_args()
    if args.precision < 30:
        parser.error("use at least 30 decimal digits")
    mp.mp.dps = args.precision
    zeta = mp.mpf(16)
    for value in ("0.5", "4", "16", "100"):
        beta = mp.mpf(value)
        coefficient = mixed_density_coefficient(beta, zeta)
        print(f"beta={value}, zeta=16, N_21={mp.nstr(coefficient, min(60, args.precision - 10))}", flush=True)


if __name__ == "__main__":
    main()
