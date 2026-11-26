#!/usr/bin/env python3
"""Check three pair-onset table points with a high-precision dilute-gas oracle.

Requires mpmath. The relativistic Maxwell-Boltzmann integral uses exact K_2,
then includes the leading Fermi correction. This independently checks the
large mixed-derivative discrepancies at three selected original-grid points;
it is not an oracle over the complete table domain.
"""

import argparse
import json
from pathlib import Path

import mpmath as mp

from compare_timmes_table import BLOCKS, read_table


def oracle(d, temperature):
    mass = mp.mpf("9.1093821545e-28")
    c = mp.mpf("2.99792458e10")
    h = mp.mpf("6.6260689633e-27")
    k = mp.mpf("1.380650424e-16")
    avogadro = mp.mpf("6.0221417930e23")
    rest = mass * c * c
    beta = k * temperature / rest
    prefactor = 8 * mp.pi * (mass * c / h) ** 3

    def density_amplitude(order):
        # A_l=C beta/l K_2(l/beta). Its exact first two T derivatives avoid
        # repeatedly differentiating expensive Bessel functions numerically.
        x = order / beta
        K1, K2 = mp.besselk(1, x), mp.besselk(2, x)
        value = prefactor * beta / order * K2
        first = prefactor / order * (3 * K2 + x * K1) * k / rest
        second = prefactor / order ** 2 * (x * x * K1 + (6 * x + x ** 3) * K2) * (k / rest) ** 2
        return lambda T: value + first * (T - temperature) + second * (T - temperature) ** 2 / 2

    A = density_amplitude(1)
    B = density_amplitude(2)

    def chemical_parameter(density, T):
        return mp.asinh(avogadro * density / (2 * A(T)))

    def number_sum(density, T):
        return mp.sqrt((avogadro * density) ** 2 + 4 * A(T) ** 2)

    def free_energy(density, T):
        n = avogadro * density
        mu = k * T * chemical_parameter(density, T) - rest
        return (n * mu - k * T * number_sum(density, T)) / density

    # First-order Legendre-transform perturbation at fixed net number:
    # delta F = kT A_2 cosh(2 zeta)/d. For the total number, the root shift
    # cancels all density dependence: delta N_sum = -2 A_2.
    def free_correction(density, T):
        return k * T * B(T) * mp.cosh(2 * chemical_parameter(density, T)) / density

    def number_correction(density, T):
        return -2 * B(T)

    values, corrections = [], []
    for block, function, correction in zip(BLOCKS, (free_energy, number_sum), (free_correction, number_correction)):
        for _, a, b in block:
            values.append(mp.diff(function, (d, temperature), (a, b)))
            corrections.append(mp.diff(correction, (d, temperature), (a, b)))
    zeta = chemical_parameter(d, temperature)
    return values, corrections, {"beta": beta, "zeta": zeta,
                                "electron_fugacity": mp.exp(zeta - 1 / beta),
                                "positron_fugacity": mp.exp(-zeta - 1 / beta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--precision", type=int, default=90)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.precision < 40:
        parser.error("use at least 40 decimal digits")
    mp.mp.dps = args.precision
    candidate = read_table(args.candidate, 541 * 201)
    reference = read_table(args.reference, 541 * 201, full_layout=True)
    names = [name for block in BLOCKS for name, _, _ in block]
    report = []
    for i, j in ((0, 104), (24, 104), (63, 106)):
        # Match the generator's double physical coordinates, then retain their
        # exact binary values throughout the higher-precision oracle.
        d = mp.mpf(10.0 ** (-12.0 + i * (27.0 / 540.0)))
        T = mp.mpf(10.0 ** (3.0 + j * (10.0 / 200.0)))
        values, corrections, state = oracle(d, T)
        row = j * 541 + i
        point = {"i": i, "j": j, "d": mp.nstr(d, 40), "T": mp.nstr(T, 40),
                 "state": {key: mp.nstr(value, 40) for key, value in state.items()}, "columns": []}
        print(f"i={i}, j={j}, d={float(d):.17g}, T={float(T):.17g}, "
              f"max fugacity={float(max(state['electron_fugacity'], state['positron_fugacity'])):.6e}", flush=True)
        for column, (name, value, correction) in enumerate(zip(names, values, corrections)):
            corrected = value + correction
            new, old = mp.mpf(candidate[column][row]), mp.mpf(reference[column][row])
            new_error = abs((new - corrected) / corrected) if corrected else abs(new)
            old_error = abs((old - corrected) / corrected) if corrected else abs(old)
            point["columns"].append({"name": name, "maxwell_boltzmann": mp.nstr(value, 60),
                                     "leading_fermi_correction": mp.nstr(correction, 60),
                                     "candidate": float(new), "reference": float(old),
                                     "candidate_relative_error": float(new_error),
                                     "reference_relative_error": float(old_error)})
            print(f"  {name:10s} oracle={mp.nstr(corrected, 22):>28s} "
                  f"candidate_rel={float(new_error):.5e} original_rel={float(old_error):.5e}", flush=True)
        report.append(point)
    if args.json:
        args.json.write_text(json.dumps({"decimal_precision": args.precision, "points": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
