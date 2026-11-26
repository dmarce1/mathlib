#!/usr/bin/env python3
"""Compare free-energy and number-density blocks with Timmes' original table.

The candidate has two blocks (9 free-energy plus 4 number-density columns).
The reference has the original four blocks; its separate pressure-derivative
and chemical-potential blocks are validated but excluded from the comparison.

This is a comparison with a historical table, not an accuracy certificate: some
of its small mixed derivatives were formed by cancellation. Report ordinary
reference-relative errors and errors scaled to the value/first-derivative scale
of each physical field, so those cases can be distinguished.
"""

import argparse
from array import array
import json
import math
from pathlib import Path
import sys


ORIGINAL_BLOCKS = (
    (("f", 0, 0), ("f_d", 1, 0), ("f_T", 0, 1), ("f_dd", 2, 0),
     ("f_TT", 0, 2), ("f_dT", 1, 1), ("f_ddT", 2, 1),
     ("f_dTT", 1, 2), ("f_ddTT", 2, 2)),
    (("P_d", 0, 0), ("P_dd", 1, 0), ("P_dT", 0, 1), ("P_ddT", 1, 1)),
    (("eta", 0, 0), ("eta_d", 1, 0), ("eta_T", 0, 1), ("eta_dT", 1, 1)),
    (("N_sum", 0, 0), ("N_sum_d", 1, 0), ("N_sum_T", 0, 1),
     ("N_sum_dT", 1, 1)),
)
BLOCKS = (ORIGINAL_BLOCKS[0], ORIGINAL_BLOCKS[3])


def read_table(path, count, full_layout=False):
    columns = []
    blocks = ORIGINAL_BLOCKS if full_layout else BLOCKS
    with path.open(encoding="ascii") as stream:
        line_number = 0
        for block_index, block in enumerate(blocks):
            values = [array("d") for _ in block]
            for _ in range(count):
                line_number += 1
                fields = stream.readline().split()
                if len(fields) != len(block):
                    raise ValueError(f"{path}:{line_number}: expected {len(block)} columns, got {len(fields)}")
                for column, field in zip(values, fields):
                    value = float(field.replace("D", "E").replace("d", "e"))
                    if not math.isfinite(value):
                        raise ValueError(f"{path}:{line_number}: nonfinite value {field}")
                    column.append(value)
            if not full_layout or block_index in (0, 3):
                columns.extend(values)
        if any(line.strip() for line in stream):
            raise ValueError(f"{path}: extra data after {len(blocks)} table blocks")
    return columns


def quantile(sorted_values, fraction):
    if not sorted_values:
        return None
    x = fraction * (len(sorted_values) - 1)
    i = int(x)
    return sorted_values[i] + (x - i) * (sorted_values[min(i + 1, len(sorted_values) - 1)] - sorted_values[i])


def compare(candidate, reference, args):
    nd, nt = args.density_count, args.temperature_count
    density = [10 ** (args.density_min_power + i * (args.density_max_power - args.density_min_power) / (nd - 1)) for i in range(nd)]
    temperature = [10 ** (args.temperature_min_power + j * (args.temperature_max_power - args.temperature_min_power) / (nt - 1)) for j in range(nt)]
    report = []
    start = 0
    for block in BLOCKS:
        # Density runs fastest in each block. Scale with the larger value or
        # physical first derivative from either table, without a unitful floor.
        derivative_columns = (1, 2)
        scales = array("d")
        for index in range(nd * nt):
            d, T = density[index % nd], temperature[index // nd]
            scales.append(max(abs(table[start][index]) for table in (candidate, reference)))
            for column, coordinate in zip(derivative_columns, (d, T)):
                scales[-1] = max(scales[-1], *(abs(table[start + column][index]) * coordinate for table in (candidate, reference)))
        for offset, (name, a, b) in enumerate(block):
            c, r = candidate[start + offset], reference[start + offset]
            relative = []
            zero_reference = 0
            zero_mismatch = 0
            largest_relative = (-1.0, 0)
            largest_scaled = (-1.0, 0)
            above_threshold = 0
            for index, (actual, old) in enumerate(zip(c, r)):
                error = abs(actual - old)
                if old != 0:
                    fraction = error / abs(old)
                    relative.append(fraction)
                    if fraction > largest_relative[0]:
                        largest_relative = (fraction, index)
                else:
                    zero_reference += 1
                    zero_mismatch += actual != 0
                d, T = density[index % nd], temperature[index // nd]
                scaled = error * d ** a * T ** b / scales[index] if scales[index] else 0.0
                above_threshold += scaled > args.threshold
                if scaled > largest_scaled[0]:
                    largest_scaled = (scaled, index)
            relative.sort()

            def location(worst):
                index = worst[1]
                return {"error": worst[0], "d": density[index % nd], "T": temperature[index // nd],
                        "candidate": c[index], "reference": r[index]}

            report.append({"column": name,
                           "reference_relative": {"median": quantile(relative, 0.5),
                                                  "p90": quantile(relative, 0.9),
                                                  "p99": quantile(relative, 0.99),
                                                  "worst": location(largest_relative) if relative else None},
                           "zero_reference_count": zero_reference,
                           "zero_reference_nonzero_candidate_count": zero_mismatch,
                           "field_scaled_worst": location(largest_scaled),
                           "field_scaled_above_threshold": above_threshold})
        start += len(block)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--candidate-full-layout", action="store_true",
                        help="read an original four-block candidate and compare only its free-energy and number-density blocks")
    parser.add_argument("--density-count", type=int, default=541)
    parser.add_argument("--temperature-count", type=int, default=201)
    parser.add_argument("--density-min-power", type=float, default=-12)
    parser.add_argument("--density-max-power", type=float, default=15)
    parser.add_argument("--temperature-min-power", type=float, default=3)
    parser.add_argument("--temperature-max-power", type=float, default=13)
    parser.add_argument("--threshold", type=float, default=1e-5,
                        help="report counts exceeding this field-scaled discrepancy; not a pass/fail tolerance")
    parser.add_argument("--json", type=Path, help="write complete machine-readable comparison")
    args = parser.parse_args()
    if min(args.density_count, args.temperature_count) < 2 or not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("grid dimensions must be at least two and threshold finite and nonnegative")
    count = args.density_count * args.temperature_count
    candidate = read_table(args.candidate, count, args.candidate_full_layout)
    reference = read_table(args.reference, count, full_layout=True)
    report = compare(candidate, reference, args)
    print(f"Validated {count} finite points; comparing 9 free-energy and 4 number-density columns.")
    print("Relative errors use |candidate-reference|/|reference|, excluding exact reference zeros.")
    print("Field-scaled errors multiply by d^a T^b and divide by the field value/first-derivative scale.")
    print("Historical mixed derivatives may contain cancellation noise; differences are not independently verified errors.")
    print(f"{'column':12s} {'median rel':>12s} {'p90 rel':>12s} {'p99 rel':>12s} {'max rel':>12s} {'max scaled':>12s} {'count':>8s}")
    for column in report:
        rel = column["reference_relative"]
        values = [rel[key] for key in ("median", "p90", "p99")] + [rel["worst"]["error"] if rel["worst"] else None]
        numbers = " ".join(f"{value:12.4e}" if value is not None else f"{'n/a':>12s}" for value in values)
        print(f"{column['column']:12s} {numbers} {column['field_scaled_worst']['error']:12.4e} {column['field_scaled_above_threshold']:8d}")
        worst = column["field_scaled_worst"]
        print(f"  max scaled at d={worst['d']:.8e}, T={worst['T']:.8e}: candidate={worst['candidate']:.8e}, reference={worst['reference']:.8e}; reference zeros={column['zero_reference_count']}, nonzero candidates there={column['zero_reference_nonzero_candidate_count']}")
    if args.json:
        payload = {"candidate": str(args.candidate), "reference": str(args.reference),
                   "candidate_full_layout": args.candidate_full_layout,
                   "grid": {"density_count": args.density_count, "temperature_count": args.temperature_count,
                            "density_min_power": args.density_min_power, "density_max_power": args.density_max_power,
                            "temperature_min_power": args.temperature_min_power, "temperature_max_power": args.temperature_max_power},
                   "threshold": args.threshold, "columns": report}
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
