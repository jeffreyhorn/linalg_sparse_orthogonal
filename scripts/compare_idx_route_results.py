#!/usr/bin/env python3
"""Compare the complete Sprint 231 local/hosted 32- and 64-bit route corpus."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re


# rows, columns, final nnz, expected factor status. Public enum values are
# recorded literally so a status drift cannot silently change the expectation.
CASES = {
    "sparse-general": (4, 4, 12, 0), "symmetric-lower": (4, 4, 12, 0),
    "symmetric-upper": (4, 4, 12, 0), "integer-general": (4, 4, 12, 0),
    "pattern-diagonal": (4, 4, 4, 0), "diagonal-8": (8, 8, 8, 0),
    "dense-4": (4, 4, 16, 0), "banded-64": (64, 64, 190, 0),
    "permuted": (4, 4, 12, 0), "duplicate": (4, 4, 12, 0),
    "final-zero": (4, 4, 12, 0), "zero-rhs": (4, 4, 12, 0),
    "nos4": (100, 100, 594, 0), "indefinite": (2, 2, 2, 12),
    "zero": (2, 2, 0, 12), "nonsymmetric": (2, 2, 3, 12),
    "rectangular": (2, 3, 1, 9),
}

# Independent ||A||inf and ||b||inf bounds from the frozen mathematical
# fixtures, not the reported backward error. Round nos4's decimal reference
# norms upward to cover coefficient/RHS accumulation differences across hosts.
REFERENCE_NORMS = {
    "sparse-general": (10.0, 13.0), "symmetric-lower": (10.0, 13.0),
    "symmetric-upper": (10.0, 13.0), "integer-general": (10.0, 13.0),
    "pattern-diagonal": (1.0, 3.0), "diagonal-8": (9.0, 72.0),
    "dense-4": (11.0, 19.0), "banded-64": (6.0, 193.0),
    "permuted": (10.0, 13.0), "duplicate": (10.0, 13.0),
    "final-zero": (10.0, 13.0), "zero-rhs": (10.0, 0.0),
    "nos4": (0.943108355, 2.500879429),
}


def expected_solution(name):
    rows, _, _, _ = CASES[name]
    if name == "zero-rhs":
        return [0.0] * rows
    if name == "permuted":
        return [3.0, 1.0, -1.0, -2.0]
    if rows == 4:
        return [1.0, -2.0, 3.0, -1.0]
    return [float(i + 1) for i in range(rows)]


def parse_records(text, width):
    if "[FAIL]" in text or "ALL TESTS PASSED" not in text:
        raise ValueError(f"idx{width}: functional owner did not pass")
    for group in ("test_s231_route_positive_corpus", "test_s231_route_non_spd_and_shape_corpus",
                  "test_s231_corpus_oracle_corruption"):
        if f"[PASS] {group}" not in text:
            raise ValueError(f"idx{width}: missing passing group {group}")
    records = {}
    for line in text.splitlines():
        if "S231_CASE\t" not in line:
            continue
        fields = line[line.index("S231_CASE\t"):].split("\t")
        if len(fields) != 17:
            raise ValueError(f"idx{width}: malformed record")
        _, name, bits, rows, cols, nnz, signature, *rest = fields
        if name not in CASES or name in records:
            raise ValueError(f"idx{width}: unexpected or duplicate case {name}")
        expected_rows, expected_cols, expected_nnz, expected_factor = CASES[name]
        if (int(bits), int(rows), int(cols), int(nnz)) != (
                width, expected_rows, expected_cols, expected_nnz):
            raise ValueError(f"idx{width}: width/shape/count mismatch in {name}")
        if not re.fullmatch(r"[0-9a-f]{16}", signature) or int(signature, 16) == 0:
            raise ValueError(f"idx{width}: invalid CSC signature in {name}")
        load, export, reconstruct, factor, solve, selected = map(int, rest[:6])
        expected_solve = 0 if expected_factor == 0 else -1
        expected_selected = -1 if expected_factor == 9 else 1
        if (load, export, reconstruct, factor, solve, selected) != (
                0, 0, 0, expected_factor, expected_solve, expected_selected):
            raise ValueError(f"idx{width}: stage/backend mismatch in {name}")
        record = {"signature": signature, "factor_status": factor, "nnz": expected_nnz}
        if expected_factor:
            if rest[6:] != ["NA"] * 4:
                raise ValueError(f"idx{width}: numerical output claimed after failure in {name}")
        else:
            residual, backward, forward = map(float, rest[6:9])
            x = [float(value) for value in rest[9].split(",")]
            if len(x) != expected_rows or not all(math.isfinite(v) for v in x):
                raise ValueError(f"idx{width}: invalid solution in {name}")
            if not all(math.isfinite(v) and v >= 0 for v in (residual, backward, forward)):
                raise ValueError(f"idx{width}: non-finite/negative metric in {name}")
            reference = expected_solution(name)
            limit = 1e-12 + 1e-10 * max(map(abs, reference))
            actual_error = max(abs(a - b) for a, b in zip(x, reference))
            if backward > 1e-12 or forward > limit or actual_error > limit:
                raise ValueError(f"idx{width}: numerical bound exceeded in {name}")
            a_norm, b_norm = REFERENCE_NORMS[name]
            scale = max(1.0, a_norm * max(map(abs, x)) + b_norm)
            if not math.isfinite(scale) or residual > 1e-12 * scale:
                raise ValueError(f"idx{width}: true residual bound exceeded in {name}")
            record.update(x=x, residual=residual, backward=backward, forward=forward)
        records[name] = record
    if set(records) != set(CASES):
        raise ValueError(f"idx{width}: missing cases: {sorted(set(CASES) - set(records))}")
    return records


def compare(text32, text64):
    left, right = parse_records(text32, 32), parse_records(text64, 64)
    results = []
    for name, (_, _, _, expected_factor) in CASES.items():
        a, b = left[name], right[name]
        if a["signature"] != b["signature"]:
            raise ValueError(f"CSC structure/value disagreement in {name}")
        result = {"case": name, "nnz": a["nnz"], "csc_signature": a["signature"],
                  "factor_status": expected_factor}
        if not expected_factor:
            delta = max(abs(x - y) for x, y in zip(a["x"], b["x"]))
            limit = 1e-12 + 1e-10 * max(abs(v) for v in expected_solution(name))
            if delta > limit:
                raise ValueError(f"solution disagreement in {name}")
            result.update(max_solution_delta=delta, residual32=a["residual"],
                          residual64=b["residual"], backward32=a["backward"],
                          backward64=b["backward"], forward32=a["forward"], forward64=b["forward"])
        results.append(result)
    return {"protocol": "s231-route-parity-v1", "result": "PASS", "positive_cases": 13,
            "negative_cases": 4, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log32", type=Path)
    parser.add_argument("log64", type=Path)
    args = parser.parse_args()
    try:
        raw32, raw64 = args.log32.read_bytes(), args.log64.read_bytes()
        result = compare(raw32.decode("utf-8"), raw64.decode("utf-8"))
        result["log_sha256"] = {"32": hashlib.sha256(raw32).hexdigest(),
                                "64": hashlib.sha256(raw64).hexdigest()}
    except (OSError, UnicodeError, ValueError) as exc:
        parser.exit(1, f"idx-route-parity: FAIL: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
