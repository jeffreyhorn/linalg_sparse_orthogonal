#!/usr/bin/env python3
"""Regression controls for missing/corrupted width-parity observations."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_idx_route_results import CASES, compare, expected_solution


def sample(width):
    lines = ["ALL TESTS PASSED", "[PASS] test_s231_route_positive_corpus",
             "[PASS] test_s231_route_non_spd_and_shape_corpus",
             "[PASS] test_s231_corpus_oracle_corruption"]
    for name, (rows, cols, nnz, factor) in CASES.items():
        numeric = ["NA"] * 4 if factor else [
            "0", "0", "0", ",".join(map(str, expected_solution(name)))]
        fields = ["S231_CASE", name, width, rows, cols, nnz, "0123456789abcdef",
                  0, 0, 0, factor, -1 if factor else 0, -1 if factor == 9 else 1, *numeric]
        lines.append("\t".join(map(str, fields)))
    return "\n".join(lines)


class RouteParityTests(unittest.TestCase):
    def test_complete_pair(self):
        result = compare(sample(32), sample(64))
        self.assertEqual(len(result["cases"]), 17)
        self.assertEqual(result["result"], "PASS")

    def test_mutations_reject(self):
        good = sample(64)
        lines = good.splitlines()
        row = next(i for i, line in enumerate(lines) if line.startswith("S231_CASE\t"))
        mutations = ["\n".join(lines[:row] + lines[row+1:]), "\n".join(lines[:row]),
                     good + "\n" + lines[row],
                     good.replace("sparse-general", "unrecognized"),
                     good.replace("[PASS] test_s231_route_positive_corpus", "not executed"),
                     good + "\n[FAIL] other_case"]
        for column, value in [(2, "32"), (5, "99"), (6, "ffffffffffffffff"),
                              (10, "12"), (12, "0"), (13, "nan"), (14, "inf"),
                              (15, "-1"), (16, "0,0,0,0")]:
            changed = list(lines)
            fields = changed[row].split("\t")
            fields[column] = value
            changed[row] = "\t".join(fields)
            mutations.append("\n".join(changed))
        negative_row = next(i for i, line in enumerate(lines) if line.startswith("S231_CASE\tindefinite\t"))
        for column, value in [(11, "0"), (13, "0")]:
            changed = list(lines)
            fields = changed[negative_row].split("\t")
            fields[column] = value
            changed[negative_row] = "\t".join(fields)
            mutations.append("\n".join(changed))
        for mutation in mutations:
            with self.subTest(mutation=mutation[-120:]):
                with self.assertRaises(ValueError):
                    compare(sample(32), mutation)

    def test_near_zero_residual_order_difference_is_allowed(self):
        original = sample(64)
        changed = original.replace("\t0\t0\t0\t1.0,", "\t1e-15\t1e-17\t0\t1.0,")
        self.assertNotEqual(original, changed)
        self.assertEqual(compare(sample(32), changed)["result"], "PASS")

    def test_oversized_finite_residual_rejects_at_either_width(self):
        for width in (32, 64):
            for name, (_, _, _, factor) in CASES.items():
                if factor:
                    continue
                for residual in ("1e-8", "1e200"):
                    with self.subTest(width=width, case=name, residual=residual):
                        lines = sample(width).splitlines()
                        row = next(i for i, line in enumerate(lines)
                                   if line.startswith(f"S231_CASE\t{name}\t"))
                        fields = lines[row].split("\t")
                        fields[13] = residual
                        lines[row] = "\t".join(fields)
                        changed = "\n".join(lines)
                        with self.assertRaises(ValueError):
                            compare(changed if width == 32 else sample(32),
                                    changed if width == 64 else sample(64))

    def test_independent_sparse_fixture_residual_scale(self):
        # The frozen sparse fixture has ||A||inf=10, ||b||inf=13, ||x||inf=3.
        lines = sample(64).splitlines()
        row = next(i for i, line in enumerate(lines)
                   if line.startswith("S231_CASE\tsparse-general\t"))
        for residual, accepted in (("4.2e-11", True), ("4.4e-11", False)):
            fields = lines[row].split("\t")
            fields[13] = residual
            changed = list(lines)
            changed[row] = "\t".join(fields)
            if accepted:
                self.assertEqual(compare(sample(32), "\n".join(changed))["result"], "PASS")
            else:
                with self.assertRaises(ValueError):
                    compare(sample(32), "\n".join(changed))


if __name__ == "__main__":
    unittest.main()
