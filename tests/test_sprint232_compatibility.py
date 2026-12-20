#!/usr/bin/env python3
"""Independent fixtures and frozen tool contracts for the Sprint 232 extraction."""

import contextlib
import copy
from fractions import Fraction
import inspect
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_sprint232_compatibility as adapter
import normalize_report_index as normalizer
import test_cg_contract_gate_registration as guard


def exact_residual_squared(case, x):
    if any(isinstance(value, float) and not math.isfinite(value) for value in x):
        raise ValueError("nonfinite oracle vector")
    values = [Fraction(value) for value in x]
    b = [Fraction(value) for value in case["b"]]
    residual = [sum(Fraction(a) * v for a, v in zip(row, values)) - rhs
                for row, rhs in zip(case["A"], b)]
    numerator = sum(value * value for value in residual)
    denominator = sum(value * value for value in b)
    return numerator / denominator if denominator else numerator


class CompatibilityTests(unittest.TestCase):
    def test_cli_policy_and_evidence_goldens(self):
        records = adapter.check()
        self.assertEqual(len(records), 18)
        self.assertTrue(all(record["match"] for record in records))

    def test_imported_names_and_signatures_remain_compatible(self):
        exports = json.loads((adapter.FIXTURES / "imports.json").read_text())
        for name, expected in exports.items():
            value = getattr(normalizer, name)
            actual = str(inspect.signature(value)) if inspect.isfunction(value) else "class"
            self.assertEqual(actual, expected, name)

    def test_oracle_rejects_changed_verdict_diagnostic_and_row_order(self):
        golden = json.loads((adapter.FIXTURES / "goldens/observations.json").read_text())[0]
        for field in ("exit_code", "stdout", "stderr", "tsv"):
            changed = copy.deepcopy(golden)
            if field == "exit_code":
                changed[field] = 99
            elif field == "tsv":
                lines = changed[field].splitlines(keepends=True)
                lines[1], lines[2] = lines[2], lines[1]
                changed[field] = "".join(lines)
            else:
                changed[field] += "changed diagnostic"
            with self.subTest(field=field), mock.patch.object(adapter, "run_case", return_value=changed):
                with self.assertRaisesRegex(ValueError, "contract differs"):
                    adapter.check()

    def test_rational_matrix_oracles_are_independent_and_finite_aware(self):
        cases = json.loads((adapter.FIXTURES / "cg-invariants.json").read_text())["cases"]
        for case in cases:
            with self.subTest(case=case["name"]):
                self.assertEqual(exact_residual_squared(case, case["expected_x"]),
                                 Fraction(case["residual_squared"]))
                for bad in (math.nan, math.inf, -math.inf):
                    vector = list(case["expected_x"])
                    vector[0] = bad
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        exact_residual_squared(case, vector)
                vector = list(case["expected_x"])
                vector[0] = Fraction(vector[0]) + 100
                self.assertNotEqual(exact_residual_squared(case, vector),
                                    Fraction(case["residual_squared"]))

    def test_c_fixture_inputs_match_the_frozen_rational_corpus(self):
        path = ROOT / "tests/test_cg_frozen_invariants.h"
        if not path.exists():
            self.skipTest("C corpus is introduced by Day 4")
        source = path.read_text().split("s232_frozen_cases[] = {", 1)[1].split("};", 1)[0]
        entries = re.split(r'\.name\s*=\s*"([^"]+)"', source)[1:]
        cases = json.loads((adapter.FIXTURES / "cg-invariants.json").read_text())["cases"]
        self.assertEqual(entries[::2], [case["name"] for case in cases])

        def rational(text):
            parts = text.replace("(", "").replace(")", "").strip().split("/")
            if not 1 <= len(parts) <= 2:
                raise ValueError("unsupported C fixture number")
            return Fraction(parts[0].strip()) / (Fraction(parts[1].strip()) if len(parts) == 2 else 1)

        for case, body in zip(cases, entries[1::2]):
            with self.subTest(case=case["name"]):
                for field, expected in (("dense", sum(case["A"], [])), ("b", case["b"]),
                                        ("x0", case["x0"]), ("expected_x", case["expected_x"])):
                    text = re.search(r"\." + field + r"\s*=\s*\{([^}]+)\}", body)[1]
                    actual = [rational(value) for value in text.split(",") if value.strip()]
                    self.assertEqual(actual, [Fraction(value) for value in expected], field)
                for field, expected in (("n", len(case["b"])), ("max_iter", case["max_iter"]),
                                        ("expected_iterations", case["iterations"]),
                                        ("tol", case["solver_tolerance"])):
                    text = re.search(r"\." + field + r"\s*=\s*([^,}\n]+)", body)[1]
                    self.assertEqual(rational(text), Fraction(expected), field)
                status = re.search(r"\.expected_status\s*=\s*(\w+)", body)[1]
                self.assertEqual(status, case["status"])
                residual = re.search(r"\.expected_relative_residual\s*=\s*([^,}\n]+)", body)[1]
                self.assertEqual(rational(residual) ** 2, Fraction(case["residual_squared"]))

    def test_each_legacy_case_has_exactly_one_execution_owner(self):
        plan = json.loads((ROOT / "docs/planning/EPIC_21/SPRINT_232/artifacts/"
                           "day2-c-and-test-migration-map.json").read_text())
        focused = ROOT / "tests/test_cg_contract.c"
        extracted = focused.exists()
        sources = {"tests/test_iterative.c": (ROOT / "tests/test_iterative.c").read_text()}
        if extracted:
            sources["tests/test_cg_contract.c"] = focused.read_text()
        for case in plan["test_moves"]:
            owners = [name for name, source in sources.items()
                      for registered in re.findall(r"RUN_TEST\((\w+)\)", source)
                      if registered == case["name"]]
            expected = case["planned_owner"] if extracted else "tests/test_iterative.c"
            self.assertEqual(owners, [expected], case["name"])

    def test_mutation_must_reach_the_frozen_input(self):
        cases = json.loads((adapter.FIXTURES / "cases.json").read_text())["cases"]
        case = copy.deepcopy(next(c for c in cases if c["id"] == "hosted-contradictory"))
        case["mutations"][0]["old"] = "THIS TEXT DOES NOT EXIST"
        with self.assertRaisesRegex(ValueError, "mutation did not apply"):
            adapter.run_case(case)

    def test_counting_guard_tolerates_wrapping_but_rejects_changed_meaning(self):
        original = guard.PUBLIC_HEADER.read_text()
        (ROOT / "build").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "build", prefix="s232-header-") as temporary:
            header = Path(temporary) / "header.h"
            header.write_text(original.replace("Other solvers retain their",
                                               "Other solvers\n        retain their"))
            with mock.patch.object(guard, "PUBLIC_HEADER", header), contextlib.redirect_stdout(io.StringIO()):
                guard.main()
            header.write_text(original.replace("Other solvers retain their",
                                               "All solvers share identical"))
            with mock.patch.object(guard, "PUBLIC_HEADER", header), self.assertRaises(AssertionError):
                guard.main()


if __name__ == "__main__":
    unittest.main()
