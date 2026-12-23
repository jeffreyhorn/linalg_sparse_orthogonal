#!/usr/bin/env python3
"""Boundary controls for the Sprint 232 normalizer ownership extraction."""

from __future__ import annotations

import ast
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import normalize_report_index as facade
import report_index_contract as contract
import report_index_freshness as freshness
import report_index_render as render
import report_index_row_model as row_model
import report_index_selection as selection

PLAN = ROOT / "docs/planning/EPIC_21/SPRINT_232/artifacts/day5-normalizer-module-map.json"


class ModuleBoundaryTests(unittest.TestCase):
    def test_original_definitions_have_one_declared_owner_and_compatible_exports(self):
        planned = json.loads(PLAN.read_text(encoding="utf-8"))["functions"]
        modules = {Path(row["future_owner"]).stem for row in planned}
        modules.add("normalize_report_index")
        definitions = {}
        for name in modules:
            module = importlib.import_module(name)
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.assertNotIn(node.name, definitions)
                    definitions[node.name] = name
        for row in planned:
            name = row["name"]
            owner = ("normalize_report_index" if name == "main"
                     else Path(row["future_owner"]).stem)
            self.assertEqual(definitions[name], owner)
            self.assertIs(getattr(facade, name), getattr(importlib.import_module(owner), name))
        self.assertEqual(set(definitions) - {"run"}, {row["name"] for row in planned})

    def test_internal_dependency_graph_is_acyclic_and_does_not_import_facade(self):
        paths = list((ROOT / "scripts").glob("report_index_*.py"))
        names = {path.stem for path in paths}
        graph = {}
        for path in paths:
            dependencies = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    dependencies.add((node.module or "").split(".")[-1])
                elif isinstance(node, ast.Import):
                    dependencies.update(alias.name.split(".")[-1] for alias in node.names)
            self.assertNotIn("normalize_report_index", dependencies, path.name)
            graph[path.stem] = dependencies & names
        visited = set()

        def visit(name, active):
            self.assertNotIn(name, active, f"import cycle: {active} -> {name}")
            if name not in visited:
                for dependency in graph[name]:
                    visit(dependency, active | {name})
                visited.add(name)

        for name in graph:
            visit(name, set())
        self.assertEqual(graph["report_index_render"], {"report_index_contract"})

    def test_both_import_modes_are_passive_and_share_the_domain_error(self):
        for prefix in ("", "scripts."):
            code = f'''
import argparse, csv, importlib, subprocess, sys
from pathlib import Path
from unittest import mock
sys.path.insert(0, {str(ROOT / "scripts")!r})
with mock.patch("argparse.ArgumentParser.parse_args", side_effect=AssertionError), \\
     mock.patch("subprocess.run", side_effect=AssertionError), \\
     mock.patch("subprocess.check_output", side_effect=AssertionError), \\
     mock.patch.object(Path, "read_text", side_effect=AssertionError), \\
     mock.patch.object(Path, "write_text", side_effect=AssertionError), \\
     mock.patch.object(Path, "open", side_effect=AssertionError), \\
     mock.patch.object(Path, "glob", side_effect=AssertionError), \\
     mock.patch.object(Path, "mkdir", side_effect=AssertionError), \\
     mock.patch("csv.DictWriter", side_effect=AssertionError):
    facade = importlib.import_module({prefix + "normalize_report_index"!r})
    for name in ("contract", "inputs", "selection", "row_model", "corpus",
                 "hosted", "generated", "rows", "freshness", "render", "cli"):
        module = importlib.import_module({prefix + "report_index_"!r} + name)
        if hasattr(module, "ReportIndexError") and module.ReportIndexError is not facade.ReportIndexError:
            raise RuntimeError(name)
'''
            result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                    text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr, "")

    def test_tsv_bytes_keep_frozen_fields_quoting_and_do_not_mutate_rows(self):
        frozen = json.loads((ROOT / "tests/fixtures/sprint232_compatibility/goldens/observations.json").read_text())
        fields = frozen[0]["tsv"].splitlines()[0].split("\t")
        self.assertEqual(contract.NORMALIZED_FIELDS, fields)
        row = dict.fromkeys(fields, "")
        row.update(row_id="one", claim_scope='quoted\t"cell"\nline', extra="ignored")
        before = copy.deepcopy(row)
        expected = "\t".join(fields) + "\n" + "\t".join(
            '"quoted\t""cell""\nline"' if field == "claim_scope"
            else "one" if field == "row_id" else "" for field in fields
        ) + "\n"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "nested" / "index.tsv"
            render.write_tsv(path, [row])
            self.assertEqual(path.read_bytes(), expected.encode())
        self.assertEqual(row, before)

    def test_sort_is_stable_and_does_not_reorder_the_input(self):
        first = {key: "same" for key in ("report_family", "subfamily", "row_origin",
                                         "row_meaning", "native_row_id", "artifact_path", "row_id")}
        second = dict(first, marker="second")
        earlier = dict(first, report_family="a")
        rows = [first, second, earlier]
        sorted_rows = render.sort_rows(rows)
        self.assertIs(sorted_rows[0], earlier)
        self.assertIs(sorted_rows[1], first)
        self.assertIs(sorted_rows[2], second)
        self.assertEqual(rows, [first, second, earlier])

    def test_duplicate_and_selected_identity_rejections_are_read_only(self):
        rows = [{"row_id": "same"}, {"row_id": "same"}]
        before = copy.deepcopy(rows)
        with self.assertRaises(contract.ReportIndexError) as raised:
            row_model.validate_unique_row_ids(rows)
        self.assertEqual(str(raised.exception), "duplicate normalized row_id 'same'")
        self.assertEqual(rows, before)
        selected = [{"family": "comparison", "target_key": "same"}] * 2
        before = copy.deepcopy(selected)
        with self.assertRaises(contract.ReportIndexError) as raised:
            selection.selected_comparison_contracts(selected)
        self.assertIn("duplicate selected comparison target_key='same'", str(raised.exception))
        self.assertEqual(selected, before)

    def test_deferred_missing_and_stale_rows_are_not_promoted_by_extraction(self):
        for state in ("deferred", "not_generated", "stale", "optional_data_skip"):
            self.assertEqual(freshness.evaluate_freshness_state({"freshness_status": state}, "now"), state)
        row = {"freshness_status": "generated_present_unchecked", "source_commit": "old"}
        self.assertEqual(freshness.evaluate_freshness_state(row, "now"), "stale")
        row.update(source_commit="now", configuration="freshness_policy=generated_compare_inputs")
        self.assertEqual(freshness.evaluate_freshness_state(row, "now"), "generated_present_unchecked")

    def test_command_rejects_duplicate_rows_before_overwriting_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "keep.tsv"
            path.write_bytes(b"keep\n")
            with mock.patch.object(sys, "argv", ["normalize_report_index.py", "--no-generated", "--output", str(path)]), \
                    mock.patch.object(facade, "read_tsv", return_value=[{"report_family": "package"}]), \
                    mock.patch.object(facade, "source_commit", return_value="now"), \
                    mock.patch.object(facade, "source_branch", return_value="branch"), \
                    mock.patch.object(facade, "emit_rows", return_value=[{"row_id": "same"}] * 2), \
                    mock.patch.object(facade, "write_tsv") as writer, \
                    self.assertRaises(contract.ReportIndexError):
                facade.main()
            writer.assert_not_called()
            self.assertEqual(path.read_bytes(), b"keep\n")


if __name__ == "__main__":
    unittest.main()
