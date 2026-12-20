#!/usr/bin/env python3
"""Frozen representation contracts; no solver, freshness or claim decisions."""

from __future__ import annotations

import ast
import hashlib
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
import report_index_inputs as inputs

FIXTURES = ROOT / "tests/fixtures/sprint232_parser/cases.json"
PARSERS = (
    "read_tsv", "split_manifest_values", "expected_int", "run_text", "source_commit",
    "source_branch", "slug", "is_generated_artifact_pattern", "pattern_to_paths",
    "display_path", "read_manifest", "configuration_value", "configuration_field",
    "configuration_fields",
)


def observe_case(module, case, path):
    kind, value = case["kind"], case["input"]
    if kind in ("tsv", "manifest"):
        path.write_bytes(value.encode("utf-8"))
        return getattr(module, "read_tsv" if kind == "tsv" else "read_manifest")(path)
    if kind == "split":
        return module.split_manifest_values(value)
    if kind == "integer":
        return module.expected_int(value, "count")
    if kind == "configuration":
        return module.configuration_value(value, case["key"])
    if kind == "fields":
        return module.configuration_fields([tuple(pair) for pair in value])
    if kind == "slug":
        return module.slug(value)
    if kind == "generated":
        return module.is_generated_artifact_pattern(value)
    raise AssertionError(f"Unknown fixture kind: {kind}")


class InputParsingTests(unittest.TestCase):
    def test_frozen_representations_and_exact_diagnostics(self):
        manifest = json.loads(FIXTURES.with_name("manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(FIXTURES.read_bytes()).hexdigest(),
                         manifest["cases_sha256"])
        cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
        self.assertEqual(len(cases), manifest["cases"])
        self.assertEqual(len(cases), len({case["id"] for case in cases}))
        with tempfile.TemporaryDirectory(prefix="s232-parser-") as temp:
            path = Path(temp) / "native path with spaces.tsv"
            for case in cases:
                with self.subTest(case=case["id"]):
                    if "error" in case:
                        with self.assertRaises(contract.ReportIndexError) as raised:
                            observe_case(inputs, case, path)
                        self.assertEqual(str(raised.exception), case["error"].format(path=path))
                    else:
                        actual = observe_case(inputs, case, path)
                        self.assertEqual(actual, case["expected"])
                        if case["kind"] == "tsv":
                            for row in actual:
                                self.assertEqual(list(row), list(case["expected"][0]))

    def test_facade_reexports_single_owners_and_error_identity(self):
        self.assertIs(facade.ReportIndexError, inputs.ReportIndexError)
        self.assertIs(inputs.ReportIndexError, contract.ReportIndexError)
        self.assertEqual(contract.REPO_ROOT, ROOT)
        for name in PARSERS:
            self.assertIs(getattr(facade, name), getattr(inputs, name), name)

    def test_parsers_have_no_transitional_duplicate_or_reverse_dependency(self):
        facade_tree = ast.parse(Path(facade.__file__).read_text(encoding="utf-8"))
        parser_tree = ast.parse(Path(inputs.__file__).read_text(encoding="utf-8"))
        names = lambda tree: {node.name for node in tree.body
                              if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        self.assertFalse(set(PARSERS) & names(facade_tree))
        self.assertEqual(set(PARSERS), names(parser_tree))
        for node in ast.walk(parser_tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn("normalize_report_index", node.module or "")
            elif isinstance(node, ast.Import):
                self.assertFalse(any("normalize_report_index" in alias.name
                                     for alias in node.names))

    def test_package_mode_shares_the_same_leaf_and_parser_owners(self):
        code = (
            "from scripts import normalize_report_index as facade\n"
            "from scripts import report_index_inputs as inputs\n"
            "from scripts import report_index_contract as contract\n"
            "if not (facade.ReportIndexError is inputs.ReportIndexError is contract.ReportIndexError):\n"
            "    raise RuntimeError('domain error identity changed')\n"
            f"for name in {PARSERS!r}:\n"
            "    if getattr(facade, name) is not getattr(inputs, name):\n"
            "        raise RuntimeError(name)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_native_read_failures_and_missing_manifest_keep_existing_behavior(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "missing.tsv"
            self.assertEqual(inputs.read_manifest(path), {})
            with self.assertRaises(FileNotFoundError):
                inputs.read_tsv(path)
            path.write_bytes(b"a\n\xff\n")
            with self.assertRaises(UnicodeDecodeError):
                inputs.read_tsv(path)

    def test_path_roots_globs_order_deduplication_and_native_separators(self):
        with tempfile.TemporaryDirectory(prefix="s232-path-") as temp:
            repo = Path(temp) / "repository with spaces"
            build = Path(temp) / "separate build"
            paths = [build / "nested" / "b.tsv", build / "nested" / "a.tsv",
                     repo / "coverage" / "c.tsv", repo / "data" / "d.tsv"]
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("a\tb\n1\t2\n", encoding="utf-8")
            patterns = "build/nested/*.tsv; build/nested/a.tsv;coverage/*.tsv;data/d.tsv;missing;"
            self.assertEqual(inputs.pattern_to_paths(patterns, build, repo),
                             sorted({path.resolve() for path in paths}))
            self.assertEqual(inputs.display_path(paths[-1], repo), "data/d.tsv")
            self.assertEqual(inputs.display_path(paths[0], repo), paths[0].as_posix())
            native = Path(str(paths[0]))
            self.assertEqual(inputs.read_tsv(native), [{"a": "1", "b": "2"}])
            # Backslashes retain pathlib's native meaning; no new path rewriting.
            native_pattern = str(Path("data") / "d.tsv")
            self.assertEqual(inputs.pattern_to_paths(native_pattern, build, repo),
                             [paths[-1].resolve()])

    def test_git_lookup_is_explicit_and_preserves_fallbacks(self):
        with mock.patch.object(inputs.subprocess, "check_output", return_value=" abc \n") as call:
            self.assertEqual(inputs.run_text(["git", "rev-parse", "HEAD"]), "abc")
            call.assert_called_once_with(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                         text=True, stderr=subprocess.DEVNULL)
        for error in (OSError("missing"), subprocess.CalledProcessError(1, ["git"])):
            with mock.patch.object(inputs.subprocess, "check_output", side_effect=error):
                self.assertEqual(inputs.source_commit(), "unknown")
                self.assertEqual(inputs.source_branch(), "unknown")
        with mock.patch.object(inputs, "run_text", return_value="HEAD") as call:
            self.assertEqual(inputs.source_branch(), "detached")
            call.assert_called_once_with(["git", "rev-parse", "--abbrev-ref", "HEAD"])

    def test_imports_do_not_parse_execute_or_write_evidence(self):
        # Use a fresh interpreter: reloading a shared error leaf would replace
        # its class while validators in other cached modules retained the old one.
        code = '''
import argparse, subprocess
from pathlib import Path
from unittest import mock
with mock.patch("argparse.ArgumentParser.parse_args", side_effect=AssertionError), \\
     mock.patch("subprocess.run", side_effect=AssertionError), \\
     mock.patch("subprocess.check_output", side_effect=AssertionError), \\
     mock.patch.object(Path, "read_text", side_effect=AssertionError), \\
     mock.patch.object(Path, "write_text", side_effect=AssertionError), \\
     mock.patch.object(Path, "open", side_effect=AssertionError):
    from scripts import report_index_contract, report_index_inputs, normalize_report_index
'''
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, "")


if __name__ == "__main__":
    unittest.main()
