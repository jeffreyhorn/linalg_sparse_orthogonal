#!/usr/bin/env python3
"""Stage-specific adversarial controls for the selected Sprint 232 surfaces."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import test_installed_idx_route as unix
import test_windows_idx_route as windows
import test_installed_idx_route_harness as unix_harness
import test_windows_idx_route_harness as windows_harness

OBSERVATIONS = []
DIAGNOSTICS = ROOT / "tests/fixtures/sprint232_adversarial/missing-archive-diagnostics.json"
HOSTED = ROOT / "tests/fixtures/sprint232_compatibility/inputs/hosted"


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames), list(reader)


def write_rows(path, fields, values):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


class AdversarialTests(unittest.TestCase):
    def cli(self, build):
        return subprocess.run([sys.executable, str(ROOT / "scripts/normalize_report_index.py"),
            "--build-root", str(build), "--family", "comparison", "--require-generated", "comparison",
            "--check-freshness", "--selected-target", "cholesky-spd-tridiag-5", "--require-hosted-selected"],
            cwd=ROOT, capture_output=True, text=True, check=False, timeout=60)

    def hosted_control(self, name, mutate, channel, diagnostic):
        with tempfile.TemporaryDirectory(prefix="s232-adversarial-") as temp:
            build = Path(temp) / "build"
            shutil.copytree(HOSTED, build)
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            for path in build.rglob("*"):
                if path.is_file():
                    path.write_text(path.read_text(encoding="utf-8").replace("@CURRENT_HEAD@", head), encoding="utf-8")
            study = build / "comparison/cholesky_spd_tridiag_5/study.tsv"
            before = {path.relative_to(build): path.read_bytes() for path in build.rglob("*") if path.is_file()}
            positive = self.cli(build)
            self.assertEqual(positive.returncode, 0, positive.stderr)
            mutate(study, head)
            self.assertNotEqual(before, {path.relative_to(build): path.read_bytes()
                                         for path in build.rglob("*") if path.is_file()}, name)
            negative = self.cli(build)
            self.assertEqual(negative.returncode, 1, negative.stdout + negative.stderr)
            self.assertIn(diagnostic, getattr(negative, channel), name)
            self.assertNotIn("Traceback", negative.stderr)
            self.assertNotIn("freshness ok", negative.stdout)
            if channel == "stderr":
                self.assertEqual(negative.stdout, "")
                self.assertTrue(negative.stderr.startswith("normalize-report-index: "))
                self.assertIn(str(build), negative.stderr)
            else:
                self.assertEqual(negative.stderr, "")
            for path in build.rglob("*"):
                if path.is_file() and path.relative_to(build) not in before:
                    path.unlink()
            for relative, content in before.items():
                path = build / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            restored = self.cli(build)
            self.assertEqual(restored.returncode, 0, restored.stderr)
            self.assertEqual(before, {path.relative_to(build): path.read_bytes()
                                     for path in build.rglob("*") if path.is_file()})
            OBSERVATIONS.append({"case": name, "surface": "hosted-normalizer-cli", "exit_code": 1,
                "channel": channel, "expected_diagnostic": diagnostic,
                "stdout": negative.stdout.replace(str(build), "<BUILD>"),
                "stderr": negative.stderr.replace(str(build), "<BUILD>"),
                "before_and_restored_exit": [positive.returncode, restored.returncode]})

    def test_hosted_identities_and_cross_file_provenance(self):
        def replace_all(study, head, value):
            for name in ("study.tsv", "manifest.tsv", "summary.md"):
                path = study.with_name(name)
                content = path.read_text(encoding="utf-8")
                self.assertIn(head, content)
                path.write_text(content.replace(head, value), encoding="utf-8")
        for value in ("unknown", "not_applicable", ""):
            self.hosted_control("source-" + (value or "missing"),
                lambda study, head: replace_all(study, head, value), "stderr", "field=source_commit")
        self.hosted_control("stale-matching-three-files",
            lambda study, head: replace_all(study, head, "b" * 40 if head != "b" * 40 else "c" * 40),
            "stdout", ": stale: source_commit does not match current HEAD")
        def manifest(study, head):
            path = study.with_name("manifest.tsv")
            path.write_text(path.read_text().replace(head, "b" * 40), encoding="utf-8")
        self.hosted_control("manifest-source-conflict", manifest, "stderr", "field=source_commit")
        def summary(study, head):
            path = study.with_name("summary.md")
            path.write_text(path.read_text().replace(head, "b" * 40), encoding="utf-8")
        self.hosted_control("summary-source-conflict", summary, "stderr", "field=summary_source_commit")

    def test_malformed_missing_rows_and_contradictory_claims(self):
        def missing_column(study, head):
            fields, values = rows(study)
            fields.remove("source_commit")
            write_rows(study, fields, [{key: value for key, value in row.items() if key != "source_commit"} for row in values])
        self.hosted_control("missing-source-column", missing_column, "stderr", "field=source_commit")
        def malformed(study, head):
            text = study.read_text()
            study.write_text(text.splitlines()[0] + "\ntruncated\n", encoding="utf-8")
        self.hosted_control("malformed-tsv-record", malformed, "stderr", ":2: expected ")
        def missing_row(study, head):
            fields, values = rows(study)
            write_rows(study, fields, values[:-1])
        self.hosted_control("missing-required-row", missing_row, "stdout", "comparison_selected_rows: row_set_mismatch")
        def mutate_row(study, field, value):
            fields, values = rows(study)
            values[0][field] = value
            write_rows(study, fields, values)
        self.hosted_control("selected-status-fail", lambda study, head: mutate_row(study, "status", "fail"),
                            "stdout", "comparison_selected_status: non_pass_selected_row")
        self.hosted_control("contradictory-claim-scope", lambda study, head: mutate_row(study, "claim_scope", "broad Windows solver parity"),
                            "stderr", "field=claim_scope")
        self.hosted_control("contradictory-nonclaims", lambda study, head: mutate_row(study, "non_claims", "none"),
                            "stderr", "field=non_claims")

    def test_qualified_archive_diagnostics_match_driver_and_audit(self):
        path = ROOT / "docs/planning/EPIC_21/SPRINT_231/artifacts/day12-audit-windows-receipts.py"
        spec = importlib.util.spec_from_file_location("s232_windows_audit", path)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        required = ("SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS\nmissing regular static archive\n"
                    "Could not find a package configuration file provided by Sparse\nSparseConfig.cmake\n")
        matrix = json.loads(DIAGNOSTICS.read_text())
        for case in matrix["cases"]:
            with self.subTest(case=case["id"]):
                text = case["text"].replace("{archive}", matrix["unix_archive"])
                positive = ("LNK1181: cannot open input file 'sparse_lu_ortho.lib'" if case["platform"] == "windows"
                            else f"ld: cannot find {matrix['unix_archive']}: No such file or directory")
                classify = (windows.missing_archive_diagnostic if case["platform"] == "windows"
                            else lambda output: unix.missing_archive_diagnostic(output, matrix["unix_archive"]))
                self.assertTrue(classify(positive))
                actual = (windows.missing_archive_diagnostic(text) if case["platform"] == "windows"
                          else unix.missing_archive_diagnostic(text, matrix["unix_archive"]))
                self.assertEqual(actual, case["accept"])
                if case["platform"] == "windows":
                    if case["accept"]:
                        audit.validate_negative_diagnostics(required + text)
                    else:
                        with self.assertRaisesRegex(ValueError, "archive-link diagnostic"):
                            audit.validate_negative_diagnostics(required + text)
                    audit.validate_negative_diagnostics(required + positive)
                self.assertTrue(classify(positive))
                OBSERVATIONS.append({"case": case["id"], "surface": "qualified-archive-diagnostic",
                                     "expected_accept": case["accept"], "actual_accept": actual,
                                     "audit_checked": case["platform"] == "windows",
                                     "audit_agrees": True if case["platform"] == "windows" else None,
                                     "positive_restored": True})

    def test_unix_driver_requires_nonzero_exit_and_qualified_diagnostic(self):
        matrix = json.loads(DIAGNOSTICS.read_text())
        archive = matrix["unix_archive"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for status, text, accept in [(2, f"ld: cannot find {archive}: No such file or directory", True),
                                        (0, f"ld: cannot find {archive}: No such file or directory", False),
                                        (2, f"cc: error: malformed object {archive}", False)]:
                command = [sys.executable, "-c", f"import sys; print({text!r}); sys.exit({status})"]
                invoke = lambda: unix.reject(command, str(archive), root / "commands.log", dict(os.environ), root,
                                            classifier=lambda output: unix.missing_archive_diagnostic(output, archive))
                if accept:
                    invoke()
                else:
                    with self.assertRaises(RuntimeError):
                        invoke()
                OBSERVATIONS.append({"case": f"unix-process-{status}-{'missing' if 'cannot find' in text else 'unrelated'}",
                                     "surface": "collector-rejection-stage", "process_exit": status,
                                     "expected_intended_rejection": accept})

    def test_success_then_failure_receipts_remain_isolated(self):
        for owner in (unix_harness.InstalledRouteEvidenceTests, windows_harness.WindowsRouteHarnessTests):
            result = unittest.TestResult()
            owner("test_success_then_failure_requires_fresh_evidence_directory").run(result)
            self.assertTrue(result.wasSuccessful(), str(result.failures) + str(result.errors))
            OBSERVATIONS.append({"case": owner.__name__ + "-receipt-isolation", "surface": "receipt-retention",
                                 "positive_restored": True, "failed_run_cannot_reuse_success_destination": True})

    def test_first_line_inline_uploads_keep_rule_location_and_restored_control(self):
        baseline = "jobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo clean\n"
        additions = ["      - uses: actions/upload-artifact@v4\n        with:\n          path: docs/api/html\n",
                     "      - {uses: actions/upload-artifact@v4, with: {path: docs/api/html}}\n"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / ".github/workflows/case.yml"
            path.parent.mkdir(parents=True)
            call = lambda: subprocess.run([sys.executable, str(ROOT / "scripts/api_docs_workflow_policy.py"), str(root)],
                                         cwd=ROOT, text=True, capture_output=True, check=False, timeout=60)
            for number, addition in enumerate(additions):
                path.write_text(baseline)
                self.assertEqual(call().returncode, 0)
                text = baseline + addition
                path.write_text(text)
                negative = call()
                line = next(i for i, text_line in enumerate(text.splitlines(), 1) if "docs/api/html" in text_line)
                column = text.splitlines()[line - 1].index("docs/api/html") + 1
                expected = f"{path}:{line}:{column}: jobs.build.steps[1]: generated API output path in path"
                self.assertEqual(negative.returncode, 1, negative.stderr)
                self.assertIn(expected, negative.stderr)
                self.assertNotIn("Traceback", negative.stderr)
                path.write_text(baseline)
                self.assertEqual(call().returncode, 0)
                OBSERVATIONS.append({"case": f"first-line-upload-{number}", "surface": "workflow-policy-cli",
                                     "exit_code": 1, "rule": "generated API output path in path",
                                     "line": line, "column": column, "job": "build", "step": 1,
                                     "positive_restored": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--report", type=Path)
    args, remaining = parser.parse_known_args()
    if args.report and (args.report.exists() or args.report.is_symlink()):
        parser.error("report destination must be fresh")
    run = unittest.main(argv=[sys.argv[0], *remaining], exit=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"tests_run": run.result.testsRun,
            "failures": len(run.result.failures), "errors": len(run.result.errors),
            "observations": OBSERVATIONS, "scope": "synthetic fixtures, not hosted acceptance"}, indent=2) + "\n")
    raise SystemExit(not run.result.wasSuccessful())
