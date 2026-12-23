#!/usr/bin/env python3
"""Dispatch-only checks; frozen CLI fixtures cover actual tool semantics."""

import contextlib
import importlib
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import report_index_cli


class DomainError(RuntimeError):
    pass


class CommandAdapterTests(unittest.TestCase):
    def test_script_and_package_entry_points_offer_help(self):
        root = Path(__file__).resolve().parents[1]
        results = [subprocess.run([sys.executable, *args, "--help"], cwd=root,
                                  text=True, capture_output=True, check=False)
                   for args in (["scripts/normalize_report_index.py"],
                                ["-m", "scripts.normalize_report_index"])]
        self.assertEqual([result.returncode for result in results], [0, 0])
        # argparse supplies invocation-specific program names and wrapping.
        for result in results:
            self.assertTrue(result.stdout.startswith("usage: "))
            self.assertIn("--corpus-root", result.stdout)
            self.assertIn("--require-hosted-selected", result.stdout)
        self.assertEqual([result.stderr for result in results], ["", ""])

    def test_import_performs_no_cli_or_evidence_io(self):
        with mock.patch("argparse.ArgumentParser.parse_args", side_effect=AssertionError), \
                mock.patch("subprocess.run", side_effect=AssertionError), \
                mock.patch.object(Path, "read_text", side_effect=AssertionError), \
                mock.patch.object(Path, "write_text", side_effect=AssertionError), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, \
                contextlib.redirect_stderr(io.StringIO()) as stderr:
            importlib.reload(report_index_cli)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")

    def test_returns_each_main_status_once(self):
        for status in (0, 1, 2):
            main = mock.Mock(return_value=status)
            self.assertEqual(report_index_cli.run(main, DomainError), status)
            main.assert_called_once_with()

    def test_facade_import_keeps_helpers_without_dispatch(self):
        with mock.patch.object(report_index_cli, "run", side_effect=AssertionError), \
                mock.patch("argparse.ArgumentParser.parse_args", side_effect=AssertionError), \
                mock.patch("subprocess.run", side_effect=AssertionError), \
                mock.patch.object(Path, "read_text", side_effect=AssertionError), \
                mock.patch.object(Path, "write_text", side_effect=AssertionError):
            facade = importlib.reload(importlib.import_module("normalize_report_index"))
        self.assertTrue(issubclass(facade.ReportIndexError, RuntimeError))
        self.assertTrue(callable(facade.selected_report_targets))
        self.assertTrue(callable(facade.main))

    def test_domain_error_keeps_diagnostic_and_exit_status(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            status = report_index_cli.run(mock.Mock(side_effect=DomainError("bad input")),
                                          DomainError)
        self.assertEqual(status, 1)
        self.assertEqual(stderr.getvalue(), "normalize-report-index: bad input\n")

    def test_argparse_exit_and_unexpected_failures_propagate(self):
        for error in (SystemExit(2), KeyError("unexpected")):
            with self.assertRaises(type(error)) as raised:
                report_index_cli.run(mock.Mock(side_effect=error), DomainError)
            self.assertIs(raised.exception, error)


if __name__ == "__main__":
    unittest.main()
