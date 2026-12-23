#!/usr/bin/env python3
"""Fail-closed checks for Windows MSBuild/configuration and receipt selection."""

from pathlib import Path
import importlib.util
import os
import sys
import tempfile
import unittest

from test_windows_idx_route import (cache_value, command, missing_archive_diagnostic,
                                    release_definitions, require_complete, retain)


class WindowsRouteHarnessTests(unittest.TestCase):
    def test_missing_library_requires_a_qualified_native_diagnostic(self):
        for code in ("LNK1104", "LNK1181"):
            self.assertTrue(missing_archive_diagnostic(code + ": cannot open input file 'prefix/sparse_lu_ortho.lib'"))
        self.assertTrue(missing_archive_diagnostic("sparse_lu_ortho.lib does not exist"))
        self.assertFalse(missing_archive_diagnostic("C1189 unrelated compiler failure sparse_lu_ortho.lib"))
        self.assertFalse(missing_archive_diagnostic("LNK1181 cannot open unrelated.lib"))

    def test_imported_target_diagnostic_ignores_command_traces(self):
        diagnostic = ('The imported target Sparse references the file\n'
                      '  "prefix with spaces/sparse_lu_ortho.lib"\n'
                      'but this file does not exist')
        self.assertTrue(missing_archive_diagnostic(diagnostic))
        echoed = diagnostic.replace("\n", " ")
        unrelated = "LNK1104: cannot open file 'unrelated.lib'"
        for prefix in ("echo ", "$ ", "> ", "+ ", "  ECHO "):
            with self.subTest(prefix=prefix):
                trace = prefix + echoed
                self.assertFalse(missing_archive_diagnostic(trace))
                self.assertFalse(missing_archive_diagnostic(trace + "\n" + unrelated))
                self.assertTrue(missing_archive_diagnostic(trace + "\n" + diagnostic))

    def test_hosted_audit_accepts_the_driver_archive_diagnostics(self):
        path = (Path(__file__).resolve().parents[1] / "docs/planning/EPIC_21/SPRINT_231/artifacts/"
                "day12-audit-windows-receipts.py")
        spec = importlib.util.spec_from_file_location("windows_receipt_audit", path)
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        required = ("SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS\n"
                    "missing regular static archive\n"
                    "Could not find a package configuration file provided by Sparse\n"
                    "SparseConfig.cmake\n")
        for output in ("LINK : fatal error LNK1104: cannot open file 'sparse_lu_ortho.lib'",
                       "LINK : fatal error LNK1181: cannot open input file 'sparse_lu_ortho.lib'",
                       "CMake Error: sparse_lu_ortho.lib does not exist",
                       'The imported target Sparse references the file\n'
                       '  "prefix with spaces/sparse_lu_ortho.lib"\nbut this file does not exist'):
            with self.subTest(output=output):
                self.assertTrue(missing_archive_diagnostic(output))
                audit.validate_negative_diagnostics(required + output)
        for output in ("", "LNK1104: cannot open file 'unrelated.lib'",
                       "C1189: unrelated compiler failure sparse_lu_ortho.lib",
                       'echo The imported target Sparse references the file "sparse_lu_ortho.lib" '
                       "but this file does not exist\nLNK1104: cannot open file 'unrelated.lib'"):
            with self.subTest(output=output), self.assertRaises(ValueError):
                audit.validate_negative_diagnostics(required + output)
        with self.assertRaisesRegex(ValueError, "SPARSE_IDX_BITS"):
            audit.validate_negative_diagnostics("LNK1181 sparse_lu_ortho.lib")

    def test_only_release_x64_definitions_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "space project.vcxproj"
            path.write_text('''<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
<ItemDefinitionGroup Condition="Debug|x64"><ClCompile><PreprocessorDefinitions>SPARSE_IDX_BITS=32</PreprocessorDefinitions></ClCompile></ItemDefinitionGroup>
<ItemDefinitionGroup Condition="Release|x64"><ClCompile><PreprocessorDefinitions>SPARSE_IDX_BITS=64;NDEBUG;%(PreprocessorDefinitions)</PreprocessorDefinitions></ClCompile></ItemDefinitionGroup>
</Project>''')
            self.assertIn("SPARSE_IDX_BITS=64", release_definitions(path))
            self.assertNotIn("SPARSE_IDX_BITS=32", release_definitions(path))
            path.write_text(path.read_text().replace("Release|x64", "Release|Win32"))
            with self.assertRaises(RuntimeError):
                release_definitions(path)

    def test_missing_and_duplicate_configurations_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "project.vcxproj"
            group = '<ItemDefinitionGroup Condition="Release|x64"><ClCompile><PreprocessorDefinitions>X=1</PreprocessorDefinitions></ClCompile></ItemDefinitionGroup>'
            for body in ("", group + group):
                path.write_text('<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">' + body + '</Project>')
                with self.assertRaises(RuntimeError):
                    release_definitions(path)

    def test_cache_values_are_exact_and_unique(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "CMakeCache.txt"
            path.write_text("S231_SIZEOF_LONG:INTERNAL=4\nS231_SIZEOF_SIZE_T:INTERNAL=8\n")
            self.assertEqual(cache_value(path, "S231_SIZEOF_LONG"), "4")
            self.assertEqual(cache_value(path, "S231_SIZEOF_SIZE_T"), "8")
            with self.assertRaises(RuntimeError):
                cache_value(path, "MISSING")
            path.write_text(path.read_text() + "S231_SIZEOF_LONG:INTERNAL=8\n")
            with self.assertRaises(RuntimeError):
                cache_value(path, "S231_SIZEOF_LONG")

    def test_complete_native_matrix_cannot_drop_a_width_or_rejection(self):
        records = [{"width": 32}, {"width": 64}]
        names = ("opposite-compile", "missing-archive-validator", "missing-archive-link", "missing-config", "mixed-archive-preuse")
        checks = [{"width": width, "check": name} for width in (32, 64) for name in names]
        require_complete(records, checks)
        for i in range(len(checks)):
            with self.subTest(missing=i), self.assertRaises(RuntimeError):
                require_complete(records, checks[:i] + checks[i+1:])
        for invalid in ([], [{"width": 32}], [{"width": 32}, {"width": 32}]):
            with self.assertRaises(RuntimeError):
                require_complete(invalid, checks)
        with self.assertRaises(RuntimeError):
            require_complete(records, checks + [checks[0]])

    def test_failure_receipts_keep_paths_and_exclude_binaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work with spaces"
            work.mkdir()
            (work / "commands.log").write_text("failed native command")
            (work / "library.lib").write_bytes(b"not an uploaded binary")
            retained = root / "retained"
            retain(work, retained)
            self.assertEqual((retained / "commands.log").read_text(), "failed native command")
            self.assertFalse((retained / "library.lib").exists())
            with self.assertRaises(RuntimeError):
                retain(work, work / "recursive")

    def test_expected_failure_requires_exit_status_and_its_diagnostic(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log = root / "commands.log"
            command([sys.executable, "-c", "import sys; print('intended failure'); sys.exit(3)"],
                    log, dict(os.environ), root, expected=("intended failure",))
            self.assertIn("EXIT 3", log.read_text())
            self.assertIn("ARGV [", log.read_text())
            with self.assertRaises(RuntimeError):
                command([sys.executable, "-c", "print('intended failure')"], log, dict(os.environ), root,
                        expected=("intended failure",))
            with self.assertRaises(RuntimeError):
                command([sys.executable, "-c", "import sys; print('unrelated'); sys.exit(3)"],
                        log, dict(os.environ), root, expected=("intended failure",))

    def test_success_then_failure_requires_fresh_evidence_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work"
            work.mkdir()
            (work / "evidence.json").write_text('{"passed": true}')
            (work / "success.log").write_text("successful run")
            target = root / "retained"
            retain(work, target)
            before = {p.name: p.read_bytes() for p in target.iterdir()}
            (work / "evidence.json").unlink()
            (work / "success.log").unlink()
            (work / "failure.log").write_text("early failure")
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                retain(work, target)
            self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, before)
            fresh = root / "failure receipts"
            retain(work, fresh)
            self.assertEqual((fresh / "failure.log").read_text(), "early failure")
            self.assertFalse((fresh / "evidence.json").exists())
            self.assertFalse((fresh / "success.log").exists())


if __name__ == "__main__":
    unittest.main()
