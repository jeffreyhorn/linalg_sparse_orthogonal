#!/usr/bin/env python3
"""Guard complete installed-route evidence and finite numerical acceptance."""

import unittest
import tempfile
from pathlib import Path

from test_installed_idx_route import (RESIDUAL_BOUND, observation, require_matrix,
                                      require_package_checks, retain_evidence, selected_archive_traced)


class InstalledRouteEvidenceTests(unittest.TestCase):
    def line(self, width=64):
        return (f"S231_INSTALLED width={width} header={width} archive={width} "
                "version=2.2.0 csc=1 residual=3.99680288865056355e-15 "
                "forward=8.88178419700125232e-16 backward=9.29489043872224080e-17")

    def records(self):
        return [{"producer": producer, "consumer": consumer, "width": width}
                for producer in ("make", "cmake") for width in (32, 64)
                for consumer in (("pkgconfig",) if producer == "make" else ("cmake", "pkgconfig"))]

    def test_accepts_both_actual_widths_and_zero_residual(self):
        for width in (32, 64):
            self.assertEqual(observation(self.line(width), width, "2.2.0")["width"], str(width))
        exact = self.line().replace("3.99680288865056355e-15", "0")
        self.assertEqual(observation(exact, 64, "2.2.0")["residual"], 0)
        # A tolerance-qualified x can slightly increase the residual scale.
        boundary = self.line().replace("3.99680288865056355e-15", str(RESIDUAL_BOUND))
        self.assertEqual(observation(boundary, 64, "2.2.0")["residual"], RESIDUAL_BOUND)

    def test_rejects_invalid_numerical_and_package_observations(self):
        for field, initial, invalid in (
            ("residual", "3.99680288865056355e-15", ("nan", "inf", "-1e-15", "1e-8")),
            ("forward", "8.88178419700125232e-16", ("nan", "-inf", "-1e-16", "1e-7")),
            ("backward", "9.29489043872224080e-17", ("nan", "inf", "-1e-17", "1e-8")),
            ("width", "64", ("32",)), ("header", "64", ("32",)),
            ("archive", "64", ("32",)), ("version", "2.2.0", ("0.0.0",)),
            ("csc", "1", ("0", "-1")),
        ):
            for value in invalid:
                with self.subTest(field=field, value=value), self.assertRaises(RuntimeError):
                    observation(self.line().replace(f"{field}={initial}", f"{field}={value}"), 64, "2.2.0")

    def test_rejects_missing_duplicate_or_unexpected_fields_and_lines(self):
        for invalid in ("", "OK", self.line() + "\n" + self.line(),
                        self.line().replace("csc=1 ", ""), self.line() + " csc=1",
                        self.line() + " other=1", self.line() + " malformed"):
            with self.subTest(text=invalid), self.assertRaises(RuntimeError):
                observation(invalid, 64, "2.2.0")

    def test_requires_complete_unique_matrix(self):
        records = self.records()
        require_matrix(records, ("make", "cmake"))
        for producer in ("make", "cmake"):
            require_matrix([r for r in records if r["producer"] == producer], (producer,))
        for index in range(len(records)):
            with self.subTest(missing=index), self.assertRaises(RuntimeError):
                require_matrix(records[:index] + records[index + 1:], ("make", "cmake"))
            with self.subTest(duplicate=index), self.assertRaises(RuntimeError):
                require_matrix(records + [records[index]], ("make", "cmake"))
        wrong = [{**r, "width": 128} for r in records]
        with self.assertRaises(RuntimeError):
            require_matrix(wrong, ("make", "cmake"))
        with self.assertRaises(RuntimeError):
            require_matrix([], ("make", "cmake"))

    def test_link_trace_identifies_archive_on_gnu_and_apple_linkers(self):
        archive = Path("/staged prefix/lib/libsparse_lu_ortho.a")
        for trace in (str(archive), str(archive) + "(sparse_cholesky.o)"):
            self.assertTrue(selected_archive_traced(trace, archive))
        for trace in ("", "$ cc " + str(archive), "/other/libsparse_lu_ortho.a",
                      str(archive) + ".other", str(archive) + "(incomplete"):
            with self.subTest(trace=trace):
                self.assertFalse(selected_archive_traced(trace, archive))

    def test_requires_every_package_negative_and_recovery_check(self):
        checks = []
        for producer in ("make", "cmake"):
            names = ["opposite-compile", "missing-archive-validator", "missing-archive-link",
                     "missing-pkgconfig", "mixed-archive-preuse"]
            if producer == "cmake":
                names += ["opposite-cmake-compile", "missing-cmake-config", "cache-rebind-recovery"]
            checks.extend({"producer": producer, "width": width, "check": name}
                          for width in (32, 64) for name in names)
        require_package_checks(checks, ("make", "cmake"))
        for index in range(len(checks)):
            with self.subTest(missing=index), self.assertRaises(RuntimeError):
                require_package_checks(checks[:index] + checks[index + 1:], ("make", "cmake"))
        with self.assertRaises(RuntimeError):
            require_package_checks(checks + [checks[0]], ("make", "cmake"))

    def test_retains_partial_failure_receipts_without_library_builds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work"
            cell = work / "make-32"
            (cell / "library").mkdir(parents=True)
            (cell / "commands.log").write_text("expected failing command\n")
            (cell / "library/unused.o").write_bytes(b"not an evidence receipt")
            (work / "tool-identity.log").write_text("compiler identity\n")
            target = root / "retained"
            retain_evidence(work, target)
            self.assertEqual((target / "make-32/commands.log").read_text(), "expected failing command\n")
            self.assertTrue((target / "tool-identity.log").is_file())
            self.assertFalse((target / "make-32/library/unused.o").exists())
            with self.assertRaises(RuntimeError):
                retain_evidence(work, work / "recursive")

    def test_success_then_failure_requires_fresh_evidence_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "work"
            work.mkdir()
            (work / "evidence.json").write_text('{"passed": true}')
            (work / "success.log").write_text("successful run")
            target = root / "retained"
            retain_evidence(work, target)
            before = {p.name: p.read_bytes() for p in target.iterdir()}
            (work / "evidence.json").unlink()
            (work / "success.log").unlink()
            (work / "failure.log").write_text("early failure")
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                retain_evidence(work, target)
            self.assertEqual({p.name: p.read_bytes() for p in target.iterdir()}, before)
            fresh = root / "failure receipts"
            retain_evidence(work, fresh)
            self.assertEqual((fresh / "failure.log").read_text(), "early failure")
            self.assertFalse((fresh / "evidence.json").exists())
            self.assertFalse((fresh / "success.log").exists())


if __name__ == "__main__":
    unittest.main()
