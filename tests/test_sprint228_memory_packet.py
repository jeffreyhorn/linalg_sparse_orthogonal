#!/usr/bin/env python3
"""Regression tests for the Sprint 228 evidence collector."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_sprint228_memory_packet", ROOT / "scripts" / "run_sprint228_memory_packet.py"
)
assert SPEC and SPEC.loader
COLLECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECTOR)


def result(workload: str, route: str, *, index_bits: int = 32) -> dict[str, object]:
    scratch = 0 if workload == "measure-zero-512-r16" or route == "default" else 2_097_152
    return {
        "schema": "s228-memory-v1",
        "workload": workload,
        "route": route,
        "index_bits": index_bits,
        "correct": True,
        "checksum": "fixture",
        "nnz": 1,
        "bidiag_work_peak_bytes": 10,
        "bidiag_work_allocations": 1,
        "retained_factor_bytes": 20,
        "retained_factor_allocations": 2,
        "reconstruction_scratch_peak_bytes": scratch,
        "reconstruction_scratch_allocations": 1 if scratch else 0,
        "sparse_shell_map_bytes": 30,
        "sparse_shell_map_allocations": 3,
        "sparse_node_slab_bytes": 40,
        "sparse_node_slab_allocations": 4,
        "wall_ns": 100,
    }


def receipt(
    workload: str,
    route: str,
    phase: str,
    pair: int,
    *,
    index_bits: int = 32,
) -> dict[str, object]:
    return {
        "phase": phase,
        "workload": workload,
        "route": route,
        "pair": pair,
        "timed_out": False,
        "returncode": 0,
        "result": result(workload, route, index_bits=index_bits),
    }


def valid_packet() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    warmups = [
        receipt(workload, route, "warmup", warmup)
        for workload in COLLECTOR.WORKLOADS
        for route in COLLECTOR.ROUTES
        for warmup in range(2)
    ]
    measured = [
        receipt(workload, route, "measured", pair)
        for workload in COLLECTOR.WORKLOADS
        for pair in range(10)
        for route in COLLECTOR.ROUTES
    ]
    return warmups, measured


def build_metadata_text(
    binary_sha: str,
    library_sha: str,
    *,
    source_sha: str | None = None,
    index_bits: str = "32",
) -> str:
    source_sha = source_sha or COLLECTOR.source_snapshot(ROOT)[0]
    return (
        "schema\ts228-memory-build-v2\n"
        "build_system\tmake\n"
        "cc\tcc\n"
        "compiler\tExample C 1.0\n"
        "cflags\t-O2\n"
        "ldflags\t-lm\n"
        f"sparse_cflags\t-O2 -DSPARSE_IDX_BITS={index_bits}\n"
        f"index_bits\t{index_bits}\n"
        f"source_snapshot_sha256\t{source_sha}\n"
        f"binary_sha256\t{binary_sha}\n"
        f"library_sha256\t{library_sha}\n"
    )


class Sprint228CollectorTests(unittest.TestCase):
    def test_source_snapshot_tracks_generated_version_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ("include", "src", "scripts", "benchmarks"):
                (root / relative).mkdir()
            fixture_files = {
                "Makefile": "fixture makefile\n",
                "CMakeLists.txt": "fixture cmake\n",
                "VERSION": "1.0.0\n",
                "include/sparse_version.h.in": "#define SPARSE_VERSION @VERSION@\n",
                "scripts/run_sprint228_memory_packet.py": "# collector\n",
                "scripts/write_sprint228_build_metadata.py": "# metadata\n",
                "benchmarks/bench_svd_lowrank_memory.c": "/* probe */\n",
                "src/fixture.c": "/* source */\n",
            }
            for relative, contents in fixture_files.items():
                (root / relative).write_text(contents, encoding="utf-8")

            initial_sha, initial_records = COLLECTOR.source_snapshot(root)
            self.assertIn("VERSION", {record["path"] for record in initial_records})
            self.assertIn(
                "include/sparse_version.h.in", {record["path"] for record in initial_records}
            )

            (root / "VERSION").write_text("1.0.1\n", encoding="utf-8")
            version_sha, _ = COLLECTOR.source_snapshot(root)
            self.assertNotEqual(version_sha, initial_sha)

            (root / "VERSION").write_text("1.0.0\n", encoding="utf-8")
            (root / "include/sparse_version.h.in").write_text(
                "#define SPARSE_VERSION_STRING @VERSION@\n", encoding="utf-8"
            )
            template_sha, _ = COLLECTOR.source_snapshot(root)
            self.assertNotEqual(template_sha, initial_sha)

    def test_probe_launch_error_is_retained_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with mock.patch.object(
                COLLECTOR.subprocess, "run", side_effect=OSError("permission denied")
            ):
                sample = COLLECTOR.collect_one(
                    Path("probe"),
                    ROOT,
                    output,
                    COLLECTOR.WORKLOADS[0],
                    COLLECTOR.ROUTES[0],
                    "warmup",
                    0,
                    0,
                    1.0,
                )

            self.assertEqual(sample["returncode"], -1)
            self.assertFalse(sample["timed_out"])
            self.assertIn("permission denied", sample["result_error"])
            receipt_path = next(output.glob("warmup-*.receipt.json"))
            retained = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(retained["result_error"], sample["result_error"])
            stderr_path = next(output.glob("warmup-*.stderr"))
            self.assertIn(b"probe launch failed", stderr_path.read_bytes())
            errors: list[str] = []
            self.assertIsNone(COLLECTOR.validate_receipt(sample, errors, 32))
            self.assertEqual(
                errors, [f"failed warmup sample: {COLLECTOR.WORKLOADS[0]} 0 default"]
            )

    def test_malformed_probe_output_is_retained_and_rejected(self) -> None:
        malformed_outputs = (b"\xff", b"{", b"{}\n{}\n", b"[]\n")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for index, stdout in enumerate(malformed_outputs):
                with self.subTest(stdout=stdout):
                    completed = subprocess.CompletedProcess(
                        args=["probe"], returncode=0, stdout=stdout, stderr=b"diagnostic"
                    )
                    with mock.patch.object(COLLECTOR.subprocess, "run", return_value=completed):
                        sample = COLLECTOR.collect_one(
                            Path("probe"),
                            ROOT,
                            output,
                            COLLECTOR.WORKLOADS[0],
                            COLLECTOR.ROUTES[0],
                            "malformed",
                            index,
                            0,
                            1.0,
                        )
                    self.assertIsNone(sample["result"])
                    self.assertTrue(sample["result_error"])
                    self.assertTrue(any(output.glob(f"malformed-*-{index:02d}-*.receipt.json")))
                    errors: list[str] = []
                    validation = COLLECTOR.validate_receipt(sample, errors, 32)
                    self.assertIsNone(validation)
                    self.assertEqual(len(errors), 1)
                    self.assertIn("failed malformed sample", errors[0])

    def test_make_metadata_tracks_archive_configuration_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            build = Path(directory) / "build"
            archive = build / "libsparse_lu_ortho.a"
            obj = build / "sparse_types.o"
            sidecar = build / "bench_svd_lowrank_memory.build.tsv"
            common = [
                "make",
                "--no-print-directory",
                "-C",
                str(ROOT),
                "PYTHON=/definitely/missing/python3",
                f"BUILDDIR={build}",
                f"LIB_OBJS={obj}",
            ]

            first = subprocess.run(
                [*common, "CFLAGS=-std=c11 -O0", str(archive)],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertIn("-O0", first.stdout)
            stamp = build / ".sparse-build-config.tsv"
            self.assertIn("cflags\t-std=c11 -O0", stamp.read_text(encoding="utf-8"))

            second = subprocess.run(
                [*common, "CFLAGS=-std=c11 -O2", str(archive)],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertIn("-O2", second.stdout)
            self.assertIn("src/sparse_types.c", second.stdout)
            self.assertIn("schema\ts228-memory-build-input-v3", stamp.read_text(encoding="utf-8"))
            self.assertNotIn("source_snapshot_sha256", stamp.read_text(encoding="utf-8"))

            quoted_cflags = (
                "-std=c11 -O2 -DNAME='\"fixture\"'",
                "-std=c11 -O2 -DNAME='fixture'",
            )
            for cflags in quoted_cflags:
                with self.subTest(cflags=cflags):
                    rebuilt = subprocess.run(
                        [*common, f"CFLAGS={cflags}", str(archive)],
                        check=True,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    )
                    self.assertIn("src/sparse_types.c", rebuilt.stdout)
                    self.assertIn(
                        f"cflags\t{cflags}\n", stamp.read_text(encoding="utf-8")
                    )

            rebuild_inputs = (
                "include/sparse_types.h",
                "src/sparse_matrix_internal.h",
                "Makefile",
                "CMakeLists.txt",
            )
            for rebuild_input in rebuild_inputs:
                with self.subTest(rebuild_input=rebuild_input):
                    rebuilt = subprocess.run(
                        [
                            *common,
                            "CFLAGS=-std=c11 -O2",
                            "-W",
                            rebuild_input,
                            str(archive),
                        ],
                        check=True,
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                    )
                    self.assertIn("src/sparse_types.c", rebuilt.stdout)

            probe = build / "probe"
            probe.write_bytes(b"linked probe")
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "write_sprint228_build_metadata.py"),
                    "--root",
                    str(ROOT),
                    "--input",
                    str(stamp),
                    "--binary",
                    str(probe),
                    "--library",
                    str(archive),
                    "--output",
                    str(sidecar),
                ],
                check=True,
            )
            metadata = COLLECTOR.load_build_metadata(sidecar)
            self.assertEqual(
                metadata["source_snapshot_sha256"], COLLECTOR.source_snapshot(ROOT)[0]
            )
            self.assertEqual(metadata["binary_sha256"], COLLECTOR.sha256_file(probe))
            self.assertEqual(metadata["library_sha256"], COLLECTOR.sha256_file(archive))

    def test_probe_metadata_failure_removes_binary_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            build = temporary / "build"
            build.mkdir()
            (build / ".sparse-idx-bits").write_text("32\n", encoding="utf-8")
            compiler = temporary / "fake-cc"
            compiler.write_text(
                "#!/bin/sh\n"
                "if [ \"$1\" = --version ]; then echo 'fake cc 1.0'; exit 0; fi\n"
                "out=\n"
                "while [ \"$#\" -gt 0 ]; do\n"
                "  if [ \"$1\" = -o ]; then shift; out=$1; fi\n"
                "  shift\n"
                "done\n"
                "if [ -n \"$out\" ]; then mkdir -p \"$(dirname \"$out\")\"; printf fake > \"$out\"; fi\n",
                encoding="utf-8",
            )
            compiler.chmod(0o755)
            archive_member = temporary / "fake.o"
            archive_member.write_bytes(b"fake object")
            binary = build / "bench_svd_lowrank_memory"
            sidecar = Path(f"{binary}.build.tsv")
            common = [
                "make",
                "--no-print-directory",
                "-C",
                str(ROOT),
                f"BUILDDIR={build}",
                f"LIB_OBJS={archive_member}",
                f"CC={compiler}",
                "SPARSE_IDX_BITS=32",
                str(binary),
            ]

            failed = subprocess.run(
                [*common, "PYTHON=/definitely/missing/python3"],
                check=False,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(binary.exists())
            self.assertFalse(sidecar.exists())

            subprocess.run([*common, f"PYTHON={sys.executable}"], check=True)
            self.assertTrue(binary.is_file())
            self.assertTrue(sidecar.is_file())

            refreshed = subprocess.run(
                [*common, f"PYTHON={sys.executable}", "-W", "CMakeLists.txt"],
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            self.assertIn("bench_svd_lowrank_memory.c", refreshed.stdout)

    def test_existing_output_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "packet"
            output.mkdir()
            with self.assertRaisesRegex(SystemExit, "refusing overwrite"):
                COLLECTOR.prepare_output_directory(output)

    def test_new_output_directory_is_created_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "packet"
            COLLECTOR.prepare_output_directory(output)
            self.assertTrue(output.is_dir())
            with self.assertRaises(SystemExit):
                COLLECTOR.prepare_output_directory(output)

    def test_build_metadata_is_exact_and_artifact_bound(self) -> None:
        contents = build_metadata_text("1" * 64, "2" * 64, index_bits="64")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.build.tsv"
            path.write_text(contents, encoding="utf-8")
            metadata = COLLECTOR.load_build_metadata(path)
            self.assertEqual(metadata["compiler"], "Example C 1.0")
            self.assertEqual(metadata["index_bits"], "64")

    def test_build_metadata_rejects_unverified_width(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.build.tsv"
            path.write_text(
                build_metadata_text("1" * 64, "2" * 64, index_bits="unknown"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SystemExit, "unverifiable"):
                COLLECTOR.load_build_metadata(path)

    def test_build_binding_rejects_stale_source_binary_or_archive(self) -> None:
        source_sha = COLLECTOR.source_snapshot(ROOT)[0]
        binary_sha = "1" * 64
        library_sha = "2" * 64
        metadata = dict(
            line.split("\t", 1)
            for line in build_metadata_text(
                binary_sha, library_sha, source_sha=source_sha
            ).splitlines()
        )
        cases = (
            ("source_snapshot_sha256", "0" * 64, source_sha, binary_sha, library_sha),
            ("binary_sha256", "0" * 64, source_sha, binary_sha, library_sha),
            ("library_sha256", "0" * 64, source_sha, binary_sha, library_sha),
        )
        for field, stale, current_source, current_binary, current_library in cases:
            with self.subTest(field=field):
                candidate = dict(metadata)
                candidate[field] = stale
                with self.assertRaisesRegex(SystemExit, field):
                    COLLECTOR.validate_build_binding(
                        candidate, current_source, current_binary, current_library
                    )

    def test_stale_build_binding_rejects_before_collection_or_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            binary = temporary / "probe"
            library = temporary / "library.a"
            build_metadata = temporary / "probe.build.tsv"
            output = temporary / "packet"
            binary.write_bytes(b"probe")
            library.write_bytes(b"library")
            build_metadata.write_text(
                build_metadata_text(
                    COLLECTOR.sha256_file(binary),
                    COLLECTOR.sha256_file(library),
                    source_sha="0" * 64,
                ),
                encoding="utf-8",
            )
            arguments = [
                "run_sprint228_memory_packet.py",
                "--binary",
                str(binary),
                "--library",
                str(library),
                "--build-metadata",
                str(build_metadata),
                "--output",
                str(output),
                "--allow-dirty-development",
            ]
            with mock.patch.object(sys, "argv", arguments), mock.patch.object(
                COLLECTOR, "collect_samples", side_effect=AssertionError("collection started")
            ):
                with self.assertRaisesRegex(SystemExit, "source_snapshot_sha256"):
                    COLLECTOR.main()
            self.assertFalse(output.exists())

    def test_valid_warmups_and_measurements_pass(self) -> None:
        warmups, measured = valid_packet()
        validation = COLLECTOR.validate(warmups, measured, 32)
        self.assertTrue(validation["memory_pass"])
        self.assertTrue(validation["timing_pass"])
        self.assertEqual(validation["errors"], [])

    def test_failed_warmup_invalidates_packet_without_entering_ratios(self) -> None:
        warmups, measured = valid_packet()
        warmups[0]["timed_out"] = True
        warmups[0]["result"] = {}
        validation = COLLECTOR.validate(warmups, measured, 32)
        self.assertFalse(validation["memory_pass"])
        self.assertTrue(validation["timing_pass"])
        self.assertIn("failed warmup sample", validation["errors"][0])

    def test_non_boolean_correctness_verdict_is_rejected(self) -> None:
        for verdict in ("false", 1, None):
            with self.subTest(verdict=verdict):
                warmups, measured = valid_packet()
                measured[0]["result"]["correct"] = verdict
                validation = COLLECTOR.validate(warmups, measured, 32)
                self.assertFalse(validation["memory_pass"])
                self.assertTrue(validation["timing_pass"])
                self.assertTrue(
                    any("correctness failure" in error for error in validation["errors"])
                )

    def test_nonpositive_timing_from_either_route_is_rejected(self) -> None:
        for route in COLLECTOR.ROUTES:
            with self.subTest(route=route):
                warmups, measured = valid_packet()
                sample = next(item for item in measured if item["route"] == route)
                sample["result"]["wall_ns"] = 0
                validation = COLLECTOR.validate(warmups, measured, 32)
                self.assertFalse(validation["memory_pass"])
                self.assertTrue(
                    any(f"invalid {route} timing" in error for error in validation["errors"])
                )

    def test_overflowing_timing_is_rejected_without_raising(self) -> None:
        warmups, measured = valid_packet()
        measured[0]["result"]["wall_ns"] = float("inf")
        validation = COLLECTOR.validate(warmups, measured, 32)
        self.assertFalse(validation["memory_pass"])
        self.assertTrue(any("invalid timing" in error for error in validation["errors"]))

    def test_oversized_integer_timing_from_either_route_is_rejected(self) -> None:
        for route in COLLECTOR.ROUTES:
            with self.subTest(route=route):
                warmups, measured = valid_packet()
                sample = next(item for item in measured if item["route"] == route)
                sample["result"]["wall_ns"] = COLLECTOR.PROBE_WALL_NS_MAX + 1
                validation = COLLECTOR.validate(warmups, measured, 32)
                self.assertFalse(validation["memory_pass"])
                self.assertTrue(
                    any(f"invalid {route} timing" in error for error in validation["errors"])
                )

    def test_non_integer_timing_is_rejected_without_coercion(self) -> None:
        for malformed in (True, 125.9, "100"):
            for route in COLLECTOR.ROUTES:
                with self.subTest(malformed=malformed, route=route):
                    warmups, measured = valid_packet()
                    sample = next(item for item in measured if item["route"] == route)
                    sample["result"]["wall_ns"] = malformed
                    validation = COLLECTOR.validate(warmups, measured, 32)
                    self.assertFalse(validation["memory_pass"])
                    self.assertTrue(
                        any("invalid timing" in error for error in validation["errors"])
                    )

    def test_missing_or_null_route_accounting_is_rejected(self) -> None:
        fields = (
            "checksum",
            "nnz",
            "bidiag_work_peak_bytes",
            "bidiag_work_allocations",
            "retained_factor_bytes",
            "retained_factor_allocations",
            "sparse_shell_map_bytes",
            "sparse_shell_map_allocations",
            "sparse_node_slab_bytes",
            "sparse_node_slab_allocations",
        )
        for mode in ("missing", "null"):
            with self.subTest(mode=mode):
                warmups, measured = valid_packet()
                samples = [
                    item
                    for item in measured
                    if item["workload"] == COLLECTOR.WORKLOADS[0] and item["pair"] == 0
                ]
                for sample in samples:
                    for field in fields:
                        if mode == "missing":
                            del sample["result"][field]
                        else:
                            sample["result"][field] = None

                validation = COLLECTOR.validate(warmups, measured, 32)
                self.assertFalse(validation["memory_pass"])
                for route in COLLECTOR.ROUTES:
                    for field in fields:
                        self.assertIn(
                            f"missing {route} accounting: {COLLECTOR.WORKLOADS[0]} "
                            f"pair 0 field {field}",
                            validation["errors"],
                        )

    def test_route_allocation_count_mismatch_is_rejected(self) -> None:
        fields = (
            "bidiag_work_allocations",
            "retained_factor_allocations",
            "sparse_shell_map_allocations",
            "sparse_node_slab_allocations",
        )
        for field in fields:
            with self.subTest(field=field):
                warmups, measured = valid_packet()
                dense = next(
                    item
                    for item in measured
                    if item["workload"] == COLLECTOR.WORKLOADS[0]
                    and item["pair"] == 0
                    and item["route"] == "dense"
                )
                dense["result"][field] = 999_999

                validation = COLLECTOR.validate(warmups, measured, 32)
                self.assertFalse(validation["memory_pass"])
                self.assertIn(
                    f"route accounting mismatch: {COLLECTOR.WORKLOADS[0]} pair 0 field {field}",
                    validation["errors"],
                )

    def test_matching_malformed_numeric_accounting_is_rejected(self) -> None:
        for field in COLLECTOR.NONNEGATIVE_INTEGER_FIELDS:
            for malformed in (-1, True, "not-a-number"):
                with self.subTest(field=field, malformed=malformed):
                    warmups, measured = valid_packet()
                    samples = [
                        item
                        for item in measured
                        if item["workload"] == COLLECTOR.WORKLOADS[0] and item["pair"] == 0
                    ]
                    for sample in samples:
                        sample["result"][field] = malformed
                    validation = COLLECTOR.validate(warmups, measured, 32)
                    self.assertFalse(validation["memory_pass"])
                    for route in COLLECTOR.ROUTES:
                        self.assertIn(
                            f"invalid accounting: measured {COLLECTOR.WORKLOADS[0]} "
                            f"0 {route} field {field}",
                            validation["errors"],
                        )

    def test_result_width_must_match_build_metadata(self) -> None:
        warmups, measured = valid_packet()
        measured[0]["result"]["index_bits"] = 64
        validation = COLLECTOR.validate(warmups, measured, 32)
        self.assertFalse(validation["memory_pass"])
        self.assertTrue(any("index-width mismatch" in error for error in validation["errors"]))

    def test_collection_cap_finalizes_failed_packet_with_actual_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            binary = temporary / "probe"
            library = temporary / "library.a"
            build_metadata = temporary / "probe.build.tsv"
            output = temporary / "packet"
            binary.write_bytes(b"probe")
            library.write_bytes(b"library")
            build_metadata.write_text(
                build_metadata_text(
                    COLLECTOR.sha256_file(binary), COLLECTOR.sha256_file(library)
                ),
                encoding="utf-8",
            )
            arguments = [
                "run_sprint228_memory_packet.py",
                "--binary",
                str(binary),
                "--library",
                str(library),
                "--build-metadata",
                str(build_metadata),
                "--output",
                str(output),
                "--allow-dirty-development",
            ]
            with mock.patch.object(sys, "argv", arguments), mock.patch.object(
                COLLECTOR, "collect_samples", return_value=([], [], True)
            ):
                self.assertEqual(COLLECTOR.main(), 1)

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["collection_cap_exceeded"])
            self.assertEqual(summary["warmup_count"], 0)
            self.assertEqual(summary["measured_count"], 0)
            self.assertFalse(summary["memory_pass"])
            self.assertFalse(summary["timing_pass"])
            self.assertFalse(summary["protocol_accepted"])
            self.assertTrue(
                any("15-minute collection cap exceeded" in error for error in summary["errors"])
            )
            manifest = (output / "manifest.sha256").read_text(encoding="utf-8")
            self.assertIn("  summary.json\n", manifest)

    def test_disappearing_selected_artifact_finalizes_failed_packet(self) -> None:
        for artifact_name in ("binary", "library"):
            with self.subTest(artifact=artifact_name), tempfile.TemporaryDirectory() as directory:
                temporary = Path(directory)
                binary = temporary / "probe"
                library = temporary / "library.a"
                build_metadata = temporary / "probe.build.tsv"
                output = temporary / "packet"
                binary.write_bytes(b"probe")
                library.write_bytes(b"library")
                build_metadata.write_text(
                    build_metadata_text(
                        COLLECTOR.sha256_file(binary), COLLECTOR.sha256_file(library)
                    ),
                    encoding="utf-8",
                )
                selected_artifact = binary if artifact_name == "binary" else library

                def remove_selected_artifact(*_args: object) -> tuple[list[object], list[object], bool]:
                    selected_artifact.unlink()
                    return [], [], False

                arguments = [
                    "run_sprint228_memory_packet.py",
                    "--binary",
                    str(binary),
                    "--library",
                    str(library),
                    "--build-metadata",
                    str(build_metadata),
                    "--output",
                    str(output),
                    "--allow-dirty-development",
                ]
                with mock.patch.object(sys, "argv", arguments), mock.patch.object(
                    COLLECTOR, "collect_samples", side_effect=remove_selected_artifact
                ):
                    self.assertEqual(COLLECTOR.main(), 1)

                summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
                self.assertFalse(summary[f"{artifact_name}_unchanged_during_collection"])
                self.assertFalse(summary["memory_pass"])
                self.assertFalse(summary["protocol_accepted"])
                self.assertTrue(
                    any(
                        f"selected {artifact_name} unreadable" in error
                        for error in summary["errors"]
                    )
                )
                manifest = (output / "manifest.sha256").read_text(encoding="utf-8")
                self.assertIn("  summary.json\n", manifest)

    def test_unreadable_final_source_snapshot_finalizes_failed_packet(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            binary = temporary / "probe"
            library = temporary / "library.a"
            build_metadata = temporary / "probe.build.tsv"
            output = temporary / "packet"
            binary.write_bytes(b"probe")
            library.write_bytes(b"library")
            initial_snapshot = COLLECTOR.source_snapshot(ROOT)
            build_metadata.write_text(
                build_metadata_text(
                    COLLECTOR.sha256_file(binary),
                    COLLECTOR.sha256_file(library),
                    source_sha=initial_snapshot[0],
                ),
                encoding="utf-8",
            )
            arguments = [
                "run_sprint228_memory_packet.py",
                "--binary",
                str(binary),
                "--library",
                str(library),
                "--build-metadata",
                str(build_metadata),
                "--output",
                str(output),
                "--allow-dirty-development",
            ]
            with mock.patch.object(sys, "argv", arguments), mock.patch.object(
                COLLECTOR, "collect_samples", return_value=([], [], False)
            ), mock.patch.object(
                COLLECTOR,
                "source_snapshot",
                side_effect=(initial_snapshot, OSError("source disappeared")),
            ):
                self.assertEqual(COLLECTOR.main(), 1)

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["source_unchanged_during_collection"])
            self.assertFalse(summary["memory_pass"])
            self.assertFalse(summary["protocol_accepted"])
            self.assertTrue(
                any("source snapshot unreadable" in error for error in summary["errors"])
            )
            manifest = (output / "manifest.sha256").read_text(encoding="utf-8")
            self.assertIn("  summary.json\n", manifest)

    def test_collection_cap_is_rechecked_after_last_receipt(self) -> None:
        monotonic_values = [1.0] * 96 + [COLLECTOR.COLLECTION_CAP_SECONDS + 1.0]
        with mock.patch.object(
            COLLECTOR, "collect_one", return_value={}
        ) as collect, mock.patch.object(COLLECTOR.time, "monotonic", side_effect=monotonic_values):
            warmups, measured, cap_exceeded = COLLECTOR.collect_samples(
                Path("probe"), ROOT, Path("packet"), 0.0
            )

        self.assertEqual(len(warmups), 16)
        self.assertEqual(len(measured), 80)
        self.assertEqual(collect.call_count, 96)
        self.assertTrue(cap_exceeded)


if __name__ == "__main__":
    unittest.main()
