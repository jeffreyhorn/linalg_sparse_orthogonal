#!/usr/bin/env python3
"""Reconcile retained local quality and downloaded selected-platform receipts.

Run at the tested checkout. RAW_ROOT has linux/macos/windows directories with
authenticated run/job/artifact metadata, ZIP and logs as documented on Day 12.
Windows additionally has powershell-job.json/log. No ZIP contents are executed.
"""

import argparse
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import re
import shlex
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


unix = module("s231_unix", "day11-audit-hosted-receipts.py")
windows = module("s231_windows", "day12-audit-windows-receipts.py")
require, sha, source = unix.require, unix.sha, unix.source


def verify(raw, quality, revision, output):
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == revision,
            "current checkout is not the tested candidate")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision], text=True).splitlines()
    inputs = {p for p in paths if Path(p).suffix in (".c", ".h") or p.startswith("cmake/")}
    inputs.update(("Makefile", "CMakeLists.txt", "VERSION", "include/sparse_version.h.in",
                   "tests/test_installed_idx_route.py", "tests/test_windows_idx_route.py",
                   "tests/test_idx_route_gate_registration.py", "tests/test_cmake_idx_width_functional.sh",
                   "scripts/compare_idx_route_results.py", ".github/workflows/ci.yml",
                   ".github/workflows/macos-ci.yml", ".github/workflows/windows-ci.yml"))
    fingerprints = {}
    for path in sorted(inputs):
        data = (unix.ROOT / path).read_bytes()
        require(data == source(revision, path), "tested input has changed: " + path)
        fingerprints[path] = sha(data)
    execution_identity = json.loads((quality / "prepublish-inputs.json").read_text())
    for path, digest in execution_identity["checkpoint_input_sha256"].items():
        require(sha(source(revision, path)) == digest, "published checkpoint differs from local execution")
    planned = list(csv.DictReader((HERE / "day2-route-case-matrix.tsv").open(), delimiter="\t"))
    cases = list(csv.DictReader((HERE / "day14-case-reconciliation.tsv").open(), delimiter="\t"))
    require(len(planned) == len(cases) == len({c["case_id"] for c in cases}) == 38, "bad case inventory")
    require({c["case_id"]: c["widths"] for c in planned} == {c["case_id"]: c["widths"] for c in cases},
            "frozen case IDs or width applicability changed")
    owner_text = source(revision, "tests/test_idx_route_helpers.h").decode()
    require("ASSERT_ERR(sparse_cholesky_solve(working, s231_b, proof->x), SPARSE_ERR_BADARG)" in owner_text,
            "reconstructed-unfactored guard is not in the tested source")
    hosts, records = {}, {}
    for platform in ("linux", "macos", "windows"):
        directory = raw / platform
        audit = windows.audit(directory, revision) if platform == "windows" else unix.audit(directory, revision, platform)
        with zipfile.ZipFile(directory / "artifact.zip") as zipped:
            for width in (32, 64):
                prefix = f"width-{width}/" if platform == "windows" else "sprint231-gate-evidence/functional/"
                functional = prefix + ("ctest.log" if platform == "windows" or width == 64 else "ctest-32.log")
                bounds = prefix + ("ctest.log" if platform == "windows" else f"ctest-bounds-{width}.log")
                text = zipped.read(bounds).decode()
                require("[PASS] test_s231_mm_allocation_recovery" in text, "hosted load sweep is missing")
                for fixture in (0, 1):
                    require(f"s231 load checked-allocation budget before success: fixture={fixture} budget=9" in text,
                            "hosted load sweep did not reach the observed first success")
                records[platform, width] = unix.parse_records(zipped.read(functional).decode(), width)
        audit["required_bounds_groups_per_width"] = 12
        audit["additional_load_recovery_witness"] = {
            "fixtures": 2, "first_success_budget_each": 9, "scope": "intercepted checked allocations only"}
        audit["limits"] = ("Selected-source component receipt inspection, not full-PR, merge/release or human approval. "
                           "Compact receipts omit binaries; their reported hashes are inventory evidence. "
                           "External decimal recomputation uses printed functional solutions; installed vectors "
                           "are checked internally. No practical huge-matrix, all-algorithm width, shared ABI "
                           "or Windows Make/pkg-config execution claim.")
        audit_name = f"day14-{platform}-hosted-audit.json"
        (output.parent / audit_name).write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        hosts[platform] = {k: audit[k] for k in ("source_sha", "run_id", "run_attempt", "job_id", "job_url",
                                                 "artifact_id", "zip_sha256", "zip_members")}
        hosts[platform].update(audit=audit_name, audit_sha256=sha((output.parent / audit_name).read_bytes()),
                               required_bounds_groups_per_width=12)
    comparisons = []
    for width in (32, 64):
        for left, right in itertools.combinations(hosts, 2):
            maximum = 0.0
            for name, item in records[left, width].items():
                other = records[right, width][name]
                require((item["signature"], item["factor_status"]) == (other["signature"], other["factor_status"]),
                        "cross-platform structure/status drift")
                if "x" in item:
                    delta = max(abs(a - b) for a, b in zip(item["x"], other["x"]))
                    require(delta <= 1e-12 + 1e-10 * max(map(abs, unix.expected_solution(name))),
                            "cross-platform solution disagreement")
                    maximum = max(maximum, delta)
            comparisons.append({"width": width, "platforms": [left, right], "max_solution_delta": maximum})
    full = (quality / "final-quality.log").read_text()
    banners = re.findall(r"^=== Running (\w+) ===$", full, re.M)
    require(len(banners) == len(set(banners)) == 62 and full.rstrip().endswith("All tests passed."),
            "full Make execution incomplete")
    require("113/113 files checked 100% done" in full and "Compiling with strict warnings (-Werror)..." in full,
            "full lint incomplete")
    cmake = (quality / "final-cmake-parity.log").read_text()
    require("100% tests passed out of 69" in cmake and
            "quality-review-cmake: passed (configure + clean rebuild + ctest -N + ctest)" in cmake,
            "reviewed CMake parity incomplete")
    local = {}
    fixtures = {c["case"]: c for c in json.loads(source(revision,
        "docs/planning/EPIC_21/SPRINT_231/artifacts/day7-fixture-manifest.json"))["cases"]}
    for filename, width in (("final-quality.log", 32), ("final-make-64.log", 64),
                            ("final-sanitize-32.log", 32), ("final-sanitize-64.log", 64)):
        text = (quality / filename).read_text()
        parsed = unix.parse_records(text, width)
        for bound in (*unix.BOUNDS, "mm_allocation_recovery"):
            require("[PASS] test_s231_" + bound in text, "local bounds group omitted: " + bound)
        for fixture in (0, 1):
            require(f"fixture={fixture} budget=9" in text, "incomplete local load sweep")
        local[filename] = {"width": width, "functional_cases": len(parsed), "named_bounds_groups": 12,
                           "sha256": sha((quality / filename).read_bytes()),
                           "independent_decimal_metrics": {
                               name: unix.independent_metrics(unix.matrix(source(revision, fixtures[name]["path"])),
                                                              record["x"], unix.expected_solution(name))
                               for name, record in parsed.items() if "x" in record}}
        if filename.startswith("final-sanitize-"):
            commands = json.loads((quality / f"final-sanitize-{width}-compile_commands.json").read_text())
            effective = {}
            for owner in ("sparse_types.c", "test_idx_width_functional.c", "test_sparse_io.c", "test_csr.c", "test_chol_csc.c"):
                selected = [c for c in commands if Path(c["file"]).name == owner]
                require(len(selected) == 1, "missing/duplicate instrumented compile owner")
                args = selected[0].get("arguments") or shlex.split(selected[0]["command"])
                require(all(flag in args for flag in (f"-DSPARSE_IDX_BITS={width}", "-fsanitize=address,undefined",
                                                      "-fno-sanitize-recover=all", "-fno-omit-frame-pointer")),
                        "instrumented width/flags differ")
                effective[owner] = args
            require("libclang_rt.asan_osx_dynamic.dylib" in
                    (quality / f"final-sanitize-{width}-runtime.txt").read_text(), "missing actual ASan runtime")
            local[filename]["effective_compile_commands"] = effective
    for width in (32, 64):
        config = (quality / f"final-normal-make-{width}-config.tsv").read_text()
        require(f"-DSPARSE_IDX_BITS={width}" in config and "-fsanitize" not in config, "normal tree contaminated")
    normal_logs = {32: full, 64: (quality / "final-make-64.log").read_text()}
    for case in cases:
        for width in map(int, case["widths"].split(",")):
            for witness in case["witness"].split(";"):
                if witness.startswith("test_"):
                    require("[PASS] " + witness in normal_logs[width],
                            f"missing idx{width} case witness: {case['case_id']}: {witness}")
                elif witness.endswith(" S231_CASE"):
                    require(witness.split()[0] in unix.parse_records(normal_logs[width], width),
                            "missing connected corpus witness: " + case["case_id"])
    relocation = json.loads((quality / "relocation.json").read_text())
    require(relocation["result"] == "PASS" and {r["width"] for r in relocation["records"]} == {32, 64} and
            all(r["original_prefix_absent_during_execution"] for r in relocation["records"]), "missing relocated route proof")
    result = {"protocol": "s231-final-route-acceptance-v1", "result": "PASS", "source_sha": revision,
              "closure": "R21-05 selected route technical acceptance; not merge/release or independent human approval",
              "epic_items": {f"231.{i}": "CLOSED_SELECTED_SCOPE" for i in range(1, 7)},
              "cases": cases, "build_input_sha256": fingerprints, "hosts": hosts,
              "local_execution_identity": execution_identity,
              "cross_platform_comparisons": comparisons, "local": local, "make_owners": banners,
              "reviewed_ctest_count": 69, "relocation": relocation,
              "leak_detection": "UNAVAILABLE on local Apple runtime; detect_leaks=0, no leak-detector claim",
              "local_receipt_sha256": {p.name: sha(p.read_bytes()) for p in sorted(quality.iterdir()) if p.is_file()},
              "limits": ["No full idx64 or full sanitized suite claim.",
                         "No practical matrix beyond 32-bit capacity or all-algorithm width claim.",
                         "No Windows Make/pkg-config execution, shared ABI or performance claim.",
                         "Binaries omitted from hosted compact receipts; independent decimal checks use printed functional vectors.",
                         "Candidate source is pinned above; later runtime/build/fixture/consumer edits require refreshed evidence."]}
    segments = re.split(r"^=== Running (\w+) ===\s*$", full, flags=re.M)
    result["reported_framework_skips"] = [
        {"owner": segments[i], "count": sum(map(int, re.findall(r"Tests skipped:\s+(\d+)", segments[i + 1])))}
        for i in range(1, len(segments), 2) if re.search(r"Tests skipped:\s+[1-9]", segments[i + 1])]
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PASS: all six selected-scope items, 38 frozen cases, local quality and three exact-source hosted platforms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--quality-dir", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}", args.source), "expected a full source SHA")
    verify(args.raw_root, args.quality_dir, args.source, args.output)
