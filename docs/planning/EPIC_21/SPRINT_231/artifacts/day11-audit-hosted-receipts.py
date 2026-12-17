#!/usr/bin/env python3
"""Independently inspect a downloaded Sprint 231 selected-job receipt ZIP.

Run from the repository root. DIRECTORY contains run.json, job.json,
artifacts.json, artifact.zip and job.log downloaded with authenticated gh api.
No archive contents are executed. Binaries are not part of the compact receipt.
"""

import argparse
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import subprocess
import sys
import zipfile

# The audit may also be copied elsewhere; the current repository is explicit.
ROOT = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
from compare_idx_route_results import compare, expected_solution, parse_records
from test_installed_idx_route import observation, require_matrix, require_package_checks

BOUNDS = (
    "mm_malformed_metadata", "mm_index_text_boundaries", "mm_size_arithmetic",
    "csc_storage_bounds", "csc_export_count_guards", "csc_invalid_pointer_and_rows",
    "csc_partial_allocation_cleanup", "chol_storage_bounds", "chol_partial_allocation_cleanup",
    "chol_growth_failure_atomicity", "factor_failure_and_solve_retry",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def source(revision, name):
    return subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)


def matrix(contents):
    lines = contents.decode().splitlines()
    header = lines[0].split()
    data = [line for line in lines[1:] if line.strip() and not line.startswith("%")]
    rows, cols, count = map(int, data[0].split())
    require(0 < rows <= 100 and 0 < cols <= 100 and len(data) == count + 1,
            "fixture dimensions/count outside frozen audit scope")
    a = [[0.0] * cols for _ in range(rows)]
    for line in data[1:]:
        fields = line.split()
        i, j = int(fields[0]) - 1, int(fields[1]) - 1
        value = 1.0 if header[3] == "pattern" else float(fields[2])
        require(0 <= i < rows and 0 <= j < cols and math.isfinite(value), "invalid fixture entry")
        a[i][j] = value  # Frozen loader semantics: last record wins, including zero.
        if header[4] == "symmetric":
            a[j][i] = value
    return a


def independent_metrics(a, x, reference):
    # Exact binary64 input values, accumulated independently in decimal precision.
    with localcontext() as context:
        context.prec = 70
        values = [[Decimal.from_float(v) for v in row] for row in a]
        dx = list(map(Decimal.from_float, x))
        dr = list(map(Decimal.from_float, reference))
        # The maintained oracle rounds the independently constructed RHS to double.
        b = [Decimal.from_float(float(sum((v * r for v, r in zip(row, dr)), Decimal(0))))
             for row in values]
        residual = max(abs(sum((v * y for v, y in zip(row, dx)), Decimal(0)) - rhs)
                       for row, rhs in zip(values, b))
        a_norm = max(sum(map(abs, row)) for row in values)
        scale = max(Decimal(1), a_norm * max(map(abs, dx)) + max(map(abs, b)))
        forward = max(abs(y - r) for y, r in zip(dx, dr))
        require(residual <= Decimal("1e-12") * scale, "independent true residual exceeds contract")
        require(forward <= Decimal("1e-12") + Decimal("1e-10") * max(map(abs, dr)),
                "independent forward error exceeds contract")
        return {"residual_inf": float(residual), "scaled_backward": float(residual / scale),
                "forward_inf": float(forward), "scale": float(scale)}


def audit(directory, revision, platform):
    for helper in ("scripts/compare_idx_route_results.py", "tests/test_installed_idx_route.py"):
        require((ROOT / helper).read_bytes() == source(revision, helper),
                f"audit helper does not match tested revision: {helper}")
    run = json.loads((directory / "run.json").read_text())
    job = json.loads((directory / "job.json").read_text())
    metadata = json.loads((directory / "artifacts.json").read_text())
    require(run["head_sha"] == revision and run["head_branch"] == "sprint-231", "wrong run source")
    require(job["run_id"] == run["id"] and job["conclusion"] == "success", "selected job did not pass")
    require("input-to-solve contract" in job["name"], "wrong selected job")
    for name in ("Verify selected route source and registration",
                 "Build and run selected 64-bit CMake functional cases",
                 "Verify Make width stamps and stale-tree rejection",
                 "Execute installed route and package negative matrix", "Retain selected route package evidence"):
        steps = [step for step in job["steps"] if step["name"] == name]
        require(len(steps) == 1 and steps[0]["conclusion"] == "success", f"missing successful step: {name}")
    expected_name = f"sprint231-{platform}-route-{run['id']}-{run['run_attempt']}"
    artifacts = [item for item in metadata["artifacts"] if item["name"] == expected_name]
    require(len(artifacts) == 1 and not artifacts[0]["expired"], "missing/expired/duplicate artifact")
    artifact = artifacts[0]
    require(artifact["workflow_run"]["head_sha"] == revision and artifact["workflow_run"]["id"] == run["id"],
            "artifact provenance differs from selected run")
    archive = (directory / "artifact.zip").read_bytes()
    require(artifact["digest"] == "sha256:" + sha(archive), "downloaded ZIP digest differs from GitHub")
    members = {}
    with zipfile.ZipFile(directory / "artifact.zip") as zipped:
        require(sum(item.file_size for item in zipped.infolist()) <= 100_000_000, "oversized receipt ZIP")
        for item in zipped.infolist():
            path = PurePosixPath(item.filename)
            require(not path.is_absolute() and ".." not in path.parts and
                    not stat.S_ISLNK(item.external_attr >> 16), "unsafe ZIP member")
            if item.is_dir():
                continue
            require(item.filename not in members, "duplicate ZIP member")
            members[item.filename] = zipped.read(item)
    gate = "sprint231-gate-evidence/functional/"
    installed = "sprint231-installed-evidence/"
    manifest = json.loads(members[installed + "evidence.json"])
    require(manifest["source_head"] == revision and not manifest["source_status"].strip(),
            "installed source is wrong or dirty")
    require(manifest["version"] == source(revision, "VERSION").decode().strip(), "wrong package version")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision], cwd=ROOT, text=True).splitlines()
    expected_sources = {name for name in paths if re.fullmatch(r"src/[^/]+\.[ch]|include/[^/]+", name)}
    expected_sources.update(("CMakeLists.txt", "Makefile", "tests/test_installed_idx_route.py"))
    require(set(manifest["source_sha256"]) == expected_sources, "source hash manifest is incomplete")
    require(set(manifest["consumer_sha256"]) == {"main.c", "CMakeLists.txt", "README.md", "input.mtx"},
            "consumer/fixture hash manifest is incomplete")
    for name, digest in manifest["source_sha256"].items():
        require(sha(source(revision, name)) == digest, f"source hash mismatch: {name}")
    for name, digest in manifest["consumer_sha256"].items():
        path = "tests/data/s231_spd_sparse_4.mtx" if name == "input.mtx" else "tests/installed_idx_route_consumer/" + name
        require(sha(source(revision, path)) == digest, f"consumer/fixture hash mismatch: {name}")
    require_matrix(manifest["records"], ("make", "cmake"))
    require_package_checks(manifest["package_checks"], ("make", "cmake"))
    for record in manifest["records"]:
        cell = f"{record['producer']}-{record['width']}/"
        filename = "cmake-final-run.log" if record["consumer"] == "cmake" else "pkgconfig-run.log"
        log = members[installed + cell + filename]
        require(sha(log) == record["run_log_sha256"], "installed run log hash mismatch")
        require(observation(log.decode(), record["width"], manifest["version"]) == record["numerical"],
                "installed numerical observation disagrees with manifest")
        inventory = json.loads(members[installed + cell + "installed-files.json"])
        require(inventory["lib/libsparse_lu_ortho.a"] == record["archive_sha256"] and
                inventory["include/sparse/sparse_version.h"] == record["header_sha256"],
                "installed header/archive inventories disagree")
    corpus = json.loads(source(revision, "docs/planning/EPIC_21/SPRINT_231/artifacts/day7-fixture-manifest.json"))
    fixtures = {case["case"]: case for case in corpus["cases"]}
    numerical = {}
    flags = {}
    for width, build, filename in ((32, "control-32", "ctest-32.log"), (64, "build", "ctest.log")):
        text = members[gate + filename].decode()
        require(f"index width: typedef={width} header={width} archive={width}" in text, "missing actual width witness")
        records = parse_records(text, width)
        independent = {}
        for name, record in records.items():
            fixture = fixtures[name]
            contents = source(revision, fixture["path"])
            require(sha(contents) == fixture["sha256"] and record["signature"] == fixture["csc_signature"],
                    f"fixture/signature differs: {name}")
            if record["factor_status"] == 0:
                independent[name] = independent_metrics(matrix(contents), record["x"], expected_solution(name))
        numerical[str(width)] = independent
        bounds = members[gate + f"ctest-bounds-{width}.log"].decode()
        require("100% tests passed" in bounds and "[FAIL]" not in bounds, "bounded rejection owners failed")
        for name in BOUNDS:
            require(f"[PASS] test_s231_{name}" in bounds, f"missing idx{width} bounded rejection: {name}")
        commands = json.loads(members[gate + build + "-compile_commands.json"])
        flags[str(width)] = {}
        for name in ("sparse_types.c", "test_idx_width_functional.c", "test_sparse_io.c", "test_csr.c", "test_chol_csc.c"):
            matching = [entry for entry in commands if Path(entry["file"]).name == name]
            require(len(matching) == 1, f"missing compile owner {name}")
            args = matching[0].get("arguments") or shlex.split(matching[0]["command"])
            require(f"-DSPARSE_IDX_BITS={width}" in args, f"wrong compiled width: {name}")
            flags[str(width)][name] = args
    tool_text = members[installed + "tool-identity.log"].decode()
    require(("gcc" in tool_text.lower()) if platform == "linux" else ("Apple clang version" in tool_text),
            "wrong compiler identity")
    parity = compare(members[gate + "ctest-32.log"].decode(), members[gate + "ctest.log"].decode())
    return {"result": "PASS", "source_sha": revision, "platform": platform, "run_id": run["id"],
            "run_attempt": run["run_attempt"], "run_url": run["html_url"], "job_id": job["id"],
            "job_url": job["html_url"], "job_name": job["name"], "runner_labels": job["labels"],
            "artifact_id": artifact["id"], "artifact_name": artifact["name"], "zip_sha256": sha(archive),
            "zip_members": len(members), "tool_identity": tool_text, "parity": parity,
            "independent_decimal_metrics": numerical, "effective_compile_commands": flags,
            "installed_records": manifest["records"], "package_checks": manifest["package_checks"],
            "bounded_groups_per_width": len(BOUNDS),
            "receipt_sha256": {name: sha(data) for name, data in sorted(members.items())},
            "limits": "Compact receipts omit actual archive/executable bytes; their reported hashes are cross-checked with inventories. Decimal recomputation uses the printed functional-corpus solutions; installed consumers print metrics and perform independent checks in the source-bound job. No full-PR, final-source, Windows or capacity acceptance."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--platform", choices=("linux", "macos"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}", args.source), "expected a full source SHA")
    try:
        result = audit(args.directory, args.source, args.platform)
    except (KeyError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        print(f"REJECT: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: {args.platform} exact-source ZIP, widths, bounds, package negatives and independent numerical checks")
