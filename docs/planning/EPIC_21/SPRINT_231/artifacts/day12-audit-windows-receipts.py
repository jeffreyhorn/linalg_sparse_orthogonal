#!/usr/bin/env python3
"""Audit downloaded native Day 12 receipts without executing their contents.

DIRECTORY contains run.json, job.json, artifacts.json, artifact.zip, job.log,
powershell-job.json and powershell-job.log. Run from the matching checkout.
"""

import argparse
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("unix_audit", HERE / "day11-audit-hosted-receipts.py")
unix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(unix)
from compare_idx_route_results import compare, expected_solution, parse_records
from test_installed_idx_route import observation
from test_windows_idx_route import OWNERS, missing_archive_diagnostic, require_complete

require, sha, source = unix.require, unix.sha, unix.source


def validate_negative_diagnostics(negatives):
    for marker in ("SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS", "missing regular static archive",
                   "Could not find a package configuration file provided by", "SparseConfig.cmake"):
        require(marker in negatives, "missing native negative diagnostic: " + marker)
    require(missing_archive_diagnostic(negatives), "missing native archive-link diagnostic")


def release(project):
    ns = {"m": "http://schemas.microsoft.com/developer/msbuild/2003"}
    groups = [g for g in ET.fromstring(project).findall("m:ItemDefinitionGroup", ns)
              if "Release|x64" in g.get("Condition", "")]
    require(len(groups) == 1, "missing/duplicate Release x64 project configuration")
    compiler = groups[0].find("m:ClCompile", ns)
    require(compiler is not None, "missing actual compiler configuration")
    return {node.tag.split("}")[-1]: node.text for node in compiler}


def audit(directory, revision):
    for helper in ("scripts/compare_idx_route_results.py", "tests/test_installed_idx_route.py",
                   "tests/test_windows_idx_route.py"):
        require((unix.ROOT / helper).read_bytes() == source(revision, helper), "helper source mismatch")
    read = lambda name: json.loads((directory / name).read_text())
    run, job, meta = read("run.json"), read("job.json"), read("artifacts.json")
    require(run["head_sha"] == revision and run["head_branch"] == "sprint-231", "wrong run source")
    require(job["run_id"] == run["id"] and job["conclusion"] == "success" and
            job["name"] == "Windows MSVC selected 32/64-bit input-to-solve contract", "wrong/failed job")
    for name in ("Preserve canonical source bytes for Windows receipt hashes",
                 "Verify Windows selected-route registration and harness",
                 "Execute native MSVC route and installed CMake matrix", "Retain selected Windows route evidence"):
        steps = [s for s in job["steps"] if s["name"] == name]
        require(len(steps) == 1 and steps[0]["conclusion"] == "success", "missing successful step: " + name)
    name = f"sprint231-windows-route-{run['id']}-{run['run_attempt']}"
    selected = [a for a in meta["artifacts"] if a["name"] == name]
    require(len(selected) == 1 and not selected[0]["expired"], "wrong/expired artifact")
    artifact = selected[0]
    require(artifact["workflow_run"]["head_sha"] == revision and
            artifact["workflow_run"]["id"] == run["id"], "artifact source mismatch")
    require(artifact["digest"] == "sha256:" + sha((directory / "artifact.zip").read_bytes()), "ZIP digest mismatch")
    members = {}
    with zipfile.ZipFile(directory / "artifact.zip") as zipped:
        require(sum(i.file_size for i in zipped.infolist()) <= 100_000_000, "oversized ZIP")
        for item in zipped.infolist():
            path = PurePosixPath(item.filename)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in item.filename and
                    not stat.S_ISLNK(item.external_attr >> 16), "unsafe ZIP member")
            if item.is_dir():
                continue
            require(item.filename not in members, "duplicate ZIP member")
            members[item.filename] = zipped.read(item)
    manifest = json.loads(members["evidence.json"])
    require(manifest["protocol"] == "s231-windows-route-v1" and manifest["native_windows"] is True and
            manifest["source_head"] == manifest["expected_source"] == revision and
            not manifest["source_status"].strip(), "wrong/dirty native source")
    require(manifest["generator"] == "Visual Studio 17 2022" and manifest["architecture"] == "x64",
            "wrong native toolchain")
    require(manifest["version"] == source(revision, "VERSION").decode().strip(), "wrong version")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision], text=True).splitlines()
    expected = {p for p in paths if re.fullmatch(r"src/[^/]+\.[ch]|include/[^/]+", p)}
    expected.update(("CMakeLists.txt", "tests/test_windows_idx_route.py", "tests/test_idx_route_gate_registration.py"))
    require(set(manifest["source_sha256"]) == expected, "incomplete source inventory")
    for path, digest in manifest["source_sha256"].items():
        require(sha(source(revision, path)) == digest, "source bytes differ: " + path)
    require(set(manifest["consumer_sha256"]) == {"main.c", "CMakeLists.txt", "README.md", "input fixture.mtx"},
            "incomplete consumer inventory")
    for path, digest in manifest["consumer_sha256"].items():
        original = "tests/data/s231_spd_sparse_4.mtx" if path == "input fixture.mtx" else "tests/installed_idx_route_consumer/" + path
        require(sha(source(revision, original)) == digest == sha(members["source/" + path]), "consumer bytes differ")
    require(manifest["fixture_sha256"] == manifest["consumer_sha256"]["input fixture.mtx"], "fixture differs")
    require_complete(manifest["records"], manifest["checks"])
    fixtures = {c["case"]: c for c in json.loads(source(revision,
        "docs/planning/EPIC_21/SPRINT_231/artifacts/day7-fixture-manifest.json"))["cases"]}
    numerical, compilers, definitions, logs = {}, {}, {}, {}
    for record in manifest["records"]:
        width = record["width"]
        cell = f"width-{width}/"
        require(record["producer"] == record["consumer"] == "cmake", "wrong package surface")
        log = members[cell + "installed-run.log"]
        require(record["installed_run_sha256"] == sha(log) and
                observation(log.decode(), width, manifest["version"]) == record["numerical"], "installed observation differs")
        inventory = json.loads(members[cell + "installed-files.json"])
        require(inventory["lib/sparse_lu_ortho.lib"] == record["archive_sha256"], "archive inventory differs")
        require(record["abi"] == {"long_bytes": 4, "size_t_bytes": 8}, "not x64 LLP64")
        cache = members[cell + "consumer/CMakeCache.txt"].decode()
        for field, value in (("S231_SIZEOF_LONG", 4), ("S231_SIZEOF_SIZE_T", 8)):
            require(re.findall(rf"^{field}:[^=\r\n]+=([^\r\n]*)\r?$", cache, re.M) == [str(value)], "ABI cache differs")
        compiler = members[cell + "compiler.cmake"].decode()
        require('set(CMAKE_C_COMPILER_ID "MSVC")' in compiler, "not MSVC")
        compilers[str(width)] = compiler
        definitions[str(width)] = {}
        for owner in ("sparse_lu_ortho", *OWNERS):
            config = release(members[cell + f"library/{owner}.vcxproj"])
            defs = [v.strip() for v in config["PreprocessorDefinitions"].split(";") if v.strip()]
            require(defs == record["release_definitions"][owner] and f"SPARSE_IDX_BITS={width}" in defs,
                    "effective compiler width differs")
            definitions[str(width)][owner] = config
        consumer = release(members[cell + "consumer/installed_route.vcxproj"])
        require(f"SPARSE_PACKAGE_IDX_BITS={width}" in consumer["PreprocessorDefinitions"].split(";"), "wrong package width")
        result = members[cell + "ctest.log"].decode()
        require("100% tests passed" in result and "[FAIL]" not in result and
                f"index width: typedef={width} header={width} archive={width}" in result, "owner/width failure")
        for bound in unix.BOUNDS:
            require(f"[PASS] test_s231_{bound}" in result, "missing bounds group: " + bound)
        records = parse_records(result, width)
        numerical[str(width)] = {}
        for name, item in records.items():
            fixture = fixtures[name]
            contents = source(revision, fixture["path"])
            require(sha(contents) == fixture["sha256"] and item["signature"] == fixture["csc_signature"], "fixture differs")
            if item["factor_status"] == 0:
                numerical[str(width)][name] = unix.independent_metrics(unix.matrix(contents), item["x"], expected_solution(name))
        negatives = members[cell + "negatives.log"].decode()
        validate_negative_diagnostics(negatives)
        require("sparse_idx_bits() == requested_bits" in members[cell + "mixed.log"].decode(), "missing mixed guard")
        require("input fixture.mtx" in log.decode() and "s231 windows route" in log.decode(), "spaced path not exercised")
        logs[width] = result
    parity = compare(logs[32], logs[64])
    require(parity == manifest["parity"], "width parity summary differs")
    ps = read("powershell-job.json")
    pslog = (directory / "powershell-job.log").read_bytes()
    require(ps["run_id"] == run["id"] and ps["conclusion"] == "success" and
            b"PowerShell parse validation (12 snippets) ok" in pslog, "missing native PowerShell validation")
    return {"result": "PASS", "source_sha": revision, "platform": manifest["platform"],
            "run_id": run["id"], "run_attempt": run["run_attempt"], "run_url": run["html_url"],
            "job_id": job["id"], "job_url": job["html_url"], "artifact_id": artifact["id"],
            "artifact_name": artifact["name"], "zip_sha256": sha((directory / "artifact.zip").read_bytes()),
            "zip_members": len(members), "parity": parity, "installed_records": manifest["records"],
            "package_checks": manifest["checks"], "independent_decimal_metrics": numerical,
            "effective_release_configuration": definitions, "compiler_identity": compilers,
            "powershell_job_id": ps["id"], "powershell_log_sha256": sha(pslog),
            "receipt_sha256": {name: sha(data) for name, data in sorted(members.items())},
            "limits": "Receipt inspection, not independent human approval. Binaries omitted; reported binary hashes are inventory evidence only. External decimal recomputation covers printed functional vectors; installed vectors are checked by the source-bound consumer. No Windows Make/pkg-config execution, shared ABI, huge-matrix or final sprint acceptance."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"[0-9a-f]{40}", args.source), "expected a full source SHA")
    result = audit(args.directory, args.source)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: native Windows source, ZIP, both widths, LLP64, package negatives and numerical receipts")
