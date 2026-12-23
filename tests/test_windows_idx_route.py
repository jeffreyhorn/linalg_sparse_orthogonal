#!/usr/bin/env python3
"""Native Windows/MSVC selected input-to-solve and installed CMake proof.

Both widths run serially with isolated TEMP/TMP/TMPDIR paths containing spaces.
No Make or pkg-config executable is invoked. Compact receipts survive failure.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from test_installed_idx_route import FIXTURE_SHA, observation, require

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_idx_route_results import compare, parse_records

OWNERS = ("test_idx_width_functional", "test_sparse_io", "test_csr", "test_chol_csc")
BOUNDS = ("mm_malformed_metadata", "mm_index_text_boundaries", "mm_size_arithmetic", "mm_allocation_recovery",
          "csc_storage_bounds", "csc_export_count_guards", "csc_invalid_pointer_and_rows",
          "csc_partial_allocation_cleanup", "chol_storage_bounds", "chol_partial_allocation_cleanup",
          "chol_growth_failure_atomicity", "factor_failure_and_solve_retry")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def cache_value(path, name):
    matches = re.findall(rf"^{re.escape(name)}:[^=\r\n]+=([^\r\n]*)$", text(path), re.MULTILINE)
    require(len(matches) == 1, f"missing/duplicate CMake cache field: {name}")
    return matches[0]


def release_definitions(path):
    root = ET.fromstring(text(path))
    ns = {"m": "http://schemas.microsoft.com/developer/msbuild/2003"}
    groups = [g for g in root.findall("m:ItemDefinitionGroup", ns)
              if "Release|x64" in g.get("Condition", "")]
    require(len(groups) == 1, "missing/duplicate Release|x64 MSBuild configuration")
    nodes = groups[0].findall("m:ClCompile/m:PreprocessorDefinitions", ns)
    require(len(nodes) == 1 and nodes[0].text, "missing Release compiler definitions")
    return [value.strip() for value in nodes[0].text.split(";") if value.strip()]


def command(args, log, env, cwd, expected=None):
    args = list(map(str, args))
    with log.open("a", encoding="utf-8") as stream:
        stream.write("ARGV " + json.dumps(args) + "\n")
    try:
        result = subprocess.run(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=300)
    except subprocess.TimeoutExpired as error:
        with log.open("a", encoding="utf-8") as stream:
            stream.write((error.stdout or b"").decode("utf-8", errors="replace") + "\nEXIT TIMEOUT\n")
        raise
    output = result.stdout.decode("utf-8", errors="replace")
    with log.open("a", encoding="utf-8") as stream:
        stream.write(output + f"\nEXIT {result.returncode}\n")
    if expected is None:
        require(result.returncode == 0, f"command failed; inspect {log}")
    else:
        require(result.returncode != 0 and all(value in output for value in expected),
                f"missing intended rejection {expected}; inspect {log}")
    return output


def inventory(prefix):
    return {p.relative_to(prefix).as_posix(): digest(p) for p in sorted(prefix.rglob("*")) if p.is_file()}


def missing_archive_diagnostic(output):
    output = "\n".join(line for line in output.splitlines()
                       if not re.match(r"^(?:\$\s|>\s|\+\s|echo\s)", line.strip(), re.I))
    imported = re.search(r"The imported target[^\r\n]+references the file\s+['\"]([^'\"]+)['\"]"
                         r"\s+but this file does not exist", output, re.I)
    if imported and PureWindowsPath(imported[1]).name.casefold() == "sparse_lu_ortho.lib":
        return True
    for line in output.splitlines():
        text = line.strip()
        match = re.search(r"\bLNK(?:1104|1181):\s*cannot open (?:input )?file\s+(['\"])([^'\"]+)\1", text, re.I)
        if match and PureWindowsPath(match[2]).name.casefold() == "sparse_lu_ortho.lib":
            return True
        match = re.fullmatch(r"(?:CMake Error:\s*)?(.+?)\s+does not exist\.?", text, re.I)
        if match and PureWindowsPath(match[1].strip("'\"")).name.casefold() == "sparse_lu_ortho.lib":
            return True
    return False


def require_complete(records, checks):
    require(len(records) == 2 and {r["width"] for r in records} == {32, 64},
            "incomplete/duplicate Windows width matrix")
    names = {"opposite-compile", "missing-archive-validator", "missing-archive-link",
             "missing-config", "mixed-archive-preuse"}
    required = {(width, name) for width in (32, 64) for name in names}
    actual = [(item["width"], item["check"]) for item in checks]
    require(len(actual) == len(required) and set(actual) == required,
            "incomplete/duplicate Windows package checks")


def retain(work, destination):
    require(destination != work and work not in destination.parents, "recursive evidence destination")
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError("evidence directory must be fresh: " + str(destination)) from error
    for path in work.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(work)
        if (relative.parts[0] == "source" or path.suffix in (".log", ".json", ".vcxproj") or
                path.name in ("CMakeCache.txt", "compiler.cmake")):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def prove(work):
    require(os.name == "nt", "native Windows is required; local Unix is not MSVC evidence")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    expected = os.environ.get("EXPECTED_SOURCE_SHA")
    if expected:
        require(head == expected and not status.strip(), "wrong/dirty hosted Windows source")
        newline_mode = subprocess.check_output(["git", "config", "--get", "core.autocrlf"], cwd=ROOT, text=True).strip()
        require(newline_mode == "false", "hosted source bytes must preserve Git line endings")
    env = dict(os.environ)
    for name in ("CC", "CXX", "CFLAGS", "CPPFLAGS", "LDFLAGS", "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE"):
        env.pop(name, None)
    env.update(CMAKE_GENERATOR="Visual Studio 17 2022", CMAKE_GENERATOR_PLATFORM="x64",
               SPARSE_CHOL_DENSE_BACKEND="builtin", CTEST_PARALLEL_LEVEL="1",
               MSBUILDDISABLENODEREUSE="1")
    stage = work / "source"
    shutil.copytree(ROOT / "tests/installed_idx_route_consumer", stage)
    fixture = stage / "input fixture.mtx"
    shutil.copyfile(ROOT / "tests/data/s231_spd_sparse_4.mtx", fixture)
    require(digest(fixture) == FIXTURE_SHA, "fixture bytes differ")
    version = (ROOT / "VERSION").read_text().strip()
    records, checks, logs = [], [], {}
    generator = ["-G", "Visual Studio 17 2022", "-A", "x64"]
    for width in (32, 64):
        cell = work / f"width-{width}"
        temporary = cell / "tmp"
        temporary.mkdir(parents=True)
        # Test helpers use TEMP on Windows; all three variables agree and each
        # child exits before fixtures, prefixes or archives are moved/removed.
        cell_env = {**env, "TEMP": str(temporary), "TMP": str(temporary), "TMPDIR": str(temporary)}
        library, prefix, consumer = cell / "library", cell / "prefix", cell / "consumer"
        log = cell / "commands.log"
        command(["cmake", "-S", ROOT, "-B", library, *generator, f"-DSPARSE_IDX_BITS={width}",
                 f"-DCMAKE_INSTALL_PREFIX={prefix.as_posix()}", "-DCMAKE_INSTALL_LIBDIR=lib"], log, cell_env, work)
        command(["cmake", "--build", library, "--config", "Release", "--target", *OWNERS], log, cell_env, work)
        cache = library / "CMakeCache.txt"
        require(cache_value(cache, "SPARSE_IDX_BITS") == str(width), "wrong library cache width")
        definitions = {}
        for owner in ("sparse_lu_ortho", *OWNERS):
            definitions[owner] = release_definitions(library / f"{owner}.vcxproj")
            require(f"SPARSE_IDX_BITS={width}" in definitions[owner], f"wrong compiled width: {owner}")
        compiler_files = list(library.glob("CMakeFiles/*/CMakeCCompiler.cmake"))
        require(len(compiler_files) == 1 and 'set(CMAKE_C_COMPILER_ID "MSVC")' in text(compiler_files[0]),
                "not the maintained MSVC compiler")
        shutil.copyfile(compiler_files[0], cell / "compiler.cmake")
        selector = "^(" + "|".join(OWNERS) + ")$"
        discovery = command(["cmake", "-E", "chdir", library, "ctest", "-C", "Release", "-N", "-R", selector],
                            cell / "discovery.log", cell_env, work)
        require("Total Tests: 4" in discovery and all(name in discovery for name in OWNERS), "missing owner discovery")
        result = command(["cmake", "-E", "chdir", library, "ctest", "-C", "Release", "-V", "-j", "1", "-R", selector],
                         cell / "ctest.log", cell_env, work)
        parse_records(result, width)
        require(f"index width: typedef={width} header={width} archive={width}" in result, "missing actual width witness")
        for name in BOUNDS:
            require(f"[PASS] test_s231_{name}" in result, f"missing bounded owner group: {name}")
        logs[width] = result
        command(["cmake", "-DCMAKE_INSTALL_CONFIG_NAME=Release", "-P", library / "cmake_install.cmake"],
                log, cell_env, work)
        validator = [sys.executable, ROOT / "scripts/check_static_install_contract.py", prefix,
                     "--mode", "cmake", "--platform", "windows", "--version", version]
        command(validator, log, cell_env, work)
        before = inventory(prefix)
        archive = prefix / "lib/sparse_lu_ortho.lib"
        configure = ["cmake", "-S", stage, "-B", consumer, *generator,
                     f"-DS231_PREFIX:PATH={prefix.as_posix()}", f"-DS231_VERSION={version}", "-DS231_INSPECT_ABI=ON"]
        command(configure, log, cell_env, work)
        abi = {"long_bytes": int(cache_value(consumer / "CMakeCache.txt", "S231_SIZEOF_LONG")),
               "size_t_bytes": int(cache_value(consumer / "CMakeCache.txt", "S231_SIZEOF_SIZE_T"))}
        require(abi == {"long_bytes": 4, "size_t_bytes": 8}, "unexpected MSVC x64 ABI")
        require(f"SPARSE_PACKAGE_IDX_BITS={width}" in release_definitions(consumer / "installed_route.vcxproj"),
                "imported target did not propagate package width")
        build_consumer = ["cmake", "--build", consumer, "--config", "Release"]
        command(build_consumer, log, cell_env, work)
        exe = consumer / "Release/installed_route.exe"
        observation(command([exe, fixture, width], cell / "initial-solve.log", cell_env, work), width, version)
        negatives = cell / "negatives.log"
        conflict = cell / "opposite consumer"
        command(["cmake", "-S", stage, "-B", conflict, *generator, f"-DS231_PREFIX:PATH={prefix.as_posix()}",
                 f"-DS231_VERSION={version}", f"-DCMAKE_C_FLAGS=/DSPARSE_IDX_BITS={96-width}"], negatives, cell_env, work)
        command(["cmake", "--build", conflict, "--config", "Release"], negatives, cell_env, work,
                expected=("SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS",))
        checks.append({"width": width, "check": "opposite-compile"})
        hidden = cell / "hidden.lib"
        archive.rename(hidden)
        try:
            command(validator, negatives, cell_env, work, expected=("missing regular static archive", "sparse_lu_ortho.lib"))
            checks.append({"width": width, "check": "missing-archive-validator"})
            output = command([*build_consumer, "--clean-first"], negatives, cell_env, work,
                             expected=("sparse_lu_ortho.lib",))
            require(missing_archive_diagnostic(output), "missing archive failed at unrelated phase")
            checks.append({"width": width, "check": "missing-archive-link"})
        finally:
            hidden.rename(archive)
        config = prefix / "lib/cmake/Sparse/SparseConfig.cmake"
        hidden_config = cell / "hidden-SparseConfig.cmake"
        config.rename(hidden_config)
        try:
            command(["cmake", "-S", stage, "-B", cell / "missing config", *generator,
                     f"-DS231_PREFIX:PATH={prefix.as_posix()}", f"-DS231_VERSION={version}"], negatives, cell_env, work,
                    expected=("Could not find a package configuration file provided by", "SparseConfig.cmake"))
            checks.append({"width": width, "check": "missing-config"})
        finally:
            hidden_config.rename(config)
        command(build_consumer, log, cell_env, work)
        observed = observation(command([exe, fixture, width], cell / "installed-run.log", cell_env, work), width, version)
        require(inventory(prefix) == before, "installed package did not recover exactly")
        (cell / "installed-files.json").write_text(json.dumps(before, indent=2) + "\n")
        records.append({"width": width, "producer": "cmake", "consumer": "cmake", "abi": abi,
                        "numerical": observed, "archive_sha256": digest(archive), "executable_sha256": digest(exe),
                        "installed_run_sha256": digest(cell / "installed-run.log"), "release_definitions": definitions})
        print(f"PASS: native MSVC idx{width} route, bounds, installed target and package recovery", flush=True)
    for width in (32, 64):
        cell = work / f"width-{width}"
        mixed = cell / "mixed consumer"
        foreign = work / f"width-{96-width}/prefix/lib/sparse_lu_ortho.lib"
        command(["cmake", "-S", stage, "-B", mixed, *generator,
                 f"-DS231_PREFIX:PATH={(cell/'prefix').as_posix()}", f"-DS231_VERSION={version}",
                 f"-DS231_ARCHIVE_OVERRIDE:FILEPATH={foreign.as_posix()}"], cell / "mixed.log", env, work)
        command(["cmake", "--build", mixed, "--config", "Release"], cell / "mixed.log", env, work)
        command([mixed / "Release/installed_route.exe", fixture, width], cell / "mixed.log", env, work,
                expected=("sparse_idx_bits() == requested_bits",))
        checks.append({"width": width, "check": "mixed-archive-preuse"})
    require_complete(records, checks)
    evidence = {"protocol": "s231-windows-route-v1", "source_head": head, "source_status": status,
                "expected_source": expected, "native_windows": True, "platform": platform.platform(),
                "generator": env["CMAKE_GENERATOR"], "architecture": "x64", "version": version,
                "fixture_sha256": digest(fixture), "records": records, "checks": checks,
                "parity": compare(logs[32], logs[64]),
                "consumer_sha256": {p.name: digest(p) for p in stage.iterdir() if p.is_file()}}
    paths = [*(ROOT / "src").glob("*.[ch]"), *(ROOT / "include").glob("*"), ROOT / "CMakeLists.txt",
             Path(__file__).resolve(), ROOT / "tests/test_idx_route_gate_registration.py"]
    evidence["source_sha256"] = {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths) if p.is_file()}
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.evidence_dir and (args.evidence_dir.exists() or args.evidence_dir.is_symlink()):
        parser.error("evidence directory must be fresh: " + str(args.evidence_dir))
    work = args.work_root.resolve()
    require(work != ROOT and ROOT not in work.parents, "work root must be outside the checkout")
    work.mkdir(parents=True, exist_ok=False)
    try:
        prove(work)
    finally:
        retain(work, args.evidence_dir.resolve())


if __name__ == "__main__":
    main()
