#!/usr/bin/env python3
"""Prove the connected route against fresh Make and CMake static packages.

Make/pkg-config and CMake/imported-target are required at both widths.
Additional CMake/pkg-config observations preserve the Day 8 discovery control.
Use --work-root for retained evidence; it must be a new directory outside the repo.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_SHA = "4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a"
FORWARD_BOUND = 1e-12 + 3e-10
# A_inf=10, b_inf=13, expected x_inf=3. Allow the consumer's
# accepted forward error when bounding the independently reported residual.
RESIDUAL_BOUND = (10 * (3 + FORWARD_BOUND) + 13) * 1e-12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, log, env, cwd):
    with log.open("a", encoding="utf-8") as output:
        output.write("$ " + shlex.join(map(str, command)) + "\n")
        output.flush()
        subprocess.run(list(map(str, command)), check=True, cwd=cwd, env=env,
                       stdout=output, stderr=subprocess.STDOUT, timeout=300)


def reject(command, diagnostic, log, env, cwd, classifier=None):
    result = subprocess.run(list(map(str, command)), cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    with log.open("a", encoding="utf-8") as output:
        output.write("$ " + shlex.join(map(str, command)) + "\n" + result.stdout)
    require(result.returncode != 0 and diagnostic in result.stdout
            and (classifier is None or classifier(result.stdout)), result.stdout)


def missing_archive_diagnostic(output, archive):
    target = r"(?<![^\s'\":])" + re.escape(str(archive))
    before = re.compile(r"(?i:no such file or directory|file not found|cannot find|cannot open)"
                        r"[^\r\n]*?['\"]?" + target + r"['\"]?(?=[:\s]|$)")
    after = re.compile(target + r"['\"]?:?\s*(?i:no such file or directory|file not found|does not exist)")
    for line in output.splitlines():
        if re.match(r"^\s*(?:\$\s|>\s|\+\s|echo\s)", line, re.I):
            continue
        if before.search(line) or after.search(line):
            return True
    return False


def observation(text, width, version):
    lines = [line for line in text.splitlines() if line.startswith("S231_INSTALLED ")]
    require(len(lines) == 1, "expected exactly one installed route observation")
    pairs = [token.split("=", 1) for token in lines[0].split()[1:]]
    require(all(len(pair) == 2 for pair in pairs), "malformed observation")
    fields = dict(pairs)
    require(len(fields) == len(pairs) and set(fields) == {
        "width", "header", "archive", "version", "csc", "residual", "forward", "backward"
    }, "duplicate, missing or unexpected observation fields")
    require(all(fields[key] == str(width) for key in ("width", "header", "archive")),
            "observed widths differ from requested width")
    require(fields["version"] == version and fields["csc"] == "1",
            "wrong version or incomplete CSC backend")
    for key, bound in (("residual", RESIDUAL_BOUND), ("forward", FORWARD_BOUND), ("backward", 1e-12)):
        value = float(fields[key])
        require(math.isfinite(value) and 0 <= value <= bound, f"invalid {key}: {fields[key]}")
        fields[key] = value
    return fields


def require_matrix(records, producers):
    expected = {(producer, method, width) for producer in producers for width in (32, 64)
                for method in (("pkgconfig",) if producer == "make" else ("cmake", "pkgconfig"))}
    actual = [(item["producer"], item["consumer"], item["width"]) for item in records]
    require(len(actual) == len(expected) and set(actual) == expected,
            "installed observation matrix is incomplete or duplicated")


def selected_archive_traced(text, archive):
    expected = str(archive)
    # GNU ld reports the archive itself; Apple ld reports selected members.
    return any(line == expected or (line.startswith(expected + "(") and line.endswith(")"))
               for line in text.splitlines())


def require_package_checks(checks, producers):
    expected = set()
    for producer in producers:
        for width in (32, 64):
            names = ["opposite-compile", "missing-archive-validator", "missing-archive-link",
                     "missing-pkgconfig", "mixed-archive-preuse"]
            if producer == "cmake":
                names += ["opposite-cmake-compile", "missing-cmake-config", "cache-rebind-recovery"]
            expected.update((producer, width, name) for name in names)
    actual = [(c["producer"], c["width"], c["check"]) for c in checks]
    require(len(actual) == len(expected) and set(actual) == expected,
            "package check matrix is incomplete or duplicated")


def package_negatives(cell, stage, fixture, width, producer, version, compiler, flags, env, work):
    prefix = cell / "prefix"
    archive = prefix / "lib/libsparse_lu_ortho.a"
    log = cell / "package-negatives.log"
    other = 96 - width
    completed = []
    def checked(name, command, diagnostic, classifier=None):
        reject(command, diagnostic, log, env, work, classifier=classifier)
        completed.append({"producer": producer, "width": width, "check": name})
    checked("opposite-compile", [compiler, "-std=c11", *flags, f"-DSPARSE_IDX_BITS={other}",
                                "-fsyntax-only", stage / "main.c"],
            "SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS")
    if producer == "cmake":
        conflict = cell / "opposite-consumer"
        run(["cmake", "-G", "Unix Makefiles", "-S", stage, "-B", conflict,
             f"-DS231_PREFIX={prefix}", f"-DS231_VERSION={version}",
             f"-DCMAKE_C_FLAGS=-DSPARSE_IDX_BITS={other}"], log, env, work)
        checked("opposite-cmake-compile", ["cmake", "--build", conflict],
                "SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS")
        config = prefix / "lib/cmake/Sparse/SparseConfig.cmake"
        hidden = cell / "hidden-SparseConfig.cmake"
        config.rename(hidden)
        try:
            checked("missing-cmake-config", ["cmake", "-G", "Unix Makefiles", "-S", stage,
                    "-B", cell / "missing-config-consumer", f"-DS231_PREFIX={prefix}",
                    f"-DS231_VERSION={version}"],
                    'Could not find a package configuration file provided by "Sparse"')
        finally:
            hidden.rename(config)
    # Compile while all headers are present; the negative link has no source,
    # fixture, or include dependency that could mask its missing-archive cause.
    obj = cell / "known-good.o"
    run([compiler, "-std=c11", *flags, "-c", stage / "main.c", "-o", obj], log, env, work)
    hidden_archive = cell / "hidden-archive.a"
    archive.rename(hidden_archive)
    try:
        checked("missing-archive-validator", [sys.executable,
                ROOT / "scripts/check_static_install_contract.py", prefix,
                "--mode", producer, "--platform", "unix", "--version", version],
                f"missing regular static archive: {archive}")
        checked("missing-archive-link", [compiler, obj, archive, "-lm", "-o", cell / "missing-link"],
                str(archive), lambda output: missing_archive_diagnostic(output, archive))
    finally:
        hidden_archive.rename(archive)
    pc = prefix / "lib/pkgconfig/sparse.pc"
    hidden_pc = cell / "hidden-sparse.pc"
    pc.rename(hidden_pc)
    try:
        checked("missing-pkgconfig", ["pkg-config", "--modversion", "sparse"], "not found")
    finally:
        hidden_pc.rename(pc)
    # Recovery must execute the original connected route, not just rediscover it.
    recovery = cell / "package-recovery.log"
    run([cell / "pkg-route", fixture, width], recovery, env, work)
    observation(recovery.read_text(), width, version)
    return completed


def cross_package_checks(work, stage, fixture, producers, version, compiler, env):
    completed = []
    for producer in producers:
        for width in (32, 64):
            cell = work / f"{producer}-{width}"
            prefix = cell / "prefix"
            other_prefix = work / f"{producer}-{96 - width}" / "prefix"
            log = cell / "cross-package.log"
            exe = cell / "mixed-archive"
            run([compiler, "-std=c11", f"-I{prefix}/include", f"-DSPARSE_PACKAGE_IDX_BITS={width}",
                 stage / "main.c", other_prefix / "lib/libsparse_lu_ortho.a", "-lm", "-o", exe],
                log, env, work)
            reject([exe, fixture, width], "sparse_idx_bits() == requested_bits", log, env, work)
            completed.append({"producer": producer, "width": width, "check": "mixed-archive-preuse"})
            if producer != "cmake":
                continue
            # Reuse the actual connected-route consumer cache, switch width,
            # clean-rebuild and solve, then restore and solve its original width.
            for selected, bits in ((other_prefix, 96 - width), (prefix, width)):
                consumer = cell / "consumer"
                run(["cmake", "-S", stage, "-B", consumer, f"-DS231_PREFIX={selected}",
                     f"-DS231_VERSION={version}"], log, env, work)
                run(["cmake", "--build", consumer, "--clean-first"], log, env, work)
                require(f"Sparse_DIR:PATH={selected}/lib/cmake/Sparse" in
                        (consumer / "CMakeCache.txt").read_text(), "consumer cache did not rebind")
                output = cell / f"rebound-{bits}.log"
                run([consumer / "installed_route", fixture, bits], output, env, work)
                observation(output.read_text(), bits, version)
            completed.append({"producer": producer, "width": width, "check": "cache-rebind-recovery"})
    return completed


def retain_evidence(work, destination):
    require(destination != work and work not in destination.parents,
            "evidence directory must be outside the temporary work root")
    try:
        destination.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise RuntimeError("evidence directory must be fresh: " + str(destination)) from error
    for path in work.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(work)
        selected = (len(relative.parts) == 1 and (path.name == "evidence.json" or path.suffix == ".log")) or (
            len(relative.parts) == 2 and (path.suffix == ".log" or path.name == "installed-files.json")
        ) or (relative.parts[0] == "source") or (
            path.name in ("compile_commands.json", "link.txt", "CMakeCache.txt"))
        if selected:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def prove(work, producers):
    version = (ROOT / "VERSION").read_text().strip()
    env = dict(os.environ)
    # Prevent caller include/library variables from defeating prefix isolation.
    for name in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH",
                 "CMAKE_PREFIX_PATH", "CMAKE_TOOLCHAIN_FILE", "CFLAGS", "CPPFLAGS", "LDFLAGS",
                 "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "DESTDIR", "SPARSE_OPENMP", "SPARSE_MUTEX"):
        env.pop(name, None)
    env["SPARSE_CHOL_DENSE_BACKEND"] = "builtin"
    env["PKG_CONFIG_PATH"] = ""
    compiler = shutil.which(env.get("CC", "cc"))
    if not compiler:
        raise ValueError("CC must name a single compiler executable, without flags")
    env["CC"] = compiler
    stage = work / "source"
    shutil.copytree(ROOT / "tests/installed_idx_route_consumer", stage)
    fixture = stage / "input.mtx"
    shutil.copyfile(ROOT / "tests/data/s231_spd_sparse_4.mtx", fixture)
    require(digest(fixture) == FIXTURE_SHA, "frozen fixture changed")
    records = []
    package_checks = []
    for producer, width in ((producer, width) for producer in producers for width in (32, 64)):
        cell = work / f"{producer}-{width}"
        cell.mkdir()
        prefix, build = cell / "prefix", cell / "library"
        log = cell / "commands.log"
        if producer == "make":
            run(["make", "-C", ROOT, "-j2", f"BUILDDIR={build}", f"SPARSE_IDX_BITS={width}",
                 f"CC={compiler}", f"PREFIX={prefix}", "install"], log, env, work)
        else:
            run(["cmake", "-G", "Unix Makefiles", "-S", ROOT, "-B", build, f"-DSPARSE_IDX_BITS={width}",
                 "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={prefix}",
                 "-DCMAKE_INSTALL_LIBDIR=lib"], log, env, work)
            run(["cmake", "--build", build, "--target", "sparse_lu_ortho", "--parallel", "2"],
                log, env, work)
            # Compatible with the supported CMake 3.14 minimum.
            run(["cmake", "-P", build / "cmake_install.cmake"], log, env, work)
        run([sys.executable, ROOT / "scripts/check_static_install_contract.py", prefix,
             "--mode", producer, "--platform", "unix", "--version", version], log, env, work)
        header = prefix / "include/sparse/sparse_version.h"
        require(f"#define SPARSE_BUILT_IDX_BITS {width}\n" in header.read_text(), "wrong installed header width")
        if producer == "cmake":
            targets = prefix / "lib/cmake/Sparse/SparseTargets.cmake"
            require(f'SPARSE_PACKAGE_IDX_BITS={width}' in targets.read_text(), "wrong exported target width")
        for metadata in (prefix / "lib/cmake/Sparse").glob("*.cmake"):
            require(str(ROOT) not in metadata.read_text(), f"source leak: {metadata}")
            require(str(build) not in metadata.read_text(), f"build leak: {metadata}")
        archive = prefix / "lib/libsparse_lu_ortho.a"
        installed_before = {str(p.relative_to(prefix)): digest(p) for p in sorted(prefix.rglob("*")) if p.is_file()}
        executables = []
        if producer == "cmake":
            consumer = cell / "consumer"
            run(["cmake", "-G", "Unix Makefiles", "-S", stage, "-B", consumer, f"-DS231_PREFIX={prefix}",
                 f"-DS231_VERSION={version}", "-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"], log, env, work)
            run(["cmake", "--build", consumer, "--verbose"], log, env, work)
            commands = json.loads((consumer / "compile_commands.json").read_text())
            require(len(commands) == 1 and Path(commands[0]["file"]).resolve() == stage / "main.c",
                    "consumer is not the staged standalone source")
            command = commands[0]["command"]
            require(str(prefix / "include") in command and f"SPARSE_PACKAGE_IDX_BITS={width}" in command,
                    "consumer include/width flags differ")
            require(str(ROOT) not in command and str(build) not in command, "consumer source/build include leak")
            require(str(archive) in (consumer / "CMakeFiles/installed_route.dir/link.txt").read_text(),
                    "consumer link did not select installed archive")
            executables.append(("cmake", consumer / "installed_route"))
        # Resolve only the selected package and trace the actual archive chosen
        # by its unmodified pkg-config --libs flags (GNU ld and Apple ld -t).
        env["PKG_CONFIG_LIBDIR"] = str(prefix / "lib/pkgconfig")
        def pkg(*args):
            command = ["pkg-config", *args, "sparse"]
            output = subprocess.check_output(command, env=env, cwd=work, text=True, timeout=30).strip()
            with (cell / "discovery.log").open("a", encoding="utf-8") as discovery:
                discovery.write("$ " + shlex.join(command) + "\n" + output + "\n")
            return output
        require(pkg("--modversion") == version, "pkg-config version differs")
        require(Path(pkg("--variable=prefix")).resolve() == prefix, "pkg-config prefix differs")
        flags = shlex.split(pkg("--cflags"))
        require(flags == [f"-I{prefix}/include", f"-DSPARSE_PACKAGE_IDX_BITS={width}"],
                "pkg-config include/width flags differ")
        libs = shlex.split(pkg("--libs"))
        require(libs == [f"-L{prefix}/lib", "-lsparse_lu_ortho", "-lm"], "pkg-config link flags differ")
        require(shlex.split(pkg("--static", "--libs")) == libs, "unexpected private dependencies")
        pkg_exe = cell / "pkg-route"
        pkg_link_log = cell / "pkg-link.log"
        run([compiler, "-std=c11", "-Wall", "-Wextra", "-Werror",
             *flags, stage / "main.c", *libs, "-Wl,-t", "-o", pkg_exe], pkg_link_log, env, work)
        require(selected_archive_traced(pkg_link_log.read_text(), archive),
                "linker did not trace the selected installed archive")
        executables.append(("pkgconfig", pkg_exe))
        for method, executable in executables:
            output = cell / f"{method}-run.log"
            run([executable, fixture, width], output, env, work)
            text = output.read_text()
            numerical = observation(text, width, version)
            records.append({"producer": producer, "consumer": method, "width": width,
                            "archive_sha256": digest(archive), "header_sha256": digest(header),
                            "executable_sha256": digest(executable), "numerical": numerical,
                            "run_log_sha256": digest(output), "observation": text.splitlines()[-1]})
        controls = cell / "rejection-controls.log"
        executable = executables[0][1]
        reject([executable, fixture, 96 - width], "sizeof(idx_t) * CHAR_BIT == requested_bits",
               controls, env, work)
        changed = cell / "changed.mtx"
        original = fixture.read_text()
        require(original.count("1 1 6\n") == 1, "fixture mutation would not be unique")
        changed.write_text(original.replace("1 1 6\n", "1 1 7\n"))
        reject([executable, changed, width], "csc->values[i] == values[i]", controls, env, work)
        reject([executable, fixture, width], 'strcmp(backend, "builtin")', controls,
               {**env, "SPARSE_CHOL_DENSE_BACKEND": "invalid"}, work)
        package_checks.extend(package_negatives(cell, stage, fixture, width, producer,
                                               version, compiler, flags, env, work))
        installed_after = {str(p.relative_to(prefix)): digest(p) for p in sorted(prefix.rglob("*")) if p.is_file()}
        require(installed_before == installed_after, "installed package changed during execution")
        (cell / "installed-files.json").write_text(json.dumps(installed_after, indent=2) + "\n")
        print(f"PASS: fresh {producer} idx{width} package, isolated route consumers", flush=True)
    require_matrix(records, producers)
    package_checks.extend(cross_package_checks(work, stage, fixture, producers, version, compiler, env))
    require_package_checks(package_checks, producers)
    # Cache-rebind recovery rebuilt the imported-target executables. Bind their
    # final retained identities to a fresh observation of the restored package.
    for record in records:
        if record["consumer"] != "cmake":
            continue
        cell = work / f"cmake-{record['width']}"
        executable = cell / "consumer/installed_route"
        output = cell / "cmake-final-run.log"
        run([executable, fixture, record["width"]], output, env, work)
        record.update(numerical=observation(output.read_text(), record["width"], version),
                      executable_sha256=digest(executable), run_log_sha256=digest(output),
                      observation=output.read_text().splitlines()[-1])
    for producer in producers:
        for width in (32, 64):
            cell = work / f"{producer}-{width}"
            prefix = cell / "prefix"
            saved = json.loads((cell / "installed-files.json").read_text())
            current = {str(p.relative_to(prefix)): digest(p) for p in sorted(prefix.rglob("*")) if p.is_file()}
            require(current == saved, "cross-package checks changed installed files")
    identity_log = work / "tool-identity.log"
    for tool in ([compiler, "--version"], ["cmake", "--version"], ["make", "--version"],
                 ["pkg-config", "--version"]):
        run(tool, identity_log, env, work)
    evidence = {"scope": "s231-route-v1 Day 10 installed positive and package negative matrix",
                "producers": list(producers), "package_checks": package_checks,
                "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "source_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
                "platform": platform.platform(), "compiler": compiler,
                "fixture_sha256": digest(fixture), "version": version, "records": records,
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in
                                  sorted([*(ROOT / "src").glob("*.[ch]"),
                                          *(ROOT / "include").glob("*"),
                                          ROOT / "CMakeLists.txt", ROOT / "Makefile",
                                          Path(__file__).resolve()]) if p.is_file()},
                "consumer_sha256": {p.name: digest(p) for p in stage.iterdir() if p.is_file()}}
    evidence["controls"] = ["opposite requested width", "changed CSC input value", "wrong dense backend"]
    (work / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--producer", choices=("all", "make", "cmake"), default="all")
    parser.add_argument("--evidence-dir", type=Path, help="retain compact logs on success or failure")
    args = parser.parse_args()
    if args.evidence_dir and (args.evidence_dir.exists() or args.evidence_dir.is_symlink()):
        parser.error("evidence directory must be fresh: " + str(args.evidence_dir))
    producers = ("make", "cmake") if args.producer == "all" else (args.producer,)
    if args.work_root:
        work = args.work_root.resolve()
        if work == ROOT or ROOT in work.parents:
            parser.error("work root must be outside the checkout")
        work.mkdir(parents=True, exist_ok=False)
        try:
            prove(work, producers)
        finally:
            if args.evidence_dir:
                retain_evidence(work, args.evidence_dir.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="s231-installed-") as temporary:
            work = Path(temporary).resolve()
            try:
                prove(work, producers)
            finally:
                if args.evidence_dir:
                    retain_evidence(work, args.evidence_dir.resolve())


if __name__ == "__main__":
    main()
