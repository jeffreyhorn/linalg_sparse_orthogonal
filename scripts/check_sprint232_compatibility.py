#!/usr/bin/env python3
"""Replay frozen Sprint 232 tool contracts without historical Git objects."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/sprint232_compatibility"


def git_identity(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_case(case):
    head = git_identity("rev-parse", "HEAD")
    branch = git_identity("rev-parse", "--abbrev-ref", "HEAD")
    if branch == "HEAD":
        branch = "detached"
    with tempfile.TemporaryDirectory(prefix="s232-compat-") as temporary:
        work = Path(temporary)
        build = work / "build"
        output = work / "result.tsv"
        if case.get("build_fixture"):
            shutil.copytree(FIXTURES / case["build_fixture"], build)
            for mutation in case.get("mutations", []):
                for name in mutation["files"]:
                    path = build / name
                    text = path.read_text()
                    if mutation["old"] not in text:
                        raise ValueError(f"mutation did not apply: {case['id']}:{name}")
                    path.write_text(text.replace(mutation["old"], mutation["new"]))
            for path in build.rglob("*"):
                if path.is_file():
                    path.write_text(path.read_text().replace("@CURRENT_HEAD@", head))
        else:
            build.mkdir()
        replacements = {
            "{OUTPUT}": str(output), "{BUILD}": str(build), "{FIXTURES}": str(FIXTURES),
        }
        if case["tool"] == "normalizer":
            arguments = []
            for argument in case["args"]:
                for before, after in replacements.items():
                    argument = argument.replace(before, after)
                arguments.append(argument)
            command = [sys.executable, str(ROOT / "scripts/normalize_report_index.py"), *arguments]
        elif case["tool"] == "policy":
            workflow = work / ".github/workflows/case.yml"
            workflow.parent.mkdir(parents=True)
            shutil.copyfile(FIXTURES / case["workflow"], workflow)
            command = [sys.executable, str(ROOT / "scripts/api_docs_workflow_policy.py"), str(work)]
        elif case["tool"] == "external":
            command = [sys.executable, str(ROOT / "scripts/validate_external_baseline_evidence.py"),
                       "--schema", str(ROOT / "tests/corpus/schemas/external_baseline_evidence_v1.json"),
                       "--input", str(FIXTURES / case["input"])]
        else:
            raise ValueError(f"unknown tool: {case['tool']}")
        # Child tools and their maintained helpers use this same pinned interpreter.
        env = dict(os.environ, COLUMNS="80", PYTHON_COLORS="0")
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                text=True, timeout=60)

        def stable(text):
            # Only invocation-owned paths and the explicitly labelled current HEAD
            # diagnostic vary. Recorded stale commits, claims and pointers stay exact.
            paths = ((FIXTURES, "<FIXTURES>"), (output, "<OUTPUT>"),
                     (build, "<BUILD>"), (work, "<WORK>"),
                     (ROOT / "scripts/normalize_report_index.py", "normalize_report_index.py"))
            substitutions = {(str(form), label) for path, label in paths
                             for form in (path, path.resolve())}
            for actual, label in sorted(substitutions, key=lambda pair: -len(pair[0])):
                text = text.replace(actual, label)
            return text.replace("current=" + head, "current=<HEAD>")

        observation = {"id": case["id"], "exit_code": result.returncode,
                       "stdout": stable(result.stdout), "stderr": stable(result.stderr),
                       "tsv": None}
        if case.get("tsv"):
            if not output.is_file():
                raise ValueError(f"missing TSV: {case['id']}")
            reader = csv.DictReader(io.StringIO(output.read_text()), delimiter="\t")
            fields = reader.fieldnames
            rows = list(reader)
            for row in rows:
                if row["source_commit"] != head or row["source_branch"] != branch:
                    raise ValueError(f"wrong live Git identity in TSV: {case['id']}")
                row["source_commit"] = "<HEAD>"
                row["source_branch"] = "<BRANCH>"
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            observation["tsv"] = stream.getvalue()
        elif output.exists():
            raise ValueError(f"unexpected output file: {case['id']}")
        return observation


def check():
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    actual_files = {p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*")
                    if p.is_file() and p != FIXTURES / "manifest.json"}
    if actual_files != set(manifest["fixture_sha256"]):
        raise ValueError("frozen fixture membership differs")
    for name, digest in manifest["fixture_sha256"].items():
        if hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"frozen fixture hash differs: {name}")
    for name, digest in manifest["contract_input_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"frozen contract input differs: {name}")
    expected = json.loads((FIXTURES / "goldens/observations.json").read_text())
    cases = json.loads((FIXTURES / "cases.json").read_text())["cases"]
    if len({c["id"] for c in cases}) != len(cases) or [c["id"] for c in cases] != [c["id"] for c in expected]:
        raise ValueError("frozen case identity/order differs")
    records = []
    for case, golden in zip(cases, expected):
        observation = run_case(case)
        if observation != golden:
            changed = [key for key in golden if observation.get(key) != golden[key]]
            raise ValueError(f"contract differs: {case['id']}: {', '.join(changed)}")
        records.append({"id": case["id"], "exit_code": observation["exit_code"], "match": True})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        records = check()
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"sprint232-compatibility: FAIL: {error}", file=sys.stderr)
        return 1
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"cases": records}, indent=2) + "\n")
    print(f"sprint232-compatibility: PASS ({len(records)} frozen cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
