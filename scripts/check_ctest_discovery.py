#!/usr/bin/env python3
"""Check CTest identities against maintained C owners and focused aliases."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def declared_inventory(root=ROOT, label=None):
    makefile = (root / "Makefile").read_text()
    block = re.search(r"(?m)^TEST_SRCS\s*=\s*((?:[^\n]*\\\n)*[^\n]*)", makefile)
    if not block:
        raise ValueError("missing TEST_SRCS declaration")
    owners = re.findall(r"\$\(TESTDIR\)/(test_\w+)\.c", block[1])
    remainder = re.sub(r"\$\(TESTDIR\)/test_\w+\.c|\\\n|\s+", "", block[1])
    if remainder or not owners or len(set(owners)) != len(owners):
        raise ValueError("ambiguous or duplicate TEST_SRCS owners")
    for owner in owners:
        if not (root / "tests" / (owner + ".c")).is_file():
            raise ValueError(f"missing declared test source: {owner}")
    cmake = re.sub(r"(?m)^\s*#.*$", "", (root / "CMakeLists.txt").read_text())
    aliases = re.findall(r"(?m)^\s*add_test\(\s*NAME\s+(\w+)\s+COMMAND\s+(\w+)", cmake)
    expected = {owner: owner for owner in owners}
    for name, owner in aliases:
        if name in expected or owner not in owners:
            raise ValueError(f"duplicate alias or unknown owner: {name} -> {owner}")
        expected[name] = owner
    if label is not None:
        selected = set()
        for names, properties in re.findall(r"set_tests_properties\(\s*([^()]*?)\s+PROPERTIES\s+([^()]*?)\)", cmake):
            labels = re.search(r'\bLABELS\s+"([^"]+)"', properties)
            if labels and label in labels[1].split(";"):
                selected.update(names.split())
        if not selected or selected - expected.keys():
            raise ValueError(f"missing or ambiguous declared label: {label}")
        return {name: expected[name] for name in sorted(selected)}
    return expected


def validate_discovery(document, expected, require_built=False):
    tests = document["tests"]
    names = [test["name"] for test in tests]
    if len(set(names)) != len(names):
        raise ValueError("duplicate discovered test identity")
    missing = sorted(set(expected) - set(names))
    extra = sorted(set(names) - set(expected))
    if missing or extra:
        raise ValueError(f"CTest identity mismatch: missing={missing}; unexpected={extra}")
    for test in tests:
        if any(prop.get("name") == "DISABLED" and prop.get("value") in (True, "TRUE", "ON", "1")
               for prop in test.get("properties", [])):
            raise ValueError(f"disabled declared test: {test['name']}")
        command = test.get("command")
        if not command:
            if require_built:
                raise ValueError(f"missing built executable: {test['name']}")
            continue
        executable = Path(command[0].replace("\\", "/")).name.removesuffix(".exe")
        if executable != expected[test["name"]]:
            raise ValueError(f"wrong executable owner: {test['name']} -> {executable}")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--configuration")
    parser.add_argument("--require-built", action="store_true")
    parser.add_argument("--label", help="exact declared CMake test label")
    args = parser.parse_args()
    command = ["ctest", "--show-only=json-v1"]
    if args.configuration:
        command += ["-C", args.configuration]
    if args.label:
        command += ["-L", "^" + re.escape(args.label) + "$"]
    try:
        # cwd also supports CTest releases predating --test-dir.
        result = subprocess.run(command, cwd=args.build_root.resolve(), capture_output=True,
                                text=True, check=True)
        count = validate_discovery(json.loads(result.stdout), declared_inventory(label=args.label), args.require_built)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        print(f"ctest-discovery: FAIL: {error}", file=sys.stderr)
        return 1
    print(f"ctest-discovery: PASS ({count} declared identities and executable owners)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
