#!/usr/bin/env python3
"""Verify the Sprint 232 content delta without accepting hosted CI evidence.

Use --commit with a full published Git SHA to compare Git blobs, or omit it
to inspect the working tree. Every invocation requires a fresh report path.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess


PREFIX = "docs/planning/EPIC_21/SPRINT_232/"
EXCLUSIONS = {
    "exact": [PREFIX + name for name in ("PLAN.md", "WORKING_NOTES.md", "RETROSPECTIVE.md")],
    "prefixes": [PREFIX + "artifacts/day14-"],
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def commit_id(root, value):
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value):
        raise ValueError("a full immutable Git commit SHA is required")
    return git(root, "rev-parse", "--verify", value + "^{commit}").decode().strip()


def included(path):
    return path not in EXCLUSIONS["exact"] and not any(path.startswith(p) for p in EXCLUSIONS["prefixes"])


def describe(content, mode):
    return {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content), "mode": mode}


def snapshot(root, baseline, published=None):
    base = commit_id(root, baseline)
    target = commit_id(root, published) if published else None
    arguments = ["diff", "--no-renames", "--name-only", "-z", base]
    if target:
        arguments.append(target)
    paths = set(git(root, *arguments).decode().rstrip("\0").split("\0")) - {""}
    tree = {}
    if target:
        for record in git(root, "ls-tree", "-r", "-z", target).split(b"\0"):
            if record:
                metadata, path = record.split(b"\t", 1)
                mode, kind, object_id = metadata.decode().split()
                tree[path.decode()] = (mode, kind, object_id)
    else:
        paths.update(git(root, "ls-files", "--others", "--exclude-standard", "-z").decode().rstrip("\0").split("\0"))
        paths.discard("")
    files, deleted = {}, []
    for name in sorted(path for path in paths if included(path)):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("invalid repository-relative path")
        if target:
            entry = tree.get(name)
            if not entry:
                deleted.append(name)
                continue
            mode, kind, object_id = entry
            if kind != "blob" or mode not in {"100644", "100755", "120000"}:
                raise ValueError("unsupported Git source mode: " + name)
            content = git(root, "cat-file", "blob", object_id)
        else:
            path = root / name
            if path.is_symlink():
                content, mode = os.readlink(path).encode(), "120000"
            elif not path.exists():
                deleted.append(name)
                continue
            elif path.is_file():
                content = path.read_bytes()
                mode = "100755" if path.stat().st_mode & stat.S_IXUSR else "100644"
            else:
                raise ValueError("unsupported working-tree source mode: " + name)
        files[name] = describe(content, mode)
    return {"version": 1, "base_commit": base,
            "base_tree": git(root, "rev-parse", base + "^{tree}").decode().strip(),
            "exclusions": EXCLUSIONS, "files": files, "deleted_paths": deleted}


def fingerprint(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return "s232-sha256:" + hashlib.sha256(encoded).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[5])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("report destination must be fresh")
    report = {"hosted_execution_verified": False, "sprint_acceptance_granted": False}
    try:
        manifest = json.loads(args.manifest.read_text())
        expected = manifest["payload"]
        if (expected["version"] != 1 or expected["exclusions"] != EXCLUSIONS
                or fingerprint(expected) != manifest["candidate_id"]):
            raise ValueError("invalid manifest schema, exclusions or fingerprint")
        actual = snapshot(args.repo_root.resolve(), expected["base_commit"], args.commit)
        match = actual == expected
        report.update(candidate_id=manifest["candidate_id"], observed_id=fingerprint(actual),
                      content_matches=match, published_commit=args.commit,
                      changed_file_inputs=sorted(name for name in set(expected["files"]) | set(actual["files"])
                                                 if expected["files"].get(name) != actual["files"].get(name)),
                      deleted_paths_match=expected["deleted_paths"] == actual["deleted_paths"],
                      rule="S232_CANDIDATE_MATCH" if match else "S232_CANDIDATE_MISMATCH")
        code = 0 if match else 1
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        report.update(content_matches=False, rule="S232_CANDIDATE_INVALID", error=str(error))
        code = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(f"candidate-verify: {report['rule']}; hosted execution remains unverified")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
