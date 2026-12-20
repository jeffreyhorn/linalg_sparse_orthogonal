"""Representation readers and conversions for the normalized report index.

Functions preserve the existing TSV/manifest/configuration/path semantics.
Only explicit reader, path-discovery and Git calls perform I/O; imports are
passive. This module does not classify freshness, promote claims or write rows.
"""

from __future__ import annotations

import csv
import re
import subprocess
from pathlib import Path

if __package__:
    from .report_index_contract import GENERATED_PREFIXES, REPO_ROOT, ReportIndexError
else:
    from report_index_contract import GENERATED_PREFIXES, REPO_ROOT, ReportIndexError


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    if not rows:
        raise ReportIndexError(f"{path}: empty TSV")
    width = len(rows[0])
    for index, row in enumerate(rows, start=1):
        if len(row) != width:
            raise ReportIndexError(f"{path}:{index}: expected {width} columns, got {len(row)}")
    header = rows[0]
    if len(set(header)) != len(header):
        raise ReportIndexError(f"{path}: duplicate header fields")
    return [dict(zip(header, row)) for row in rows[1:]]


def split_manifest_values(value: str) -> list[str]:
    if value == "none":
        return []
    return [part for part in value.split(";") if part]


def expected_int(row: dict[str, str], field: str) -> int:
    target_id = row.get("target_id", "unknown")
    value = row.get(field, "")
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ReportIndexError(
            f"selected_report_targets.tsv: target_id={target_id}: "
            f"{field} must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise ReportIndexError(
            f"selected_report_targets.tsv: target_id={target_id}: "
            f"{field} must be a positive integer"
        )
    return parsed


def run_text(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            args, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def source_commit() -> str:
    return run_text(["git", "rev-parse", "HEAD"])


def source_branch() -> str:
    branch = run_text(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    return "detached" if branch == "HEAD" else branch


def slug(value: str) -> str:
    lowered = value.strip().lower()
    collapsed = re.sub(r"[^a-z0-9]+", "_", lowered)
    return collapsed.strip("_") or "unknown"


def is_generated_artifact_pattern(pattern: str) -> bool:
    return pattern.startswith(GENERATED_PREFIXES)


def pattern_to_paths(pattern: str, build_root: Path, repo_root: Path) -> list[Path]:
    paths: list[Path] = []
    for part in pattern.split(";"):
        candidate = part.strip()
        if not candidate:
            continue
        if candidate.startswith("build/"):
            relative_pattern = candidate.removeprefix("build/")
            if any(char in relative_pattern for char in "*?[]"):
                paths.extend(sorted(build_root.glob(relative_pattern)))
            else:
                path = build_root / relative_pattern
                if path.exists():
                    paths.append(path)
        elif candidate.startswith("coverage/"):
            if any(char in candidate for char in "*?[]"):
                paths.extend(sorted(repo_root.glob(candidate)))
            else:
                path = repo_root / candidate
                if path.exists():
                    paths.append(path)
        else:
            path = repo_root / candidate
            if any(char in candidate for char in "*?[]"):
                paths.extend(sorted(repo_root.glob(candidate)))
            elif path.exists():
                paths.append(path)
    return sorted({path.resolve() for path in paths})


def display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def read_manifest(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text().splitlines():
        if "=" not in raw_line:
            continue
        key, value = raw_line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def configuration_value(configuration: str, key: str) -> str:
    prefix = f"{key}="
    for part in configuration.split(";"):
        if part.startswith(prefix):
            return part.removeprefix(prefix)
    return ""


def configuration_field(key: str, value: str) -> str:
    escaped = value.replace("%", "%25").replace(";", "%3B").replace("\n", "%0A")
    return f"{key}={escaped}"


def configuration_fields(fields: list[tuple[str, str]]) -> str:
    return ";".join(configuration_field(key, value) for key, value in fields)
