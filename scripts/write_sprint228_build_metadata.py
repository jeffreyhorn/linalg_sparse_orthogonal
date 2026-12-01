#!/usr/bin/env python3
"""Write the artifact-bound Sprint 228 memory-probe build receipt."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from run_sprint228_memory_packet import sha256_file, source_snapshot


INPUT_FIELDS = (
    "schema",
    "build_system",
    "cc",
    "compiler",
    "cflags",
    "ldflags",
    "sparse_cflags",
    "index_bits",
    "source_snapshot_sha256",
)


def load_input(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split("\t", 1)
        if len(fields) != 2 or not fields[0] or not fields[1] or fields[0] in values:
            raise SystemExit(f"sprint228-build: invalid input receipt at {path}:{line_number}")
        values[fields[0]] = fields[1]
    if tuple(values) != INPUT_FIELDS or values["schema"] != "s228-memory-build-input-v2":
        raise SystemExit(f"sprint228-build: unsupported input receipt schema: {path}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--print-source-snapshot", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    current_source_sha, _ = source_snapshot(root)
    if args.print_source_snapshot:
        if any(value is not None for value in (args.input, args.binary, args.library, args.output)):
            parser.error("--print-source-snapshot cannot be combined with receipt paths")
        print(current_source_sha)
        return 0
    if any(value is None for value in (args.input, args.binary, args.library, args.output)):
        parser.error("--input, --binary, --library, and --output are required")

    values = load_input(args.input)
    if values["source_snapshot_sha256"] != current_source_sha:
        raise SystemExit("sprint228-build: source changed after the build input receipt")
    output_values = {
        **values,
        "schema": "s228-memory-build-v2",
        "binary_sha256": sha256_file(args.binary),
        "library_sha256": sha256_file(args.library),
    }
    temporary = args.output.with_name(f"{args.output.name}.tmp.{os.getpid()}")
    temporary.write_text(
        "".join(f"{key}\t{value}\n" for key, value in output_values.items()),
        encoding="utf-8",
    )
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
