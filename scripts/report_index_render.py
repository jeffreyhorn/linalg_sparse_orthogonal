"""Stable row ordering and TSV rendering; no freshness or provenance decisions.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

import csv
from pathlib import Path

if __package__:
    from .report_index_contract import NORMALIZED_FIELDS
else:
    from report_index_contract import NORMALIZED_FIELDS


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=NORMALIZED_FIELDS,
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def sort_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(
        rows,
        key=lambda row: (
            row["report_family"],
            row["subfamily"],
            row["row_origin"],
            row["row_meaning"],
            row["native_row_id"],
            row["artifact_path"],
            row["row_id"],
        ),
    )
