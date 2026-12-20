"""Normalized row construction and unique-row validation.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

if __package__:
    from .report_index_contract import (
        CANONICAL_ORACLE_REMEDIATION,
        ReportIndexError,
    )
    from .report_index_inputs import (
        display_path,
        slug,
    )
else:
    from report_index_contract import (
        CANONICAL_ORACLE_REMEDIATION,
        ReportIndexError,
    )
    from report_index_inputs import (
        display_path,
        slug,
    )


def base_row(contract: dict[str, str], commit: str, branch: str) -> dict[str, str]:
    return {
        "report_family": contract["report_family"],
        "subfamily": contract["subfamily"],
        "native_row_id": (
            f"{contract['report_family']}/{contract['subfamily']}/{contract['row_meaning']}"
        ),
        "row_origin": contract["row_origin"],
        "row_meaning": contract["row_meaning"],
        "status": contract["status"],
        "status_reason": "contract_row",
        "support_tier": contract["support_tier"],
        "claim_scope": contract["claim_scope"],
        "non_claims": contract["non_claims"],
        "generator_command": contract["generator_command"],
        "source_commit": commit,
        "source_branch": branch,
        "generated_at_utc": "not_applicable",
        "platform": "not_applicable",
        "compiler": "not_applicable",
        "configuration": f"freshness_policy={contract['freshness_policy']}",
        "artifact_path": contract["artifact_pattern"],
        "freshness_status": "source_controlled",
        "freshness_reason": "source_controlled_contract",
        "skip_or_defer_reason": "",
    }


def row_with_overrides(
    contract: dict[str, str], commit: str, branch: str, overrides: dict[str, str]
) -> dict[str, str]:
    row = base_row(contract, commit, branch)
    row.update(overrides)
    return row


def contract_row(contract: dict[str, str], commit: str, branch: str) -> dict[str, str]:
    row = base_row(contract, commit, branch)
    row["row_id"] = "_".join(
        [
            "report_contract",
            slug(contract["report_family"]),
            slug(contract["subfamily"]),
            slug(contract["row_meaning"]),
            "v1",
        ]
    )
    if contract["status"] == "defer":
        row["freshness_status"] = "deferred"
        row["freshness_reason"] = "governance_deferred"
        row["skip_or_defer_reason"] = contract["claim_scope"]
    return row


def generated_artifact_row(
    contract: dict[str, str], path: Path, commit: str, branch: str, repo_root: Path
) -> dict[str, str]:
    row = base_row(contract, commit, branch)
    artifact = display_path(path, repo_root)
    row["row_id"] = "_".join(
        [
            "report_artifact",
            slug(contract["report_family"]),
            slug(contract["subfamily"]),
            slug(contract["row_meaning"]),
            slug(artifact),
            "v1",
        ]
    )
    row["native_row_id"] = artifact
    row["status"] = "unknown"
    row["status_reason"] = "generated_artifact_present"
    row["artifact_path"] = artifact
    row["freshness_status"] = "generated_present_unchecked"
    row["freshness_reason"] = "day6_presence_only;stale_rules_deferred_to_days10_11"
    row["generated_at_utc"] = "unknown"
    row["platform"] = "unknown"
    row["compiler"] = "unknown"
    return row


def not_generated_row(contract: dict[str, str], commit: str, branch: str) -> dict[str, str]:
    row = base_row(contract, commit, branch)
    row["row_id"] = "_".join(
        [
            "report_missing",
            slug(contract["report_family"]),
            slug(contract["subfamily"]),
            slug(contract["row_meaning"]),
            "v1",
        ]
    )
    row["status"] = "unknown"
    row["status_reason"] = "generated_report_missing"
    row["freshness_status"] = "not_generated"
    row["freshness_reason"] = "local_generated_artifact_not_found"
    row["skip_or_defer_reason"] = "missing generated rows are not pass evidence"
    if contract["report_family"] == "oracle":
        row["freshness_reason"] = (
            "local_generated_artifact_not_found;"
            f" expected_artifact={contract['artifact_pattern']};"
            f" remediation={CANONICAL_ORACLE_REMEDIATION}"
        )
        row["skip_or_defer_reason"] = (
            "missing generated oracle rows are not pass evidence;"
            f" run {CANONICAL_ORACLE_REMEDIATION}"
        )
    if contract["report_family"] == "comparison":
        row["freshness_reason"] = (
            "local_generated_artifact_not_found;"
            f" expected_artifact={contract['artifact_pattern']};"
            " remediation=make report-index-comparison-freshness"
        )
        row["skip_or_defer_reason"] = (
            "missing generated comparison rows are not pass evidence;"
            " run make report-index-comparison-freshness"
        )
    return row


def validate_unique_row_ids(rows: Iterable[dict[str, str]]) -> None:
    seen: set[str] = set()
    for row in rows:
        row_id = row["row_id"]
        if row_id in seen:
            raise ReportIndexError(f"duplicate normalized row_id {row_id!r}")
        seen.add(row_id)
