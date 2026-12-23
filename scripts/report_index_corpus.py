"""Corpus metadata rows; loading delegates to the input owner.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .report_index_inputs import (
        display_path,
        read_tsv,
        slug,
    )
    from .report_index_row_model import row_with_overrides
else:
    from report_index_inputs import (
        display_path,
        read_tsv,
        slug,
    )
    from report_index_row_model import row_with_overrides


def corpus_fixture_rows(
    contract: dict[str, str], corpus_root: Path, repo_root: Path, commit: str, branch: str
) -> list[dict[str, str]]:
    path = corpus_root / "manifests" / "fixtures.tsv"
    rows: list[dict[str, str]] = []
    for fixture in read_tsv(path):
        rows.append(
            row_with_overrides(
                contract,
                commit,
                branch,
                {
                    "row_id": f"corpus_fixture_{slug(fixture['fixture_key'])}_v1",
                    "native_row_id": fixture["fixture_key"],
                    "status": "advisory",
                    "status_reason": fixture["expected_behavior"],
                    "support_tier": fixture["support_tier"],
                    "claim_scope": fixture["claim_scope"],
                    "non_claims": fixture["non_claims"],
                    "generator_command": fixture["validation_command"],
                    "configuration": (
                        f"fixture_family={fixture['fixture_family']};"
                        f"storage_kind={fixture['storage_kind']};"
                        f"generator_key={fixture['generator_key'] or 'not_applicable'};"
                        f"rows={fixture['rows']};cols={fixture['cols']};nnz={fixture['nnz']};"
                        f"rank_status={fixture['rank_status']}"
                    ),
                    "artifact_path": display_path(path, repo_root),
                },
            )
        )
    return rows


def corpus_generator_rows(
    contract: dict[str, str], corpus_root: Path, repo_root: Path, commit: str, branch: str
) -> list[dict[str, str]]:
    path = corpus_root / "manifests" / "generators.tsv"
    rows: list[dict[str, str]] = []
    for generator in read_tsv(path):
        rows.append(
            row_with_overrides(
                contract,
                commit,
                branch,
                {
                    "row_id": f"corpus_generator_{slug(generator['generator_key'])}_v1",
                    "native_row_id": generator["generator_key"],
                    "status": "advisory",
                    "status_reason": "generator_metadata",
                    "generator_command": generator["regeneration_command"],
                    "configuration": (
                        f"generator_version={generator['generator_version']};"
                        f"algorithm={generator['algorithm']};seed={generator['seed']};"
                        f"canonical_format={generator['canonical_format']};"
                        f"change_policy={generator['change_policy']}"
                    ),
                    "artifact_path": display_path(path, repo_root),
                },
            )
        )
    return rows


def corpus_optional_rows(
    contract: dict[str, str], corpus_root: Path, repo_root: Path, commit: str, branch: str
) -> list[dict[str, str]]:
    path = corpus_root / "manifests" / "optional_data.tsv"
    rows: list[dict[str, str]] = []
    for optional in read_tsv(path):
        state = optional["availability_state"]
        status = "advisory" if state == "available" else "defer" if state == "deferred" else "skip"
        reason = optional["defer_reason"] if status == "defer" else optional["skip_reason"]
        rows.append(
            row_with_overrides(
                contract,
                commit,
                branch,
                {
                    "row_id": f"corpus_optional_{slug(optional['optional_data_key'])}_v1",
                    "native_row_id": optional["optional_data_key"],
                    "status": status,
                    "status_reason": f"optional_data_{state}",
                    "claim_scope": "Optional-data policy evidence only.",
                    "non_claims": optional["claim_boundary"],
                    "generator_command": optional["validation_command"],
                    "configuration": (
                        f"availability_state={state};fixture_keys={optional['fixture_keys']};"
                        f"expected_location={optional['expected_location']}"
                    ),
                    "artifact_path": display_path(path, repo_root),
                    "freshness_status": "optional_data_skip",
                    "freshness_reason": "source_controlled_optional_data_policy",
                    "skip_or_defer_reason": reason,
                },
            )
        )
    return rows


def corpus_expected_rows(
    contract: dict[str, str], corpus_root: Path, repo_root: Path, commit: str, branch: str
) -> list[dict[str, str]]:
    expected_dir = corpus_root / "expected"
    rows: list[dict[str, str]] = []
    for path in sorted(expected_dir.glob("*.tsv")):
        for expected in read_tsv(path):
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"corpus_expected_{slug(expected['oracle_row_id'])}_v1",
                        "native_row_id": expected["oracle_row_id"],
                        "status": "advisory",
                        "status_reason": expected["status"],
                        "claim_scope": expected["claim_scope"],
                        "non_claims": expected["non_claims"],
                        "configuration": (
                            f"fixture_key={expected['fixture_key']};"
                            f"operation={expected['operation']};"
                            f"comparison_kind={expected['comparison_kind']};"
                            f"expected_result_kind={expected['expected_result_kind']};"
                            f"tolerance_kind={expected['tolerance_kind']};"
                            f"tolerance_value={expected['tolerance_value'] or 'not_applicable'}"
                        ),
                        "artifact_path": display_path(path, repo_root),
                    },
                )
            )
    return rows
