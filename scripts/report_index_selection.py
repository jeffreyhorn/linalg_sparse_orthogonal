"""Selected-target identity, artifact and required-file contracts.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .report_index_contract import (
        ReportIndexError,
        SELECTED_ORACLE_TARGET_ID,
        SELECTED_REPORT_TARGET_MANIFEST,
        SELECTED_TARGET_VALIDATION_COMMAND,
    )
    from .report_index_inputs import (
        expected_int,
        read_tsv,
        split_manifest_values,
    )
else:
    from report_index_contract import (
        ReportIndexError,
        SELECTED_ORACLE_TARGET_ID,
        SELECTED_REPORT_TARGET_MANIFEST,
        SELECTED_TARGET_VALIDATION_COMMAND,
    )
    from report_index_inputs import (
        expected_int,
        read_tsv,
        split_manifest_values,
    )


def selected_report_targets(corpus_root: Path) -> list[dict[str, str]]:
    return read_tsv(corpus_root / SELECTED_REPORT_TARGET_MANIFEST)


def selected_targets_by_family(
    selected_targets: list[dict[str, str]], family: str
) -> list[dict[str, str]]:
    return [row for row in selected_targets if row.get("family") == family]


def selected_oracle_contract(selected_targets: list[dict[str, str]]) -> dict[str, str]:
    oracle_rows = [
        row
        for row in selected_targets_by_family(selected_targets, "oracle")
        if row.get("target_id") == SELECTED_ORACLE_TARGET_ID
    ]
    if len(oracle_rows) != 1:
        raise ReportIndexError(
            "selected_report_targets.tsv: expected exactly one selected oracle "
            f"target_id={SELECTED_ORACLE_TARGET_ID}, found {len(oracle_rows)}; "
            f"run {SELECTED_TARGET_VALIDATION_COMMAND}"
        )
    return oracle_rows[0]


def selected_comparison_contracts(
    selected_targets: list[dict[str, str]],
    target_keys: set[str] | None = None,
) -> list[dict[str, str]]:
    rows = selected_targets_by_family(selected_targets, "comparison")
    if target_keys:
        rows = [row for row in rows if row.get("target_key", "") in target_keys]
    if not rows:
        if target_keys:
            targets = ",".join(sorted(target_keys))
            raise ReportIndexError(
                "selected_report_targets.tsv: missing selected comparison "
                f"target_key={targets}; run {SELECTED_TARGET_VALIDATION_COMMAND}"
            )
        raise ReportIndexError(
            "selected_report_targets.tsv: missing selected comparison targets; "
            f"run {SELECTED_TARGET_VALIDATION_COMMAND}"
        )
    target_keys: set[str] = set()
    for row in rows:
        target_key = row.get("target_key", "")
        if target_key in target_keys:
            raise ReportIndexError(
                "selected_report_targets.tsv: duplicate selected comparison "
                f"target_key={target_key!r}; run {SELECTED_TARGET_VALIDATION_COMMAND}"
            )
        target_keys.add(target_key)
    return rows


def selected_oracle_expected_rows(selected_targets: list[dict[str, str]]) -> int:
    return expected_int(selected_oracle_contract(selected_targets), "expected_rows")


def selected_oracle_fixture_keys(selected_targets: list[dict[str, str]]) -> set[str]:
    return set(split_manifest_values(selected_oracle_contract(selected_targets)["expected_row_ids"]))


def selected_comparison_row_ids(
    selected_targets: list[dict[str, str]], target_keys: set[str] | None = None
) -> set[str]:
    row_ids: set[str] = set()
    for row in selected_comparison_contracts(selected_targets, target_keys):
        row_ids.update(split_manifest_values(row["expected_row_ids"]))
    return row_ids


def selected_comparison_expected_rows(
    selected_targets: list[dict[str, str]], target_keys: set[str] | None = None
) -> int:
    return sum(
        expected_int(row, "expected_rows")
        for row in selected_comparison_contracts(selected_targets, target_keys)
    )


def selected_comparison_artifacts(
    selected_targets: list[dict[str, str]], target_keys: set[str] | None = None
) -> tuple[str, ...]:
    return tuple(
        row["artifact_pattern"]
        for row in selected_comparison_contracts(selected_targets, target_keys)
    )


def selected_comparison_subfamilies(
    selected_targets: list[dict[str, str]], target_keys: set[str] | None = None
) -> set[str]:
    return {
        row["subfamily"]
        for row in selected_comparison_contracts(selected_targets, target_keys)
    }


def selected_comparison_artifact_diagnostic(
    selected_targets: list[dict[str, str]], target_keys: set[str] | None = None
) -> str:
    return "artifacts=" + ",".join(selected_comparison_artifacts(selected_targets, target_keys))


def selected_comparison_required_file_diagnostics(
    selected_targets: list[dict[str, str]],
    *,
    build_root: Path,
    target_keys: set[str] | None = None,
) -> tuple[list[str], bool]:
    diagnostics: list[str] = []
    has_error = False
    for contract in selected_comparison_contracts(selected_targets, target_keys):
        artifact_pattern = contract["artifact_pattern"]
        if not artifact_pattern.startswith("build/"):
            continue
        artifact_dir = Path(artifact_pattern.removeprefix("build/")).parent
        study_path = build_root / Path(artifact_pattern.removeprefix("build/"))
        strict_selected = contract["target_key"] in {
            "cholesky-spd-tridiag-5", "qr-incompatible-ls"
        }
        if not study_path.is_file() and not (strict_selected and target_keys):
            continue
        missing: list[str] = []
        required_files = split_manifest_values(contract["required_files"])
        for filename in required_files:
            logical_path = f"build/{artifact_dir.as_posix()}/{filename}"
            physical_path = build_root / artifact_dir / filename
            if not physical_path.is_file():
                missing.append(logical_path)
        if missing:
            has_error = True
            diagnostics.append(
                "freshness: error: comparison_required_files: missing_artifact_file: "
                f"target_id={contract['target_id']}; target_key={contract['target_key']}; "
                f"missing={','.join(missing)}; "
                f"artifact={contract['artifact_pattern']}; "
                f"{selected_comparison_artifact_diagnostic(selected_targets, target_keys)}; "
                f"{selected_comparison_remediation(target_keys)}"
            )
        physical_dir = build_root / artifact_dir
        if strict_selected and physical_dir.is_dir():
            unexpected = sorted(
                child.name for child in physical_dir.iterdir()
                if child.name not in required_files
            )
            if unexpected:
                has_error = True
                diagnostics.append(
                    "freshness: error: comparison_required_files: unexpected_artifact_file: "
                    f"target_id={contract['target_id']}; target_key={contract['target_key']}; "
                    f"unexpected={','.join(unexpected)}; "
                    f"artifact={contract['artifact_pattern']}; "
                    f"{selected_comparison_remediation(target_keys)}"
                )
    return diagnostics, has_error


def selected_comparison_remediation(target_keys: set[str] | None = None) -> str:
    if target_keys:
        targets = " ".join(f"--selected-target {target}" for target in sorted(target_keys))
        return (
            "run python scripts/normalize_report_index.py --family comparison "
            f"--require-generated comparison --check-freshness {targets}"
        )
    return "run make report-index-comparison-freshness"


def comparison_artifact_path_matches(
    recorded: str, expected: str, physical_path: Path | None = None
) -> bool:
    normalized = recorded.replace("\\", "/")
    return (
        normalized == expected
        or normalized.endswith(f"/{expected}")
        or (physical_path is not None and normalized == physical_path.resolve().as_posix())
    )
