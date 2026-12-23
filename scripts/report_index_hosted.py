"""Selected hosted bundle provenance validation before row normalization.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

import re
from pathlib import Path

if __package__:
    from .report_index_contract import ReportIndexError
    from .report_index_inputs import (
        configuration_value,
        read_tsv,
    )
else:
    from report_index_contract import ReportIndexError
    from report_index_inputs import (
        configuration_value,
        read_tsv,
    )


def validate_selected_hosted_metadata(
    path: Path, rows: list[dict[str, str]], target_key: str,
    require_hosted: bool = False,
) -> None:
    """Reject contradictory selected Windows proof before normalizing study rows."""
    manifest_path = path.with_name("manifest.tsv")
    summary_path = path.with_name("summary.md")
    manifest_values = (
        {entry.get("key", ""): entry.get("value", "") for entry in read_tsv(manifest_path)}
        if manifest_path.is_file() else {}
    )
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path.is_file() else ""
    hosted = require_hosted or any(
        row.get("support_tier") == "hosted_selected"
        or configuration_value(row.get("configuration", ""), "support_tier") == "hosted_selected"
        or "selected Windows hosted lane" in row.get("claim_scope", "")
        or "no broad Windows report freshness" in row.get("non_claims", "")
        for row in rows
    ) or (
        configuration_value(manifest_values.get("configuration", ""), "support_tier")
        == "hosted_selected"
    ) or "selected Windows hosted study" in summary_text
    if not hosted:
        return
    if not rows:
        raise ReportIndexError(
            f"{path}: comparison_hosted_metadata_mismatch: field=study_rows_missing"
        )

    if target_key == "cholesky-spd-tridiag-5":
        expected_claim = (
            "fixture-local Cholesky SPD tridiagonal solve comparison "
            "on the selected Windows hosted lane only"
        )
        expected_non_claims = ";".join((
            "no broad Cholesky correctness", "no broad SPD coverage",
            "no broad reordering coverage", "no CSC-vs-linked-list parity",
            "no factor-layout identity", "no fill superiority", "no NumPy parity",
            "no SciPy parity", "no LAPACK parity", "no SuiteSparse parity",
            "no Eigen parity", "no external-library ecosystem parity",
            "no release proof", "no platform portability proof",
            "no broad Windows report freshness", "no package-manager proof",
            "no shared-library ABI proof", "no performance superiority",
            "no state-of-the-art claim",
        ))
        expected_stage = "sprint183_day8_comparison_logic"
        expected_fixture = "cholesky_spd_tridiag_5"
        expected_baseline_name = "source-controlled-dense-cholesky-reference"
        expected_baseline_version = "chol_external_dense_reference.py"
        expected_summary_scope = (
            "This selected Windows hosted study compares one fixture-local Cholesky "
            "SPD tridiagonal solve against the source-controlled dense Cholesky reference helper."
        )
    elif target_key == "qr-incompatible-ls":
        expected_claim = (
            "fixture-local QR incompatible least-squares comparison "
            "on the selected Windows hosted lane only"
        )
        expected_non_claims = ";".join((
            "no broad QR parity", "no broad least-squares parity",
            "no raw QR basis identity", "no Q sign or orientation claim",
            "no global rank-threshold policy", "no broad rank-deficient solve claim",
            "no NumPy parity", "no SciPy parity", "no LAPACK parity",
            "no SuiteSparse parity", "no Eigen parity",
            "no external-library ecosystem parity", "no release proof",
            "no broad platform portability proof", "no broad Windows report freshness",
            "no package-manager proof", "no shared-library ABI proof",
            "no performance superiority", "no state-of-the-art claim",
        ))
        expected_stage = "sprint191_day8_comparison_logic"
        expected_fixture = "qr_overdetermined_incompatible_4x2"
        expected_baseline_name = "source-controlled-dense-qr-reference"
        expected_baseline_version = "qr_external_dense_reference.py"
        expected_summary_scope = (
            "This selected Windows hosted study compares one fixture-local QR "
            "incompatible least-squares solve against the source-controlled dense reference helper."
        )
        expected_row_ids = tuple(
            f"comparison_{expected_fixture}_{metric}_v1"
            for metric in (
                "project_status", "baseline_status", "residual_norm",
                "solution_norm", "solution_values",
                "project_vs_baseline_max_abs_delta",
            )
        )
        observed_row_ids = tuple(row.get("comparison_row_id", "") for row in rows)
        if len(observed_row_ids) != len(expected_row_ids) or set(observed_row_ids) != set(
            expected_row_ids
        ):
            raise ReportIndexError(
                f"{path}: comparison_hosted_row_set_mismatch: "
                f"expected={','.join(expected_row_ids)}; "
                f"observed={','.join(observed_row_ids)}"
            )
        if observed_row_ids != expected_row_ids:
            raise ReportIndexError(
                f"{path}: comparison_hosted_row_order_mismatch: "
                f"expected={','.join(expected_row_ids)}; "
                f"observed={','.join(observed_row_ids)}"
            )
    else:
        raise ReportIndexError(f"{path}: unsupported hosted comparison target={target_key}")
    expected_configuration = (
        f"stage={expected_stage};"
        "baseline_status=integrated_and_compared;support_tier=hosted_selected"
    )
    expected_compiler = "cmake-probe:Visual Studio 17 2022:Release"
    for row in rows:
        row_id = row.get("comparison_row_id", "unknown")
        if row.get("support_tier") == "hosted_selected" and row.get("worktree_state") != "clean":
            raise ReportIndexError(
                f"{path}: comparison_dirty_worktree: row_id={row_id}; "
                f"worktree_state={row.get('worktree_state', '')}"
            )
        checks = {
            "support_tier": row.get("support_tier") == "hosted_selected",
            "source_commit": bool(
                re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", row.get("source_commit", ""))
            ),
            "platform": row.get("platform") == "windows-amd64",
            "compiler": row.get("compiler") == expected_compiler,
            "configuration": row.get("configuration") == expected_configuration,
            "claim_scope": row.get("claim_scope") == expected_claim,
            "non_claims": row.get("non_claims") == expected_non_claims,
            "worktree_state": row.get("worktree_state") == "clean",
            "source_branch": row.get("source_branch") not in {"", "unknown"},
        }
        for field, valid in checks.items():
            if not valid:
                raise ReportIndexError(
                    f"{path}: comparison_hosted_metadata_mismatch: "
                    f"row_id={row_id}; field={field}; value={row.get(field, '')}"
                )

    if not manifest_path.is_file():
        raise ReportIndexError(
            f"{manifest_path}: comparison_hosted_metadata_mismatch: field=manifest_missing"
        )
    manifest_rows = read_tsv(manifest_path)
    if any(set(row) != {"key", "value"} for row in manifest_rows):
        raise ReportIndexError(
            f"{manifest_path}: comparison_hosted_metadata_mismatch: invalid manifest fields"
        )
    manifest = {row["key"]: row["value"] for row in manifest_rows}
    if len(manifest) != len(manifest_rows):
        raise ReportIndexError(
            f"{manifest_path}: comparison_hosted_metadata_mismatch: duplicate manifest key"
        )
    expected_manifest = {
        "target": target_key,
        "fixture_key": expected_fixture,
        "platform": "windows-amd64",
        "compiler": expected_compiler,
        "configuration": expected_configuration,
        "baseline_name": expected_baseline_name,
        "baseline_type": "external-process-source-controlled-helper",
        "baseline_version": expected_baseline_version,
        "baseline_python_executable": rows[0].get("baseline_python_executable", ""),
        "baseline_python_version": rows[0].get("baseline_python_version", ""),
        "baseline_command": rows[0].get("baseline_command", ""),
        "project_version": rows[0].get("project_version", ""),
        "project_probe_command": rows[0].get("project_command", ""),
    }
    first = rows[0]
    for field in ("source_commit", "source_branch", "worktree_state", "generated_at_utc"):
        expected_manifest[field] = first.get(field, "")
    for field, expected in expected_manifest.items():
        row_field = "project_command" if field == "project_probe_command" else field
        if expected in {"", "unknown", "not_applicable"} or manifest.get(field) != expected or any(
            row.get(row_field) != expected for row in rows if field != "target"
        ):
            raise ReportIndexError(
                f"{manifest_path}: comparison_hosted_metadata_mismatch: field={field}"
            )
    if manifest.get("baseline_helper_path", "").replace("\\", "/") != (
        f"tests/{expected_baseline_version}"
    ):
        raise ReportIndexError(
            f"{manifest_path}: comparison_hosted_metadata_mismatch: "
            "field=baseline_helper_path"
        )

    if not summary_path.is_file():
        raise ReportIndexError(
            f"{summary_path}: comparison_hosted_metadata_mismatch: field=summary_missing"
        )
    summary = summary_path.read_text(encoding="utf-8")
    summary_lines = summary.splitlines()
    if target_key == "qr-incompatible-ls":
        contradictory_denial = any(
            denial in summary.lower()
            for denial in ("no hosted ci proof", "no windows report freshness")
        )
        broad_claim = any(
            re.search(
                r"\b(?:all|broad)\s+(?:Windows\s+)?QR\b|"
                r"\bWindows\s+QR\s+(?:solves?|parity|support)\b",
                line,
                re.IGNORECASE,
            )
            for line in summary_lines
            if not line.startswith("Non-claims:")
        )
        if contradictory_denial or broad_claim:
            raise ReportIndexError(
                f"{summary_path}: comparison_hosted_metadata_mismatch: "
                "field=summary_scope_or_non_claims"
            )
    if (
        summary_lines.count(expected_summary_scope) != 1
        or [line for line in summary_lines if line.startswith("Non-claims:")]
        != ["Non-claims: " + first["non_claims"]]
    ):
        raise ReportIndexError(
            f"{summary_path}: comparison_hosted_metadata_mismatch: "
            "field=summary_scope_or_non_claims"
        )
    summary_provenance = {
        "Target": manifest["target"],
        "Fixture": manifest["fixture_key"],
        "Source commit": manifest["source_commit"],
        "Source branch": manifest["source_branch"],
        "Worktree state": manifest["worktree_state"],
        "Platform": manifest["platform"],
        "Compiler": manifest["compiler"],
        "Baseline command": manifest["baseline_command"],
        "Project command": manifest["project_probe_command"],
    }
    for label, expected in summary_provenance.items():
        if [line for line in summary_lines if line.startswith(f"- {label}:")] != [
            f"- {label}: `{expected}`"
        ]:
            raise ReportIndexError(
                f"{summary_path}: comparison_hosted_metadata_mismatch: "
                f"field=summary_{label.lower().replace(' ', '_')}"
            )
