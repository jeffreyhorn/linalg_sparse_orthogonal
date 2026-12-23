"""Freshness policy, severity and diagnostics; no output file writing.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .report_index_contract import (
        ADVISORY_FRESHNESS_POLICIES,
        CANONICAL_ORACLE_REMEDIATION,
        ERROR_SEVERITIES,
        REPO_ROOT,
        SELECTED_ORACLE_ROW_COUNTS,
        SELECTED_REPORT_TARGET_MANIFEST,
        STRICT_FRESHNESS_POLICIES,
    )
    from .report_index_inputs import (
        configuration_value,
        display_path,
    )
    from .report_index_selection import (
        comparison_artifact_path_matches,
        selected_comparison_artifact_diagnostic,
        selected_comparison_artifacts,
        selected_comparison_contracts,
        selected_comparison_expected_rows,
        selected_comparison_remediation,
        selected_comparison_required_file_diagnostics,
        selected_comparison_row_ids,
        selected_comparison_subfamilies,
        selected_oracle_contract,
        selected_oracle_expected_rows,
        selected_oracle_fixture_keys,
    )
else:
    from report_index_contract import (
        ADVISORY_FRESHNESS_POLICIES,
        CANONICAL_ORACLE_REMEDIATION,
        ERROR_SEVERITIES,
        REPO_ROOT,
        SELECTED_ORACLE_ROW_COUNTS,
        SELECTED_REPORT_TARGET_MANIFEST,
        STRICT_FRESHNESS_POLICIES,
    )
    from report_index_inputs import (
        configuration_value,
        display_path,
    )
    from report_index_selection import (
        comparison_artifact_path_matches,
        selected_comparison_artifact_diagnostic,
        selected_comparison_artifacts,
        selected_comparison_contracts,
        selected_comparison_expected_rows,
        selected_comparison_remediation,
        selected_comparison_required_file_diagnostics,
        selected_comparison_row_ids,
        selected_comparison_subfamilies,
        selected_oracle_contract,
        selected_oracle_expected_rows,
        selected_oracle_fixture_keys,
    )


def freshness_policy(row: dict[str, str]) -> str:
    configured = configuration_value(row.get("configuration", ""), "freshness_policy")
    if configured:
        return configured
    if row["report_family"] == "oracle":
        return "generated_compare_inputs"
    if row["report_family"] == "sentinel" and row["row_meaning"] == "sentinel_hard_gate":
        return "generated_compare_inputs"
    if row["report_family"] == "guardrail":
        return "generated_compare_inputs"
    if row["report_family"] in {"benchmark", "coverage", "deadcode", "report_index"}:
        return "generated_local_advisory"
    if row["report_family"] == "package":
        return "source_controlled"
    if row["freshness_status"] == "optional_data_skip":
        return "optional_data_skip"
    if row["freshness_status"] == "deferred":
        return "deferred_governance"
    return ""


def is_required_family(row: dict[str, str], required_families: set[str]) -> bool:
    return row["report_family"] in required_families


def oracle_artifact_detail(build_root: Path) -> str:
    resolved = display_path(build_root / "corpus" / "oracle", REPO_ROOT)
    return f"artifact=build/corpus/oracle/*.tsv; resolved_artifact={resolved}/*.tsv"


def oracle_manifest_detail(build_root: Path) -> str:
    resolved = display_path(build_root / "corpus-reports" / "manifest.txt", REPO_ROOT)
    return f"manifest=build/corpus-reports/manifest.txt; resolved_manifest={resolved}"


def stale_source_commit_reason(
    row: dict[str, str],
    current_commit: str,
    selected_target_keys: set[str] | None = None,
) -> str:
    if row["report_family"] == "comparison":
        return (
            "source_commit does not match current HEAD; "
            f"recorded={row.get('source_commit', 'unknown')}; current={current_commit}; "
            f"artifact={row.get('artifact_path', 'unknown')}; "
            f"{selected_comparison_remediation(selected_target_keys)}"
        )
    if row["report_family"] != "oracle":
        return "source_commit does not match current HEAD"
    return (
        "source_commit does not match current HEAD; "
        f"recorded={row.get('source_commit', 'unknown')}; current={current_commit}; "
        f"artifact={row.get('artifact_path', 'unknown')}; "
        f"run {CANONICAL_ORACLE_REMEDIATION}"
    )


def selected_oracle_policy_enabled(
    required_families: set[str], strict_generated: bool
) -> bool:
    return "oracle" in required_families or strict_generated


def selected_oracle_generated_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if row["report_family"] == "oracle"
        and row["row_origin"] == "generated_local"
        and row["row_id"].startswith("oracle_")
    ]


def selected_oracle_policy_diagnostics(
    rows: list[dict[str, str]],
    *,
    build_root: Path,
    selected_targets: list[dict[str, str]],
    required_families: set[str],
    strict_generated: bool,
) -> tuple[list[str], bool]:
    if not selected_oracle_policy_enabled(required_families, strict_generated):
        return [], False

    oracle_rows = selected_oracle_generated_rows(rows)
    if not oracle_rows:
        return [], False

    oracle_contract = selected_oracle_contract(selected_targets)
    oracle_target_id = oracle_contract["target_id"]
    expected_total_rows = selected_oracle_expected_rows(selected_targets)
    expected_fixture_keys = selected_oracle_fixture_keys(selected_targets)
    counts = {solver_family: 0 for solver_family in SELECTED_ORACLE_ROW_COUNTS}
    observed_solver_families: set[str] = set()
    observed_fixture_keys: set[str] = set()
    for row in oracle_rows:
        solver_family = configuration_value(row["configuration"], "solver_family") or "unknown"
        fixture_key = configuration_value(row["configuration"], "fixture_key")
        observed_solver_families.add(solver_family)
        if fixture_key:
            observed_fixture_keys.add(fixture_key)
        counts[solver_family] = counts.get(solver_family, 0) + 1

    diagnostics: list[str] = []
    has_error = False
    if len(oracle_rows) != expected_total_rows or counts != SELECTED_ORACLE_ROW_COUNTS:
        has_error = True
        diagnostics.append(
            "freshness: error: oracle_selected_row_count: row_count_mismatch: "
            f"target_id={oracle_target_id}; "
            f"expected total={expected_total_rows} counts={SELECTED_ORACLE_ROW_COUNTS}; "
            f"observed total={len(oracle_rows)} counts={counts}; "
            f"{oracle_artifact_detail(build_root)}; "
            f"run {CANONICAL_ORACLE_REMEDIATION}"
        )

    expected_solver_families = set(SELECTED_ORACLE_ROW_COUNTS)
    missing_solver_families = sorted(expected_solver_families - observed_solver_families)
    if missing_solver_families:
        has_error = True
        diagnostics.append(
            "freshness: error: oracle_selected_solver_families: missing_solver_family: "
            f"missing={','.join(missing_solver_families)}; "
            f"observed={','.join(sorted(observed_solver_families)) or 'none'}; "
            f"{oracle_artifact_detail(build_root)}; "
            f"run {CANONICAL_ORACLE_REMEDIATION}"
        )

    missing_fixture_keys = sorted(expected_fixture_keys - observed_fixture_keys)
    if missing_fixture_keys:
        has_error = True
        diagnostics.append(
            "freshness: error: oracle_selected_fixture_keys: missing_fixture_key: "
            f"target_id={oracle_target_id}; missing={','.join(missing_fixture_keys)}; "
            f"{oracle_manifest_detail(build_root)}; "
            f"manifest={SELECTED_REPORT_TARGET_MANIFEST}; "
            f"run {CANONICAL_ORACLE_REMEDIATION}"
        )

    return diagnostics, has_error


def selected_comparison_policy_enabled(
    required_families: set[str], strict_generated: bool
) -> bool:
    return "comparison" in required_families or strict_generated


def selected_comparison_generated_rows(
    rows: list[dict[str, str]], selected_artifacts: set[str] | None = None
) -> list[dict[str, str]]:
    def matches_selected_artifact(artifact_path: str) -> bool:
        return selected_artifacts is None or any(
            comparison_artifact_path_matches(artifact_path, artifact)
            for artifact in selected_artifacts
        )

    return [
        row
        for row in rows
        if row["report_family"] == "comparison"
        and row["row_origin"] == "generated_local"
        and row["row_id"].startswith("comparison_")
        and matches_selected_artifact(row.get("artifact_path", ""))
    ]


def selected_comparison_policy_diagnostics(
    rows: list[dict[str, str]],
    *,
    build_root: Path,
    selected_targets: list[dict[str, str]],
    required_families: set[str],
    strict_generated: bool,
    selected_target_keys: set[str] | None = None,
) -> tuple[list[str], bool]:
    if not selected_comparison_policy_enabled(required_families, strict_generated):
        return [], False
    if not any(row["report_family"] == "comparison" for row in rows):
        return [], False

    selected_artifacts = set(
        selected_comparison_artifacts(selected_targets, selected_target_keys)
    )
    if selected_target_keys:
        selected_subfamilies = selected_comparison_subfamilies(
            selected_targets, selected_target_keys
        )
        comparison_rows = [
            row for row in selected_comparison_generated_rows(rows)
            if row["subfamily"] in selected_subfamilies
        ]
    else:
        comparison_rows = selected_comparison_generated_rows(rows, selected_artifacts)
    diagnostics: list[str] = []
    has_error = False
    expected_row_ids = selected_comparison_row_ids(selected_targets, selected_target_keys)
    expected_rows = selected_comparison_expected_rows(selected_targets, selected_target_keys)
    artifact_diagnostic = selected_comparison_artifact_diagnostic(
        selected_targets, selected_target_keys
    )
    required_file_diagnostics, required_files_have_error = (
        selected_comparison_required_file_diagnostics(
            selected_targets,
            build_root=build_root,
            target_keys=selected_target_keys,
        )
    )
    diagnostics.extend(required_file_diagnostics)
    has_error = has_error or required_files_have_error
    target_ids = ",".join(
        row["target_id"]
        for row in selected_comparison_contracts(selected_targets, selected_target_keys)
    )
    if not comparison_rows:
        has_error = True
        diagnostics.append(
            "freshness: error: comparison_selected_rows: row_set_mismatch: "
            f"target_ids={target_ids}; expected={expected_rows}; observed=0; "
            f"missing={','.join(sorted(expected_row_ids)) or 'none'}; "
            "duplicates=none; unexpected=none; "
            f"{artifact_diagnostic}; "
            f"{selected_comparison_remediation(selected_target_keys)}"
        )
        return diagnostics, has_error

    row_ids = [row["row_id"] for row in comparison_rows]
    observed_ids = set(row_ids)
    missing = sorted(expected_row_ids - observed_ids)
    duplicates = sorted(row_id for row_id in observed_ids if row_ids.count(row_id) > 1)
    unexpected = sorted(observed_ids - expected_row_ids)
    if missing or duplicates or unexpected or len(comparison_rows) != expected_rows:
        has_error = True
        diagnostics.append(
            "freshness: error: comparison_selected_rows: row_set_mismatch: "
            f"target_ids={target_ids}; expected={expected_rows}; observed={len(comparison_rows)}; "
            f"missing={','.join(missing) or 'none'}; "
            f"duplicates={','.join(duplicates) or 'none'}; "
            f"unexpected={','.join(unexpected) or 'none'}; "
            f"{artifact_diagnostic}; "
            f"{selected_comparison_remediation(selected_target_keys)}"
        )

    non_pass = [
        f"{row['row_id']}={row['status']}/{row['status_reason']}"
        for row in comparison_rows
        if row["row_id"] in expected_row_ids and row["status"] != "pass"
    ]
    if non_pass:
        has_error = True
        diagnostics.append(
            "freshness: error: comparison_selected_status: non_pass_selected_row: "
            f"target_ids={target_ids}; {';'.join(non_pass)}; {artifact_diagnostic}; "
            f"{selected_comparison_remediation(selected_target_keys)}"
        )

    deferred = [
        row["row_id"]
        for row in comparison_rows
        if row["status"] in {"skip", "defer"}
    ]
    if deferred:
        diagnostics.append(
            "freshness: defer: comparison_selected_rows: skip_or_defer_not_proof: "
            f"{','.join(deferred)}"
        )
    return diagnostics, has_error


def is_selected_required_generated_row(
    row: dict[str, str],
    *,
    required_families: set[str],
    strict_generated: bool,
) -> bool:
    if row["freshness_status"] != "generated_present_unchecked":
        return False
    if row["row_origin"] != "generated_local":
        return False
    if row["report_family"] == "oracle":
        return selected_oracle_policy_enabled(required_families, strict_generated) and row[
            "row_id"
        ].startswith("oracle_")
    if row["report_family"] == "comparison":
        return selected_comparison_policy_enabled(
            required_families, strict_generated
        ) and row["row_id"].startswith("comparison_")
    return False


def freshness_severity(
    row: dict[str, str],
    *,
    selected_targets: list[dict[str, str]],
    state: str,
    current_commit: str,
    required_families: set[str],
    strict_generated: bool,
    advisory_ok: bool,
    selected_target_keys: set[str] | None = None,
) -> tuple[str, str]:
    policy = freshness_policy(row)
    required = is_required_family(row, required_families)
    advisory_policy = policy in ADVISORY_FRESHNESS_POLICIES

    if row["status"] == "fail":
        if row["row_meaning"] in {"sentinel_hard_gate", "guardrail_lane"}:
            return ("error", "generated hard-gate or guardrail row reports fail")
        if row["report_family"] == "oracle" and (
            required or selected_oracle_policy_enabled(required_families, strict_generated)
        ):
            return (
                "error",
                "generated oracle row reports fail; "
                f"fixture_key={configuration_value(row['configuration'], 'fixture_key') or 'unknown'}; "
                f"artifact={row.get('artifact_path', 'unknown')}; "
                f"run {CANONICAL_ORACLE_REMEDIATION}",
            )
        if row["report_family"] == "comparison" and (
            required or selected_comparison_policy_enabled(required_families, strict_generated)
        ):
            return (
                "error",
                "generated comparison row reports fail; "
                f"artifact={row.get('artifact_path', 'unknown')}; "
                f"{selected_comparison_artifact_diagnostic(selected_targets, selected_target_keys)}; "
                f"{selected_comparison_remediation(selected_target_keys)}",
            )
        if row["report_family"] == "package":
            return ("error", "source-controlled package proof owner is missing")

    if state == "source_controlled":
        return ("advisory", "source-controlled row is governed by schema and Git review")
    if state == "optional_data_skip":
        return ("skip", row["skip_or_defer_reason"] or "optional data unavailable")
    if state == "deferred":
        return ("defer", row["skip_or_defer_reason"] or "governance deferred")
    if state == "unsupported":
        severity = "error" if required else "unsupported"
        return (severity, row["skip_or_defer_reason"] or "row is unsupported in this context")
    if state == "not_generated":
        if required:
            if row["report_family"] == "oracle":
                return (
                    "error",
                    "required generated family missing: oracle; "
                    "artifact=build/corpus/oracle/*.tsv; "
                    f"run {CANONICAL_ORACLE_REMEDIATION}",
                )
            if row["report_family"] == "comparison":
                return (
                    "error",
                    "required generated family missing: comparison; "
                    f"{selected_comparison_artifact_diagnostic(selected_targets, selected_target_keys)}; "
                    f"{selected_comparison_remediation(selected_target_keys)}",
                )
            return ("error", f"required generated family missing: {row['report_family']}")
        if policy in STRICT_FRESHNESS_POLICIES:
            return ("warning", "local generated report is absent")
        return ("advisory", "local generated advisory report is absent")
    if state == "stale":
        if required or (strict_generated and not (advisory_ok and advisory_policy)):
            return (
                "error",
                stale_source_commit_reason(row, current_commit, selected_target_keys),
            )
        if policy in STRICT_FRESHNESS_POLICIES:
            return (
                "warning",
                stale_source_commit_reason(row, current_commit, selected_target_keys),
            )
        return ("advisory", "local measurement freshness is advisory")
    if state == "fresh":
        return ("advisory", "generated row source_commit matches current HEAD")
    if state == "generated_present_unchecked":
        if row.get("source_commit") not in {"", "unknown", "not_applicable", current_commit}:
            if required or (strict_generated and not (advisory_ok and advisory_policy)):
                return (
                    "error",
                    stale_source_commit_reason(row, current_commit, selected_target_keys),
                )
            if policy in STRICT_FRESHNESS_POLICIES:
                return (
                    "warning",
                    stale_source_commit_reason(row, current_commit, selected_target_keys),
                )
            return ("advisory", "source_commit differs, but local measurement freshness is advisory")
        if policy in ADVISORY_FRESHNESS_POLICIES:
            return ("advisory", "local generated row freshness is advisory")
        return ("warning", "generated row exists but strict freshness comparison is pending")
    return ("advisory", row.get("freshness_reason", "") or "freshness state is advisory")


def evaluate_freshness_state(row: dict[str, str], current_commit: str) -> str:
    state = row.get("freshness_status", "unknown")
    if state == "generated_present_unchecked":
        source = row.get("source_commit", "")
        if source not in {"", "unknown", "not_applicable", current_commit}:
            return "stale"
        if freshness_policy(row) in STRICT_FRESHNESS_POLICIES:
            return "generated_present_unchecked"
        return "fresh"
    return state


def freshness_diagnostics(
    rows: list[dict[str, str]],
    *,
    build_root: Path,
    selected_targets: list[dict[str, str]],
    current_commit: str,
    required_families: set[str],
    strict_generated: bool,
    advisory_ok: bool,
    selected_target_keys: set[str] | None = None,
) -> tuple[list[str], bool]:
    diagnostics: list[str] = []
    has_error = False
    selected_comparison_subfamily_filter = (
        selected_comparison_subfamilies(selected_targets, selected_target_keys)
        if selected_target_keys
        else None
    )
    for row in rows:
        if (
            selected_comparison_subfamily_filter is not None
            and row["report_family"] == "comparison"
            and row.get("subfamily", "") not in selected_comparison_subfamily_filter
        ):
            continue
        state = evaluate_freshness_state(row, current_commit)
        if state == "generated_present_unchecked" and is_selected_required_generated_row(
            row,
            required_families=required_families,
            strict_generated=strict_generated,
        ):
            state = "fresh"
        severity, reason = freshness_severity(
            row,
            selected_targets=selected_targets,
            state=state,
            current_commit=current_commit,
            required_families=required_families,
            strict_generated=strict_generated,
            advisory_ok=advisory_ok,
            selected_target_keys=selected_target_keys,
        )
        if severity in ERROR_SEVERITIES:
            has_error = True
        diagnostics.append(
            f"freshness: {severity}: {row['row_id']}: {state}: {reason}"
        )
    oracle_diagnostics, oracle_has_error = selected_oracle_policy_diagnostics(
        rows,
        build_root=build_root,
        selected_targets=selected_targets,
        required_families=required_families,
        strict_generated=strict_generated,
    )
    diagnostics.extend(oracle_diagnostics)
    has_error = has_error or oracle_has_error
    comparison_diagnostics, comparison_has_error = selected_comparison_policy_diagnostics(
        rows,
        build_root=build_root,
        selected_targets=selected_targets,
        required_families=required_families,
        strict_generated=strict_generated,
        selected_target_keys=selected_target_keys,
    )
    diagnostics.extend(comparison_diagnostics)
    has_error = has_error or comparison_has_error
    return diagnostics, has_error
