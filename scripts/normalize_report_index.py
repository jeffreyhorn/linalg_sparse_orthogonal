#!/usr/bin/env python3
"""Emit a normalized report index from maintained report metadata.

The index is a navigation and freshness aid. It preserves report-family row
meaning and non-claim boundaries; it does not generate solver, benchmark,
coverage, package, or CI proof.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Compatible helper/constant re-exports; internal owners never import this facade.
if __package__:
    from .report_index_contract import (
        ADVISORY_FRESHNESS_POLICIES,
        CANONICAL_ORACLE_COMMAND,
        CANONICAL_ORACLE_REMEDIATION,
        CANONICAL_ORACLE_TARGET,
        DEFAULT_BUILD_ROOT,
        DEFAULT_CORPUS_ROOT,
        DEFAULT_OUTPUT,
        ERROR_SEVERITIES,
        GENERATED_PREFIXES,
        GENERATED_STATUS_MAP,
        HOSTED_SELECTED_COMPARISON_TARGETS,
        NORMALIZED_FIELDS,
        ORACLE_STATUS_MAP,
        REPORT_FAMILY_MANIFEST,
        REPO_ROOT,
        ReportIndexError,
        SELECTED_COMPARISON_ARTIFACTS,
        SELECTED_COMPARISON_ARTIFACT_DIAGNOSTIC,
        SELECTED_COMPARISON_ROW_IDS,
        SELECTED_ORACLE_FIXTURE_KEYS,
        SELECTED_ORACLE_ROW_COUNTS,
        SELECTED_ORACLE_TARGET_ID,
        SELECTED_ORACLE_TOTAL_ROWS,
        SELECTED_REPORT_TARGET_MANIFEST,
        SELECTED_TARGET_VALIDATION_COMMAND,
        STRICT_FRESHNESS_POLICIES,
    )
    from .report_index_corpus import (
        corpus_expected_rows,
        corpus_fixture_rows,
        corpus_generator_rows,
        corpus_optional_rows,
    )
    from .report_index_freshness import (
        evaluate_freshness_state,
        freshness_diagnostics,
        freshness_policy,
        freshness_severity,
        is_required_family,
        is_selected_required_generated_row,
        oracle_artifact_detail,
        oracle_manifest_detail,
        selected_comparison_generated_rows,
        selected_comparison_policy_diagnostics,
        selected_comparison_policy_enabled,
        selected_oracle_generated_rows,
        selected_oracle_policy_diagnostics,
        selected_oracle_policy_enabled,
        stale_source_commit_reason,
    )
    from .report_index_generated import (
        benchmark_generated_rows,
        comparison_generated_rows,
        coverage_generated_rows,
        deadcode_generated_rows,
        guardrail_generated_rows,
        oracle_generated_rows,
        package_proof_owner_rows,
        sentinel_generated_rows,
    )
    from .report_index_hosted import validate_selected_hosted_metadata
    from .report_index_inputs import (
        configuration_field,
        configuration_fields,
        configuration_value,
        display_path,
        expected_int,
        is_generated_artifact_pattern,
        pattern_to_paths,
        read_manifest,
        read_tsv,
        run_text,
        slug,
        source_branch,
        source_commit,
        split_manifest_values,
    )
    from .report_index_render import (
        sort_rows,
        write_tsv,
    )
    from .report_index_row_model import (
        base_row,
        contract_row,
        generated_artifact_row,
        not_generated_row,
        row_with_overrides,
        validate_unique_row_ids,
    )
    from .report_index_rows import (
        emit_rows,
        selected_contracts,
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
        selected_report_targets,
        selected_targets_by_family,
    )
else:
    from report_index_contract import (
        ADVISORY_FRESHNESS_POLICIES,
        CANONICAL_ORACLE_COMMAND,
        CANONICAL_ORACLE_REMEDIATION,
        CANONICAL_ORACLE_TARGET,
        DEFAULT_BUILD_ROOT,
        DEFAULT_CORPUS_ROOT,
        DEFAULT_OUTPUT,
        ERROR_SEVERITIES,
        GENERATED_PREFIXES,
        GENERATED_STATUS_MAP,
        HOSTED_SELECTED_COMPARISON_TARGETS,
        NORMALIZED_FIELDS,
        ORACLE_STATUS_MAP,
        REPORT_FAMILY_MANIFEST,
        REPO_ROOT,
        ReportIndexError,
        SELECTED_COMPARISON_ARTIFACTS,
        SELECTED_COMPARISON_ARTIFACT_DIAGNOSTIC,
        SELECTED_COMPARISON_ROW_IDS,
        SELECTED_ORACLE_FIXTURE_KEYS,
        SELECTED_ORACLE_ROW_COUNTS,
        SELECTED_ORACLE_TARGET_ID,
        SELECTED_ORACLE_TOTAL_ROWS,
        SELECTED_REPORT_TARGET_MANIFEST,
        SELECTED_TARGET_VALIDATION_COMMAND,
        STRICT_FRESHNESS_POLICIES,
    )
    from report_index_corpus import (
        corpus_expected_rows,
        corpus_fixture_rows,
        corpus_generator_rows,
        corpus_optional_rows,
    )
    from report_index_freshness import (
        evaluate_freshness_state,
        freshness_diagnostics,
        freshness_policy,
        freshness_severity,
        is_required_family,
        is_selected_required_generated_row,
        oracle_artifact_detail,
        oracle_manifest_detail,
        selected_comparison_generated_rows,
        selected_comparison_policy_diagnostics,
        selected_comparison_policy_enabled,
        selected_oracle_generated_rows,
        selected_oracle_policy_diagnostics,
        selected_oracle_policy_enabled,
        stale_source_commit_reason,
    )
    from report_index_generated import (
        benchmark_generated_rows,
        comparison_generated_rows,
        coverage_generated_rows,
        deadcode_generated_rows,
        guardrail_generated_rows,
        oracle_generated_rows,
        package_proof_owner_rows,
        sentinel_generated_rows,
    )
    from report_index_hosted import validate_selected_hosted_metadata
    from report_index_inputs import (
        configuration_field,
        configuration_fields,
        configuration_value,
        display_path,
        expected_int,
        is_generated_artifact_pattern,
        pattern_to_paths,
        read_manifest,
        read_tsv,
        run_text,
        slug,
        source_branch,
        source_commit,
        split_manifest_values,
    )
    from report_index_render import (
        sort_rows,
        write_tsv,
    )
    from report_index_row_model import (
        base_row,
        contract_row,
        generated_artifact_row,
        not_generated_row,
        row_with_overrides,
        validate_unique_row_ids,
    )
    from report_index_rows import (
        emit_rows,
        selected_contracts,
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
        selected_report_targets,
        selected_targets_by_family,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--build-root", type=Path, default=DEFAULT_BUILD_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--include-generated", dest="include_generated", action="store_true")
    parser.add_argument("--no-generated", dest="include_generated", action="store_false")
    parser.add_argument("--require-generated", action="append", default=[])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-freshness", action="store_true")
    parser.add_argument(
        "--selected-target",
        action="append",
        default=[],
        help="limit selected comparison freshness checks to the named target_key",
    )
    parser.add_argument(
        "--require-hosted-selected", action="store_true",
        help="require the named selected comparison bundle to have hosted metadata",
    )
    parser.add_argument("--strict-generated", action="store_true")
    parser.add_argument("--advisory-ok", action="store_true")
    parser.add_argument("--format", choices=["tsv"], default="tsv")
    parser.set_defaults(include_generated=True)
    args = parser.parse_args()
    if args.selected_target and not args.check_freshness:
        parser.error("--selected-target requires --check-freshness")
    if args.require_hosted_selected and (
        not args.check_freshness or len(args.selected_target) != 1 or not args.include_generated
    ):
        parser.error("--require-hosted-selected requires one --selected-target and generated freshness")
    if args.require_hosted_selected and (
        "comparison" not in args.require_generated and not args.strict_generated
    ):
        parser.error(
            "--require-hosted-selected requires --require-generated comparison "
            "or --strict-generated"
        )
    if args.require_hosted_selected and args.family and "comparison" not in args.family:
        parser.error("--require-hosted-selected requires the comparison report family")
    if (
        args.require_hosted_selected
        and args.selected_target[0] not in HOSTED_SELECTED_COMPARISON_TARGETS.values()
    ):
        parser.error(
            "--require-hosted-selected has no hosted validation profile for target "
            f"{args.selected_target[0]}"
        )

    manifest_path = args.corpus_root / REPORT_FAMILY_MANIFEST
    contracts = selected_contracts(read_tsv(manifest_path), set(args.family))
    if not contracts:
        raise ReportIndexError("no report-family contracts selected")

    commit = source_commit()
    branch = source_branch()
    selected_target_keys = set(args.selected_target)
    required_families = set(args.require_generated)
    selected_policy_families = {"oracle", "comparison"}
    requested_families = set(args.family)
    needs_selected_targets = args.check_freshness and (
        args.strict_generated
        or bool(required_families & selected_policy_families)
        or bool(requested_families & selected_policy_families)
        or bool(selected_target_keys)
    )
    selected_targets = (
        selected_report_targets(args.corpus_root) if needs_selected_targets else []
    )
    rows = emit_rows(
        contracts,
        corpus_root=args.corpus_root,
        build_root=args.build_root,
        repo_root=REPO_ROOT,
        include_generated=args.include_generated,
        commit=commit,
        branch=branch,
        selected_comparison_subfamilies_filter=(
            selected_comparison_subfamilies(selected_targets, selected_target_keys)
            if selected_target_keys else None
        ),
        require_hosted_selected_targets=(
            selected_target_keys if args.require_hosted_selected else None
        ),
    )
    validate_unique_row_ids(rows)

    if args.check_freshness:
        diagnostics, has_error = freshness_diagnostics(
            rows,
            build_root=args.build_root,
            selected_targets=selected_targets,
            current_commit=commit,
            required_families=required_families,
            strict_generated=args.strict_generated,
            advisory_ok=args.advisory_ok,
            selected_target_keys=selected_target_keys or None,
        )
        for diagnostic in diagnostics:
            print(diagnostic)
        if has_error:
            return 1
        print(f"normalize-report-index: freshness ok ({len(rows)} rows)")
        return 0

    missing_required = sorted(
        {
            row["report_family"]
            for row in rows
            if row["freshness_status"] == "not_generated"
            and row["report_family"] in required_families
        }
    )
    if missing_required:
        for family in missing_required:
            print(f"normalize-report-index: required generated family missing: {family}")
        return 1

    if not args.check:
        write_tsv(args.output, rows)
        print(f"normalize-report-index: wrote {args.output} ({len(rows)} rows)")
    else:
        print(f"normalize-report-index: {len(rows)} rows ok")
    return 0


if __name__ == "__main__":
    if __package__:
        from .report_index_cli import run
    else:
        from report_index_cli import run

    raise SystemExit(run(main, ReportIndexError))
