"""Report-family row orchestration with explicit roots and source identity.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

if __package__:
    from .report_index_corpus import (
        corpus_expected_rows,
        corpus_fixture_rows,
        corpus_generator_rows,
        corpus_optional_rows,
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
    from .report_index_inputs import (
        is_generated_artifact_pattern,
        pattern_to_paths,
    )
    from .report_index_render import sort_rows
    from .report_index_row_model import (
        contract_row,
        generated_artifact_row,
        not_generated_row,
    )
else:
    from report_index_corpus import (
        corpus_expected_rows,
        corpus_fixture_rows,
        corpus_generator_rows,
        corpus_optional_rows,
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
    from report_index_inputs import (
        is_generated_artifact_pattern,
        pattern_to_paths,
    )
    from report_index_render import sort_rows
    from report_index_row_model import (
        contract_row,
        generated_artifact_row,
        not_generated_row,
    )


def selected_contracts(
    contracts: Iterable[dict[str, str]], families: set[str]
) -> list[dict[str, str]]:
    selected = []
    for contract in contracts:
        if families and contract["report_family"] not in families:
            continue
        selected.append(contract)
    return selected


def emit_rows(
    contracts: list[dict[str, str]],
    *,
    corpus_root: Path,
    build_root: Path,
    repo_root: Path,
    include_generated: bool,
    commit: str,
    branch: str,
    selected_comparison_subfamilies_filter: set[str] | None = None,
    require_hosted_selected_targets: set[str] | None = None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for contract in contracts:
        rows.append(contract_row(contract, commit, branch))
        if contract["report_family"] == "corpus" and contract["subfamily"] == "fixtures":
            rows.extend(corpus_fixture_rows(contract, corpus_root, repo_root, commit, branch))
            continue
        if contract["report_family"] == "corpus" and contract["subfamily"] == "generators":
            rows.extend(corpus_generator_rows(contract, corpus_root, repo_root, commit, branch))
            continue
        if contract["report_family"] == "corpus" and contract["subfamily"] == "optional_data":
            rows.extend(corpus_optional_rows(contract, corpus_root, repo_root, commit, branch))
            continue
        if contract["report_family"] == "corpus" and contract["subfamily"] == "expected":
            rows.extend(corpus_expected_rows(contract, corpus_root, repo_root, commit, branch))
            continue
        if contract["report_family"] == "oracle":
            if not include_generated:
                rows.append(not_generated_row(contract, commit, branch))
            else:
                oracle_rows = oracle_generated_rows(contract, build_root, repo_root, commit, branch)
                if oracle_rows:
                    rows.extend(oracle_rows)
                else:
                    rows.append(not_generated_row(contract, commit, branch))
            continue
        if contract["report_family"] == "comparison":
            if not include_generated:
                rows.append(not_generated_row(contract, commit, branch))
            else:
                comparison_rows = comparison_generated_rows(
                    contract, build_root, repo_root, commit, branch,
                    validate_selected_hosted=(
                        selected_comparison_subfamilies_filter is None
                        or contract["subfamily"] in selected_comparison_subfamilies_filter
                    ),
                    require_hosted_selected_targets=require_hosted_selected_targets,
                )
                if comparison_rows:
                    rows.extend(comparison_rows)
                else:
                    rows.append(not_generated_row(contract, commit, branch))
            continue
        if contract["report_family"] == "benchmark":
            generated_rows = (
                []
                if not include_generated
                else benchmark_generated_rows(contract, build_root, repo_root, commit, branch)
            )
            rows.extend(generated_rows or [not_generated_row(contract, commit, branch)])
            continue
        if contract["report_family"] == "sentinel":
            generated_rows = (
                []
                if not include_generated
                else sentinel_generated_rows(contract, build_root, repo_root, commit, branch)
            )
            rows.extend(generated_rows or [not_generated_row(contract, commit, branch)])
            continue
        if contract["report_family"] == "guardrail":
            generated_rows = (
                []
                if not include_generated
                else guardrail_generated_rows(contract, build_root, repo_root, commit, branch)
            )
            rows.extend(generated_rows or [not_generated_row(contract, commit, branch)])
            continue
        if contract["report_family"] == "coverage":
            generated_rows = (
                []
                if not include_generated
                else coverage_generated_rows(contract, repo_root, commit, branch)
            )
            rows.extend(generated_rows or [not_generated_row(contract, commit, branch)])
            continue
        if contract["report_family"] == "deadcode":
            generated_rows = (
                []
                if not include_generated
                else deadcode_generated_rows(contract, build_root, repo_root, commit, branch)
            )
            rows.extend(generated_rows or [not_generated_row(contract, commit, branch)])
            continue
        if contract["report_family"] == "package":
            rows.extend(package_proof_owner_rows(contract, repo_root, commit, branch))
            continue
        if not is_generated_artifact_pattern(contract["artifact_pattern"]):
            continue
        if not include_generated:
            rows.append(not_generated_row(contract, commit, branch))
            continue
        paths = pattern_to_paths(contract["artifact_pattern"], build_root, repo_root)
        if paths:
            rows.extend(
                generated_artifact_row(contract, path, commit, branch, repo_root)
                for path in paths
            )
        else:
            rows.append(not_generated_row(contract, commit, branch))
    return sort_rows(rows)
