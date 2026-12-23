"""Generated-family rows; selected hosted evidence is validated before normalization.

Imports are passive. Internal dependencies never import the compatibility facade.
"""

from __future__ import annotations

from pathlib import Path

if __package__:
    from .report_index_contract import (
        DEFAULT_BUILD_ROOT,
        GENERATED_STATUS_MAP,
        HOSTED_SELECTED_COMPARISON_TARGETS,
        ORACLE_STATUS_MAP,
        ReportIndexError,
    )
    from .report_index_hosted import validate_selected_hosted_metadata
    from .report_index_inputs import (
        configuration_fields,
        display_path,
        pattern_to_paths,
        read_manifest,
        read_tsv,
        slug,
    )
    from .report_index_row_model import row_with_overrides
    from .report_index_selection import comparison_artifact_path_matches
else:
    from report_index_contract import (
        DEFAULT_BUILD_ROOT,
        GENERATED_STATUS_MAP,
        HOSTED_SELECTED_COMPARISON_TARGETS,
        ORACLE_STATUS_MAP,
        ReportIndexError,
    )
    from report_index_hosted import validate_selected_hosted_metadata
    from report_index_inputs import (
        configuration_fields,
        display_path,
        pattern_to_paths,
        read_manifest,
        read_tsv,
        slug,
    )
    from report_index_row_model import row_with_overrides
    from report_index_selection import comparison_artifact_path_matches


def oracle_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        for oracle in read_tsv(path):
            solver_family = oracle.get("solver_family", "unknown")
            is_solver_backed = solver_family != "unknown"
            if contract["row_meaning"] == "observed_oracle_comparison" and is_solver_backed:
                continue
            if contract["row_meaning"] == "solver_backed_fixture_proof" and not is_solver_backed:
                continue
            comparison_status = oracle.get("comparison_status", "unknown")
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"oracle_{slug(oracle['oracle_row_id'])}_{slug(artifact)}_v1",
                        "native_row_id": oracle["oracle_row_id"],
                        "status": ORACLE_STATUS_MAP.get(comparison_status, "unknown"),
                        "status_reason": oracle.get("failure_class", "") or comparison_status,
                        "support_tier": oracle.get("support_tier", contract["support_tier"]),
                        "claim_scope": oracle.get("claim_scope", contract["claim_scope"]),
                        "non_claims": oracle.get("non_claims", contract["non_claims"]),
                        "generator_command": oracle.get(
                            "command", contract["generator_command"]
                        ),
                        "source_commit": oracle.get("source_commit", commit),
                        "source_branch": oracle.get("source_branch", branch),
                        "generated_at_utc": oracle.get("generated_at_utc", "unknown"),
                        "platform": oracle.get("platform", "unknown"),
                        "compiler": oracle.get("compiler", "unknown"),
                        "configuration": (
                            f"solver_family={solver_family};fixture_key={oracle['fixture_key']};"
                            f"operation={oracle['operation']};"
                            f"comparison_kind={oracle['comparison_kind']};"
                            f"{oracle.get('configuration', '')}"
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "oracle_row_loaded;stale_rules_deferred_to_days10_11",
                        "skip_or_defer_reason": oracle.get("skip_or_defer_reason", ""),
                    },
                )
            )
    return rows


def comparison_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
    validate_selected_hosted: bool = True,
    require_hosted_selected_targets: set[str] | None = None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        comparisons = read_tsv(path)
        selected_hosted_target = HOSTED_SELECTED_COMPARISON_TARGETS.get(contract["subfamily"])
        if selected_hosted_target and validate_selected_hosted:
            validate_selected_hosted_metadata(
                path, comparisons, selected_hosted_target,
                require_hosted=(
                    selected_hosted_target in (require_hosted_selected_targets or set())
                ),
            )
        for comparison in comparisons:
            if (
                selected_hosted_target is not None
                and validate_selected_hosted
                and comparison.get("support_tier") == "hosted_selected"
                and comparison.get("worktree_state") != "clean"
            ):
                raise ReportIndexError(
                    f"{path}: comparison_dirty_worktree: "
                    f"row_id={comparison.get('comparison_row_id', 'unknown')}; "
                    f"worktree_state={comparison.get('worktree_state', '')}"
                )
            if (
                selected_hosted_target is not None
                and validate_selected_hosted
                and not comparison_artifact_path_matches(
                    comparison.get("artifact_path", ""), contract["artifact_pattern"], path
                )
                and comparison.get("artifact_path", "").replace("\\", "/") != artifact
            ):
                raise ReportIndexError(
                    f"{path}: comparison_artifact_path_mismatch: "
                    f"row_id={comparison.get('comparison_row_id', 'unknown')}; "
                    f"recorded={comparison.get('artifact_path', '')}; "
                    f"expected={contract['artifact_pattern']}"
                )
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": comparison["comparison_row_id"],
                        "native_row_id": comparison["comparison_row_id"],
                        "status": GENERATED_STATUS_MAP.get(
                            comparison.get("status", "unknown"), "unknown"
                        ),
                        "status_reason": comparison.get("status_reason", ""),
                        "support_tier": comparison.get("support_tier", contract["support_tier"]),
                        "claim_scope": comparison.get("claim_scope", contract["claim_scope"]),
                        "non_claims": comparison.get("non_claims", contract["non_claims"]),
                        "generator_command": contract["generator_command"],
                        "source_commit": comparison.get("source_commit", commit),
                        "source_branch": comparison.get("source_branch", branch),
                        "generated_at_utc": comparison.get("generated_at_utc", "unknown"),
                        "platform": comparison.get("platform", "unknown"),
                        "compiler": comparison.get("compiler", "unknown"),
                        "configuration": (
                            f"subfamily={comparison.get('subfamily', contract['subfamily'])};"
                            f"fixture_key={comparison.get('fixture_key', 'unknown')};"
                            f"operation={comparison.get('operation', 'unknown')};"
                            f"metric={comparison.get('metric', 'unknown')};"
                            f"row_kind={comparison.get('row_kind', 'unknown')};"
                            f"tolerance_kind={comparison.get('tolerance_kind', 'unknown')};"
                            f"tolerance_value={comparison.get('tolerance_value', '')};"
                            f"baseline_type={comparison.get('baseline_type', 'unknown')};"
                            f"{comparison.get('configuration', '')}"
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "comparison_row_loaded",
                        "skip_or_defer_reason": comparison.get("caveat", ""),
                    },
                )
            )
    return rows


def benchmark_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        manifest = read_manifest(path.parent / "manifest.txt")
        for benchmark in read_tsv(path):
            native_id = benchmark.get("artifact", artifact)
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"benchmark_{slug(native_id)}_{slug(artifact)}_v1",
                        "native_row_id": native_id,
                        "status": "advisory",
                        "status_reason": benchmark.get("category", "measurement"),
                        "claim_scope": contract["claim_scope"],
                        "non_claims": contract["non_claims"],
                        "generator_command": contract["generator_command"],
                        "source_commit": benchmark.get("git_commit", manifest.get("git_commit", commit)),
                        "source_branch": benchmark.get("git_branch", manifest.get("git_branch", branch)),
                        "generated_at_utc": benchmark.get(
                            "generated_at_utc", manifest.get("generated_at_utc", "unknown")
                        ),
                        "platform": benchmark.get("platform", manifest.get("platform", "unknown")),
                        "compiler": benchmark.get("compiler", manifest.get("compiler", "unknown")),
                        "configuration": configuration_fields(
                            [
                                ("surface", benchmark.get("surface", "unknown")),
                                ("category", benchmark.get("category", "unknown")),
                                ("report_label", benchmark.get("report_label", "unknown")),
                                ("build_mode", benchmark.get("build_mode", "unknown")),
                                ("omp_num_threads", benchmark.get("omp_num_threads", "unknown")),
                                ("command", benchmark.get("command", "unknown")),
                                ("relative_path", benchmark.get("relative_path", "unknown")),
                                ("row_report_family", benchmark.get("report_family", "unknown")),
                                ("row_status", benchmark.get("status", "unknown")),
                                ("row_support_tier", benchmark.get("support_tier", "unknown")),
                                ("claim_boundary", benchmark.get("claim_boundary", "unknown")),
                                ("fixture_or_workload", benchmark.get("fixture_or_workload", "unknown")),
                                ("matrix_size", benchmark.get("matrix_size", "unknown")),
                                ("repeat_semantics", benchmark.get("repeat_semantics", "unknown")),
                                ("warmup", benchmark.get("warmup", "unknown")),
                                ("variance", benchmark.get("variance", "unknown")),
                                ("baseline", benchmark.get("baseline", "unknown")),
                                ("threshold", benchmark.get("threshold", "unknown")),
                                ("backend_context", benchmark.get("backend_context", "unknown")),
                                ("methodology_notes", benchmark.get("methodology_notes", "unknown")),
                            ]
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "benchmark_row_loaded;stale_rules_deferred_to_days10_11",
                    },
                )
            )
    return rows


def sentinel_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    hard_gate_boundaries = {"local_wall_gate", "local_selected_regression_gate"}
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        manifest = read_manifest(path.parent / "manifest.txt")
        for sentinel in read_tsv(path):
            claim_boundary = sentinel.get("claim_boundary", "")
            if (
                contract["row_meaning"] == "sentinel_hard_gate"
                and claim_boundary not in hard_gate_boundaries
            ):
                continue
            if (
                contract["row_meaning"] == "sentinel_advisory_measurement"
                and claim_boundary in hard_gate_boundaries
            ):
                continue
            native_id = "_".join(
                [
                    sentinel.get("sentinel_id", "unknown"),
                    sentinel.get("matrix_or_fixture", "unknown"),
                    sentinel.get("metric", "unknown"),
                ]
            )
            status = GENERATED_STATUS_MAP.get(sentinel.get("status", "unknown"), "unknown")
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"sentinel_{slug(native_id)}_{slug(artifact)}_v1",
                        "native_row_id": native_id,
                        "status": status,
                        "status_reason": sentinel.get("notes", sentinel.get("status", "")),
                        "support_tier": contract["support_tier"],
                        "claim_scope": contract["claim_scope"],
                        "non_claims": contract["non_claims"],
                        "generator_command": sentinel.get("command", contract["generator_command"]),
                        "source_commit": manifest.get("git_commit", commit),
                        "source_branch": manifest.get("git_branch", branch),
                        "generated_at_utc": manifest.get("generated_at_utc", "unknown"),
                        "platform": manifest.get("platform", "unknown"),
                        "compiler": manifest.get("compiler", "unknown"),
                        "configuration": configuration_fields(
                            [
                                ("sentinel_id", sentinel.get("sentinel_id", "unknown")),
                                ("claim_boundary", claim_boundary or "unknown"),
                                ("row_support_tier", sentinel.get("support_tier", "unknown")),
                                ("build_mode", sentinel.get("build_mode", "unknown")),
                                ("omp_num_threads", sentinel.get("omp_num_threads", "unknown")),
                                ("metric", sentinel.get("metric", "unknown")),
                                ("value", sentinel.get("value", "unknown")),
                                ("baseline", sentinel.get("baseline", "unknown")),
                                ("threshold", sentinel.get("threshold", "unknown")),
                                (
                                    "baseline_provenance",
                                    sentinel.get("baseline_provenance", "unknown"),
                                ),
                                ("repeat_semantics", sentinel.get("repeat_semantics", "unknown")),
                                ("warmup", sentinel.get("warmup", "unknown")),
                                ("variance", sentinel.get("variance", "unknown")),
                                ("backend_request", sentinel.get("backend_request", "unknown")),
                                ("backend_selected", sentinel.get("backend_selected", "unknown")),
                                ("backend_fallback", sentinel.get("backend_fallback", "unknown")),
                                ("methodology_notes", sentinel.get("methodology_notes", "unknown")),
                            ]
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "sentinel_row_loaded;stale_rules_deferred_to_days10_11",
                        "skip_or_defer_reason": (
                            sentinel.get("notes", "") if status in {"skip", "defer"} else ""
                        ),
                    },
                )
            )
    return rows


def guardrail_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        manifest = read_manifest(path.parent / "manifest.txt")
        for guardrail in read_tsv(path):
            native_id = guardrail.get("lane_id", "unknown")
            status = GENERATED_STATUS_MAP.get(guardrail.get("status", "unknown"), "unknown")
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"guardrail_{slug(native_id)}_{slug(artifact)}_v1",
                        "native_row_id": native_id,
                        "status": status,
                        "status_reason": guardrail.get("notes", guardrail.get("status", "")),
                        "claim_scope": contract["claim_scope"],
                        "non_claims": contract["non_claims"],
                        "generator_command": guardrail.get("command", contract["generator_command"]),
                        "source_commit": manifest.get("git_commit", commit),
                        "source_branch": manifest.get("git_branch", branch),
                        "generated_at_utc": manifest.get("generated_at_utc", "unknown"),
                        "platform": manifest.get("platform", "unknown"),
                        "compiler": manifest.get("compiler", "unknown"),
                        "configuration": (
                            f"lane_id={native_id};category={guardrail.get('category', 'unknown')};"
                            f"artifact={guardrail.get('artifact', 'unknown')};"
                            f"supplemental={manifest.get('supplemental', 'unknown')}"
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "guardrail_row_loaded;stale_rules_deferred_to_days10_11",
                        "skip_or_defer_reason": (
                            guardrail.get("notes", "") if status in {"skip", "defer"} else ""
                        ),
                    },
                )
            )
    return rows


def coverage_generated_rows(
    contract: dict[str, str],
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], DEFAULT_BUILD_ROOT, repo_root):
        artifact = display_path(path, repo_root)
        rows.append(
            row_with_overrides(
                contract,
                commit,
                branch,
                {
                    "row_id": f"coverage_{slug(artifact)}_v1",
                    "native_row_id": artifact,
                    "status": "advisory",
                    "status_reason": "coverage_artifact_present",
                    "configuration": (
                        "backend=unknown_from_artifact_presence;"
                        "threshold=makefile_cov_threshold;"
                        "source_scope=src"
                    ),
                    "artifact_path": artifact,
                    "freshness_status": "generated_present_unchecked",
                    "freshness_reason": "coverage_artifact_present;stale_rules_deferred_to_days10_11",
                },
            )
        )
    return rows


def deadcode_generated_rows(
    contract: dict[str, str],
    build_root: Path,
    repo_root: Path,
    commit: str,
    branch: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in pattern_to_paths(contract["artifact_pattern"], build_root, repo_root):
        artifact = display_path(path, repo_root)
        for deadcode in read_tsv(path):
            native_id = "_".join(
                [
                    deadcode.get("bucket", "unknown"),
                    deadcode.get("tool", "unknown"),
                    deadcode.get("symbol", "") or deadcode.get("path", "unknown"),
                    deadcode.get("line", "") or "summary",
                ]
            )
            rows.append(
                row_with_overrides(
                    contract,
                    commit,
                    branch,
                    {
                        "row_id": f"deadcode_{slug(native_id)}_{slug(artifact)}_v1",
                        "native_row_id": native_id,
                        "status": "advisory",
                        "status_reason": deadcode.get("bucket", "deadcode_classification"),
                        "claim_scope": contract["claim_scope"],
                        "non_claims": contract["non_claims"],
                        "configuration": (
                            f"bucket={deadcode.get('bucket', 'unknown')};"
                            f"tool={deadcode.get('tool', 'unknown')};"
                            f"symbol={deadcode.get('symbol', '') or 'not_applicable'};"
                            f"path={deadcode.get('path', 'unknown')};"
                            f"line={deadcode.get('line', '') or 'not_applicable'};"
                            f"disposition={deadcode.get('disposition', 'unknown')}"
                        ),
                        "artifact_path": artifact,
                        "freshness_status": "generated_present_unchecked",
                        "freshness_reason": "deadcode_row_loaded;stale_rules_deferred_to_days10_11",
                    },
                )
            )
    return rows


def package_proof_owner_rows(
    contract: dict[str, str], repo_root: Path, commit: str, branch: str
) -> list[dict[str, str]]:
    proof_owners = [
        {
            "proof_name": "make_install_pkg_config",
            "path": "tests/test_install.sh",
            "command": "bash tests/test_install.sh",
            "scope": "Unix-side Make install/uninstall plus pkg-config downstream proof.",
        },
        {
            "proof_name": "cmake_install_export",
            "path": "tests/test_cmake_install.sh",
            "command": "bash tests/test_cmake_install.sh",
            "scope": "Unix-side CMake install/export plus find_package downstream proof.",
        },
        {
            "proof_name": "pkg_config_template",
            "path": "sparse.pc.in",
            "command": "template consumed by Make and CMake install paths",
            "scope": "pkg-config metadata template for the maintained static archive link surface.",
        },
        {
            "proof_name": "cmake_package_config",
            "path": "cmake/SparseConfig.cmake.in",
            "command": "cmake configure_file and install export",
            "scope": "CMake package config template for the maintained static imported target.",
        },
        {
            "proof_name": "static_package_deferral",
            "path": "scripts/static_package_deferral_check.sh",
            "command": "bash scripts/static_package_deferral_check.sh",
            "scope": "Static-first package decision guardrail for deferred shared-library or ABI claims.",
        },
        {
            "proof_name": "package_manager_deferral",
            "path": "scripts/package_manager_deferral_check.sh",
            "command": "bash scripts/package_manager_deferral_check.sh",
            "scope": "Package-manager deferral guardrail for provider support non-claims.",
        },
    ]
    rows: list[dict[str, str]] = []
    for owner in proof_owners:
        path = repo_root / owner["path"]
        exists = path.exists()
        rows.append(
            row_with_overrides(
                contract,
                commit,
                branch,
                {
                    "row_id": f"package_{slug(owner['proof_name'])}_v1",
                    "native_row_id": owner["proof_name"],
                    "status": "advisory" if exists else "fail",
                    "status_reason": "source_controlled_proof_owner" if exists else "proof_owner_missing",
                    "claim_scope": owner["scope"],
                    "non_claims": contract["non_claims"],
                    "generator_command": owner["command"],
                    "configuration": "package_surface=static_first;artifact_kind=source_controlled",
                    "artifact_path": owner["path"],
                    "freshness_status": "source_controlled" if exists else "not_generated",
                    "freshness_reason": (
                        "source_controlled_package_proof_owner"
                        if exists
                        else "source_controlled_package_proof_owner_missing"
                    ),
                    "skip_or_defer_reason": "" if exists else "required proof-owner path missing",
                },
            )
        )
    return rows
