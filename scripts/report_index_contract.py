"""Shared leaf constants, defaults and domain error for report-index modules.

Paths are anchored to the repository, never to the invocation directory.
No CLI, evidence loading, freshness decisions or output writing occurs here.
"""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATED_PREFIXES = ("build/", "coverage/")


DEFAULT_CORPUS_ROOT = REPO_ROOT / "tests" / "corpus"

DEFAULT_BUILD_ROOT = REPO_ROOT / "build"

DEFAULT_OUTPUT = DEFAULT_BUILD_ROOT / "report-index" / "normalized-index.tsv"

REPORT_FAMILY_MANIFEST = Path("manifests") / "report_families.tsv"

SELECTED_REPORT_TARGET_MANIFEST = Path("manifests") / "selected_report_targets.tsv"

ORACLE_STATUS_MAP = {
    "pass": "pass",
    "fail": "fail",
    "skip": "skip",
    "defer": "defer",
    "unsupported": "unsupported",
    "xfail": "xfail",
}

GENERATED_STATUS_MAP = {
    "pass": "pass",
    "fail": "fail",
    "skip": "skip",
    "defer": "defer",
    "unsupported": "unsupported",
    "xfail": "xfail",
    "report": "advisory",
    "measurement": "advisory",
    "unknown": "unknown",
}

STRICT_FRESHNESS_POLICIES = {"generated_compare_inputs"}

ADVISORY_FRESHNESS_POLICIES = {"generated_local_advisory", "hosted_ci_external"}

HOSTED_SELECTED_COMPARISON_TARGETS = {
    "cholesky_spd_tridiag_5": "cholesky-spd-tridiag-5",
    "qr_incompatible_ls": "qr-incompatible-ls",
}

ERROR_SEVERITIES = {"error"}

CANONICAL_ORACLE_TARGET = "make report-index-oracle-freshness"

CANONICAL_ORACLE_COMMAND = (
    "python3 scripts/run_corpus_oracle.py --include-solver-qr --include-partial-svd"
)

CANONICAL_ORACLE_REMEDIATION = (
    f"{CANONICAL_ORACLE_TARGET} (fallback: {CANONICAL_ORACLE_COMMAND})"
)

SELECTED_ORACLE_ROW_COUNTS = {
    "partial_svd": 26,
    "qr": 23,
    "unknown": 3,
}

SELECTED_ORACLE_TOTAL_ROWS = sum(SELECTED_ORACLE_ROW_COUNTS.values())

SELECTED_ORACLE_FIXTURE_KEYS = {
    "partial_svd_clustered_repeated_diag8x6_k3_v1",
    "partial_svd_fail_closed_diag6_k2_v1",
    "partial_svd_lowrank_rect5x7_k3_sparse_output_v1",
    "partial_svd_rankdef_diag6x4_k2_range_projector_v1",
    "qr_minnorm_3x6_exact_values",
    "qr_minnorm_5x10_exact_values",
    "qr_rank_deficient_6x4_nullspace_v1",
    "qr_rankdef_dependent_row_4x3_v1",
    "qr_rankdef_duplicate_5x4_v1",
    "qr_underdetermined_minnorm_2x4",
}

SELECTED_COMPARISON_ROW_IDS = {
    "comparison_qr_underdetermined_minnorm_2x4_project_status_v1",
    "comparison_qr_underdetermined_minnorm_2x4_baseline_status_v1",
    "comparison_qr_underdetermined_minnorm_2x4_residual_norm_v1",
    "comparison_qr_underdetermined_minnorm_2x4_solution_norm_v1",
    "comparison_qr_underdetermined_minnorm_2x4_solution_values_v1",
    "comparison_qr_underdetermined_minnorm_2x4_project_vs_baseline_max_abs_delta_v1",
    "comparison_qr_overdetermined_compatible_5x3_project_status_v1",
    "comparison_qr_overdetermined_compatible_5x3_baseline_status_v1",
    "comparison_qr_overdetermined_compatible_5x3_residual_norm_v1",
    "comparison_qr_overdetermined_compatible_5x3_solution_norm_v1",
    "comparison_qr_overdetermined_compatible_5x3_solution_values_v1",
    "comparison_qr_overdetermined_compatible_5x3_project_vs_baseline_max_abs_delta_v1",
    "comparison_qr_overdetermined_incompatible_4x2_project_status_v1",
    "comparison_qr_overdetermined_incompatible_4x2_baseline_status_v1",
    "comparison_qr_overdetermined_incompatible_4x2_residual_norm_v1",
    "comparison_qr_overdetermined_incompatible_4x2_solution_norm_v1",
    "comparison_qr_overdetermined_incompatible_4x2_solution_values_v1",
    "comparison_qr_overdetermined_incompatible_4x2_project_vs_baseline_max_abs_delta_v1",
    "comparison_partial_svd_diag6_k2_project_status_v1",
    "comparison_partial_svd_diag6_k2_baseline_status_v1",
    "comparison_partial_svd_diag6_k2_singular_value_0_v1",
    "comparison_partial_svd_diag6_k2_singular_value_1_v1",
    "comparison_partial_svd_diag6_k2_singular_values_max_abs_delta_v1",
    "comparison_partial_svd_diag6_k2_residual_norm_v1",
    "comparison_partial_svd_diag6_k2_u_orthogonality_v1",
    "comparison_partial_svd_diag6_k2_v_orthogonality_v1",
    "comparison_partial_svd_diag6_k2_u_projector_diag_v1",
    "comparison_partial_svd_diag6_k2_v_projector_diag_v1",
    "comparison_lu_nonsym_square_5_project_status_v1",
    "comparison_lu_nonsym_square_5_baseline_status_v1",
    "comparison_lu_nonsym_square_5_residual_norm_v1",
    "comparison_lu_nonsym_square_5_solution_norm_v1",
    "comparison_lu_nonsym_square_5_solution_values_v1",
    "comparison_lu_nonsym_square_5_project_vs_baseline_max_abs_delta_v1",
    "comparison_cholesky_spd_tridiag_5_project_status_v1",
    "comparison_cholesky_spd_tridiag_5_baseline_status_v1",
    "comparison_cholesky_spd_tridiag_5_residual_norm_v1",
    "comparison_cholesky_spd_tridiag_5_solution_norm_v1",
    "comparison_cholesky_spd_tridiag_5_solution_values_v1",
    "comparison_cholesky_spd_tridiag_5_project_vs_baseline_max_abs_delta_v1",
}

SELECTED_COMPARISON_ARTIFACTS = (
    "build/comparison/qr_minnorm/study.tsv",
    "build/comparison/qr_compatible_ls/study.tsv",
    "build/comparison/qr_incompatible_ls/study.tsv",
    "build/comparison/partial_svd_diag6_k2/study.tsv",
    "build/comparison/lu_nonsym_square_5/study.tsv",
    "build/comparison/cholesky_spd_tridiag_5/study.tsv",
)

SELECTED_COMPARISON_ARTIFACT_DIAGNOSTIC = "artifacts=" + ",".join(
    SELECTED_COMPARISON_ARTIFACTS
)

SELECTED_ORACLE_TARGET_ID = "SRT-ORACLE-QR-PSVD-LOCAL"

SELECTED_TARGET_VALIDATION_COMMAND = "python3 scripts/validate_corpus_schema.py"

NORMALIZED_FIELDS = [
    "row_id",
    "report_family",
    "subfamily",
    "native_row_id",
    "row_origin",
    "row_meaning",
    "status",
    "status_reason",
    "support_tier",
    "claim_scope",
    "non_claims",
    "generator_command",
    "source_commit",
    "source_branch",
    "generated_at_utc",
    "platform",
    "compiler",
    "configuration",
    "artifact_path",
    "freshness_status",
    "freshness_reason",
    "skip_or_defer_reason",
]


class ReportIndexError(RuntimeError):
    pass
