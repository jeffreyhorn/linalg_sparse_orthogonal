#!/usr/bin/env python3
"""Guard selected report freshness workflow integration."""

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from normalize_report_index import (  # noqa: E402
    expected_int,
    selected_report_targets,
    split_manifest_values,
)


LINUX_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
MACOS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "macos-ci.yml"
WINDOWS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "windows-ci.yml"
SELECTED_TARGET_MANIFEST = REPO_ROOT / "tests" / "corpus"
WINDOWS_DEFERRAL_RECORD = (
    REPO_ROOT
    / "docs"
    / "planning"
    / "EPIC_16"
    / "SPRINT_182"
    / "artifacts"
    / "windows-report-freshness-deferral-decision.md"
)
ORACLE_UPLOAD_PATHS = [
    "build/corpus/oracle/corpus.oracle.tsv",
    "build/corpus-reports/index.tsv",
    "build/corpus-reports/skips.tsv",
    "build/corpus-reports/manifest.txt",
]
BENCHMARK_FORBIDDEN_UPLOAD_PATHS = [
    "build/bench-reports/canonical/bench_chol_csc.csv",
    "build/bench-reports/canonical/bench_iterative_reuse.csv",
    "build/bench-reports/canonical/bench_eigs_reuse.csv",
]
WINDOWS_FORBIDDEN_SELECTED_FRESHNESS = [
    "report-index-oracle-freshness",
    "report-index-comparison-freshness",
    "bench-canonical-report-freshness",
    "check_bench_canonical_freshness.py",
    "sprint159-oracle-freshness",
    "sprint175-linux-selected-comparison-freshness",
    "sprint175-macos-selected-comparison-freshness",
    "sprint168-selected-performance-freshness",
]
WINDOWS_DEFERRAL_REQUIRED_TEXT = [
    "Windows report freshness remains formally deferred",
    "no reviewed Windows Makefile parity",
    "no Windows-safe CMake/MSVC project probe path",
    "no Windows-native canonical benchmark report generator",
    "selected target manifest rows do not list `windows`",
]
SELECTED_CHOLESKY_TARGET_ID = "SRT-COMP-CHOLESKY-SPD-TRIDIAG-5"
WINDOWS_SELECTED_CHOLESKY_ARTIFACT = "sprint190-windows-selected-comparison-cholesky"
WINDOWS_QR_INCOMPATIBLE_JOB = "selected-qr-incompatible-comparison-freshness"
WINDOWS_QR_INCOMPATIBLE_TARGET = "qr-incompatible-ls"
WINDOWS_QR_INCOMPATIBLE_SUBFAMILY = "qr_incompatible_ls"
WINDOWS_QR_INCOMPATIBLE_ARTIFACT = "sprint209-windows-selected-comparison-qr-incompatible"
WINDOWS_QR_INCOMPATIBLE_GENERATOR = (
    "python scripts/run_external_comparison.py --target qr-incompatible-ls "
    "--probe-build-system cmake --cmake-generator \"Visual Studio 17 2022\" "
    "--cmake-arch x64 --cmake-config Release --library build/Release/sparse_lu_ortho.lib"
)
WINDOWS_QR_INCOMPATIBLE_FRESHNESS = (
    "python scripts/normalize_report_index.py --family comparison --require-generated "
    "comparison --check-freshness --selected-target qr-incompatible-ls --require-hosted-selected"
)
WINDOWS_QR_INCOMPATIBLE_FILES = [
    "build/comparison/qr_incompatible_ls/project_observations.tsv",
    "build/comparison/qr_incompatible_ls/baseline_observations.tsv",
    "build/comparison/qr_incompatible_ls/dependency_status.tsv",
    "build/comparison/qr_incompatible_ls/study.tsv",
    "build/comparison/qr_incompatible_ls/summary.md",
    "build/comparison/qr_incompatible_ls/manifest.tsv",
]
WINDOWS_SELECTED_CHOLESKY_FILES = [
    "build/comparison/cholesky_spd_tridiag_5/project_observations.tsv",
    "build/comparison/cholesky_spd_tridiag_5/baseline_observations.tsv",
    "build/comparison/cholesky_spd_tridiag_5/dependency_status.tsv",
    "build/comparison/cholesky_spd_tridiag_5/study.tsv",
    "build/comparison/cholesky_spd_tridiag_5/summary.md",
    "build/comparison/cholesky_spd_tridiag_5/manifest.tsv",
]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def assert_contains(text: str, needle: str, *, label: str) -> None:
    if needle not in text:
        raise AssertionError(f"{label} missing {needle!r}")


def assert_raises_with(fn, expected: str) -> None:
    try:
        fn()
    except AssertionError as exc:
        message = str(exc)
        if expected not in message:
            raise AssertionError(f"expected {expected!r} in {message!r}") from exc
        return
    raise AssertionError(f"expected failure containing {expected!r}")


def workflow_rows(workflow_path: Path, job_id: str) -> list[dict[str, str]]:
    rows = []
    workflow_file = str(workflow_path.relative_to(REPO_ROOT))
    for row in selected_report_targets(SELECTED_TARGET_MANIFEST):
        files = split_manifest_values(row["workflow_file"])
        jobs = split_manifest_values(row["workflow_job"])
        if workflow_file in files and job_id in jobs:
            rows.append(row)
    return rows


def comparison_rows(workflow_path: Path, job_id: str) -> list[dict[str, str]]:
    rows = [row for row in workflow_rows(workflow_path, job_id) if row["family"] == "comparison"]
    if not rows:
        raise AssertionError(
            f"{workflow_path.name}:{job_id} expected selected comparison rows from manifest"
        )
    return rows


def single_row(workflow_path: Path, job_id: str, family: str) -> dict[str, str]:
    rows = [row for row in workflow_rows(workflow_path, job_id) if row["family"] == family]
    if len(rows) != 1:
        raise AssertionError(
            f"{workflow_path.name}:{job_id} expected one selected {family} row, got {len(rows)}"
        )
    return rows[0]


def job_block(text: str, job_id: str, *, label: str) -> str:
    match = re.search(rf"(?m)^  {re.escape(job_id)}:\n", text)
    if match is None:
        raise AssertionError(f"{label} missing job {job_id!r}")
    next_job = re.search(r"(?m)^  [A-Za-z0-9_-]+:\n", text[match.end() :])
    end = match.end() + next_job.start() if next_job else len(text)
    return text[match.start() : end]


def upload_block(job: str, artifact_name: str, *, label: str) -> str:
    name_index = job.find(f"name: {artifact_name}")
    if name_index == -1:
        raise AssertionError(f"{label} missing upload artifact name {artifact_name!r}")
    block_start = job.rfind("- name:", 0, name_index)
    if block_start == -1:
        raise AssertionError(f"{label} missing upload step for {artifact_name!r}")
    next_step = job.find("\n      - ", name_index)
    block_end = next_step if next_step != -1 else len(job)
    return job[block_start:block_end]


def assert_upload_fail_closed(job: str, artifact_name: str, *, label: str) -> str:
    block = upload_block(job, artifact_name, label=label)
    assert_contains(block, "uses: actions/upload-artifact@v4", label=label)
    assert_contains(block, "if-no-files-found: error", label=label)
    return block


def upload_path_entries(block: str, *, label: str) -> list[str]:
    lines = block.splitlines()
    for index, line in enumerate(lines):
        if line == "          path: |":
            paths = []
            for path_line in lines[index + 1 :]:
                if not path_line.startswith("            "):
                    break
                stripped = path_line.strip()
                if stripped:
                    paths.append(stripped)
            if not paths:
                raise AssertionError(f"{label} upload path block is empty")
            return paths
    raise AssertionError(f"{label} missing upload path block")


def comparison_directory(row: dict[str, str]) -> str:
    return str(Path(row["artifact_pattern"]).parent)


def workflow_artifact_name(row: dict[str, str], platform: str) -> str:
    artifacts = split_manifest_values(row["workflow_artifact"])
    platforms = split_manifest_values(row["workflow_platforms"])
    if len(artifacts) == 1:
        return artifacts[0]
    if len(artifacts) != len(platforms):
        raise AssertionError(
            f"{row['target_id']} has mismatched workflow_artifact/workflow_platforms"
        )
    if platform not in platforms:
        raise AssertionError(f"{row['target_id']} missing workflow platform {platform!r}")
    return artifacts[platforms.index(platform)]


def shared_workflow_artifact_name(rows: list[dict[str, str]], platform: str) -> str:
    names = {workflow_artifact_name(row, platform) for row in rows}
    if len(names) != 1:
        raise AssertionError(f"expected one shared {platform} workflow artifact, got {names}")
    return names.pop()


def assert_selected_targets(job: str, rows: list[dict[str, str]], *, label: str) -> None:
    for row in rows:
        assert_contains(
            job,
            f'("{row["target_key"]}", Path("{comparison_directory(row)}"), '
            f"{expected_int(row, 'expected_rows')})",
            label=label,
        )


def assert_selected_cholesky_target_present(rows: list[dict[str, str]], *, label: str) -> None:
    matching = [row for row in rows if row["target_id"] == SELECTED_CHOLESKY_TARGET_ID]
    if len(matching) != 1:
        raise AssertionError(
            f"{label} expected one selected Cholesky comparison target, got {len(matching)}"
        )


def assert_comparison_upload_paths(
    job: str,
    rows: list[dict[str, str]],
    artifact_name: str,
    *,
    label: str,
) -> None:
    block = assert_upload_fail_closed(job, artifact_name, label=label)
    if "build/comparison/**" in block:
        raise AssertionError(f"{label} must not use a broad comparison upload path")
    for row in rows:
        directory = comparison_directory(row)
        for filename in split_manifest_values(row["required_files"]):
            assert_contains(block, f"{directory}/{filename}", label=label)


def assert_performance_upload_paths(
    job: str,
    row: dict[str, str],
    artifact_name: str,
    *,
    label: str,
) -> None:
    block = assert_upload_fail_closed(job, artifact_name, label=label)
    assert_contains(block, "retention-days: 7", label=label)
    for pattern in [
        "build/bench-reports/**",
        "build/bench-reports/canonical/**",
    ]:
        if pattern in block:
            raise AssertionError(f"{label} must not use broad benchmark upload paths")
    directory = str(Path(row["artifact_pattern"]).parent)
    expected_paths = {
        f"{directory}/{filename}" for filename in split_manifest_values(row["required_files"])
    }
    actual_paths = set(upload_path_entries(block, label=label))
    if actual_paths != expected_paths:
        raise AssertionError(
            f"{label} upload paths must equal {sorted(expected_paths)!r}, "
            f"got {sorted(actual_paths)!r}"
        )
    for path in BENCHMARK_FORBIDDEN_UPLOAD_PATHS:
        if path in block:
            raise AssertionError(f"{label} must not upload unselected benchmark path {path!r}")


def assert_summary_fail_closed(job: str, *, label: str) -> None:
    for needle in [
        "uploaded_files = [",
        "missing uploaded artifact",
        "expected {expected_rows} selected rows",
        "expected {expected_rows} pass rows",
        "missing manifest {key}",
        "selected_targets={len(targets)}",
        "total_selected_rows={total_rows}",
        "total_pass_rows={total_pass_rows}",
        '"source_commit", "source_branch", "platform"',
    ]:
        assert_contains(job, needle, label=label)


def assert_linux_guard_runs_outside_validated_lane(text: str) -> None:
    build_job = job_block(text, "build-and-test", label="linux")
    freshness_job = job_block(text, "generated-report-freshness", label="linux")
    guard_step = "Run selected comparison workflow guard"
    guard_command = "python3 tests/test_selected_comparison_workflow.py"

    assert_contains(build_job, guard_step, label="linux build-and-test")
    assert_contains(build_job, guard_command, label="linux build-and-test")
    if guard_step in freshness_job or guard_command in freshness_job:
        raise AssertionError("linux generated-report-freshness must not host its own guard")


def assert_no_report_freshness_lane(text: str, *, label: str) -> None:
    try:
        selected_job = job_block(text, "selected-comparison-freshness", label=label)
    except AssertionError:
        selected_job = ""
    searchable = text.replace(selected_job, "", 1)
    for needle in WINDOWS_FORBIDDEN_SELECTED_FRESHNESS:
        if needle in searchable:
            raise AssertionError(
                f"{label} must not run or upload selected report freshness {needle!r}"
            )


def assert_windows_selected_cholesky_lane(text: str) -> None:
    job = job_block(text, "selected-comparison-freshness", label="windows")
    for required in (
        "SPARSE_SELECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
        "SPARSE_SELECTED_SOURCE_BRANCH: ${{ github.head_ref || github.ref_name }}",
        "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
    ):
        assert_contains(job, required, label="windows selected cholesky")
    assert_contains(job, "timeout-minutes: 20", label="windows selected cholesky")
    assert_contains(job, "python scripts/run_external_comparison.py", label="windows selected cholesky")
    assert_contains(job, "--target cholesky-spd-tridiag-5", label="windows selected cholesky")
    assert_contains(job, "--probe-build-system cmake", label="windows selected cholesky")
    assert_contains(
        job,
        "--library build/Release/sparse_lu_ortho.lib",
        label="windows selected cholesky",
    )
    assert_contains(
        job,
        "python scripts/normalize_report_index.py --family comparison --require-generated "
        "comparison --check-freshness --selected-target cholesky-spd-tridiag-5",
        label="windows selected cholesky",
    )
    block = assert_upload_fail_closed(
        job,
        WINDOWS_SELECTED_CHOLESKY_ARTIFACT,
        label="windows selected cholesky upload",
    )
    if "build/comparison/**" in block:
        raise AssertionError("windows selected cholesky upload must not use broad paths")
    for path in WINDOWS_SELECTED_CHOLESKY_FILES:
        assert_contains(block, path, label="windows selected cholesky upload")
    paths = upload_path_entries(block, label="windows selected cholesky upload")
    if paths != list(WINDOWS_SELECTED_CHOLESKY_FILES):
        raise AssertionError(
            "windows selected cholesky upload paths must match exact six-file contract"
        )


def assert_windows_selected_qr_incompatible_lane(text: str) -> str:
    job = job_block(text, WINDOWS_QR_INCOMPATIBLE_JOB, label="windows")
    for required in (
        "SPARSE_SELECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
        "SPARSE_SELECTED_SOURCE_BRANCH: ${{ github.head_ref || github.ref_name }}",
        "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
    ):
        assert_contains(job, required, label="windows selected qr incompatible")
    assert_contains(job, "timeout-minutes: 20", label="windows selected qr incompatible")
    assert_contains(
        job,
        "Configure selected QR incompatible comparison library",
        label="windows selected qr incompatible",
    )
    assert_contains(
        job,
        "Build selected QR incompatible comparison library",
        label="windows selected qr incompatible",
    )
    for needle in (
        WINDOWS_QR_INCOMPATIBLE_GENERATOR,
        WINDOWS_QR_INCOMPATIBLE_FRESHNESS,
        "--probe-build-system cmake",
        "--library build/Release/sparse_lu_ortho.lib",
    ):
        assert_contains(job, needle, label="windows selected qr incompatible")
    block = assert_upload_fail_closed(
        job,
        WINDOWS_QR_INCOMPATIBLE_ARTIFACT,
        label="windows selected qr incompatible upload",
    )
    if "build/comparison/**" in block or "build/comparison/\n" in block:
        raise AssertionError("windows selected qr incompatible upload must not use broad paths")
    for path in WINDOWS_QR_INCOMPATIBLE_FILES:
        assert_contains(block, path, label="windows selected qr incompatible upload")
    paths = upload_path_entries(block, label="windows selected qr incompatible upload")
    if paths != WINDOWS_QR_INCOMPATIBLE_FILES:
        raise AssertionError(
            "windows selected qr incompatible upload paths must match exact six-file contract"
        )
    return job


def assert_windows_qr_incompatible_has_no_unowned_surface(text: str) -> None:
    owned_job = assert_windows_selected_qr_incompatible_lane(text)
    searchable = text.replace(owned_job, "", 1)
    forbidden = [
        f"--target {WINDOWS_QR_INCOMPATIBLE_TARGET}",
        f"--target={WINDOWS_QR_INCOMPATIBLE_TARGET}",
        f"--selected-target {WINDOWS_QR_INCOMPATIBLE_TARGET}",
        f"--selected-target={WINDOWS_QR_INCOMPATIBLE_TARGET}",
        WINDOWS_QR_INCOMPATIBLE_ARTIFACT,
        *WINDOWS_QR_INCOMPATIBLE_FILES,
        WINDOWS_QR_INCOMPATIBLE_TARGET,
        WINDOWS_QR_INCOMPATIBLE_SUBFAMILY,
    ]
    for needle in forbidden:
        if needle in searchable:
            raise AssertionError(
                "windows QR incompatible must remain bounded to owned job; unexpected "
                f"{needle!r}"
            )


def assert_windows_workflow_contract(text: str) -> None:
    build_job = job_block(text, "build-and-test", label="windows")
    install_job = job_block(text, "install-and-downstream", label="windows")
    assert_contains(
        build_job,
        "Run enforced reviewed CMake configure path",
        label="windows build-and-test",
    )
    assert_contains(
        install_job,
        "Run reviewed CMake install/downstream validation proof",
        label="windows install-and-downstream",
    )
    assert_contains(
        text,
        "Sprint 190 promotes one bounded selected Cholesky comparison",
        label="windows workflow",
    )
    assert_contains(
        text,
        "generated report freshness",
        label="windows workflow",
    )


def assert_only_owned_selected_manifest_platforms() -> None:
    for row in selected_report_targets(SELECTED_TARGET_MANIFEST):
        platforms = split_manifest_values(row["workflow_platforms"])
        if "windows" in platforms:
            if row["target_id"] == "SRT-COMP-CHOLESKY-SPD-TRIDIAG-5":
                assert row["support_tier"] == "hosted_selected"
                assert row["workflow_artifact"].split(";")[-1] == "sprint190-windows-selected-comparison-cholesky"
                continue
            if row["target_id"] == "SRT-COMP-QR-INCOMPATIBLE-LS":
                assert row["support_tier"] == "hosted_selected"
                assert row["workflow_artifact"].split(";")[-1] == WINDOWS_QR_INCOMPATIBLE_ARTIFACT
                continue
            raise AssertionError(
                "selected_report_targets.tsv may list windows only for owned "
                f"selected comparison freshness: {row['target_id']}"
            )


def assert_windows_deferral_record(path: Path = WINDOWS_DEFERRAL_RECORD) -> None:
    try:
        text = read_text(path)
    except FileNotFoundError as exc:
        raise AssertionError(f"windows deferral record missing file: {path}") from exc
    for needle in WINDOWS_DEFERRAL_REQUIRED_TEXT:
        assert_contains(text, needle, label="windows deferral record")


def test_linux_selected_oracle_lane() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "generated-report-freshness", "oracle")
    artifact_name = workflow_artifact_name(row, "linux")

    assert_contains(job, "Linux reviewed hosted oracle/comparison freshness", label="linux")
    assert_contains(job, "Run reviewed hosted oracle freshness", label="linux")
    assert_contains(job, row["generator_command"], label="linux")
    block = assert_upload_fail_closed(job, artifact_name, label="linux oracle upload")
    for path in ORACLE_UPLOAD_PATHS:
        assert_contains(block, path, label="linux oracle upload")
    if "build/corpus/**" in block or "build/report-index/**" in block:
        raise AssertionError("linux oracle upload must not use broad generated-report paths")


def test_linux_selected_comparison_lane() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")

    assert_contains(job, "Run reviewed hosted selected comparison freshness", label="linux")
    assert_linux_guard_runs_outside_validated_lane(text)
    assert_contains(job, "make report-index-comparison-freshness", label="linux")
    assert_selected_cholesky_target_present(rows, label="linux")
    assert_selected_targets(job, rows, label="linux")
    assert_comparison_upload_paths(
        job,
        rows,
        artifact_name,
        label="linux selected comparison upload",
    )
    assert_summary_fail_closed(job, label="linux")


def test_linux_selected_performance_lane() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    selected_artifact = split_manifest_values(row["expected_row_ids"])[0]
    selected_path = row["artifact_pattern"]

    assert_contains(job, "Linux reviewed hosted selected performance freshness", label="linux")
    assert_contains(job, "timeout-minutes: 10", label="linux")
    assert_contains(job, "BENCH_CANONICAL_REPORT_LABEL: sprint-168-hosted-performance", label="linux")
    assert_contains(job, "SPARSE_CANONICAL_SUPPORT_TIER: hosted_selected", label="linux")
    assert_contains(
        job,
        "SPARSE_CANONICAL_CLAIM_BOUNDARY: hosted_selected_threshold_free",
        label="linux",
    )
    assert_contains(job, "Run reviewed hosted selected performance report", label="linux")
    assert_contains(job, "make bench-canonical-report", label="linux")
    assert_contains(job, "check_bench_canonical_freshness.py", label="linux")
    assert_contains(job, "--mode hosted", label="linux")
    assert_contains(job, f'row["artifact"] == "{selected_artifact}"', label="linux")
    assert_contains(job, selected_path, label="linux")
    assert_contains(job, "uploaded_paths=", label="linux")
    for path in [
        "build/bench-reports/canonical/bench_refactor_csc.csv,",
        "build/bench-reports/canonical/index.tsv,",
        "build/bench-reports/canonical/manifest.txt",
    ]:
        assert_contains(job, path, label="linux")
    assert_performance_upload_paths(
        job,
        row,
        artifact_name,
        label="linux performance upload",
    )


def test_macos_selected_performance_lane() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    row = single_row(MACOS_WORKFLOW, "selected-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "macos")
    selected_artifact = split_manifest_values(row["expected_row_ids"])[0]
    selected_path = row["artifact_pattern"]

    assert_contains(job, "macOS reviewed hosted selected performance freshness", label="macos")
    assert_contains(job, "timeout-minutes: 10", label="macos")
    assert_contains(
        job,
        "BENCH_CANONICAL_REPORT_LABEL: sprint202-macos-hosted-performance",
        label="macos",
    )
    assert_contains(job, "SPARSE_CANONICAL_SUPPORT_TIER: hosted_selected", label="macos")
    assert_contains(
        job,
        "SPARSE_CANONICAL_CLAIM_BOUNDARY: hosted_selected_threshold_free",
        label="macos",
    )
    assert_contains(
        job,
        "SPARSE_CANONICAL_RUNNER_CONTEXT: github-actions-macos-latest",
        label="macos",
    )
    assert_contains(job, "sysctl -n machdep.cpu.brand_string", label="macos")
    assert_contains(job, "Run reviewed hosted selected performance report", label="macos")
    assert_contains(job, "make bench-canonical-report", label="macos")
    assert_contains(job, "check_bench_canonical_freshness.py", label="macos")
    assert_contains(job, "--mode hosted", label="macos")
    assert_contains(job, f'row["artifact"] == "{selected_artifact}"', label="macos")
    assert_contains(job, selected_path, label="macos")
    assert_contains(job, "uploaded_paths=", label="macos")
    assert_contains(job, "sprint202-macos-performance-summary", label="macos")
    for non_claim in [
        "timing threshold",
        "portable performance",
        "broad benchmark-family",
        "Windows selected benchmark",
        "state-of-the-art sparse linear algebra claim",
    ]:
        assert_contains(job, non_claim, label="macos")
    for path in [
        "build/bench-reports/canonical/bench_refactor_csc.csv,",
        "build/bench-reports/canonical/index.tsv,",
        "build/bench-reports/canonical/manifest.txt",
    ]:
        assert_contains(job, path, label="macos")
    assert_performance_upload_paths(
        job,
        row,
        artifact_name,
        label="macos performance upload",
    )


def test_macos_selected_comparison_lane() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-comparison-freshness", label="macos")
    rows = comparison_rows(MACOS_WORKFLOW, "selected-comparison-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "macos")

    assert_contains(job, "macOS reviewed selected comparison freshness", label="macos")
    assert_contains(job, "Run reviewed selected comparison freshness", label="macos")
    assert_contains(job, "make report-index-comparison-freshness", label="macos")
    assert_selected_cholesky_target_present(rows, label="macos")
    assert_selected_targets(job, rows, label="macos")
    assert_comparison_upload_paths(
        job,
        rows,
        artifact_name,
        label="macos selected comparison upload",
    )
    assert_summary_fail_closed(job, label="macos")
    for non_claim in [
        "Windows report freshness",
        "external-library parity",
        "package/ABI support",
        "performance superiority",
        "state-of-the-art status",
    ]:
        assert_contains(text, non_claim, label="macos")


def test_windows_report_freshness_keeps_bounded_selected_targets() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    assert_windows_workflow_contract(text)
    assert_windows_selected_cholesky_lane(text)
    assert_windows_selected_qr_incompatible_lane(text)
    assert_windows_qr_incompatible_has_no_unowned_surface(text)
    assert_no_report_freshness_lane(text, label="windows")
    assert_only_owned_selected_manifest_platforms()
    assert_windows_deferral_record()
    assert_contains(text, "Windows does not claim Makefile parity", label="windows")
    assert_contains(text, "package-manager support", label="windows")


def test_windows_drift_selected_command_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text + "\n# drift\nrun: make report-index-comparison-freshness\n"
    assert_raises_with(
        lambda: assert_no_report_freshness_lane(drifted, label="windows"),
        "windows must not run or upload selected report freshness "
        "'report-index-comparison-freshness'",
    )


def test_windows_drift_selected_artifact_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text + "\n# drift\nname: sprint175-macos-selected-comparison-freshness\n"
    assert_raises_with(
        lambda: assert_no_report_freshness_lane(drifted, label="windows"),
        "windows must not run or upload selected report freshness "
        "'sprint175-macos-selected-comparison-freshness'",
    )


def test_windows_selected_cholesky_missing_timeout_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    job = job_block(text, "selected-comparison-freshness", label="windows")
    drifted_job = job.replace("    timeout-minutes: 20\n", "", 1)
    assert drifted_job != job, "Cholesky timeout mutation did not change its job"
    drifted = text.replace(job, drifted_job, 1)
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky missing 'timeout-minutes: 20'",
    )


def test_windows_selected_cholesky_wrong_source_checkout_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    job = job_block(text, "selected-comparison-freshness", label="windows")
    for required in (
        "SPARSE_SELECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
        "SPARSE_SELECTED_SOURCE_BRANCH: ${{ github.head_ref || github.ref_name }}",
        "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
    ):
        drifted_job = job.replace(
            required,
            required.replace("github.event.pull_request.head.sha", "github.sha").replace(
                "github.head_ref", "github.ref_name"
            ),
            1,
        )
        drifted = text.replace(job, drifted_job, 1)
        assert_raises_with(
            lambda: assert_windows_selected_cholesky_lane(drifted),
            f"windows selected cholesky missing {required!r}",
        )


def test_windows_selected_cholesky_wrong_target_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace("--target cholesky-spd-tridiag-5", "--target qr-minnorm", 1)
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky missing '--target cholesky-spd-tridiag-5'",
    )


def test_windows_selected_cholesky_missing_freshness_target_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(" --selected-target cholesky-spd-tridiag-5", "", 1)
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky missing "
        "'python scripts/normalize_report_index.py --family comparison",
    )


def test_windows_selected_cholesky_wrong_artifact_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        f"          name: {WINDOWS_SELECTED_CHOLESKY_ARTIFACT}",
        "          name: sprint175-macos-selected-comparison-freshness",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky upload missing upload artifact name",
    )


def test_windows_selected_cholesky_broad_upload_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "            build/comparison/cholesky_spd_tridiag_5/project_observations.tsv",
        "            build/comparison/**",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky upload must not use broad paths",
    )


def test_windows_selected_cholesky_missing_required_file_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "            build/comparison/cholesky_spd_tridiag_5/manifest.tsv\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky upload missing "
        "'build/comparison/cholesky_spd_tridiag_5/manifest.tsv'",
    )


def test_windows_selected_cholesky_extra_upload_file_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    anchor = "            build/comparison/cholesky_spd_tridiag_5/manifest.tsv\n"
    drifted = text.replace(
        anchor,
        anchor + "            build/comparison/cholesky_spd_tridiag_5/debug.log\n",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky upload paths must match exact six-file contract",
    )


def test_windows_selected_cholesky_duplicate_upload_file_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    anchor = "            build/comparison/cholesky_spd_tridiag_5/manifest.tsv\n"
    drifted = text.replace(anchor, anchor + anchor, 1)
    assert_raises_with(
        lambda: assert_windows_selected_cholesky_lane(drifted),
        "windows selected cholesky upload paths must match exact six-file contract",
    )


def test_windows_qr_incompatible_target_drift_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = (
        text
        + "\n# drift\n"
        + "run: python scripts/run_external_comparison.py --target qr-incompatible-ls\n"
    )
    assert_raises_with(
        lambda: assert_windows_qr_incompatible_has_no_unowned_surface(drifted),
        "windows QR incompatible must remain bounded to owned job; unexpected "
        "'--target qr-incompatible-ls'",
    )


def test_windows_qr_incompatible_freshness_target_drift_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = (
        text
        + "\n# drift\n"
        + "run: python scripts/normalize_report_index.py --selected-target "
        + "qr-incompatible-ls\n"
    )
    assert_raises_with(
        lambda: assert_windows_qr_incompatible_has_no_unowned_surface(drifted),
        "windows QR incompatible must remain bounded to owned job; unexpected "
        "'--selected-target qr-incompatible-ls'",
    )


def test_windows_qr_incompatible_hosted_requirement_cannot_be_removed() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(" --require-hosted-selected\n", "\n", 1)
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        "windows selected qr incompatible missing",
    )


def test_windows_qr_incompatible_equals_target_drift_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = (
        text
        + "\n# drift\n"
        + "run: python scripts/run_external_comparison.py --target=qr-incompatible-ls\n"
    )
    assert_raises_with(
        lambda: assert_windows_qr_incompatible_has_no_unowned_surface(drifted),
        "windows QR incompatible must remain bounded to owned job; unexpected "
        "'--target=qr-incompatible-ls'",
    )


def test_windows_qr_incompatible_subfamily_drift_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text + "\n# drift\n" + "path: build/comparison/qr_incompatible_ls\n"
    assert_raises_with(
        lambda: assert_windows_qr_incompatible_has_no_unowned_surface(drifted),
        "windows QR incompatible must remain bounded to owned job; unexpected "
        "'qr_incompatible_ls'",
    )


def test_windows_qr_incompatible_artifact_upload_drift_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = (
        text
        + "\n# drift\n"
        + "path: build/comparison/qr_incompatible_ls/project_observations.tsv\n"
    )
    assert_raises_with(
        lambda: assert_windows_qr_incompatible_has_no_unowned_surface(drifted),
        "windows QR incompatible must remain bounded to owned job; unexpected "
        "'build/comparison/qr_incompatible_ls/project_observations.tsv'",
    )


def test_windows_qr_incompatible_missing_job_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    job = job_block(text, WINDOWS_QR_INCOMPATIBLE_JOB, label="windows")
    drifted = text.replace(job, "", 1)
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        f"windows missing job '{WINDOWS_QR_INCOMPATIBLE_JOB}'",
    )


def test_windows_qr_incompatible_source_provenance_drift_fails() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    job = job_block(text, WINDOWS_QR_INCOMPATIBLE_JOB, label="windows")
    for token in (
        "SPARSE_SELECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
        "SPARSE_SELECTED_SOURCE_BRANCH: ${{ github.head_ref || github.ref_name }}",
        "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
    ):
        drifted = text.replace(job, job.replace(token, "wrong-source", 1), 1)
        assert_raises_with(
            lambda: assert_windows_selected_qr_incompatible_lane(drifted),
            "windows selected qr incompatible missing",
        )


def test_windows_qr_incompatible_wrong_artifact_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        f"          name: {WINDOWS_QR_INCOMPATIBLE_ARTIFACT}",
        "          name: sprint203-windows-selected-comparison-qr-incompatible",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        "windows selected qr incompatible upload missing upload artifact name",
    )


def test_windows_qr_incompatible_broad_upload_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "            build/comparison/qr_incompatible_ls/project_observations.tsv",
        "            build/comparison/**",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        "windows selected qr incompatible upload must not use broad paths",
    )


def test_windows_qr_incompatible_missing_required_file_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "            build/comparison/qr_incompatible_ls/manifest.tsv\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        "windows selected qr incompatible upload missing "
        "'build/comparison/qr_incompatible_ls/manifest.tsv'",
    )


def test_windows_qr_incompatible_extra_or_duplicate_upload_fails() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    anchor = "            build/comparison/qr_incompatible_ls/manifest.tsv\n"
    for extra in (
        "            build/comparison/qr_incompatible_ls/debug.log\n",
        anchor,
    ):
        drifted = text.replace(anchor, anchor + extra, 1)
        assert_raises_with(
            lambda: assert_windows_selected_qr_incompatible_lane(drifted),
            "upload paths must match exact six-file contract",
        )


def test_windows_qr_incompatible_renamed_upload_fails() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "build/comparison/qr_incompatible_ls/summary.md",
        "build/comparison/qr_incompatible_ls/renamed-summary.md",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_selected_qr_incompatible_lane(drifted),
        "upload missing 'build/comparison/qr_incompatible_ls/summary.md'",
    )


def test_windows_qr_incompatible_noncontract_path_forms_fail() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    expected = "build/comparison/qr_incompatible_ls/study.tsv"
    for replacement in (
        r"D:\a\repo\build\comparison\qr_incompatible_ls\study.tsv",
        r"build\comparison\qr_incompatible_ls\study.tsv",
        r"build/comparison\qr_incompatible_ls/study.tsv",
        "build/comparison/qr_incompatible_ls_extra/study.tsv",
        "build/comparison/qr_incompatible_ls/study.tsv.bak",
    ):
        drifted = text.replace("            " + expected + "\n", "            " + replacement + "\n", 1)
        assert drifted != text, expected
        assert_raises_with(
            lambda: assert_windows_selected_qr_incompatible_lane(drifted),
            (
                "upload paths must match exact six-file contract"
                if expected in replacement
                else "upload missing 'build/comparison/qr_incompatible_ls/study.tsv'"
            ),
        )


def test_windows_deferral_record_missing_blocker_fails_clearly() -> None:
    original = read_text(WINDOWS_DEFERRAL_RECORD)
    drifted = original.replace("no Windows-native canonical benchmark report generator", "")
    assert_raises_with(
        lambda: [
            assert_contains(drifted, needle, label="windows deferral record")
            for needle in WINDOWS_DEFERRAL_REQUIRED_TEXT
        ],
        "windows deferral record missing "
        "'no Windows-native canonical benchmark report generator'",
    )


def test_windows_deferral_record_missing_file_fails_clearly() -> None:
    missing_path = WINDOWS_DEFERRAL_RECORD.with_name("missing-windows-deferral.md")
    assert_raises_with(
        lambda: assert_windows_deferral_record(missing_path),
        f"windows deferral record missing file: {missing_path}",
    )


def test_windows_workflow_missing_reviewed_job_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    job = job_block(text, "install-and-downstream", label="windows")
    drifted = text.replace(job, "", 1)
    assert_raises_with(
        lambda: assert_windows_workflow_contract(drifted),
        "windows missing job 'install-and-downstream'",
    )


def test_windows_workflow_missing_deferral_comment_fails_clearly() -> None:
    text = read_text(WINDOWS_WORKFLOW)
    drifted = text.replace(
        "# parity. Sprint 190 promotes one bounded selected Cholesky comparison\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_windows_workflow_contract(drifted),
        "windows workflow missing 'Sprint 190 promotes one bounded selected Cholesky comparison'",
    )


def test_workflow_drift_missing_job_fails_clearly() -> None:
    text = "jobs:\n  build-and-test:\n    steps: []\n"
    assert_raises_with(
        lambda: job_block(text, "generated-report-freshness", label="linux"),
        "linux missing job 'generated-report-freshness'",
    )


def test_workflow_drift_wrong_upload_artifact_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")
    drifted = job.replace(
        f"          name: {artifact_name}",
        "          name: drifted-selected-comparison-freshness",
        1,
    )
    assert_raises_with(
        lambda: assert_upload_fail_closed(
            drifted,
            artifact_name,
            label="linux selected comparison upload",
        ),
        "linux selected comparison upload missing upload artifact name",
    )


def test_workflow_drift_missing_fail_closed_setting_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")
    block = upload_block(job, artifact_name, label="linux selected comparison upload")
    drifted_block = block.replace("          if-no-files-found: error\n", "", 1)
    drifted = job.replace(block, drifted_block, 1)
    assert_raises_with(
        lambda: assert_upload_fail_closed(
            drifted,
            artifact_name,
            label="linux selected comparison upload",
        ),
        "linux selected comparison upload missing 'if-no-files-found: error'",
    )


def test_workflow_drift_broad_comparison_upload_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")
    drifted = job.replace(
        "            build/comparison/qr_minnorm/project_observations.tsv",
        "            build/comparison/**",
        1,
    )
    assert_raises_with(
        lambda: assert_comparison_upload_paths(
            drifted,
            rows,
            artifact_name,
            label="linux selected comparison upload",
        ),
        "linux selected comparison upload must not use a broad comparison upload path",
    )


def test_workflow_drift_missing_required_upload_file_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")
    drifted = job.replace(
        "            build/comparison/qr_minnorm/project_observations.tsv\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_comparison_upload_paths(
            drifted,
            rows,
            artifact_name,
            label="linux selected comparison upload",
        ),
        "linux selected comparison upload missing "
        "'build/comparison/qr_minnorm/project_observations.tsv'",
    )


def test_workflow_drift_missing_cholesky_upload_file_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "generated-report-freshness", label="linux")
    rows = comparison_rows(LINUX_WORKFLOW, "generated-report-freshness")
    artifact_name = shared_workflow_artifact_name(rows, "linux")
    drifted = job.replace(
        "            build/comparison/cholesky_spd_tridiag_5/study.tsv\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_comparison_upload_paths(
            drifted,
            rows,
            artifact_name,
            label="linux selected comparison upload",
        ),
        "linux selected comparison upload missing "
        "'build/comparison/cholesky_spd_tridiag_5/study.tsv'",
    )


def test_performance_workflow_missing_timeout_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    drifted = job.replace("    timeout-minutes: 10\n", "", 1)
    assert_raises_with(
        lambda: assert_contains(drifted, "timeout-minutes: 10", label="linux"),
        "linux missing 'timeout-minutes: 10'",
    )


def test_performance_workflow_wrong_upload_artifact_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    drifted = job.replace(
        f"          name: {artifact_name}",
        "          name: broad-performance-freshness",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="linux performance upload",
        ),
        "linux performance upload missing upload artifact name",
    )


def test_performance_workflow_broad_upload_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    drifted = job.replace(
        "            build/bench-reports/canonical/bench_refactor_csc.csv",
        "            build/bench-reports/canonical/**",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="linux performance upload",
        ),
        "linux performance upload must not use broad benchmark upload paths",
    )


def test_performance_workflow_unselected_upload_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    drifted = job.replace(
        "            build/bench-reports/canonical/bench_refactor_csc.csv\n",
        "            build/bench-reports/canonical/bench_refactor_csc.csv\n"
        "            build/bench-reports/canonical/bench_chol_csc.csv\n",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="linux performance upload",
        ),
        "linux performance upload upload paths must equal",
    )


def test_performance_workflow_missing_retention_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    drifted = job.replace("          retention-days: 7\n", "", 1)
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="linux performance upload",
        ),
        "linux performance upload missing 'retention-days: 7'",
    )


def test_performance_workflow_missing_required_upload_file_fails_clearly() -> None:
    text = read_text(LINUX_WORKFLOW)
    job = job_block(text, "hosted-performance-freshness", label="linux")
    row = single_row(LINUX_WORKFLOW, "hosted-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "linux")
    drifted = job.replace(
        "            build/bench-reports/canonical/manifest.txt\n",
        "",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="linux performance upload",
        ),
        "linux performance upload upload paths must equal",
    )


def test_macos_performance_workflow_unselected_upload_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    row = single_row(MACOS_WORKFLOW, "selected-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "macos")
    drifted = job.replace(
        "            build/bench-reports/canonical/bench_refactor_csc.csv\n",
        "            build/bench-reports/canonical/bench_refactor_csc.csv\n"
        "            build/bench-reports/canonical/bench_eigs_reuse.csv\n",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="macos performance upload",
        ),
        "macos performance upload upload paths must equal",
    )


def test_macos_performance_workflow_extra_upload_path_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    row = single_row(MACOS_WORKFLOW, "selected-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "macos")
    drifted = job.replace(
        "            build/bench-reports/canonical/manifest.txt\n",
        "            build/bench-reports/canonical/manifest.txt\n"
        "            build/bench-reports/canonical/extra-local-report.csv\n",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="macos performance upload",
        ),
        "macos performance upload upload paths must equal",
    )


def test_macos_performance_workflow_missing_job_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    drifted = text.replace(job, "", 1)
    assert_raises_with(
        lambda: job_block(drifted, "selected-performance-freshness", label="macos"),
        "macos missing job 'selected-performance-freshness'",
    )


def test_macos_performance_workflow_wrong_runner_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    drifted = job.replace("    runs-on: macos-latest\n", "    runs-on: ubuntu-latest\n", 1)
    assert_raises_with(
        lambda: assert_contains(drifted, "runs-on: macos-latest", label="macos"),
        "macos missing 'runs-on: macos-latest'",
    )


def test_macos_performance_workflow_missing_generation_step_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    drifted = job.replace("        run: make bench-canonical-report\n", "", 1)
    assert_raises_with(
        lambda: assert_contains(drifted, "run: make bench-canonical-report", label="macos"),
        "macos missing 'run: make bench-canonical-report'",
    )


def test_macos_performance_workflow_missing_checker_mode_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    drifted = job.replace(" --mode hosted", " --mode local", 1)
    assert_raises_with(
        lambda: assert_contains(drifted, "--mode hosted", label="macos"),
        "macos missing '--mode hosted'",
    )


def test_macos_performance_workflow_wrong_upload_path_fails_clearly() -> None:
    text = read_text(MACOS_WORKFLOW)
    job = job_block(text, "selected-performance-freshness", label="macos")
    row = single_row(MACOS_WORKFLOW, "selected-performance-freshness", "benchmark")
    artifact_name = workflow_artifact_name(row, "macos")
    drifted = job.replace(
        "            build/bench-reports/canonical/bench_refactor_csc.csv\n",
        "            build/bench-reports/canonical/bench_chol_csc.csv\n",
        1,
    )
    assert_raises_with(
        lambda: assert_performance_upload_paths(
            drifted,
            row,
            artifact_name,
            label="macos performance upload",
        ),
        "macos performance upload upload paths must equal",
    )


def test_macos_performance_manifest_missing_platform_fails_clearly() -> None:
    row = dict(single_row(MACOS_WORKFLOW, "selected-performance-freshness", "benchmark"))
    row["workflow_platforms"] = "linux;windows"
    assert_raises_with(
        lambda: workflow_artifact_name(row, "macos"),
        "missing workflow platform 'macos'",
    )


def main() -> int:
    test_linux_selected_oracle_lane()
    test_linux_selected_comparison_lane()
    test_linux_selected_performance_lane()
    test_macos_selected_performance_lane()
    test_macos_selected_comparison_lane()
    test_windows_report_freshness_keeps_bounded_selected_targets()
    test_windows_drift_selected_command_fails_clearly()
    test_windows_drift_selected_artifact_fails_clearly()
    test_windows_selected_cholesky_missing_timeout_fails_clearly()
    test_windows_selected_cholesky_wrong_source_checkout_fails_clearly()
    test_windows_selected_cholesky_wrong_target_fails_clearly()
    test_windows_selected_cholesky_missing_freshness_target_fails_clearly()
    test_windows_selected_cholesky_wrong_artifact_fails_clearly()
    test_windows_selected_cholesky_broad_upload_fails_clearly()
    test_windows_selected_cholesky_missing_required_file_fails_clearly()
    test_windows_selected_cholesky_extra_upload_file_fails_clearly()
    test_windows_selected_cholesky_duplicate_upload_file_fails_clearly()
    test_windows_qr_incompatible_target_drift_fails_clearly()
    test_windows_qr_incompatible_freshness_target_drift_fails_clearly()
    test_windows_qr_incompatible_hosted_requirement_cannot_be_removed()
    test_windows_qr_incompatible_equals_target_drift_fails_clearly()
    test_windows_qr_incompatible_subfamily_drift_fails_clearly()
    test_windows_qr_incompatible_artifact_upload_drift_fails_clearly()
    test_windows_qr_incompatible_missing_job_fails_clearly()
    test_windows_qr_incompatible_source_provenance_drift_fails()
    test_windows_qr_incompatible_wrong_artifact_fails_clearly()
    test_windows_qr_incompatible_broad_upload_fails_clearly()
    test_windows_qr_incompatible_missing_required_file_fails_clearly()
    test_windows_qr_incompatible_extra_or_duplicate_upload_fails()
    test_windows_qr_incompatible_renamed_upload_fails()
    test_windows_qr_incompatible_noncontract_path_forms_fail()
    test_windows_deferral_record_missing_blocker_fails_clearly()
    test_windows_deferral_record_missing_file_fails_clearly()
    test_windows_workflow_missing_reviewed_job_fails_clearly()
    test_windows_workflow_missing_deferral_comment_fails_clearly()
    test_workflow_drift_missing_job_fails_clearly()
    test_workflow_drift_wrong_upload_artifact_fails_clearly()
    test_workflow_drift_missing_fail_closed_setting_fails_clearly()
    test_workflow_drift_broad_comparison_upload_fails_clearly()
    test_workflow_drift_missing_required_upload_file_fails_clearly()
    test_workflow_drift_missing_cholesky_upload_file_fails_clearly()
    test_performance_workflow_missing_timeout_fails_clearly()
    test_performance_workflow_wrong_upload_artifact_fails_clearly()
    test_performance_workflow_broad_upload_fails_clearly()
    test_performance_workflow_unselected_upload_fails_clearly()
    test_performance_workflow_missing_retention_fails_clearly()
    test_performance_workflow_missing_required_upload_file_fails_clearly()
    test_macos_performance_workflow_unselected_upload_fails_clearly()
    test_macos_performance_workflow_extra_upload_path_fails_clearly()
    test_macos_performance_workflow_missing_job_fails_clearly()
    test_macos_performance_workflow_wrong_runner_fails_clearly()
    test_macos_performance_workflow_missing_generation_step_fails_clearly()
    test_macos_performance_workflow_missing_checker_mode_fails_clearly()
    test_macos_performance_workflow_wrong_upload_path_fails_clearly()
    test_macos_performance_manifest_missing_platform_fails_clearly()
    print("test-selected-comparison-workflow: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
