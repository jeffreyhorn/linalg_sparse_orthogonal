#!/usr/bin/env python3
"""Guard Sprint 230 focused MINRES contract registration and hosted selectors."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"
CMAKE = ROOT / "CMakeLists.txt"
MINRES = ROOT / "tests" / "test_minres.c"
ITERATIVE = ROOT / "tests" / "test_iterative.c"
STAGNATION = ROOT / "tests" / "test_stagnation.c"
WORKFLOWS = (
    ROOT / ".github" / "workflows" / "ci.yml",
    ROOT / ".github" / "workflows" / "macos-ci.yml",
    ROOT / ".github" / "workflows" / "windows-ci.yml",
)


def require_contains(text: str, needle: str, *, owner: Path) -> None:
    if needle not in text:
        raise AssertionError(f"{owner.relative_to(ROOT)} missing: {needle}")


def require_job(source: str, name: str, *, owner: Path) -> str:
    pattern = re.compile(
        rf"^  {re.escape(name)}:\n.*?(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(source)
    if not match:
        raise AssertionError(f"{owner.relative_to(ROOT)} missing job: {name}")
    return match.group(0)


def main() -> None:
    makefile = MAKEFILE.read_text(encoding="utf-8")
    cmake = CMAKE.read_text(encoding="utf-8")

    for needle in (
        ".PHONY: minres-contract-gate",
        "minres-contract-gate: $(BUILDDIR)/test_minres",
        "$(BUILDDIR)/test_iterative",
        "$(BUILDDIR)/test_stagnation",
        "python3 tests/test_minres_contract_gate_registration.py",
        "$(BUILDDIR)/test_minres: $(TESTDIR)/test_minres.c $(TESTDIR)/test_minres_contract_helpers.h $(TESTDIR)/test_minres_breakdown_helpers.h $(TESTDIR)/test_minres_initialization_helpers.h $(TESTDIR)/test_minres_recurrence_helpers.h $(TESTDIR)/test_minres_handle_reuse_helpers.h $(TESTDIR)/test_minres_lifecycle_helpers.h",
        "$(BUILDDIR)/test_iterative: $(TESTDIR)/test_iterative.c $(TESTDIR)/test_cg_contract_helpers.h $(TESTDIR)/test_cg_scale_mf_helpers.h $(TESTDIR)/test_iterative_handle_helpers.h",
    ):
        require_contains(makefile, needle, owner=MAKEFILE)

    expected_aliases = {
        "minres_contract_core": "test_minres",
        "minres_contract_handles": "test_iterative",
        "minres_contract_observability": "test_stagnation",
    }
    for name, executable in expected_aliases.items():
        require_contains(cmake, f"add_test(NAME {name} COMMAND {executable})", owner=CMAKE)
    require_contains(cmake, 'LABELS "minres_contract;', owner=CMAKE)
    require_contains(cmake, "TIMEOUT 120", owner=CMAKE)

    required_owner_tests = {
        MINRES: (
            "RUN_TEST(test_minres_day3_symmetric_contract_oracle);",
            "RUN_TEST(test_minres_day4_block_contract);",
            "RUN_TEST(test_minres_day7_recurrence_and_final_verification);",
            "RUN_TEST(test_minres_day8_handle_reuse_after_terminal_classes);",
            "RUN_TEST(test_minres_day10_block_aggregate_matches_independent_columns);",
            "RUN_TEST(test_minres_day10_callback_history_and_cancellation_lifecycle);",
            "RUN_TEST(test_minres_day10_one_shot_and_block_allocation_sweeps);",
            "RUN_TEST(test_minres_day10_nested_distinct_handle_reentrancy);",
        ),
        ITERATIVE: (
            "RUN_TEST(test_minres_public_handle_prepare_reuse_and_growth);",
            "RUN_TEST(test_minres_day9_prepare_capacity_growth_and_failure_recovery);",
            "RUN_TEST(test_minres_day9_underprepared_growth_and_dimension_alternation);",
            "RUN_TEST(test_minres_empty_handle_preflight_skips_owner_allocation);",
        ),
        STAGNATION: (
            "RUN_TEST(test_minres_stagnation_detected);",
            "RUN_TEST(test_minres_residual_history);",
            "RUN_TEST(test_minres_callback_invoked);",
            "RUN_TEST(test_minres_breakdown_singular);",
        ),
    }
    for owner, test_names in required_owner_tests.items():
        source = owner.read_text(encoding="utf-8")
        for test_name in test_names:
            require_contains(source, test_name, owner=owner)

    for workflow in WORKFLOWS:
        source = workflow.read_text(encoding="utf-8")
        minres_job = require_job(source, "minres-contract", owner=workflow)
        for needle in (
            "MINRES contract",
            "EXPECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
            "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
            "minres_contract",
            "minres_contract_core",
            "test_minres_contract_gate_registration.py",
            "--timeout 120",
        ):
            require_contains(minres_job, needle, owner=workflow)
        sha_comparison = (
            "$actual -ne $env:EXPECTED_SOURCE_SHA"
            if workflow.name == "windows-ci.yml"
            else 'test "$(git rev-parse HEAD)" = "$EXPECTED_SOURCE_SHA"'
        )
        require_contains(minres_job, sha_comparison, owner=workflow)

    print("minres-contract-gate-registration: passed")


if __name__ == "__main__":
    main()
