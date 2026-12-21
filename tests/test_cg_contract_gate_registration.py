#!/usr/bin/env python3
"""Guard Sprint 229 focused CG contract registration and hosted selectors."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAKEFILE = ROOT / "Makefile"
CMAKE = ROOT / "CMakeLists.txt"
CG = ROOT / "tests" / "test_cg_contract.c"
BLOCK = ROOT / "tests" / "test_block_solvers.c"
THREADS = ROOT / "tests" / "test_threads.c"
PUBLIC_HEADER = ROOT / "include" / "sparse_iterative.h"
WORKFLOWS = (
    ROOT / ".github" / "workflows" / "ci.yml",
    ROOT / ".github" / "workflows" / "macos-ci.yml",
    ROOT / ".github" / "workflows" / "windows-ci.yml",
)


def require_contains(text: str, needle: str, *, owner: Path) -> None:
    if needle not in text:
        raise AssertionError(f"{owner.relative_to(ROOT)} missing: {needle}")


def main() -> None:
    makefile = MAKEFILE.read_text(encoding="utf-8")
    cmake = CMAKE.read_text(encoding="utf-8")

    for needle in (
        ".PHONY: cg-contract-gate",
        "cg-contract-gate: $(BUILDDIR)/test_cg_contract",
        "$(BUILDDIR)/test_block_solvers",
        "$(BUILDDIR)/test_threads",
        "python3 tests/test_cg_contract_gate_registration.py",
        "$(BUILDDIR)/test_cg_contract: $(TESTDIR)/test_cg_contract.c $(TESTDIR)/test_iterative_shared_helpers.h $(TESTDIR)/test_cg_contract_helpers.h $(TESTDIR)/test_cg_scale_mf_helpers.h $(TESTDIR)/test_cg_handle_helpers.h",
        "$(BUILDDIR)/test_block_solvers: $(TESTDIR)/test_block_solvers.c $(TESTDIR)/test_cg_block_contract_helpers.h",
    ):
        require_contains(makefile, needle, owner=MAKEFILE)

    require_contains(
        makefile,
        "iterative-allocation-failure-gate: $(BUILDDIR)/test_iterative $(BUILDDIR)/test_cg_contract\n"
        '\t@echo "=== Running iterative allocation-failure regression gate ==="\n'
        "\t@$(BUILDDIR)/test_iterative\n"
        "\t@$(BUILDDIR)/test_cg_contract\n",
        owner=MAKEFILE,
    )
    for name in ("test_iterative", "test_cg_contract"):
        require_contains(
            cmake,
            f'set_tests_properties({name} PROPERTIES LABELS "iterative;allocation_failure")',
            owner=CMAKE,
        )

    for name in (
        "cg_contract_iterative",
        "cg_contract_block",
        "cg_contract_threads",
    ):
        require_contains(cmake, f"NAME {name}", owner=CMAKE)
    require_contains(cmake, "NAME cg_contract_iterative COMMAND test_cg_contract", owner=CMAKE)
    require_contains(cmake, 'LABELS "cg_contract;', owner=CMAKE)
    require_contains(cmake, "TIMEOUT 120", owner=CMAKE)

    required_owner_tests = {
        CG: (
            "RUN_TEST(test_cg_assembled_contract_oracle);",
            "RUN_TEST(test_cg_day6_assembled_completed_step_terminals);",
            "RUN_TEST(test_cg_day7_assembled_mf_differential);",
            "RUN_TEST(test_cg_day9_reuse_after_all_terminal_classes);",
            "RUN_TEST(test_cg_day10_one_shot_allocation_boundaries_retry_cleanly);",
            "RUN_TEST(test_cg_day10_reentrant_callback_and_context_isolation);",
        ),
        BLOCK: (
            "RUN_TEST(test_cg_day5_block_aggregation_oracle_rejects_mutations);",
            "RUN_TEST(test_cg_day8_block_observability_and_stagnation);",
            "RUN_TEST(test_cg_day8_block_cancellation_retains_completed_state);",
            "RUN_TEST(test_cg_day10_block_allocation_boundaries_retry_cleanly);",
        ),
        THREADS: (
            "RUN_TEST(test_independent_cg_handle_and_matrix_free_threads);",
        ),
    }
    for owner, test_names in required_owner_tests.items():
        source = owner.read_text(encoding="utf-8")
        for test_name in test_names:
            require_contains(source, test_name, owner=owner)

    public_header = PUBLIC_HEADER.read_text(encoding="utf-8")
    for needle in (
        "Other solvers retain solver-specific callback",
        "The tested\n * concurrent-solve guarantee is CG-specific",
        "including columns already\n * converged or broken down",
    ):
        require_contains(public_header, needle, owner=PUBLIC_HEADER)
    require_contains(
        " ".join(public_header.split()),
        "Other solvers retain their solver-specific counting semantics.",
        owner=PUBLIC_HEADER,
    )

    for workflow in WORKFLOWS:
        source = workflow.read_text(encoding="utf-8")
        for needle in (
            "CG contract",
            "EXPECTED_SOURCE_SHA: ${{ github.event.pull_request.head.sha || github.sha }}",
            "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
            "cg_contract",
            "scripts/check_ctest_discovery.py",
            "--timeout 120",
            "--target test_cg_contract test_block_solvers test_threads",
            "tests/test_cg_contract_gate_registration.py",
            "tests/test_ctest_discovery.py",
        ):
            require_contains(source, needle, owner=workflow)

    print("cg-contract-gate-registration: passed")


if __name__ == "__main__":
    main()
