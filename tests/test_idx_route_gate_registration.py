#!/usr/bin/env python3
"""Keep the Sprint 231 selected route and package regressions in hosted CI."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def job(text, name):
    match = re.search(rf"^  {re.escape(name)}:\n.*?(?=^  [A-Za-z0-9_-]+:\n|\Z)",
                      text, re.MULTILINE | re.DOTALL)
    if not match:
        raise AssertionError(f"missing job: {name}")
    return match.group()


def main():
    for filename, compiler in (("ci.yml", "gcc"), ("macos-ci.yml", "cc")):
        text = (ROOT / ".github/workflows" / filename).read_text()
        selected = job(text, "selected-index-width-64")
        for expected in (
            f"CC: {compiler}", "timeout-minutes: 20",
            "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
            'test "$(git rev-parse HEAD)" = "$EXPECTED_SOURCE_SHA"',
            "python3 tests/test_idx_route_gate_registration.py",
            "python3 tests/test_installed_idx_route_harness.py",
            "bash tests/test_cmake_idx_width_functional.sh",
            "bash tests/test_make_idx_width.sh",
            'python3 tests/test_installed_idx_route.py --work-root "$RUNNER_TEMP/s231-installed" --evidence-dir build/sprint231-installed-evidence',
            "uses: actions/upload-artifact@v4", "build/sprint231-gate-evidence",
            "build/sprint231-installed-evidence", "S231_FUNCTIONAL_EVIDENCE_DIR:",
        ):
            if expected not in selected:
                raise AssertionError(f"{filename}: missing gate registration: {expected}")
        if "continue-on-error:" in selected or re.findall(r"^\s+if:\s*(.*)$", selected, re.MULTILINE) != ["always()"]:
            raise AssertionError(f"{filename}: selected route gate can be skipped or softened")
    windows_workflow = (ROOT / ".github/workflows/windows-ci.yml").read_text()
    selected_windows = job(windows_workflow, "selected-index-width-route")
    for expected in ("runs-on: windows-2022", "timeout-minutes: 20",
                     "git config --global core.autocrlf false",
                     "ref: ${{ github.event.pull_request.head.sha || github.sha }}",
                     "EXPECTED_SOURCE_SHA:", "python tests/test_windows_idx_route_harness.py",
                     'python tests/test_windows_idx_route.py --work-root "$env:RUNNER_TEMP/s231 windows route" --evidence-dir build/sprint231-windows-evidence',
                     "uses: actions/upload-artifact@v4", "build/sprint231-windows-evidence", "if-no-files-found: error"):
        if expected not in selected_windows:
            raise AssertionError(f"missing Windows both-width route registration: {expected}")
    if "continue-on-error:" in selected_windows or re.findall(r"^\s+if:\s*(.*)$", selected_windows, re.MULTILINE) != ["always()"]:
        raise AssertionError("Windows selected gate can be skipped or softened")
    windows = job(windows_workflow, "build-and-test")
    if "-DSPARSE_IDX_BITS=32" not in windows or "ctest --test-dir build -C Release --output-on-failure" not in windows:
        raise AssertionError("missing explicit Windows idx32 CMake execution")
    for name in ("test_idx_width", "test_idx_width_functional", "test_sparse_io", "test_csr", "test_chol_csc"):
        if f'"{name}"' not in windows:
            raise AssertionError(f"Windows discovery omits {name}")
    cmake = (ROOT / "CMakeLists.txt").read_text()
    make = (ROOT / "Makefile").read_text()
    for name in ("test_idx_width_functional", "test_sparse_io", "test_csr", "test_chol_csc"):
        if f"add_sparse_test({name})" not in cmake or f"$(TESTDIR)/{name}.c" not in make:
            raise AssertionError(f"missing maintained Make/CTest owner: {name}")
    owner = (ROOT / "tests/test_idx_width_functional.c").read_text()
    for name in ("test_s231_connected_csc_cholesky_route", "test_s231_route_rejects_bypass_and_corruption",
                 "test_s231_route_positive_corpus", "test_s231_route_non_spd_and_shape_corpus",
                 "test_s231_corpus_oracle_corruption"):
        if f"RUN_TEST({name});" not in owner:
            raise AssertionError(f"missing selected route case: {name}")
    script = (ROOT / "tests/test_cmake_idx_width_functional.sh").read_text()
    for expected in ("--target test_idx_width_functional test_sparse_io test_csr test_chol_csc",
                     "for width in 32 64; do", "ctest-bounds-$width.log",
                     "test_s231_mm_malformed_metadata", "test_s231_mm_index_text_boundaries",
                     "test_s231_mm_size_arithmetic", "test_s231_mm_allocation_recovery", "test_s231_csc_storage_bounds",
                     "test_s231_chol_storage_bounds", "test_s231_factor_failure_and_solve_retry"):
        if expected not in script:
            raise AssertionError(f"selected gate omits bounded rejection evidence: {expected}")
    io = (ROOT / "tests/test_sparse_io.c").read_text()
    if "RUN_TEST(test_s231_mm_allocation_recovery);" not in io:
        raise AssertionError("I/O owner omits nonempty load allocation recovery")
    native = (ROOT / "tests/test_windows_idx_route.py").read_text()
    if '"mm_allocation_recovery"' not in native:
        raise AssertionError("native selected gate omits nonempty load allocation recovery")
    print("PASS: Sprint 231 Linux/macOS gates and explicit Windows CMake subset registered")


if __name__ == "__main__":
    main()
