#!/usr/bin/env bash
# Build the selected 64-bit lane plus a fresh 32-bit parity control.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/sparse-functional-64.XXXXXX")"
retain_and_cleanup() {
    local status=$?
    if [ -n "${S231_FUNCTIONAL_EVIDENCE_DIR:-}" ]; then
        mkdir -p "$S231_FUNCTIONAL_EVIDENCE_DIR"
        for file in "$TMP_ROOT"/*.log; do
            if [ -f "$file" ]; then cp "$file" "$S231_FUNCTIONAL_EVIDENCE_DIR/"; fi
        done
        for name in build control-32; do
            for file in CMakeCache.txt compile_commands.json; do
                if [ -f "$TMP_ROOT/$name/$file" ]; then
                    cp "$TMP_ROOT/$name/$file" "$S231_FUNCTIONAL_EVIDENCE_DIR/$name-$file"
                fi
            done
        done
    fi
    rm -rf "$TMP_ROOT"
    return "$status"
}
trap retain_and_cleanup EXIT
build="$TMP_ROOT/build"
log="$TMP_ROOT/build.log"
ctest_log="$TMP_ROOT/ctest.log"

if ! cmake -S "$ROOT_DIR" -B "$build" -DSPARSE_IDX_BITS=64 \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >"$log" 2>&1 || \
    ! cmake --build "$build" --target test_idx_width_functional test_sparse_io test_csr test_chol_csc --parallel 4 \
        >>"$log" 2>&1; then
    tail -40 "$log"
    exit 1
fi

if ! grep -Fxq 'SPARSE_IDX_BITS:STRING=64' "$build/CMakeCache.txt" || \
    ! grep -Fxq '#define SPARSE_BUILT_IDX_BITS 64' \
        "$build/include/sparse_version.h"; then
    echo '64-bit CMake cache or generated header identity missing' >&2
    exit 1
fi

if ! python3 - "$build/compile_commands.json" <<'PY'
import json
import shlex
import sys
from pathlib import Path

commands = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for name in ("sparse_types.c", "test_idx_width_functional.c", "test_sparse_io.c", "test_csr.c", "test_chol_csc.c"):
    matches = [entry for entry in commands if Path(entry["file"]).name == name]
    if len(matches) != 1:
        raise SystemExit(f"expected one compile command for {name}, found {len(matches)}")
    argv = matches[0].get("arguments") or shlex.split(matches[0]["command"])
    if "-DSPARSE_IDX_BITS=64" not in argv:
        raise SystemExit(f"64-bit compile definition missing for {name}")
PY
then
    exit 1
fi

if ! cmake -E chdir "$build" ctest -N -R '^test_idx_width_functional$' \
    >"$ctest_log" 2>&1 || \
    ! grep -Fq 'test_idx_width_functional' "$ctest_log"; then
    cat "$ctest_log"
    exit 1
fi
if ! TMPDIR="$TMP_ROOT" cmake -E chdir "$build" ctest -V -R '^test_idx_width_functional$' \
    >"$ctest_log" 2>&1; then
    cat "$ctest_log"
    exit 1
fi

if ! grep -Fq 'index width: typedef=64 header=64 archive=64' "$ctest_log"; then
    echo 'selected lane did not run against a 64-bit archive' >&2
    cat "$ctest_log"
    exit 1
fi
for case in test_width_identity test_matrix_insert_and_lu \
    test_matrix_market_roundtrip test_csr_csc_roundtrip \
    test_index_text_boundary test_s231_independent_oracle_seed \
    test_s231_connected_csc_cholesky_route \
    test_s231_route_rejects_bypass_and_corruption test_s231_route_positive_corpus \
    test_s231_route_non_spd_and_shape_corpus test_s231_corpus_oracle_corruption; do
    if ! grep -Fq "[PASS] $case" "$ctest_log"; then
        echo "missing selected case: $case" >&2
        cat "$ctest_log"
        exit 1
    fi
done

python3 "$ROOT_DIR/tests/test_idx_route_parity.py"
control_build="$TMP_ROOT/control-32"
control_log="$TMP_ROOT/control-32.log"
if ! cmake -S "$ROOT_DIR" -B "$control_build" -DSPARSE_IDX_BITS=32 \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >"$control_log" 2>&1 || \
    ! cmake --build "$control_build" --target test_idx_width_functional test_sparse_io test_csr test_chol_csc --parallel 4 \
        >>"$control_log" 2>&1; then
    tail -40 "$control_log"
    exit 1
fi
if ! grep -Fxq 'SPARSE_IDX_BITS:STRING=32' "$control_build/CMakeCache.txt" || \
    ! grep -Fxq '#define SPARSE_BUILT_IDX_BITS 32' "$control_build/include/sparse_version.h"; then
    echo '32-bit control cache or header identity missing' >&2
    exit 1
fi
if ! TMPDIR="$TMP_ROOT" cmake -E chdir "$control_build" ctest -V \
    -R '^test_idx_width_functional$' >"$TMP_ROOT/ctest-32.log" 2>&1; then
    cat "$TMP_ROOT/ctest-32.log"
    exit 1
fi
python3 "$ROOT_DIR/scripts/compare_idx_route_results.py" "$TMP_ROOT/ctest-32.log" "$ctest_log"

for width in 32 64; do
    bounds_build="$control_build"
    if [ "$width" -eq 64 ]; then bounds_build="$build"; fi
    bounds_log="$TMP_ROOT/ctest-bounds-$width.log"
    if ! TMPDIR="$TMP_ROOT" cmake -E chdir "$bounds_build" ctest -V \
        -R '^(test_sparse_io|test_csr|test_chol_csc)$' >"$bounds_log" 2>&1; then
        cat "$bounds_log"
        exit 1
    fi
    for case in test_s231_mm_malformed_metadata test_s231_mm_index_text_boundaries \
        test_s231_mm_size_arithmetic test_s231_mm_allocation_recovery test_s231_csc_storage_bounds \
        test_s231_csc_export_count_guards test_s231_csc_invalid_pointer_and_rows \
        test_s231_csc_partial_allocation_cleanup test_s231_chol_storage_bounds \
        test_s231_chol_partial_allocation_cleanup test_s231_chol_growth_failure_atomicity \
        test_s231_factor_failure_and_solve_retry; do
        if ! grep -Fq "[PASS] $case" "$bounds_log"; then
            echo "missing idx$width parser/CSC/factor guard: $case" >&2
            cat "$bounds_log"
            exit 1
        fi
    done
    echo "idx$width parser, CSC, factor bounds and recovery owners: PASS"
    grep -E '\[PASS\] test_s231_|100% tests passed' "$bounds_log"
done

echo '64-bit CMake cache, generated header, library and test compile flags: PASS'
grep -E 'index width:|\[PASS\] test_|100% tests passed' "$ctest_log"
