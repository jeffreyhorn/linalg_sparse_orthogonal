# Day 7 Matrix-Free CG Repair

## Outcome

Matrix-free CG now follows the frozen scalar numerical and lifecycle contract used by assembled one-shot and reusable-handle CG. The independent matrix-free loop retains direct operator/preconditioner error propagation and exact operator-call ownership while matching scalar status, completed-update, callback, progress, history, recurrence, and final-verification semantics.

## Control-flow repair

The matrix-free loop now separates attempted work from completed updates:

1. Initial convergence and a zero iteration budget remain decided before preconditioning or recurrence setup.
2. Initial finite `r^Tz` is classified before iteration: negative is `SPARSE_ERR_BADARG`; zero or tolerance-zero is breakdown followed by final true-residual verification.
3. Progress and verbose callbacks publish the current completed-update count before an attempted update.
4. Nonpositive or tolerance-zero `p^T A p` is pre-update breakdown.
5. A validated `x/r` update records one history sample and increments `completed` exactly once.
6. Convergence and budget exhaustion stop before unused recurrence work.
7. Stagnation, late zero-product breakdown, and selected numeric failure retain the completed count and history.
8. Every normal terminal condition invokes one final operator call for true-residual verification; operator and preconditioner errors remain hard errors and are returned unchanged.

This closes D4-02 without changing assembled or block CG. Block lifecycle and observability discrepancies remain owned by Day 8.

## Executable evidence

Four maintained `test_iterative` cases cover the repaired matrix-free surface:

| Case | Frozen observation |
| --- | --- |
| Initial negative/zero `r^Tz` | Negative returns `SPARSE_ERR_BADARG` after one initial operator and preconditioner call; zero publishes breakdown after one final verification call and no callback/history. |
| Negative curvature | One pre-update callback/progress event, zero completed updates/history, breakdown, and three total operator calls: initial, attempted direction, final verification. |
| Completed-step terminals | Stagnation and late zero/non-finite products retain one completed update and history sample; no terminal performs unused recurrence work. |
| Late negative `r^Tz` | Returns hard `SPARSE_ERR_BADARG` after the first finite update, with exactly two operator and two preconditioner calls. |
| Operator failures | Failures on initial, direction, and final-verification calls propagate unchanged with exact call counts. |
| Preconditioner failure | A second-call failure propagates unchanged after exactly one completed update and no final operator call. |
| Assembled differential | Converged, stagnated, and initial-breakdown cases match status, result flags, completed count, callback/progress sequences, history, residual, solution, and preconditioner calls. |

The previous implementation is rejected by the negative-preconditioner, negative-curvature, stagnation-count, late-breakdown-count, and differential assertions.

## Verification

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day7-probe SPARSE_IDX_BITS=32 build/sprint229-day7-probe/test_iterative && build/sprint229-day7-probe/test_iterative` | Exit 0; 109 tests, 1,251 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day7-idx64 SPARSE_IDX_BITS=64 build/sprint229-day7-idx64/test_iterative && build/sprint229-day7-idx64/test_iterative` | Exit 0; the same 109 tests and 1,251 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed on the final tree. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |
