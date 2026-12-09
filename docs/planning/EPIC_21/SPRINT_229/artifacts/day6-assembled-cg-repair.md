# Day 6 Assembled CG Repair

## Outcome

Assembled one-shot and reusable-handle CG now follow the frozen Day 2 numerical and lifecycle contract. Both public entry points delegate to the repaired workspace implementation, so they share one completed-update counter, recurrence classification, callback/history sequence, final verification path, and reusable-state behavior.

## Control-flow repair

The assembled loop now distinguishes attempted work from completed updates:

1. Initial convergence and a zero iteration budget remain decided before preconditioning or recurrence setup.
2. Initial finite `r^Tz` is classified before entering the loop: negative is `SPARSE_ERR_BADARG`; zero or tolerance-zero is breakdown followed by final true-residual verification.
3. Progress and verbose callbacks publish the current completed-update count before work.
4. Nonpositive or tolerance-zero `p^T A p` is breakdown before an update and does not increment the count.
5. A finite `x/r` update records one history sample and increments `completed` exactly once.
6. Convergence and budget exhaustion stop before another preconditioner call.
7. Stagnation, late zero-product breakdown, and selected numeric failure during next-recurrence preparation retain the completed update.
8. Every normal terminal condition reaches the existing independent true-residual verification and complete result publication.

This removes the former dependence on the loop index as both callback index and iteration count. It also closes D4-01 without changing matrix-free or block CG, which remain owned by Days 7 and 8.

## Executable evidence

Two new maintained `test_iterative` cases run every selected condition through one-shot and reusable-handle entry points:

| Case | Frozen observation |
| --- | --- |
| Negative initial `r^Tz` | `SPARSE_ERR_BADARG`, one preconditioner call, no recurrence work. |
| Zero initial `r^Tz` | Zero completed updates, no callback/history, `breakdown=1`, final residual `1`. |
| Negative curvature | One attempted callback/progress event, zero completed updates/history, `breakdown=1`, final residual `1`. |
| One-step stagnation | One completed update, one callback/progress/history event, no second preconditioner call, final residual `1/3`. |
| Late zero `r^Tz` | One completed update, two preconditioner calls, `breakdown=1`, one callback/progress/history event, final residual `1/3`. |
| Late non-finite preconditioner | `SPARSE_ERR_NUMERIC` with one completed update, one retained history entry, and NaN published residual. |
| Reuse after hard error | A prepared handle succeeds on an immediate valid recovery solve after negative-preconditioner rejection. |

The old implementation is rejected in three independent ways: it accepted the negative preconditioner, accepted negative curvature as an update, and reported zero rather than one completed update after stagnation or late recurrence failure.

## Verification

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make lint` | Exit 0; tooling tests, strict warning compile, clang-tidy, and cppcheck passed on the final tree. |
| `make BUILDDIR=build/sprint229-day6-idx32 SPARSE_IDX_BITS=32 build/sprint229-day6-idx32/test_iterative && build/sprint229-day6-idx32/test_iterative` | Exit 0; 105 tests, 1,131 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day6-idx64 SPARSE_IDX_BITS=64 build/sprint229-day6-idx64/test_iterative && build/sprint229-day6-idx64/test_iterative` | Exit 0; the same 105 tests and 1,131 assertions passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

