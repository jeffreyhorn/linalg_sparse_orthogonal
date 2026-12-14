# Day 10 Allocation, Callback, and Reentrancy Closure

## Outcome

The remaining local CG lifecycle scope is closed. Every reachable one-shot and block allocation boundary is injected repeatedly, every failed call is followed by a successful retry, nested solver work from a callback retains separate state, and independent reusable-handle and matrix-free solves remain isolated under the maintained thread harness. The complete maintained test suite also passes under UndefinedBehaviorSanitizer.

## Allocation ledger

The implementation consolidates related vectors into contiguous owners, so the reachable boundaries are fewer than the provisional Day 8 matrix implied.

| Route | Failure index | Allocation boundary | Frozen failure behavior | Retry proof |
| --- | ---: | --- | --- | --- |
| Assembled one-shot CG | 0 | Temporary public handle owner | `SPARSE_ERR_ALLOC`; caller-buffer guards and unwritten history remain intact; no temporary handle escapes; numerical `x`/result content is not asserted | Same inputs solve in two completed updates after injector reset |
| Assembled one-shot CG | 1 | One contiguous four-vector CG workspace | `SPARSE_ERR_ALLOC`; temporary handle cleanup runs; caller-buffer guards and unwritten history remain intact; numerical `x`/result content is not asserted | Same inputs solve in two completed updates after injector reset |
| Assembled one-shot CG | 2 | Optional stagnation tracker | `SPARSE_ERR_ALLOC`; workspace and temporary handle are released; caller-buffer guards and unwritten history remain intact; numerical `x`/result content is not asserted | Same inputs solve in two completed updates after injector reset |
| Block CG | 0 | Consolidated double workspace: four `n*nrhs` vectors and three `nrhs` arrays | `SPARSE_ERR_ALLOC`; caller-buffer guards and unwritten history remain intact; numerical `X`/result content is not asserted | Identity block solves in one productive shared update |
| Block CG | 1 | Integer active-state workspace | `SPARSE_ERR_ALLOC`; the preceding double workspace is released; caller-buffer guards and unwritten history remain intact; numerical `X`/result content is not asserted | Identity block solves in one productive shared update |
| Block CG | 2 | Optional stagnation tracker | `SPARSE_ERR_ALLOC`; both preceding local workspaces are released; caller-buffer guards and unwritten history remain intact; numerical `X`/result content is not asserted | Identity block solves in one productive shared update |

Each boundary is failed and retried four times. A final armed `fail_after(3)` probe must complete successfully for each path, proving that the enumerated three sites are the complete current allocation surface rather than only a tested prefix. Residual-history storage is caller-owned and introduces no solver allocation boundary. Reusable-handle owner creation and workspace growth were already injected, retried, and proven atomic on Day 9. Matrix-free CG uses fixed caller-stack workspace for this surface and has no reachable solver allocation boundary.

## Callback and reentrancy proof

An outer two-step assembled CG solve uses separate verbose and progress contexts. Each verbose event validates the outer solver name, zero-based iteration, and finite residual, then starts and completes a nested one-shot CG solve on a distinct identity matrix. Both nested solves succeed, the outer solve retains exactly two verbose events, two progress events, and two history samples, and the outer solution remains exact. This proves nested library work does not overwrite the active solve's result, trace, history, or user contexts.

Cancellation before and after a completed update, bounded history, and terminal result publication remain covered by the Day 8 block corpus and the Day 9 sequential-handle corpus. Day 10 does not duplicate those tests; it closes the distinct reentrant-work boundary.

## Independent concurrency proof

The thread harness starts four workers against one read-only identity matrix:

- two workers own distinct prepared assembled-CG handles;
- two workers own distinct matrix-free operator contexts;
- every worker performs 64 one-step solves with its own right-hand sides, result, verbose context, progress context, and preconditioner context;
- every worker observes exactly 64 verbose calls, 64 progress calls, and 64 preconditioner calls;
- each matrix-free worker observes exactly three operator calls per solve: initial residual, direction product, and final verification;
- every solution is exact and every final residual is zero.

This is 256 concurrent independent solves and proves the supported isolation boundary. Concurrent use of the same mutable handle remains intentionally unsupported because the handle owns writable Krylov workspace and exposes no synchronization contract.

## Cleanup and sanitizer evidence

Repeated failure/retry cycles exercise cleanup after zero, one, and two successful local allocations. Existing lifecycle tests also cover failed handle owner creation, atomic failed growth, double `free`, `free(NULL)`, and reuse after every selected terminal class. No failed allocation publishes a solver-owned pointer or releases caller-owned storage.

`make sanitize` rebuilt and ran every maintained test with UndefinedBehaviorSanitizer. The expanded iterative, block, and thread suites passed without sanitizer diagnostics, and the full target completed successfully. The repository's macOS ASan target is intentionally not used because its maintained target documents an Apple Clang hang; broader ASan/TSan evidence remains part of the hosted quality closure on Days 12–13.

## Verification

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day10-probe SPARSE_IDX_BITS=32 build/sprint229-day10-probe/test_iterative build/sprint229-day10-probe/test_block_solvers build/sprint229-day10-probe/test_threads` plus the three binaries | Exit 0; iterative 114/1,513, block 31/580, and threads 9/165 passed with zero failures. |
| Equivalent isolated `SPARSE_IDX_BITS=64` build and execution | Exit 0; the same test and assertion totals passed. |
| `make sanitize` | Exit 0; the complete maintained suite passed under UndefinedBehaviorSanitizer. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

## Completion state

- Every reachable one-shot and block allocation boundary has deterministic status, ownership assertions, repeated cleanup, and a successful retry.
- Nested and concurrent independent solves retain distinct callback, progress, preconditioner, operator, result, history, and workspace state.
- No local lifecycle discrepancy remains for Day 11; the next work is focused registration and hosted-gate definition.
