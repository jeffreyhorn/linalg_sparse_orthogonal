# Day 9 Handle Preparation, Growth, and Reuse

## Outcome

The reusable CG handle now has executable state-transition evidence for explicit preparation, no-allocation reuse, atomic growth failure, successful retry, on-demand solve growth, alternating dimensions, and recovery after every selected numerical or hard terminal class. The workspace's `n_capacity` metadata now remains a high-water capacity instead of regressing when a smaller problem is prepared.

## Storage and ownership contract

A CG handle owns one internal workspace shell and one contiguous allocation containing four `n`-element vectors: `r`, `z`, `p`, and `Ap`. Caller-owned matrices, vectors, options, callback contexts, history buffers, and result structs are never retained by the handle.

The Day 9 transitions establish these invariants:

| Transition | Allocation and state result |
| --- | --- |
| Zero-initialized handle to first `prepare_cg(4)` | One workspace shell and one 16-double backing allocation are published. |
| `prepare_cg(4)` at exact capacity | No allocation; shell, backing pointer, and capacity remain unchanged. |
| `prepare_cg(2)` below capacity | No allocation; the 4-row high-water capacity and backing pointer remain unchanged. |
| Failed `prepare_cg(8)` | New storage allocation fails before old storage is freed; the 4-row/16-double state remains usable. |
| Retried `prepare_cg(8)` | One replacement 32-double allocation is published only after allocation succeeds. |
| Failed `prepare_cg(12)` after growth | The 8-row/32-double state remains intact and reusable. |
| Retried `prepare_cg(12)` | Capacity advances atomically to 12 rows/48 doubles. |
| Solve a larger matrix through an underprepared handle | The solve grows the same handle on demand and publishes the larger high-water capacity. |
| Solve a smaller matrix after growth | No shrink or reallocation occurs; numerical state is recomputed from caller inputs. |
| Repeated equal/larger solves | Results reproduce the expected solution without stale recurrence data. |
| `free` after any successful transition | Workspace and backing allocation are released and the public handle returns to `{0}`. |

The allocation injector remains armed across exact and smaller prepares, then triggers on the next actual growth. This proves those no-growth transitions consume zero allocation sites rather than merely succeeding by accident.

## Terminal recovery corpus

One prepared two-row handle is reused in sequence after:

- one-step budget exhaustion (`SPARSE_ERR_NOT_CONVERGED`);
- zero-product breakdown (`SPARSE_ERR_NOT_CONVERGED` with breakdown);
- negative preconditioned inner product (`SPARSE_ERR_BADARG`);
- non-finite preconditioned product (`SPARSE_ERR_NUMERIC`);
- propagated late preconditioner error (`SPARSE_ERR_SHAPE`);
- progress cancellation after one completed update (`SPARSE_ERR_CANCELLED`).

Every transition retains the same backing allocation. A final known-good diagonal solve uses fresh result, history, verbose-callback, progress-callback, and preconditioner contexts and reproduces the independent solution `[1, 0.5]`, two completed updates, two history entries, and two callback/progress/preconditioner calls. The untouched third history slot proves that the prior solves and current solve do not overpublish caller storage.

## Scope boundary for Day 10

Day 9 closes all reusable-handle preparation, growth, and sequential reuse rows from the Day 8 lifecycle matrix. Day 10 still owns:

- one-shot temporary-handle allocation interruption;
- every block workspace reserve boundary and partial cleanup;
- callback reentrancy and interruption cleanup beyond the sequential recovery proof;
- concurrent one-shot, matrix-free, and distinct-handle isolation;
- repeated/free-after-failed-prepare cleanup stress;
- sanitizer-focused success/failure alternation.

## Verification

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day9-probe SPARSE_IDX_BITS=32 build/sprint229-day9-probe/test_iterative && build/sprint229-day9-probe/test_iterative` | Exit 0; 112 tests, 1,363 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day9-idx64 SPARSE_IDX_BITS=64 build/sprint229-day9-idx64/test_iterative && build/sprint229-day9-idx64/test_iterative` | Exit 0; the same 112 tests and 1,363 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |
