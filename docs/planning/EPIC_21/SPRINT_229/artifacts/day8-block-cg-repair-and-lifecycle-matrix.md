# Day 8 Block CG Repair and Lifecycle Matrix

## Outcome

Block CG now implements the frozen per-column and aggregate contract. Initially converged, newly converged, and broken columns leave the active recurrence set; a shared iteration is counted only when at least one column completes a finite solution/residual update; and final shared true-residual verification preserves successful-column evidence without masking aggregate breakdown or stagnation.

## Control-flow repair

The block loop now applies this ordering:

1. Validate shape and options even when `nrhs == 0`, then handle the empty right-hand-side set without numerical work.
2. Compute every initial true residual and classify each column as converged or active before recurrence setup.
3. Classify initial finite `r^Tz`: negative is `SPARSE_ERR_BADARG`; zero or tolerance-zero marks only that column broken; non-finite is numeric failure.
4. Emit one aggregate progress and verbose callback before each attempted shared update, using the completed shared-step count and maximum active pre-update residual.
5. Classify nonpositive or tolerance-zero `p^T A p` as a per-column pre-update breakdown while allowing independent active columns to proceed.
6. Record one maximum post-update residual history sample and increment `completed` exactly once when at least one column updates.
7. Stop for budget, no active columns, or aggregate stagnation before preparing unused recurrence products.
8. Classify late recurrence products per column and remove broken columns without creating empty iterations.
9. Perform one final shared SpMV on every normal terminal path, recompute true per-column residuals, and publish the aggregate maximum and retained flags.

This closes D4-03 through D4-08 and D4-10. D4-09 was already closed by finite-option validation on Day 5, so every Day 4 discrepancy is now closed.

## Executable evidence

| Case | Frozen observation |
| --- | --- |
| Mixed initial convergence and budget | Initially converged columns perform no recurrence work; active columns preserve completed shared-step and maximum-residual data. |
| Partial breakdown | Broken columns leave the active set, successful columns retain their solution, and aggregate breakdown remains set after final verification. |
| Initial and late recurrence classification | Negative finite products return `SPARSE_ERR_BADARG`; zero products produce breakdown; non-finite products return `SPARSE_ERR_NUMERIC`. |
| Callback and short history | One pre-update verbose/progress event and one post-update aggregate history sample occur per completed shared step; published history count is capacity-clamped. |
| Cancellation | Cancellation before the first update reports zero completed steps; cancellation after one update retains one completed step, one history sample, and the current aggregate residual. |
| Stagnation | A completed shared step is retained, stagnation is reported, and no next-recurrence preconditioner call occurs. |
| Scalar differential | Three independent scalar CG solves and one three-column block solve match final solutions, aggregate status, maximum completed count, and maximum true residual. |
| Empty RHS validation | Rectangular shape and invalid tolerance are rejected before the `nrhs == 0` success path. |

The previous implementation is rejected by the fixed zero-discrepancy probe, callback/history assertions, cancellation trace, late-product classification, and scalar-column differential.

## Lifecycle and failure-case matrix

Day 8 enumerates the remaining lifecycle work without changing the public ownership model. Day 9 owns reusable-handle preparation, growth, and repeated solve state. Day 10 owns allocation interruption, callbacks, cleanup, and independent concurrency.

| Owner | Transition or interruption | Required assertion |
| --- | --- | --- |
| Day 9 | Zero-initialized handle to `init` and first exact-capacity `prepare_cg` | Four vectors are owned at the requested capacity and a known-good solve succeeds. |
| Day 9 | Repeated prepare at equal or smaller `n` | Capacity and valid allocations are retained; no stale Krylov values affect the next solve. |
| Day 9 | Prepare or implicit solve growth to larger `n` | All four vectors reach one coherent capacity and the larger solve succeeds. |
| Day 9 | Allocation failure at each growth reserve | Existing capacity remains usable, no partial new state is published, and retry succeeds after allocator restoration. |
| Day 9 | Reuse after success or `SPARSE_ERR_NOT_CONVERGED` | Result, counters, history, and callback state start fresh and a known-good solve reproduces its baseline. |
| Day 9 | Reuse after numeric failure, cancellation, invalid preconditioner, or propagated preconditioner failure | Handle storage remains owned and recoverable; a subsequent known-good solve succeeds. |
| Day 9 | Alternating dimensions and callback/history contexts | No vector, result, history, or user-context state crosses solve boundaries. |
| Day 10 | One-shot temporary-handle allocation failure | Deterministic allocation status, no caller-owned output release, and no leaked temporary storage. |
| Day 10 | Block failure at the consolidated double-workspace allocation (four `n*nrhs` vectors plus three `nrhs` scalar arrays) | Caller-owned `B`, `X`, options, history, and result remain caller-owned and no partial workspace is published. |
| Day 10 | Block failure at the integer state-array allocation after the double workspace succeeds | The earlier workspace is released, outputs retain their allocation-status guarantees, and a later block solve succeeds. |
| Day 10 | Block failure at optional stagnation-tracker creation after both workspaces succeed | Both workspaces are released, history remains untouched, and a later block solve succeeds. |
| Day 10 | Callback cancellation before and after a completed update | Status-qualified completed count/history follow the frozen callback contract; workspace is released or remains reusable as appropriate. |
| Day 10 | Reentrant callback invoking unrelated library work | Per-solve callback context and progress data remain isolated. |
| Day 10 | Concurrent matrix-free contexts and distinct prepared handles | No hidden mutable state, callback leakage, result leakage, or shared workspace appears under the maintained thread harness. |
| Day 10 | Repeated `free`, `free(NULL)`, and free after failed prepare | Cleanup is idempotent where documented and does not double free. |
| Day 10 | Operator/preconditioner hard error versus normal terminal | Hard errors skip final verification unless expressly required; normal terminals perform it exactly once. |

Using the same mutable handle concurrently is intentionally excluded: the object owns writable Krylov workspace and has no synchronization contract.

## Verification

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day8-probe SPARSE_IDX_BITS=32 build/sprint229-day8-probe/test_block_solvers && build/sprint229-day8-probe/test_block_solvers` | Exit 0; 30 tests, 339 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day8-idx64 SPARSE_IDX_BITS=64 build/sprint229-day8-idx64/test_block_solvers && build/sprint229-day8-idx64/test_block_solvers` | Exit 0; the same 30 tests and 339 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |
