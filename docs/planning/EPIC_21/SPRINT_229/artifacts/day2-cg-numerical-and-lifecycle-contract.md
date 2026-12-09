# Day 2: CG Numerical and Lifecycle Contract

## Status

This is the normative Sprint 229 contract for the CG family. Days 3–14 may repair implementations and public documentation to match it, but may not weaken it merely to preserve an observed Day 1 discrepancy.

The contract applies to:

- `sparse_solve_cg` (assembled one-shot);
- `sparse_solve_cg_with_handle` (assembled reusable-handle);
- `sparse_solve_cg_mf` (matrix-free scalar);
- `sparse_cg_solve_block` (assembled block); and
- the CG lifecycle operations `sparse_iter_handle_init`, `sparse_iter_handle_prepare_cg`, and `sparse_iter_handle_free`.

No conclusion is extended to MINRES, GMRES, BiCGSTAB, LOBPCG, or another Krylov method.

## Contract vocabulary

- A **completed scalar iteration** is one successful update of both `x` and its recurrence residual `r`.
- A **completed block iteration** is one shared outer step in which at least one active column successfully updates both `X(:,k)` and `R(:,k)`.
- The **recurrence residual** is the incrementally maintained residual after an update.
- The **true residual** is independently recomputed from `b - A*x`, or through the caller's matrix-free operator, after a normal algorithmic terminal condition.
- A **normal algorithmic terminal condition** is initial convergence, zero budget, post-update convergence, budget exhaustion, stagnation, or detected breakdown. It excludes invalid input, allocation failure, cancellation, and operator/preconditioner callback errors.
- A **selected computed numeric failure** is a non-finite or invalid computed norm, relative residual, recurrence scalar, recurrence vector, or solution value detected by the solver after valid caller inputs have been accepted.
- A **hard error** is null/bad input, shape error, allocation failure, cancellation, or an error propagated from a caller operator or preconditioner.

## Validation and precedence

The following precedence is frozen for nonempty scalar systems and nonempty block calls:

1. Required pointer and handle checks.
2. Shape or dimension checks.
3. Option checks.
4. Finite caller-vector checks.
5. Trivial zero-dimension or zero-RHS handling where applicable.
6. Computed norm checks.
7. Workspace preparation.
8. Initial residual evaluation.
9. Initial convergence or zero-budget decision.
10. Preconditioner and recurrence initialization only when iteration is still required.

Specific rules:

- `max_iter < 0` returns `SPARSE_ERR_BADARG`.
- `tol` must be finite and nonnegative. Negative, NaN, positive infinity, and negative infinity return `SPARSE_ERR_BADARG` before operator, preconditioner, recurrence, callback, or history work.
- Nonempty caller-supplied `b`/`B` and initial `x`/`X` must be finite. Failure returns `SPARSE_ERR_BADARG`, including when a zero RHS would otherwise be a trivial success.
- Assembled scalar `A` and block `A` must be square. Matrix-free `n` must be nonnegative. Block `nrhs` must be nonnegative.
- `n == 0` is a converged zero-iteration success for otherwise valid scalar calls. `nrhs == 0` is a converged zero-iteration block success after required pointer, shape, and option validation; it does not bypass an invalid matrix or invalid options.
- A zero scalar RHS or zero block column is a converged zero-iteration result for that scalar/column. Its solution is canonicalized to zero, with no operator, preconditioner, progress, verbose-callback, or history invocation for that scalar/column.
- Validation and hard-error result/output guarantees are limited to the status, absence of leaks/out-of-bounds access, and lifecycle guarantees stated below. Tests must not infer numerical result fields from zero-initialization unless the contract explicitly names them.

## Initial residual, convergence, and zero budget

For every nonzero RHS:

1. Compute the true initial residual from the caller's initial guess.
2. Compute its scaled relative norm using the maintained overflow-safe norm path.
3. If the relative residual is non-finite or cannot be represented without false underflow to zero, return `SPARSE_ERR_NUMERIC` under the selected computed-failure contract.
4. If the initial relative residual is at most `tol`, return `SPARSE_OK` with zero completed iterations. Do not invoke the preconditioner or form `r^T z`, `p^T A p`, or another recurrence product.
5. If `max_iter == 0` and the initial relative residual exceeds `tol`, return `SPARSE_ERR_NOT_CONVERGED` with zero completed iterations and the finite initial true relative residual. Do not invoke the preconditioner or form recurrence products.
6. Only a nonconverged solve with positive budget may initialize the preconditioned recurrence.

The initial residual is not written to residual history and does not invoke the verbose callback. Matrix-free operator invocation needed to compute the initial residual is still required for a nonzero RHS.

## Preconditioner contract

- The preconditioner receives finite `r` and must write every element of `z` on `SPARSE_OK`.
- A preconditioner callback error is propagated unchanged. It is a hard error, so no final residual or general result-field guarantee is made; `x`/`X` may contain earlier completed updates.
- Non-finite `z` or a non-finite `r^T z` after callback success is a selected computed numeric failure and returns `SPARSE_ERR_NUMERIC`.
- A strictly negative finite `r^T z` violates the positive-definite preconditioner requirement and returns `SPARSE_ERR_BADARG`. This is a runtime contract rejection, not a computed numeric failure.
- An exactly zero or tolerance-classified zero finite `r^T z` with a residual still above tolerance is a CG breakdown. It is not `SPARSE_ERR_BADARG`; normal final verification determines `SPARSE_OK` versus `SPARSE_ERR_NOT_CONVERGED`, with `breakdown=1`.
- No preconditioner invocation is permitted after initial convergence, zero-budget exhaustion, post-update convergence, final-budget completion, or a previously detected terminal condition.

## Iteration and recurrence rules

### Scalar assembled and matrix-free

For each attempted iteration:

1. Invoke `progress_cb` before the update with `phase="cg"`, `step=completed_iterations`, and `total=max_iter`.
2. If progress cancellation is requested, return `SPARSE_ERR_CANCELLED` without an additional completed iteration.
3. Invoke the verbose callback (or verbose stderr report) once with zero-based `iteration=completed_iterations` and the current pre-update relative recurrence residual.
4. Form `A*p` and `p^T A p`.
5. A non-finite product is a selected numeric failure. A nonpositive or tolerance-classified-zero finite product is breakdown before an update; set `breakdown=1` and perform normal final verification without incrementing `iterations`.
6. Compute finite `alpha`, update `x` and `r`, validate both, then increment `completed_iterations` exactly once.
7. Compute and record the post-update relative recurrence residual.
8. If converged or the budget is exhausted, do not apply the preconditioner and do not prepare another recurrence.
9. Evaluate stagnation after the completed update. If stagnated, set `stagnated=1`; the just-completed update remains counted.
10. Only when another iteration is required may the solver apply the preconditioner and form the next `r^T z` and `beta`.
11. A denominator breakdown detected while preparing the next recurrence sets `breakdown=1`; the preceding completed update remains counted.

`result.iterations` is always the number of completed updates, never the zero-based callback index and never merely the number of attempted loop entries.

### Block CG

- Each column has independent active, converged, broken-down, and zero-RHS state.
- Initially converged and zero-RHS columns never initialize or continue a recurrence.
- `progress_cb` is invoked once per attempted shared outer step, before shared SpMV, with `phase="cg"`, `step=completed_block_iterations`, and `total=max_iter`.
- The block verbose callback is invoked once per attempted shared outer step with `solver="CG"`, zero-based `iteration=completed_block_iterations`, and the maximum finite pre-update relative residual among active columns.
- Cancellation before shared SpMV updates no column and does not increment `iterations`.
- A column with nonpositive or tolerance-classified-zero finite `p^T A p` is marked broken down and removed from later recurrence work. Other columns continue.
- A completed block iteration is counted once if at least one active column completes its `X`/`R` update. A shared step in which every remaining column breaks down before updating is not counted.
- Post-update convergence, final-budget completion, stagnation, and recurrence preparation are evaluated per column where possible. A converged column performs no further recurrence work.
- The public aggregate `breakdown` flag is one if any column breaks down. The public aggregate `stagnated` flag is one if global stagnation terminates remaining active work.
- Block residual history and stagnation use one aggregate sample per completed block iteration: the maximum post-update relative recurrence residual across all nonzero-RHS columns. The history count is capacity-clamped exactly as in scalar CG.
- Global stagnation is evaluated from the aggregate history after a completed block iteration and terminates all still-active columns. It never changes already converged columns.
- The block result reports the number of completed block iterations and the maximum final true relative residual across columns. Public API does not expose per-column result structs; the conformance harness must retain per-column oracle expectations independently.

## Callback and history sequences

| Event | Progress callback | Verbose callback | Residual history |
| --- | --- | --- | --- |
| Invalid input or allocation failure before iteration | None | None | No entries |
| Zero RHS / empty system | None | None | No entries |
| Initially converged nonzero RHS | None | None | No entries |
| Zero budget, not converged | None | None | No entries |
| Each attempted scalar/shared block update | Once before work | Once after progress acceptance and before work | None yet |
| Each completed scalar/shared block update | No additional call | No additional call | One post-update sample, capacity permitting |
| Progress cancellation | The cancelling invocation occurs | No verbose invocation for that step | No entry for the cancelled step |
| Pre-update breakdown | Calls for the attempted step occurred | Calls for the attempted step occurred | No entry because no update completed |
| Post-update convergence/stagnation/late breakdown | Calls already occurred | Calls already occurred | One entry for the completed update |

The reported `residual_history_count` is `min(completed_updates, max(history_len, 0))` when a non-null buffer is supplied, otherwise zero. The solver never writes beyond the caller-provided capacity and never retains or frees the buffer.

## Normal final verification and status

Every normal algorithmic terminal condition performs a fresh true-residual evaluation:

- assembled scalar uses `b - A*x`;
- matrix-free scalar calls the operator once more and uses `b - A*x`;
- block uses a final shared SpMV and evaluates every column.

The final true residual, not the recurrence estimate, determines convergence publication:

- finite final residual at or below `tol` returns `SPARSE_OK` with `converged=1`;
- finite final residual above `tol` returns `SPARSE_ERR_NOT_CONVERGED` with `converged=0`;
- invalid/non-finite final computation returns `SPARSE_ERR_NUMERIC` with `converged=0` and `residual_norm=NaN`.

Breakdown or stagnation flags describe why recurrence work stopped; they do not override a final true residual that satisfies tolerance. Block success requires every column to satisfy tolerance.

## Status-qualified result and output guarantees

| Status class | `x` / `X` | `iterations` | `residual_norm` | Flags/history |
| --- | --- | --- | --- | --- |
| `SPARSE_OK` | Accepted finite solution; zero RHS canonicalized to zero | Completed updates | Finite final true relative residual, maximum across block columns | `converged=1`; breakdown/stagnation reflect observed path; history count is capacity-clamped completed updates |
| `SPARSE_ERR_NOT_CONVERGED` | Latest finite approximation | Completed updates | Finite final true relative residual, maximum across block columns | `converged=0`; breakdown/stagnation reflect observed path; history count retained |
| Selected `SPARSE_ERR_NUMERIC` | May be partially updated; no solution-quality claim | Completed updates before failure | NaN | `converged=0`; history count retained; no stale success flags |
| `SPARSE_ERR_CANCELLED` | Latest approximation before cancelled update | Completed updates | Current finite recurrence relative residual when available; otherwise unspecified | `converged=0`; completed history retained; no final true-residual claim |
| Null/badarg/shape/alloc or propagated callback error | Only documented ownership and no-leak guarantees; numerical content otherwise unspecified | Unspecified unless explicitly stated by a specific API clause | Unspecified | Unspecified except no nested ownership is transferred |

Tests for hard errors must assert only the return code, memory/handle safety, no out-of-bounds writes, and any API-specific guarantee explicitly named here. They must not require NaN residuals or zeroed result structs for hard errors.

## Reusable-handle lifecycle

1. A zero-initialized or explicitly initialized handle is valid.
2. `sparse_iter_handle_prepare_cg(handle, n)` requires non-null `handle` and `n >= 1`.
3. Successful prepare provides capacity for dimension `n`; later same-or-smaller solves reuse capacity without allocation.
4. A solve may grow a zeroed or underprepared handle on demand.
5. Growth must allocate replacement storage before releasing retained usable storage. Failed growth returns `SPARSE_ERR_ALLOC`, preserves the previous capacity, and permits an immediate same-size retry followed by a later successful growth retry.
6. Every solve starts with fresh numerical state. No recurrence vector, result flag, callback context, history count, or block state leaks from a prior solve.
7. The handle remains valid and reusable after `SPARSE_OK`, `SPARSE_ERR_NOT_CONVERGED`, `SPARSE_ERR_NUMERIC`, `SPARSE_ERR_CANCELLED`, allocation failure, and propagated preconditioner failure.
8. `sparse_iter_handle_free` is null-safe and repeatable and returns a non-null handle to the zero state.
9. A handle may not be used concurrently by multiple solves. Distinct handles and one-shot/matrix-free calls must be reentrant and share no mutable numerical state.

## Block aggregate status precedence

After valid input and successful workspace preparation:

1. A selected computed numeric failure in any column aborts and returns `SPARSE_ERR_NUMERIC` with aggregate NaN residual.
2. A preconditioner or operator error is propagated immediately as a hard error.
3. Cancellation returns `SPARSE_ERR_CANCELLED`.
4. Otherwise all columns receive final true-residual verification.
5. Return `SPARSE_OK` only if every column satisfies tolerance.
6. Return `SPARSE_ERR_NOT_CONVERGED` if any column remains above tolerance, including a broken-down or stagnated column.

`breakdown` and `stagnated` are aggregate observations, not higher-priority return codes.

## Independent residual and oracle rules

- The test oracle must not call any production CG entry point to derive expected status, iteration count, callback sequence, or solution.
- Small deterministic cases use hand-derived exact or hexadecimal-power-of-two arithmetic where practical.
- General SPD cases use a separately implemented dense long-double reference solve or an analytically constructed exact solution and independently form `b = A*x_exact` outside the CG path under test.
- True residual checks independently accumulate `b - A*x` in long double from frozen fixture data, not through `sparse_matvec` or the matrix-free callback under test.
- A completed selected solve is accepted only when the independent true relative residual satisfies the case tolerance and agrees with `result.residual_norm` within the schema's comparison bound.
- Near-zero comparisons use an absolute-plus-relative rule tied to matrix/RHS scale. No case may declare exact zero solely because the production recurrence produced zero.
- Extreme-scale cases use exact powers of two so expected ratios and overflow/non-overflow classifications are reproducible across compilers.

## Deferred implementation differences

The following Day 1 observations conflict with this contract and are repair candidates for Days 5–8:

- NaN and infinite tolerances are not currently rejected.
- Scalar stagnation and late recurrence breakdown can undercount a completed update.
- A negative finite preconditioned inner product is not explicitly rejected as `SPARSE_ERR_BADARG`.
- A negative finite `p^T A p` is not explicitly classified as breakdown.
- Block CG currently ignores callback, progress-cancellation, history, and stagnation options.
- Block CG does not aggregate per-column breakdown and counts an attempted shared step before proving any column updated.
- `nrhs == 0` currently succeeds before matrix shape and option validation.

These are recorded as expected pre-repair failures once the corresponding oracle rows are executable; they are not grounds to weaken the contract.

## Acceptance decision

The contract is complete enough to begin the independent oracle:

- every inventoried terminal path has an explicit status and completed-iteration rule;
- callback, history, cancellation, breakdown, reusable-handle, and block aggregation behavior is specified;
- computed numeric failures are distinguished from invalid input and hard errors; and
- true residual and output assertions are explicitly status-qualified.
