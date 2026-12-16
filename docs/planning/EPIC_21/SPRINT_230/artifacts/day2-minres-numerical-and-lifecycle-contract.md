# Day 2: MINRES Numerical and Lifecycle Contract

## Status

This is the normative Sprint 230 contract for assembled MINRES. Days 3–14 may
repair implementation, tests, and public documentation to match it. An
observed Day 1 behavior is not grounds to weaken this contract without a new
reviewed numerical argument and an update to the oracle schema.

The contract applies to:

- `sparse_solve_minres`;
- `sparse_solve_minres_with_handle`;
- `sparse_minres_solve_block`; and
- `sparse_iter_handle_init`, `sparse_iter_handle_prepare_minres`, and
  `sparse_iter_handle_free` when used by MINRES.

It does not define CG, GMRES, BiCGSTAB, a matrix-free MINRES API, or a native
block Lanczos algorithm.

## Vocabulary

- A **completed iteration** is a finite update of `x` by the current MINRES
  direction. It remains completed if convergence verification, stagnation,
  late Lanczos termination, or a later computed failure ends the solve.
- The **recurrence estimate** is `|phi_bar| / ||b||` after a completed update.
- The **true residual** is independently recomputed as `||b-Ax|| / ||b||`,
  except that the already computed true initial residual is sufficient when
  no update occurs.
- **Lanczos closure** is a finite exact, underflowed, or threshold-classified
  zero `beta_new` indicating that no next Lanczos vector is available.
- **QR breakdown** is a finite threshold-classified zero rotation denominator
  `gamma` before the current solution update.
- A **lucky breakdown** is Lanczos closure or QR breakdown whose true residual
  satisfies tolerance. It returns success while retaining `breakdown=1` so
  callers can observe why recurrence work stopped.
- An **unresolved breakdown** is the same event with true residual above
  tolerance. It returns `SPARSE_ERR_NOT_CONVERGED` with `breakdown=1`.
- A **selected computed numeric failure** is a detected non-finite or invalid
  computed norm, scaled residual, recurrence scalar/vector, or solution value
  after valid caller inputs have been accepted.
- A **hard error** is null/bad input, shape error, allocation failure,
  cancellation, or an error propagated from a caller preconditioner. A
  negative preconditioned inner product is an invalid-preconditioner hard
  error even when the callback itself returned success.

## Validation and precedence

For a nonempty scalar call, validation and execution occur in this order:

1. Required pointer and reusable-handle checks.
2. Matrix shape checks.
3. Option checks.
4. Empty-system handling.
5. Finite caller-vector checks.
6. RHS norm and zero-RHS handling.
7. Workspace and optional stagnation allocation.
8. True initial residual evaluation.
9. Initial convergence and zero-budget decisions.
10. Preconditioner and Lanczos initialization only if iteration is required.

The frozen rules are:

- `max_iter` must be nonnegative.
- `tol` must be finite and nonnegative. NaN and either infinity return
  `SPARSE_ERR_BADARG` before vector, allocation, operator, preconditioner,
  progress, verbose-callback, or history work.
- `stagnation_window <= 0` means disabled, preserving the shared options
  convention. It is not an error.
- A null history pointer disables history regardless of length. A nonpositive
  history length disables history regardless of pointer. This preserves the
  existing bounded-buffer convention and performs no write.
- A nonempty `b` and initial `x` must be finite. Non-finite caller data returns
  `SPARSE_ERR_BADARG`, including when `b` would otherwise be zero.
- An empty square system succeeds with zero iterations and residual, without
  dereferencing vector storage.
- A finite zero RHS canonicalizes `x` to zero and succeeds with no allocation,
  matrix-vector product, preconditioner, progress, verbose callback, or
  history sample.
- A non-finite computed RHS norm is `SPARSE_ERR_NUMERIC`.

For block calls, required `A`, `B`, and `X` pointers, nonnegative `nrhs`, square
shape, options, and size-product bounds are checked before `nrhs == 0` or
`n == 0` succeeds. For a nonempty block, all caller-supplied `B` and initial
`X` values are validated before any column is mutated. Thus an invalid later
column cannot leave earlier columns partially solved.

## Initial residual and zero budget

For each finite nonzero RHS:

1. Compute the true initial residual from the caller's initial guess.
2. Compute its ratio through the overflow-safe relative-residual helper.
3. A non-finite ratio, including false underflow to zero, is a selected
   computed numeric failure.
4. If the ratio is at most `tol`, return `SPARSE_OK`, zero completed
   iterations, and that finite true residual. Do not apply a preconditioner or
   initialize the recurrence.
5. If `max_iter == 0` and the ratio exceeds tolerance, return
   `SPARSE_ERR_NOT_CONVERGED`, zero completed iterations, and that finite true
   residual. Do not apply a preconditioner or initialize the recurrence.

The initial residual is not a history sample and does not invoke either
callback. Because it is already a true residual, these zero-update terminals
do not require a redundant second matrix-vector product.

## Preconditioner and inner-product classification

The preconditioner must represent an SPD operation for MINRES.

- It receives a finite input and must write every output element when it
  returns `SPARSE_OK`.
- A callback error is propagated unchanged and is a hard error.
- A successful callback producing any non-finite vector element is a selected
  computed numeric failure, even if a later dot product might hide it.
- A non-finite `v^Tz` or `w^Tz_tmp` is a selected computed numeric failure.
- A strictly negative finite inner product is an SPD contract violation and
  returns `SPARSE_ERR_BADARG`.
- An exactly zero or positive-underflowed initial `v^Tz`, while the true
  residual is above tolerance, is an unresolved initial breakdown:
  `SPARSE_ERR_NOT_CONVERGED`, zero iterations, finite initial residual, and
  `breakdown=1`.
- An exactly zero, underflowed, or `DROP_TOL`-classified late
  `w^Tz_tmp`/`beta_new` is Lanczos closure. The current iteration may still
  complete because `beta_new` is needed for the next basis vector, not the
  current solution update. Final true-residual verification classifies the
  closure as lucky or unresolved.
- The preconditioner is never invoked after initial convergence, a zero
  budget, accepted convergence, final-budget completion, cancellation, or a
  previously detected terminal condition.

## Iteration and recurrence ordering

Let `completed` start at zero. For each attempted iteration:

1. Invoke `progress_cb` with `phase="minres"`, `step=completed`, and
   `total=max_iter` before recurrence work.
2. If it cancels, return without incrementing `completed`.
3. Form the matrix-vector product, alpha, next Lanczos vector, and optional
   preconditioned inner product. Any callback error or invalid computed value
   terminates before the current solution update. If finite `beta_new` is
   threshold-zero, record pending Lanczos closure; it is still part of the
   current rotation and does not prevent the current update.
4. Form the implicit-QR quantities. A finite threshold-zero `gamma` is QR
   breakdown before the update and does not increment `completed`.
5. Compute the direction and update `x`. Only after the updated `x` is finite
   does the iteration become completed; increment `completed` exactly once.
6. Compute the finite recurrence estimate, invoke the verbose callback with
   `solver="MINRES"` and zero-based `iteration=completed-1`, and append one
   history sample.
7. If the estimate satisfies tolerance, recompute the true residual. Accept
   convergence only when the true residual also satisfies tolerance.
8. Evaluate stagnation from recurrence-estimate history. A stagnation exit
   retains the just-completed update.
9. If this was the final budgeted update, do not normalize or prepare a next
   basis vector.
10. If step 7 accepted convergence from its recurrence-estimate trigger, that
    normal convergence takes precedence and does not publish breakdown. If it
    did not, pending Lanczos closure stops recurrence with `breakdown=1`;
    otherwise normalize and rotate state for the next iteration.

This ordering avoids unused recurrence normalization after convergence or
budget exhaustion. `result.iterations` always equals completed solution
updates, never attempted loop entries and never a zero-based callback index.

## Callback and history contract

| Event | Progress callback | Verbose callback | Residual history |
| --- | --- | --- | --- |
| Validation/allocation failure | None | None | No entries |
| Empty system or zero RHS | None | None | No entries |
| Initial convergence | None | None | No entries |
| Zero budget | None | None | No entries |
| Attempted iteration | Once before work | None before work | None before work |
| Completed iteration | No second call | Once after finite estimate | One recurrence-estimate sample |
| Cancellation | Cancelling invocation occurs | None for cancelled step | None for cancelled step |
| Pre-update hard/numeric failure or QR breakdown | Invocation occurred | None for failed step | None for failed step |
| Post-update convergence, stagnation, or Lanczos closure | Invocation occurred | One | One |

History stores recurrence estimates, not true residuals. It is not promised to
equal the final true residual or to be monotonically decreasing in finite
precision. The published count is the number of stored entries,
`min(completed_samples, positive_capacity)`, and is zero when recording is
disabled. No write may exceed capacity.

On progress cancellation, `iterations` is the number of prior completed
updates, `residual_norm` is the latest finite recurrence estimate (or the true
initial residual before the first update), `converged=0`, existing
breakdown/stagnation flags are retained, and the stored history count is
retained. No final true-residual claim is made.

The verbose callback is `void`; it cannot report an error. A callback error in
this contract means progress cancellation or an error returned by the
preconditioner.

## Final true-residual verification

Every normal algorithmic exit has a finite true-residual decision:

- initial convergence and zero budget use the already computed true initial
  residual;
- recurrence-estimate convergence may cache an immediately verified true
  residual;
- exhaustion, stagnation, QR breakdown, and Lanczos closure recompute
  `b-Ax` unless a valid verification for the same `x` is already cached.

The true residual controls status:

- at or below tolerance: `SPARSE_OK`, `converged=1`;
- above tolerance: `SPARSE_ERR_NOT_CONVERGED`, `converged=0`;
- non-finite/invalid: `SPARSE_ERR_NUMERIC`, `converged=0`, residual NaN.

Breakdown records why recurrence stopped and does not override a satisfying
true residual. A lucky breakdown therefore publishes both `breakdown=1` and
`converged=1`. Stagnation similarly remains observable if final verification
happens to satisfy tolerance.

## Status-qualified output guarantees

| Status class | `x` / `X` | Iterations | Residual | Flags and history |
| --- | --- | --- | --- | --- |
| `SPARSE_OK` | Accepted finite approximation; zero RHS is canonical zero | Completed updates; block maximum | Finite true relative residual; block maximum | `converged=1`; event flags retained; stored history count |
| `SPARSE_ERR_NOT_CONVERGED` | Latest finite approximation | Completed updates; block maximum | Finite true relative residual; block maximum | `converged=0`; event flags retained; stored history count |
| Selected `SPARSE_ERR_NUMERIC` | May be partially updated | Completed updates before failure | NaN | `converged=0`; prior event flags and stored history retained |
| `SPARSE_ERR_CANCELLED` | Latest approximation before cancelled work | Prior completed updates | Latest finite estimate when available, not a final true residual | `converged=0`; prior event flags and stored history retained |
| Null/badarg/shape/alloc or propagated preconditioner error | Numerical content unspecified; no ownership transfer | Unspecified | Unspecified | Unspecified, except lifecycle/no-leak rules |

Tests for a hard error assert status, absence of forbidden calls or writes,
memory safety, and explicitly documented lifecycle effects. They must not rely
on incidental zero-initialization of result fields.

## Reusable-handle lifecycle

1. A zeroed or explicitly initialized handle is valid.
2. `sparse_iter_handle_prepare_minres` requires a non-null handle and `n >= 1`.
3. Successful explicit prepare reserves the eight-vector preconditioned layout
   and therefore supports later preconditioned or unpreconditioned solves.
4. Same-or-smaller solves reuse storage without allocation. Capacity metadata
   is monotonic and describes retained usable capacity, not merely the most
   recent dimension.
5. A zeroed or underprepared handle may grow on demand. An unpreconditioned
   six-vector allocation may later grow to the eight-vector layout.
6. Growth allocates replacement storage before releasing retained storage.
   Failed growth preserves the prior capacity and permits immediate same-size
   reuse and later successful retry.
7. Every solve zeros active recurrence state. No basis vector, direction,
   result flag, callback context, or history count leaks between calls.
8. The handle remains reusable after success, non-convergence, breakdown,
   numeric failure, cancellation, allocation failure, and propagated
   preconditioner failure.
9. `sparse_iter_handle_free` is null-safe and repeatable and restores a
   non-null handle to zero state.
10. A single handle is not concurrently shareable. Distinct handles and
    one-shot calls are reentrant and share no mutable numerical state.

Handle-null and missing-owner allocation errors can occur before the common
core resets `result`; their numerical result fields remain hard-error
unspecified.

## Block adapter contract

Block MINRES remains an ordered adapter over independent scalar solves, not a
native block recurrence.

### Column execution

- Validate the entire block before solving column zero.
- Visit columns in increasing index order.
- Zero-RHS and initially converged columns follow scalar rules.
- `SPARSE_OK` and `SPARSE_ERR_NOT_CONVERGED` are normal per-column outcomes;
  continue to later columns.
- A selected numeric failure, cancellation, allocation failure, invalid
  preconditioner, or propagated callback error is fail-fast. Do not invoke a
  preconditioner/callback or mutate `X` for a later column.
- Earlier normally completed columns retain their documented outputs. The
  failing column follows its scalar status-qualified output rule.

### Aggregate result after all normal columns

- `iterations` is the maximum completed scalar iteration count.
- `residual_norm` is the maximum finite final true relative residual.
- `converged=1` only when every column converged.
- `breakdown` and `stagnated` are OR reductions over columns, including lucky
  breakdowns.
- Return `SPARSE_OK` only when every column converged; otherwise return
  `SPARSE_ERR_NOT_CONVERGED`.

For a selected numeric failure, return `SPARSE_ERR_NUMERIC`, residual NaN,
`converged=0`, maximum completed iterations seen through the failing column,
OR-reduced flags through that column, and the retained stored history count.
Other fail-fast hard errors retain the public best-effort/unspecified aggregate
numerical fields.

### Block callback and history sequence

The scalar options apply independently to each column. Callback traces are
concatenated in column order; scalar iteration/step numbers restart at zero for
each column. The current ABI has no column identifier, so callers needing
per-column callback identity must solve columns explicitly.

Residual-history samples are concatenated in column order into the one caller
buffer. Capacity is global for the block call. Once full, later samples are
not written. `result.residual_history_count` is the total number stored, not
the sum of unbounded per-column sample counts. Stagnation windows remain
per-column and never span a column boundary.

This deterministic rule replaces the observed overwrite-from-index-zero and
zero aggregate count behavior.

## Independent oracle rules

- Expected statuses, iterations, flags, and traces are fixture constants or
  are derived without calling production MINRES.
- Small diagonal, tridiagonal, singular, and KKT cases use analytical or
  hexadecimal-power-of-two expectations where practical.
- General true residuals are accumulated in long double from frozen dense
  matrix/RHS data, not through `sparse_matvec` or a MINRES recurrence value.
- Residual comparisons reject NaN and infinity before applying an
  absolute-plus-relative bound tied to fixture scale.
- Rank and symmetry expectations are independently checked for breakdown
  fixtures; a production `breakdown` flag is never its own oracle.
- Extreme-scale fixtures use powers of two to make overflow and underflow
  classification reproducible across compilers.
- Mutation tests must prove rejection of wrong status, off-by-one iteration,
  stale flags, omitted callback/history events, false convergence, NaN-blind
  comparisons, later-column work after a hard error, and non-monotonic handle
  capacity.

## Accepted repair targets

The following Day 1 observations conflict with this contract:

1. NaN and infinite tolerances are accepted.
2. Successful preconditioner output is not explicitly checked element-wise
   before dot-product classification.
3. Cancellation does not publish the latest finite estimate/history contract.
4. MINRES capacity metadata can shrink after a smaller solve.
5. Block history overwrites per column and aggregate history count remains
   zero.
6. Block execution continues after hard errors and numeric failure is allowed
   to override an earlier different hard error.
7. Permissive stagnation and breakdown tests accept incompatible outcomes
   without independent residual/status authority.
8. The shared public breakdown summary says only GMRES can converge with a
   breakdown flag; it must also describe accepted MINRES lucky breakdown.

These become expected pre-repair oracle discrepancies. They are not reasons to
relax the contract.

## Acceptance decision

Every Day 1 terminal path now has a defined status, completed-iteration rule,
residual rule, flag rule, callback/history sequence, and output guarantee or an
explicit hard-error unspecified boundary. Invalid preconditioners, selected
computed failures, lucky/unresolved breakdown, cancellation, allocation, and
normal non-convergence are distinct. The independent oracle may begin.
