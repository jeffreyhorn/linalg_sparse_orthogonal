# Day 1: MINRES Surface and Contract Inventory

**Date:** 2026-12-13

**Source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

**Purpose:** Freeze the observed MINRES implementation, ownership, and test
surface before Sprint 230 changes numerical or lifecycle semantics.

## Scope and public routes

| Public route or object | Implementation owner | Numerical/workspace owner | Primary test owner |
| --- | --- | --- | --- |
| `sparse_solve_minres` | `src/sparse_iterative_minres.c` | Local `sparse_iter_workspace_t`; common MINRES core | `tests/test_minres.c` |
| `sparse_solve_minres_with_handle` | `src/sparse_iterative_minres.c` | Caller handle via `s49_iter_handle_ensure`; common MINRES core | `tests/test_iterative.c`, `tests/test_iterative_handle_helpers.h` |
| `sparse_iter_handle_prepare_minres` | `src/sparse_iterative.c` | Eight-vector prepared slab | `tests/test_iterative_handle_helpers.h` |
| `sparse_iter_handle_init/free` | `src/sparse_iterative.c` | Opaque owner plus retained double/int slabs | `tests/test_iterative_handle_helpers.h` |
| `sparse_minres_solve_block` | `src/sparse_iterative_block.c` | Sequential independent calls to one-shot MINRES | `tests/test_minres.c` |
| Shared result/options types | `include/sparse_iterative.h` | Caller-owned records and buffers | Mixed iterative suites |

There is no matrix-free MINRES API and no reusable-handle block MINRES API.
The block route is an adapter over independent scalar solves; it is not a
shared block Lanczos implementation.

## Call graph

```text
sparse_solve_minres
  -> initialize local sparse_iter_workspace_t
  -> sparse_solve_minres_with_workspace_internal
       -> reset result
       -> validate pointers, shape, options, vectors, and RHS norm
       -> sparse_iter_workspace_prepare_minres
            -> sparse_iter_workspace_reserve_doubles
            -> zero 6*n or 8*n active doubles
       -> sparse_iter_stag_init
       -> sparse_matvec(A, x) and true initial residual
       -> optional preconditioner and initial v^T z
       -> Lanczos/implicit-QR recurrence
            -> optional progress callback before each attempted update
            -> sparse_matvec and optional preconditioner
            -> x update
            -> verbose callback and residual-history sample
            -> optional in-loop true-residual verification
       -> final sparse_matvec and true-residual verification
       -> result publication / cleanup
  -> sparse_iter_workspace_free

sparse_solve_minres_with_handle
  -> s49_iter_handle_ensure
       -> allocate and initialize opaque workspace owner when absent
  -> sparse_solve_minres_with_workspace_internal

sparse_iter_handle_prepare_minres
  -> s49_iter_handle_ensure
  -> sparse_iter_workspace_prepare_minres(with_precond = 1)

sparse_minres_solve_block
  -> reset aggregate result and validate block envelope
  -> for every RHS column, even after an earlier error:
       -> sparse_solve_minres (new local workspace per column)
       -> aggregate maximum iterations/residual and OR flags
  -> numeric failure dominates first other hard error
  -> otherwise first hard error dominates NOT_CONVERGED
```

## Workspace and ownership map

| Object | Owner and lifetime | Current behavior |
| --- | --- | --- |
| `A`, `b`/`B` | Caller, borrowed for call | Never retained or freed. Matrix is assumed symmetric; symmetry is not checked. |
| `x`/`X` | Caller, mutable | Initial guess on entry; accepted approximation on normal returns; may be partially updated on hard/numeric returns. |
| `result` | Caller, scalar fields only | Core resets it before normal validation. Handle-null or missing-owner allocation failure occurs before the core reset. |
| Residual-history storage | Caller | Scalar core writes recurrence estimates up to capacity. Block columns reuse the same buffer from index zero and aggregate result leaves its count at zero. |
| Progress/verbose callback records | Solver stack | Progress callback runs before an attempted update; verbose callback runs after an update. Records are not retained. |
| Preconditioner vectors | Solver workspace | Borrowed for callback duration. Callback errors are propagated without final verification. |
| One-shot double slab | Local workspace | Six vectors without a preconditioner; eight with one; freed on return. |
| Prepared/handle double slab | Caller handle | Prepare reserves eight vectors. Later solves reuse/grow the slab; numerical state is zeroed and not retained. |
| Stagnation ring | Per scalar call | Separate allocation only for positive window; freed after initialization on every observed core exit. |
| Block temporary state | One scalar call per column | No shared block slab. A later column still runs after an earlier column hard-fails. |

`sparse_iter_workspace_reserve_doubles` grows atomically by allocating before
freeing retained storage. However, `sparse_iter_workspace_prepare_minres`
assigns `ws->n_capacity = n` after every prepare. A smaller solve can therefore
reduce the metadata even though the larger allocation remains retained. This
is a lifecycle contract candidate, not a Day 1 source change.

## Validation and recurrence order

Observed order in the common scalar core after a workspace owner exists:

1. Zero all `result` fields.
2. Reject null `A`, `b`, `x`, or internal workspace.
3. Reject a nonsquare matrix.
4. Select defaults; reject only `max_iter < 0` or `tol < 0`.
5. Return converged success for `n == 0`.
6. Reject non-finite nonempty `b` or initial `x` as `SPARSE_ERR_BADARG`.
7. Compute `||b||`; zero RHS zeros `x` and succeeds; non-finite norm is a
   computed numeric failure.
8. Allocate/zero the MINRES slab, then allocate optional stagnation state.
9. Compute `r0 = b - A*x`, its norm, and overflow-safe relative residual.
10. Accept initial convergence before preconditioning. Return initial residual
    with `SPARSE_ERR_NOT_CONVERGED` for zero budget before preconditioning.
11. If preconditioned, apply the preconditioner and compute `v^T z`: non-finite
    is numeric failure, negative is `BADARG`, and zero is
    `NOT_CONVERGED` with `breakdown=1`.
12. Normalize Lanczos vectors and reject non-finite normalized values.
13. For each one-based loop iteration, invoke progress with zero-based
    `step=iter-1`; cancellation returns immediately.
14. Apply `A`, calculate alpha, form the next Lanczos vector, optionally apply
    the preconditioner, and compute beta-new.
15. Form QR quantities. If gamma is below `DROP_TOL`, mark breakdown, decrement
    `iter`, and exit before updating `x`.
16. Update the direction and `x`; reject non-finite `x`; compute the recurrence
    residual estimate; report callback/history using zero-based `iter-1`.
17. If the estimate meets tolerance, recompute a true residual immediately and
    accept only if that true residual also meets tolerance.
18. Check stagnation. Then rotate recurrence storage. If beta-new is too small,
    mark breakdown and exit after the completed update.
19. On an ordinary exit, use the cached verified residual or recompute a final
    true residual, clamp iteration count to the budget, publish all flags, and
    return `OK` or `NOT_CONVERGED`.
20. On a selected computed failure, clamp the count, publish residual `NaN`,
    preserve the bounded history count, clear convergence, and return
    `SPARSE_ERR_NUMERIC`.

## Current terminal and output matrix

| Terminal class | Status and observed publication | Classification for Day 2 |
| --- | --- | --- |
| Empty system | `OK`, zero iterations/residual, converged | Specified current behavior |
| Zero RHS | `OK`, canonical zero `x`, zero iterations/residual, converged | Specified current behavior |
| Acceptable initial guess | `OK`, zero iterations, finite true initial residual, no preconditioner | Specified current behavior |
| Zero budget | `NOT_CONVERGED`, zero iterations, finite true initial residual, no preconditioner | Specified current behavior |
| Negative initial `v^Tz` | `BADARG`, reset/best-effort result | Documented; exact block propagation needs freeze |
| Zero initial `v^Tz` | `NOT_CONVERGED`, zero iterations, initial residual, `breakdown=1` | Documented; underflow and block aggregation need oracle |
| Non-finite initial/late recurrence | `NUMERIC`, residual `NaN`, no convergence claim | Specified selected numeric class |
| Gamma breakdown before update | `NOT_CONVERGED` unless final residual passes; no update counted; `breakdown=1` | Candidate: exact lucky/unresolved rules need freeze |
| Beta-new breakdown after update | Final verification; current loop index retained; `breakdown=1` | Candidate: completed-step count and callback/history consistency |
| Recurrence-estimate convergence | In-loop true verification, then final/cached publication | Specified principle; tolerance/oracle still needed |
| Stagnation | Final true verification; `stagnated=1` when tracker fires | Candidate: exact count and numeric trajectory |
| Exhausted budget | Final true verification; count clamped to budget | Specified current behavior |
| Progress cancellation | `CANCELLED`; only iterations explicitly updated; no final true residual | Hard-error fields documented unspecified; candidate normalization |
| Preconditioner callback error | Error propagated immediately; no final true residual | Hard-error fields documented unspecified |
| Workspace/stagnation allocation failure | `ALLOC`; one-shot frees local state, handle retains prior slab where applicable | Failure atomicity needs complete tests |

### Option-validation discrepancy

The header promises `BADARG` for invalid options, while the core checks only
negative tolerance. `NaN` and positive infinity are not rejected. A NaN
tolerance makes every convergence comparison false; infinity can accept any
finite initial residual. Finite tolerance validation is a repair candidate.

### Iteration, callback, and history discrepancy

- Progress uses the attempted update number before work; verbose callback and
  history use the same zero-based number after a completed update.
- History stores recurrence estimates, not initial or final true residuals.
- A gamma breakdown exits before callback/history; a beta-new breakdown exits
  after both. Day 2 must bind `result.iterations` to completed updates on both.
- Cancellation publishes `iter-1`, but no status-qualified residual or flag
  contract exists.
- The callback type is `void`; "callback error" in this sprint therefore means
  progress cancellation or a preconditioner callback error, not a verbose
  callback return value.

## Block adapter behavior

The public block route validates `A`, `B`, `X`, `nrhs`, shape, and offset
overflow, then invokes one-shot scalar MINRES independently for each column.
It does not validate options itself, share a handle, or stop after a hard
error.

| Aggregate field/decision | Current rule | Classification |
| --- | --- | --- |
| `iterations` | Maximum scalar result count | Documented current behavior |
| `residual_norm` | Maximum finite scalar residual; NaN if any scalar returned numeric or a non-finite residual | Principle documented; hard-error residual omission needs freeze |
| `converged` | All scalar results converged and no numeric failure | Documented current behavior |
| `stagnated`, `breakdown` | OR across scalar result flags | Useful current behavior; needs mixed-column oracle |
| `residual_history_count` | Left zero by aggregate reset | Unspecified/candidate repair |
| callback/history buffers | Same option object reused for each column; histories overwrite from slot zero and callbacks have no column identity | Unspecified/candidate repair |
| hard-error precedence | Numeric dominates; otherwise first non-OK/non-NOT_CONVERGED error; otherwise aggregate NOT_CONVERGED | Unspecified/candidate repair |
| work after hard error | Remaining columns still execute and may mutate `X` or invoke callbacks | Unspecified/candidate repair |

The aggregate result cannot identify which column failed. Day 2 must choose a
bounded, testable contract without inventing a new ABI during this sprint.

## Test and registration inventory

### Direct owners

| Binary | Relevant coverage | Make/CMake registration |
| --- | --- | --- |
| `test_minres` | 49 scalar/block tests: validation, SPD/indefinite/KKT, preconditioning, scale, direct-solver comparison, zero budget, initial zero beta, numeric failure, final-count clamp | `TEST_BINS`; `add_sparse_test(test_minres)` |
| `test_iterative` | Public MINRES handle prepare/reuse/growth and growth-allocation recovery | `TEST_BINS`; `add_sparse_test(test_iterative)` |
| `test_stagnation` | Stagnation, history, verbose callback, breakdown, and cross-solver behavior | `TEST_BINS`; `add_sparse_test(test_stagnation)` |

### Secondary owners

- `test_block_solvers` owns CG/GMRES block infrastructure and is relevant to
  any shared adapter change, but currently contains no MINRES block test.
- `test_cross_solver_oracle` is an SPD pilot that currently compares LU,
  Cholesky, QR, and CG; it does not include MINRES despite its name.
- `test_threads` has no focused independent-handle MINRES concurrency case.
- `test_ic`, integration suites, and examples exercise related
  preconditioners or MINRES use but do not freeze this contract.

Make and CMake both register `test_minres`, `test_iterative`,
`test_stagnation`, `test_block_solvers`, and `test_cross_solver_oracle` as
ordinary test executables. There is no named `minres_contract` Make target,
CTest label, or focused hosted compiler/index-width matrix yet.

### Existing strengths

1. Sprint 217 regressions already protect initial convergence and zero-budget
   ordering before Lanczos initialization.
2. Final numeric-failure iteration count is clamped to the budget.
3. The core checks finite caller vectors, normalized Lanczos vectors, selected
   recurrence values, updated `x`, and true residuals.
4. One-shot and handle routes share a single numerical implementation.
5. Existing block tests compare block results with independent scalar solves
   for ordinary successful cases.

### Gaps retained for Sprint 230

1. No independent table-driven oracle freezes exact status, count, flags,
   traces, and long-double true residual across one-shot, handle, and block.
2. NaN/infinite tolerance behavior is not rejected or directly tested.
3. Initial/late/lucky/unresolved breakdown tests are permissive and do not
   independently distinguish the terminal classes.
4. The stagnation fixture explicitly accepts either numeric failure,
   stagnation, or full exhaustion depending on trajectory; on this baseline it
   passed with `SPARSE_ERR_NUMERIC`, 3295 iterations, and residual `NaN`.
5. `test_minres_residual_history` claims monotonic MINRES residuals using an
   estimate-only trace; the public docs correctly say finite-precision true
   residuals need not decrease every iteration.
6. No focused tests freeze progress cancellation, preconditioner error output,
   exact callback/history counts at every terminal, or nested callback safety.
7. Handle tests do not cover every terminal class, dimension alternation,
   monotonic capacity metadata, repeated allocation interruption, or
   concurrent independent handles.
8. Block tests do not freeze mixed hard errors, aggregate precedence,
   callback/history overwrite, cancellation, partial output, or processing of
   columns after a failure.
9. No dedicated MINRES contract registration or exact-head hosted matrix is
   present.

## Focused baseline evidence

The baseline used isolated Make trees so index-width results could not share
objects or configuration receipts.

```sh
make BUILDDIR=build/sprint230-day1-idx32 SPARSE_IDX_BITS=32 \
  build/sprint230-day1-idx32/test_minres \
  build/sprint230-day1-idx32/test_iterative \
  build/sprint230-day1-idx32/test_block_solvers \
  build/sprint230-day1-idx32/test_stagnation \
  build/sprint230-day1-idx32/test_cross_solver_oracle

make BUILDDIR=build/sprint230-day1-idx64 SPARSE_IDX_BITS=64 \
  build/sprint230-day1-idx64/test_minres \
  build/sprint230-day1-idx64/test_iterative \
  build/sprint230-day1-idx64/test_block_solvers \
  build/sprint230-day1-idx64/test_stagnation \
  build/sprint230-day1-idx64/test_cross_solver_oracle
```

| Width | `test_minres` | `test_iterative` | `test_block_solvers` | `test_stagnation` | `test_cross_solver_oracle` | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 49 / 752 | 115 / 1,556 | 33 / 536 | 47 / 322 | 1 / 42 | 245 tests / 3,208 assertions |
| 64 | 49 / 752 | 115 / 1,556 | 33 / 536 | 47 / 322 | 1 / 42 | 245 tests / 3,208 assertions |

All listed tests and assertions passed in both widths on Darwin 24.6.0 x86_64
with the maintained C11 Make build. These are mixed-suite regression results,
not proof that current ambiguous semantics are correct.

## Day 1 classification summary

| Finding | Classification |
| --- | --- |
| Initial convergence and zero budget precede preconditioner/Lanczos work | Specified current behavior |
| One-shot and handle share the same numerical core | Intentional architecture |
| Block delegates independent scalar solves | Intentional architecture with incomplete aggregate contract |
| Final true residual controls ordinary scalar success | Specified current behavior |
| Selected computed failures publish NaN and no convergence claim | Specified current behavior |
| NaN/infinite tolerance acceptance | Repair candidate |
| Initial zero-beta and late breakdown distinctions | Partly documented; oracle/contract candidate |
| Completed-update count around gamma/beta-new breakdown | Repair candidate |
| Progress versus verbose/history cadence | Observed but not fully specified |
| Cancellation/preconditioner-error result fields | Intentionally unspecified today; Day 2 decision required |
| Non-monotonic MINRES `n_capacity` metadata | Lifecycle repair candidate |
| Block history/callback/error precedence and continued work | Unspecified/repair candidate |
| Permissive stagnation and breakdown assertions | Test-authority repair candidate |

## Completion assessment

Every public MINRES route and reusable object now has a named implementation,
workspace, result, and test owner. Current differences have been classified as
specified, intentionally unspecified, or repair candidates. Day 1 changes no
numerical source and makes no claim beyond the recorded local baseline.
