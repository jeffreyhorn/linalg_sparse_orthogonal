# Day 1: CG Surface and Contract Inventory

## Purpose

This artifact records the Sprint 229 starting point before the status contract, independent oracle, or implementation repairs are frozen. It covers only the conjugate-gradient family named by the Epic: assembled one-shot, assembled reusable-handle, matrix-free, and block CG.

The inventory is descriptive. A difference marked **unspecified** or **candidate repair** is not accepted merely because it exists in the current implementation. Day 2 owns the normative decision.

## Source identity and reviewed surface

- Base source commit: `075a94c1fffa254174a6e8ebe24bd7f5a588befa`.
- Public declarations and result/options documentation: `include/sparse_iterative.h`.
- Scalar assembled and matrix-free implementation: `src/sparse_iterative.c`.
- Block implementation: `src/sparse_iterative_block.c`.
- Shared result, finite, residual, callback, history, and internal-entry helpers: `src/sparse_iterative_internal.h`.
- Reusable workspace owner and typed views: `src/sparse_iterative_workspace_internal.h` and `src/sparse_iterative_workspace_internal.c`.
- Primary tests: `tests/test_iterative.c`, `tests/test_iterative_handle_helpers.h`, `tests/test_block_solvers.c`, and `tests/test_stagnation.c`.
- Secondary integration/preconditioner owners: `tests/test_ic.c`, `tests/test_ilu.c`, `tests/test_cross_solver_oracle.c`, `tests/test_integration.c`, `tests/test_omp.c`, and Sprint integration binaries.
- Build registration: `Makefile` and `CMakeLists.txt`.

## Public entry points and implementation owners

| Public surface | Implementation owner | Workspace owner | Direct test owner | Day 1 classification |
| --- | --- | --- | --- | --- |
| `sparse_solve_cg` | Thin wrapper in `src/sparse_iterative.c`; creates a zeroed handle, calls `sparse_solve_cg_with_handle`, then frees it | Temporary public handle and its internal workspace | `tests/test_iterative.c` | Intentional one-shot adapter |
| `sparse_solve_cg_with_handle` | `src/sparse_iterative.c`; ensures an internal workspace and calls `sparse_solve_cg_with_workspace_internal` | Caller-owned `sparse_iter_handle_t` owns heap state until `sparse_iter_handle_free` | `tests/test_iterative_handle_helpers.h` through `test_iterative` | Intentional reusable adapter; growth/failure corpus incomplete |
| `sparse_solve_cg_with_workspace_internal` | Core assembled algorithm in `src/sparse_iterative.c` | Borrowed reusable workspace view | Exercised through both public assembled entry points | Internal single source of assembled numerical semantics |
| `sparse_solve_cg_mf` | Independent scalar algorithm in `src/sparse_iterative.c` | Local stack owner with heap vector slab | `tests/test_iterative.c` | Intended numerical peer; duplicated loop requires differential proof |
| `sparse_cg_solve_block` | Shared-SpMV multi-column algorithm in `src/sparse_iterative_block.c` | Local stack owner with heap double/int slabs | `tests/test_block_solvers.c` | Intentional block algorithm; several option/result semantics unspecified |
| `sparse_iter_handle_init` / `sparse_iter_handle_prepare_cg` / `sparse_iter_handle_free` | `src/sparse_iterative.c` | Public handle owns opaque workspace, double slab, and optional int slab | `tests/test_iterative_handle_helpers.h` | Public lifecycle; direct CG growth and post-failure reuse coverage incomplete |

There is no public reusable-handle block CG entry point and no reusable-handle matrix-free CG entry point. Sprint 229 does not infer or add those APIs on Day 1.

## Call graph

```text
sparse_solve_cg
  -> sparse_solve_cg_with_handle
       -> s49_iter_handle_ensure
            -> sparse_malloc_array(workspace owner), when absent
            -> sparse_iter_workspace_init
       -> sparse_solve_cg_with_workspace_internal
            -> s85_iter_result_reset
            -> s85_iter_handle_trivial_system
            -> sparse_iter_workspace_prepare_cg
                 -> sparse_iter_workspace_reserve_doubles (4*n doubles)
            -> sparse_iter_stag_init (optional separate allocation)
            -> sparse_matvec / vector helpers / optional preconditioner
            -> reshist_record / iter_report / optional progress callback
            -> final sparse_matvec and true relative residual
  -> sparse_iter_handle_free

sparse_iter_handle_prepare_cg
  -> s49_iter_handle_ensure
  -> sparse_iter_workspace_prepare_cg

sparse_solve_cg_mf
  -> s85_iter_result_reset
  -> s85_iter_handle_trivial_system
  -> local sparse_iter_workspace_t
       -> sparse_iter_workspace_prepare_cg (4*n doubles)
  -> caller matvec / vector helpers / optional preconditioner
  -> reshist_record / iter_report / optional progress callback
  -> final caller matvec and true relative residual
  -> sparse_iter_workspace_free

sparse_cg_solve_block
  -> s85_iter_result_reset
  -> local sparse_iter_workspace_t
       -> sparse_iter_workspace_prepare_block_cg
            -> four n*nrhs double vectors (R, Z, P, AP)
            -> three nrhs double arrays (bnorms, rz, rnorms)
            -> one nrhs int array (conv)
  -> sparse_matvec_block / vector helpers / per-column preconditioner
  -> final sparse_matvec_block and per-column true relative residuals
  -> aggregate result publication
  -> sparse_iter_workspace_free
```

## Workspace and ownership inventory

| Object | Owner | Lifetime | Publication/cleanup behavior |
| --- | --- | --- | --- |
| `SparseMatrix A` or matrix-free operator context | Caller | Entire solve | Borrowed; CG does not retain or free it. |
| `b` / `B` | Caller | Entire solve | Borrowed read-only by contract. |
| `x` / `X` | Caller | Before, during, and after solve | Initial guess on entry; approximation on normal completion; may be partially updated on documented computed/hard failures. |
| `sparse_iter_result_t` | Caller | Call boundary | Scalar fields only; no nested allocation. Core paths reset it before validation, with the handle-owner allocation exception below. |
| Residual-history buffer | Caller | Entire scalar solve | Solver writes at most supplied capacity; does not allocate, retain, or free it. |
| Progress/callback records | Solver stack | Callback invocation only | Borrowed by callback; must not be retained. |
| Preconditioner input/output vectors | Solver workspace | Callback invocation only | Borrowed; callback must fully write output on success and must not retain either vector. |
| Public iterative handle | Caller | Across solves until free | Owns opaque workspace state; free is null/zero safe and resets the handle. |
| CG reusable double slab | Handle/internal workspace | Across prepared solves | Four `n`-element vectors. Growth allocates replacement first and frees old storage only after allocation succeeds. |
| Matrix-free CG double slab | Local workspace | One call | Four `n`-element vectors; freed on every path after preparation. |
| Block double slab | Local workspace | One call | `4*n*nrhs + 3*nrhs` doubles; freed on every path after preparation. |
| Block integer slab | Local workspace | One call | `nrhs` convergence flags; if int reserve fails after double reserve, local cleanup frees the retained double slab. |
| Stagnation ring | Scalar assembled/matrix-free solve | One call | Allocated only for a positive window; freed on scalar terminal paths after initialization. |

### Handle allocation boundary

`sparse_solve_cg_with_handle` calls `s49_iter_handle_ensure` before entering the core function that resets `result` and validates `A`, `b`, `x`, shape, or options. Therefore:

- a null handle returns `SPARSE_ERR_NULL` before result reset;
- failure to allocate a missing workspace owner returns `SPARSE_ERR_ALLOC` before result reset;
- after an owner exists, core validation resets result first;
- workspace growth uses allocate-before-free, so an existing double slab survives failed growth;
- creating an owner followed by failure of its first vector-slab allocation leaves a valid empty owner for retry.

Public documentation already limits hard-error fields to best-effort/unspecified unless documented otherwise. Day 2 must decide whether this observed distinction remains intentionally unspecified or is normalized.

## Validation and terminal-flow inventory

### Assembled one-shot and reusable-handle core

Observed order after the handle owner is available:

1. Reset `result` to zero.
2. Reject null `A`, `b`, or `x`; reject null internal workspace.
3. Reject a nonsquare matrix.
4. Select defaults when `opts == NULL`; reject negative `max_iter` or `tol`.
5. Reject non-finite nonempty `b` or initial `x`.
6. For `n == 0`, return converged success. For zero RHS, zero `x` and return converged success.
7. Reject a non-finite RHS norm as computed numeric failure.
8. Prepare four-vector workspace and optional stagnation storage.
9. Compute `r0 = b - A*x0` and its relative residual.
10. Reject a non-finite initial relative residual as numeric failure.
11. Only when budget is positive and the initial residual exceeds tolerance, apply the preconditioner, initialize `p`, and compute/check `r^T z`.
12. At each loop top, recheck convergence, invoke progress cancellation, then issue the verbose callback/report.
13. Compute/check `p^T A p`; a near-zero value marks breakdown and exits before an update.
14. Update `x` and `r`, compute/check relative residual, record post-update history, and terminate before recurrence if converged or budget-exhausted.
15. Check stagnation, then apply preconditioner and prepare the next recurrence.
16. Recompute the true residual from `b - A*x`, publish aggregate scalar fields, and return `SPARSE_OK` or `SPARSE_ERR_NOT_CONVERGED`.

### Matrix-free scalar core

The matrix-free path follows the same numerical ordering from initial residual through final verification, but owns a local workspace and propagates errors from both initial/final and recurrence matvec callbacks. It is a duplicated algorithm rather than an adapter around the assembled core.

### Block core

Observed order:

1. Reset `result`; reject null `A`, `B`, or `X`.
2. Reject negative `nrhs`; treat a zero right-hand-side count (`nrhs == 0`) as converged success before shape validation.
3. Reject nonsquare `A`; reject negative `max_iter` or `tol`.
4. Treat `n == 0` as converged success.
5. Validate `n*nrhs`, the implementation's `INT32_MAX` block bound, and finite `B`/initial `X`.
6. Prepare local block workspace.
7. Compute each RHS norm; zero-RHS columns zero their corresponding `X` and use a denominator sentinel of one.
8. Compute all initial residuals with shared block SpMV.
9. Mark initially converged columns. Only active columns with positive budget apply preconditioning and initialize recurrence products.
10. For each outer step, stop if all columns converged; set aggregate completed iteration to `iter + 1`; perform shared block SpMV.
11. Per active column, check `p^T A p`; exact zero currently skips that column without recording a breakdown flag.
12. Update `X`/`R`; terminate that column before recurrence when converged or at the last budgeted step; otherwise prepare its next recurrence.
13. Recompute true residuals for all columns, publish maximum residual and maximum iterations, and return success only if all columns pass tolerance.

## Observable-behavior matrix

| Behavior | Assembled scalar | Matrix-free scalar | Block | Classification for Day 2 |
| --- | --- | --- | --- | --- |
| Null required input | `SPARSE_ERR_NULL`; core resets result unless handle/owner fails first | `SPARSE_ERR_NULL`; result reset | `SPARSE_ERR_NULL`; result reset | Mostly documented; handle exception remains hard-error unspecified |
| Invalid shape/dimension | Nonsquare is `SPARSE_ERR_SHAPE` | Negative `n` is `SPARSE_ERR_BADARG` | Negative `nrhs` is `BADARG`; nonsquare is `SHAPE` | Intentional surface-specific validation |
| Negative options | `SPARSE_ERR_BADARG` | Same | Same | Documented |
| NaN tolerance | Not rejected; comparisons remain false and path normally returns not converged | Same | Same; explicit regression exists | **Unspecified/candidate repair** |
| Non-finite caller vector | `SPARSE_ERR_BADARG` before zero-RHS shortcut | Same | Entire `B`/`X` rejected before column work | Documented and regression-covered |
| Empty system | Converged success | Converged success | Converged success; `nrhs == 0` precedes shape check | Mostly intentional; validation precedence needs freeze |
| Zero RHS | Zeros `x`, zero iterations, converged success | Same | Zeros each zero-RHS column | Documented behavior; mixed block precedence needs oracle |
| Initial convergence | No preconditioner or recurrence product; final true residual still checked | Same, with final matvec callback | Column marked and skipped; final shared SpMV | Historical regression covered |
| Zero budget, not converged | No preconditioner/recurrence; final true residual; not converged | Same | Active columns skip recurrence; final shared residual; not converged | Historical behavior; exact callbacks/history need contract |
| Verbose callback | At top of each attempted scalar iteration, before update | Same | Ignored | **Block behavior unspecified/candidate repair** |
| Progress cancellation | At top of each attempted scalar iteration; partial result fields | Same | Ignored | **Block behavior unspecified/candidate repair** |
| Residual history | Post-update scalar relative residual, capacity-clamped count | Same | Ignored | **Block behavior unspecified/candidate repair** |
| Stagnation | Post-update check; exits to final verification | Same | Ignored | **Block behavior unspecified/candidate repair** |
| Post-update convergence | Records history, increments completed step, skips recurrence | Same | Marks column converged, zeros its direction, skips recurrence | Historical overflow regressions covered |
| Budget exhaustion after update | Increments completed step, skips recurrence | Same | Skips recurrence on final step | Intentional |
| Pre-update `pAp` breakdown | Sets scalar `breakdown=1`, no step counted, final verification | Same | Exact zero silently skips active column; no result flag | **Block behavior candidate repair** |
| Late `rz` denominator breakdown | Occurs after an update; exits with zero-based `iter` | Same | Uses beta zero when old `rz` is zero | **Completed-step semantics candidate repair** |
| Computed non-finite value | `SPARSE_ERR_NUMERIC`, `converged=0`, residual NaN, completed/history counts retained as supplied | Same | Same aggregate numeric result with `max_iter_done` | Documented selected numeric-failure class |
| Preconditioner error | Propagated; no final verification; `x` may be partially updated | Same | Propagated; earlier columns/steps may be updated | Hard-error outputs documented as unspecified |
| Matvec error | Assembled matrix call is not a caller callback | Propagated; no final verification when callback fails | Internal block SpMV error propagated | Matrix-free call-count and result guarantees need oracle |
| Normal terminal result | Final true residual controls success/not-converged | Same | Final true residual for every column controls aggregate status | Documented |

## Iteration, callback, and history baseline

- Scalar `iter_report` and progress cancellation are issued at the top of an iteration with a zero-based iteration number and the pre-update relative residual.
- Scalar residual history records the post-update recurrence residual, not the initial residual and not the separately recomputed final true residual.
- On ordinary convergence or final-budget completion after an update, scalar code increments `iter` before leaving the loop. Existing tests expect callback count and history count to equal completed iterations in ordinary solves.
- If stagnation triggers after an update, or a recurrence-denominator breakdown triggers after the update, scalar code leaves with the current zero-based loop index. That can report one fewer completed update than convergence/max-budget paths. This is a candidate contract discrepancy, not yet repaired.
- Block `max_iter_done` is set to `iter + 1` before each shared block step and therefore reports the maximum outer step attempted. It has no per-column iteration output.
- Block options reuse `sparse_iter_opts_t`, but callback, progress, history, and stagnation fields are not read by the implementation.

## Output and result guarantees by return class

| Return class | Current documented/observed guarantees | Day 1 note |
| --- | --- | --- |
| `SPARSE_OK` | `x`/`X` contains accepted approximation; final true relative residual is reported; `converged=1` | Zero RHS is special-cased to exact zero output. |
| `SPARSE_ERR_NOT_CONVERGED` | `x`/`X` contains latest approximation; final true relative residual is reported; `converged=0`; iteration, stagnation, and breakdown fields describe the path where implemented | Block does not expose per-column status or breakdown. |
| `SPARSE_ERR_NUMERIC` | Selected computed failures set `converged=0`, `residual_norm=NaN`; iteration/history count may retain completed work; output may be partial | Aggregate block failure intentionally prevents a convergence claim for the whole solve. |
| `SPARSE_ERR_BADARG`, `NULL`, `SHAPE` | No usable residual promised; core result is normally zeroed | Handle-null/owner-allocation paths occur before core reset. |
| `SPARSE_ERR_ALLOC` | Hard-error output/result fields unspecified; owned temporary memory must be released or retained safely by caller-owned handle | Existing tests cover owner failure and first slab failure, but not every growth/reuse transition. |
| Callback/operator/preconditioner error or cancellation | Error propagated; no general final residual promise; approximation may be partial | Exact callback counts and post-failure handle reuse are future corpus work. |

## Test ownership and coverage inventory

### Direct owner suites

| Binary | CG coverage | Registration |
| --- | --- | --- |
| `test_iterative` | Core assembled fixtures, initial guesses, budgets, result fields, preconditioning, SuiteSparse cases, numerical regressions, initial/post-update recurrence skipping, reusable handle basics/failures, and matrix-free equivalence | Make `TEST_BINS`; CMake `add_sparse_test(test_iterative)` |
| `test_block_solvers` | Null/zero-RHS-count cases, scalar parity, mixed numerical input, numeric failure, NaN tolerance observation, initial/post-update recurrence skipping, residuals, and aggregate iterations | Make `TEST_BINS`; CMake `add_sparse_test(test_block_solvers)` |
| `test_stagnation` | Scalar stagnation, residual history, verbose callback, callback fields, breakdown, cross-solver residual/callback relation | Make `TEST_BINS`; CMake `add_sparse_test(test_stagnation)` |

### Secondary owners

- `test_ic` and `test_ilu` exercise preconditioned assembled CG and real matrices.
- `test_cross_solver_oracle`, `test_integration`, `test_sprint5_integration`, `test_sprint6_integration`, `test_sprint10_integration`, and `test_sprint13_integration` compare CG with other solvers or features.
- `test_omp` checks selected threaded integration behavior, but there is no focused concurrent independent-handle CG contract corpus.
- There is no dedicated CG-only test binary or CTest label. The current contract surface is distributed across mixed solver suites.

### Confirmed strengths

- Historical Sprint 217 regressions already prove initial and post-update convergence occurs before unused recurrence products for assembled, matrix-free, and block paths.
- Both index widths execute the same focused test and assertion counts.
- Scalar final true-residual verification is implemented for assembled and matrix-free paths; block performs per-column final verification.
- Public-handle owner and first workspace-allocation failures have recovery tests.

### Coverage gaps carried into later days

1. No table-driven independent oracle spans all four public CG entry points with status-qualified outputs and exact expected iteration counts.
2. No direct CG handle test grows from a smaller prepared dimension to a larger solve, then reuses after success and each failure class.
3. No focused matrix-free CG test asserts propagation and cleanup for initial, recurrence, and final matvec callback failures.
4. No focused scalar tests freeze NaN tolerance, zero-budget callback/history/preconditioner counts, or completed-step counts on stagnation and late recurrence breakdown.
5. No block tests define callback, progress cancellation, residual-history, stagnation, per-column breakdown, or mixed-column aggregate status beyond selected current regressions.
6. No exhaustive allocation-failure sweep covers handle owner, scalar slab growth, stagnation storage, block double slab, block int slab, and clean retry.
7. No focused reentrancy/thread test proves independent handles and callback contexts have no hidden shared state.
8. No explicit hosted GCC/Apple Clang/MSVC gate names and executes a CG contract corpus at exact head.

## Known differences classified for Day 2

| Difference | Classification | Reason |
| --- | --- | --- |
| One-shot assembled delegates through a temporary reusable handle | Intentional | Guarantees one assembled numerical implementation and automatic cleanup. |
| Matrix-free duplicates the scalar recurrence | Intentional implementation shape, verification risk | Operator errors require a callback-aware path, but duplicated ordering can drift. |
| Block uses shared SpMV and aggregate-only result | Intentional architecture, incomplete contract | It is not merely independent scalar solves; per-column termination affects aggregate semantics. |
| Initial convergence and zero budget skip recurrence work | Accepted current contract | Public comments and Sprint 217 regressions support it. |
| Post-update convergence skips recurrence and counts the step | Accepted current contract | Regression-covered on assembled, matrix-free, and block paths. |
| NaN tolerance is accepted by negative-only validation | Unspecified/candidate repair | Header says invalid tolerance/negative tolerance inconsistently; comparisons with NaN cannot establish convergence. |
| Scalar stagnation/late-breakdown may undercount an update | Candidate repair | `iterations` is documented as iterations performed, unlike the zero-based callback index. |
| Block ignores callback/history/stagnation/cancellation fields | Unspecified/candidate repair | It accepts the same options type but does not state that these fields are unsupported. |
| Block exact `pAp == 0` does not publish breakdown | Candidate repair | Scalar result exposes breakdown; block result has the same field but never sets it. |
| Handle-null and owner-allocation failures precede result reset | Intentional hard-error latitude or candidate normalization | Current public result documentation makes hard errors unspecified; Day 2 must choose deliberately. |

## Focused baseline evidence

### Environment

- Darwin `yog-sothoth` 24.6.0, x86_64.
- Apple Clang 17.0.0 (`clang-1700.6.4.2`).
- GNU Make 3.81.
- CMake 4.4.4.
- Maintained Make flags include C11, `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -O2`, and the selected `SPARSE_IDX_BITS` definition.

### Results

| Width | Binary | Tests | Assertions | Failures | Skips |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | `test_iterative` | 97 | 807 | 0 | 0 |
| 32 | `test_block_solvers` | 20 | 201 | 0 | 0 |
| 32 | `test_stagnation` | 47 | 322 | 0 | 0 |
| 64 | `test_iterative` | 97 | 807 | 0 | 0 |
| 64 | `test_block_solvers` | 20 | 201 | 0 | 0 |
| 64 | `test_stagnation` | 47 | 322 | 0 | 0 |

### Reproduction commands

```sh
make BUILDDIR=build/sprint229-day1-idx32 SPARSE_IDX_BITS=32 \
  build/sprint229-day1-idx32/test_iterative \
  build/sprint229-day1-idx32/test_block_solvers \
  build/sprint229-day1-idx32/test_stagnation
build/sprint229-day1-idx32/test_iterative
build/sprint229-day1-idx32/test_block_solvers
build/sprint229-day1-idx32/test_stagnation

make BUILDDIR=build/sprint229-day1-idx64 SPARSE_IDX_BITS=64 \
  build/sprint229-day1-idx64/test_iterative \
  build/sprint229-day1-idx64/test_block_solvers \
  build/sprint229-day1-idx64/test_stagnation
build/sprint229-day1-idx64/test_iterative
build/sprint229-day1-idx64/test_block_solvers
build/sprint229-day1-idx64/test_stagnation
```

## Day 1 completion decision

Day 1 is complete:

- every supported CG entry point and reusable object has a named implementation, workspace, ownership, and test owner;
- validation, convergence, recurrence, iteration, callback/history, final verification, result publication, and cleanup behavior is mapped;
- known differences are explicitly classified rather than assumed equivalent;
- both supported index-width focused baselines pass; and
- no production source or public header changed.

Day 2 must turn the open classifications into a normative contract before the independent oracle is encoded.
