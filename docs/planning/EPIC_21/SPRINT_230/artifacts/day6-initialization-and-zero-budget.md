# Day 6: MINRES Initialization and Zero-Budget Closure

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

The scalar, prepared-handle, and block MINRES entry paths now enforce the
frozen initialization precedence. A tolerance must be finite and
nonnegative, finite vectors are checked before zero-RHS canonicalization, and
an accepted initial solution or exhausted zero budget returns before any
preconditioner or Lanczos recurrence work.

The audit found one production defect: scalar and block MINRES accepted NaN
and positive-infinite tolerances because they tested only `tol < 0`. Both
owners now reject every non-finite tolerance with `SPARSE_ERR_BADARG`.

## Frozen execution order

The Day 6 tests enforce this order:

1. validate dimensions, pointers, options, and matrix shape;
2. reject non-finite caller vectors;
3. canonicalize a zero right-hand side to the exact zero solution;
4. compute and publish the finite initial true relative residual;
5. accept an initial solution that satisfies tolerance;
6. report zero-budget exhaustion with that initial residual; and
7. only then apply the preconditioner and form the initial Lanczos product.

This order prevents unused recurrence arithmetic from overriding a valid
initial outcome. In particular, the tests use an overflowing preconditioner
on both a tolerance-qualified initial guess and a zero-budget solve and prove
that it is never called.

## Exact terminal and classification evidence

`tests/test_minres_initialization_helpers.h` runs each scalar case through
both the one-shot and prepared-handle routes and pins result fields, mutation,
history, callbacks, and preconditioner calls.

| Case | Expected status and publication | Forbidden work |
| --- | --- | --- |
| NaN or either infinite tolerance | `BADARG`; caller state unchanged | No preconditioner, callbacks, or history writes |
| Non-finite `b` or `x` | `BADARG`; caller state unchanged | No preconditioner, callbacks, or history writes |
| Zero RHS with overflow-prone `A*x` | `OK`, exact zero solution, zero iterations and residual | No matvec, preconditioner, callbacks, or history writes |
| Exact or tolerance-qualified initial guess | `OK`, converged, zero iterations, finite true residual | No preconditioner or recurrence product |
| Zero iteration budget | `NOT_CONVERGED`, zero iterations, valid initial residual | No preconditioner or recurrence product |
| Negative initial preconditioned product | `BADARG` | No update, callback, or history sample |
| Zero or positive-underflowed product | `NOT_CONVERGED`, `breakdown=1`, residual retained | No update, callback, or history sample |
| NaN or infinite preconditioner output/product | `NUMERIC`, NaN residual | No update, callback, or history sample |

The block API also proves that `nrhs == 0` does not bypass option validation:
an infinite tolerance remains `BADARG`.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               57 tests, 1,421 assertions
test_iterative           115 tests, 1,556 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    253 tests, 3,877 assertions
```

The repository-wide gates also passed after the repair:

```text
make format        PASS
make lint          PASS
make test          PASS (All tests passed.)
make format-check  PASS
git diff --check   PASS
```

## Remaining scope

Day 7 owns recurrence-product ordering after completed updates, terminal
breakdown handling, final true-residual verification, and iteration-count
clamping. Day 6 does not claim lifecycle allocation-failure closure, public
documentation completion, sanitizer acceptance, or hosted compiler evidence.
