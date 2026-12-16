# Day 7: MINRES Recurrence and Final Verification Closure

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

MINRES now counts finite completed solution updates independently from the
one-based recurrence-attempt index. Numeric failure, cancellation, breakdown,
budget exhaustion, and final verification therefore publish work that
actually completed, never the iteration currently being attempted.

The audit found a concrete off-by-one defect: a numeric failure in alpha,
beta, rotation, or direction formation used the loop index. A failure on the
second attempt consequently reported two iterations after only one finite
solution update. The implementation now increments `completed_updates`
immediately after a finite update to `x` and uses that count for every
terminal result.

## Reviewed recurrence order

The repaired core uses this order for each attempted step:

1. publish progress and honor cancellation before recurrence work;
2. form and validate the matrix product and alpha;
3. form and validate the preconditioned product and beta;
4. form and validate the rotation and direction;
5. apply the solution update and reject a non-finite result;
6. count the finite completed update exactly once;
7. compute and publish the recurrence residual, callback, and history sample;
8. verify a tolerance candidate with a fresh true residual;
9. evaluate stagnation and Lanczos closure; and
10. stop on budget exhaustion before normalizing or rotating state for a next
    recurrence that will not run.

Every normal terminal without a cached just-computed true residual performs a
fresh `A*x-b` verification. A non-finite verification is `SPARSE_ERR_NUMERIC`
and retains the completed-update count, including exhaustion at the iteration
budget.

## Mutation-sensitive regression evidence

`tests/test_minres_recurrence_helpers.h` runs the following cases through both
one-shot and prepared-handle routes:

| Case | Required result | Historical behavior rejected |
| --- | --- | --- |
| First-attempt alpha overflow | `NUMERIC`, zero iterations, no callback/history sample | Publishing the attempted iteration as one |
| Matrix corruption after update one | Second-attempt `NUMERIC`, one iteration and one sample | Publishing two iterations |
| Matrix corruption before final verification at budget one | `NUMERIC`, one iteration and one sample | Discarding or overcounting the completed update |
| One-step budget exhaustion on `diag(1,2)` | `NOT_CONVERGED`, one iteration, independently derived true residual `sqrt(0.1)` | Publishing the recurrence estimate without final verification |
| Zero operator QR breakdown | `NOT_CONVERGED`, `breakdown=1`, zero iterations and samples | Counting an update that never occurred |

The inherited PR #241 final-verification regression remains active and checks
that exhaustion cannot report `max_iter + 1`.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               58 tests, 1,516 assertions
test_iterative           115 tests, 1,556 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    254 tests, 3,972 assertions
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

Day 8 owns the final public-route and documentation alignment plus the first
complete reusable-handle terminal-state matrix. Later days retain allocation
failure, capacity-growth, sanitizer, and hosted compiler closure.
