# Day 8: MINRES Public Surfaces and Initial Handle Reuse

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

The one-shot, prepared-handle, and independent-column block MINRES surfaces
now have matching executable and documented contracts. The accepted scalar
oracle continues to run identically through one-shot and prepared-handle
entry points, the block oracle pins column ordering and aggregate publication,
and a new retained-handle matrix proves recovery after every selected terminal
class.

The public-header audit found one inaccurate cross-solver statement: the
global breakdown summary said every non-GMRES breakdown was unconverged.
MINRES lucky Lanczos/QR closure may instead set both `breakdown=1` and
`converged=1` when fresh true-residual verification satisfies tolerance. The
summary and detailed MINRES documentation now state that solver-specific rule
without extending it to CG or BiCGSTAB.

## Public-route closure

### One-shot and prepared-handle scalar routes

Both routes execute the same internal numerical core and now document:

- finite, nonnegative tolerance and finite caller vectors;
- zero-RHS canonicalization, initial convergence, and zero-budget precedence;
- finite completed-update iteration counting;
- progress before an attempted update and verbose/history publication after a
  completed update;
- cancellation publication without a fresh true-residual claim;
- negative, zero/underflowed, and non-finite preconditioner classification;
- true-residual verification for normal terminal conditions; and
- lucky versus unresolved MINRES breakdown.

### Independent-column block route

The block API is explicitly documented as an adapter, not a block Lanczos
algorithm. It validates all B and initial-X entries before column zero,
executes scalar MINRES in column order, concatenates bounded history by column,
continues through normal success/non-convergence, and fails fast on numeric,
cancellation, preconditioner, or other hard errors. Normal aggregate results
publish maximum completed iterations, maximum final true residual, all-column
convergence, and OR-reduced breakdown/stagnation flags.

The Day 4 block oracle remains the mutation-sensitive authority for these
rules, including late invalid input, mixed normal outcomes, lucky/unresolved
closure, bounded history, middle-column numeric failure, propagated callback
error, and cancellation.

## Prepared-handle terminal-state matrix

`tests/test_minres_handle_reuse_helpers.h` prepares one dimension-two MINRES
handle and reuses it through this sequence:

| Terminal | Pinned outcome | Immediate follow-up |
| --- | --- | --- |
| Success | Two finite updates, converged solution, two history samples | Exact recovery rerun |
| Budget exhaustion | One update, one sample, true residual `sqrt(0.1)` | Exact recovery rerun |
| QR breakdown | Zero updates, `breakdown=1`, residual 1 | Exact recovery rerun |
| Numeric preconditioner output | `NUMERIC`, zero updates, NaN residual | Exact recovery rerun |
| Progress cancellation | `CANCELLED`, zero updates, retained initial residual | Exact recovery rerun |
| Preconditioner callback error | Error propagated after one callback | Exact recovery rerun |

Every recovery uses fresh result, history, vector, and callback state. This
proves that selected terminals do not leak recurrence or result state into the
next solve. Day 9 retains exhaustive owner/workspace allocation injection,
capacity growth, alternating dimensions, and pointer/capacity atomicity.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               59 tests, 1,603 assertions
test_iterative           115 tests, 1,556 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    255 tests, 4,059 assertions
```

The repository-wide gates also passed after the public-surface changes:

```text
make format        PASS
make lint          PASS
make test          PASS (All tests passed.)
make format-check  PASS
git diff --check   PASS
```

## Remaining scope

Day 9 owns exhaustive handle preparation, growth, dimension alternation,
allocation-failure atomicity, and cleanup. Day 10 retains complete block,
callback, history, and one-shot allocation lifecycle closure.
