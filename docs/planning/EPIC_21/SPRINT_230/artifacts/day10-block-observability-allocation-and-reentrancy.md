# Day 10: MINRES Block, Observability, Allocation, and Reentrancy Closure

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

The remaining MINRES block aggregation, callback/history, one-shot and block
allocation, retry, cleanup, and permitted reentrancy surfaces are now closed
by `tests/test_minres_lifecycle_helpers.h`. No new production discrepancy was
found: the current fail-fast and status-qualified publication behavior matched
the frozen Day 2 contract and the repaired Day 4 corpus.

## Block aggregation and status precedence

A mixed four-column fixture runs zero RHS, exact initial convergence, one-step
convergence, and one-step budget exhaustion through both independent scalar
calls and the block adapter. The block result is compared directly with the
independent records for:

- maximum completed iteration count;
- maximum finite final true relative residual;
- all-column convergence;
- OR-reduced breakdown and stagnation flags; and
- every solution entry, including zero-RHS canonicalization and preservation
  of an accepted initial solution.

The retained Day 4 corpus supplies the complementary lucky and unresolved
breakdown, late invalid input, middle-column numeric failure, cancellation,
and propagated preconditioner-error rows. Those hard errors remain fail-fast:
later columns are unvisited, while aggregate state is published only through
the failing column under the guarantees stated in the public header.

## Callback and history lifecycle

The new event trace pins a two-update scalar solve to this exact order:

```text
progress(step=0) -> callback(iteration=0) ->
progress(step=1) -> callback(iteration=1)
```

Every progress event has `phase="minres"`, the configured total, and a finite
nonnegative elapsed time. Every completed-update callback has
`solver="MINRES"`, a zero-based iteration, and a residual exactly matching the
corresponding stored history sample.

Null history, non-null zero-capacity history, and a one-entry short history are
covered with surrounding canaries. Published counts are clamped to writable
capacity. Cancellation before work publishes zero updates and no history;
cancellation before the second attempt retains exactly one callback, one
history sample, and the latest recurrence estimate.

## Allocation and retry proof

With a nonzero stagnation window, scalar MINRES has two reachable allocations:
the six-vector workspace slab and the stagnation buffer. Both are failed three
times, each followed by a successful immediate retry. An armed success at
failure index two proves the upper boundary.

The two-column block adapter has four reachable allocations because each
column owns one scalar workspace slab and one stagnation buffer. Failure
indices zero through three are each exercised three times. Outer X and history
canaries survive every failure, and a fresh immediate retry solves both
columns. An armed success at index four proves there is no hidden fifth
allocation.

The tests deliberately avoid requiring unpromised interior X/history contents
after a hard allocation error in a later column; only documented aggregate and
memory-boundary guarantees are asserted.

## Reentrancy boundary

A completed-update callback on an outer prepared handle runs a nested MINRES
solve on a distinct prepared handle. Both solves converge, both handle owners
remain stable, and both handles complete independent recovery solves
afterward. This closes nested distinct-context reentrancy without claiming
simultaneous MINRES handle execution. The public contract explicitly reserves
its tested concurrent-solve guarantee for CG, so no MINRES concurrency claim
or thread test was added.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               63 tests, 1,908 assertions
test_iterative           117 tests, 1,662 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    261 tests, 4,470 assertions
```

Repository-wide gates also passed after the focused matrix:

```text
make format       PASS
make lint         PASS
make test         PASS (All tests passed.)
make format-check PASS
git diff --check  PASS
```

## Remaining scope

Day 11 owns named Make and CTest selectors, complete helper prerequisites, and
hosted-lane discovery design. Day 10 makes no portability, sanitizer, or
hosted exact-head execution claim.
