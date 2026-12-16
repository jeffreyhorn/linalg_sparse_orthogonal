# Day 9: MINRES Handle Preparation, Growth, and Reuse

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

MINRES reusable-handle preparation, capacity growth, dimension alternation,
allocation-failure recovery, and cleanup are now covered by executable tests.
The audit found and repaired one contract violation: a successful smaller
prepare rewrote `n_capacity` to the smaller dimension even though the retained
allocation did not shrink. `sparse_iter_workspace_prepare_minres()` now keeps
dimension capacity monotonic, matching the frozen Day 2 lifecycle contract.

## State transitions

| Starting state | Operation | Resulting state |
| --- | --- | --- |
| Zero-initialized handle | Owner allocation fails | Empty and immediately retryable |
| Zero-initialized handle | Slab allocation fails | Empty owner may remain; no slab or published capacity |
| Retained empty owner | Retry prepare | Prepared owner with `8 * n` doubles |
| Prepared handle | Exact or smaller prepare | Same owner, slab, and monotonic capacity |
| Prepared handle | Growth allocation fails | Old owner, slab, and capacities remain usable |
| Failed growth | Same-size retry | No allocation; old state remains usable |
| Failed growth | Successful growth retry | New slab published only after allocation succeeds |
| Underprepared handle | Unpreconditioned solve | Grows as needed to `6 * n` doubles |
| Unpreconditioned handle | Preconditioned solve | Grows as needed to `8 * n` doubles |
| Any prepared state | Alternating smaller/exact dimensions | No shrink or reallocation |
| Prepared handle | Free, repeated free, or `free(NULL)` | Safe empty state |

## Allocation boundaries and atomicity

The initial prepare path has two reachable allocation boundaries: the
workspace owner and its contiguous double slab. Tests inject failure at both
sites. The retained-empty-owner case publishes neither storage nor capacity
and succeeds on immediate retry.

Growth has one allocation boundary. It allocates the replacement slab before
freeing the old one. Failure therefore preserves the old pointer,
`double_capacity`, and `n_capacity`; a same-size operation remains usable and
a later growth retry succeeds. Exact and smaller prepares are executed with a
failure injection left armed, proving that they consume no allocation.

The checked capacities are exact:

- explicit preparation uses eight vectors (`8 * n` doubles);
- an on-demand unpreconditioned solve uses six vectors (`6 * n` doubles);
- a later preconditioned solve grows to eight vectors (`8 * n` doubles); and
- smaller operations retain both the slab and the largest prepared dimension.

## Terminal reuse strengthening

The Day 8 terminal matrix now verifies storage identity after success, budget
exhaustion, breakdown, numeric failure, cancellation, preconditioner error,
and each immediate recovery solve. Every terminal retains the same workspace
owner and slab with `double_capacity=16` and `n_capacity=2`. Fresh caller
vectors, results, history, and callback state continue to prevent
caller-owned state from leaking between runs.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               59 tests, 1,633 assertions
test_iterative           117 tests, 1,662 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    257 tests, 4,195 assertions
```

The repository-wide gates also passed after the lifecycle repair and tests:

```text
make format        PASS
make lint          PASS
make test          PASS (All tests passed.)
make format-check  PASS
git diff --check   PASS
```

## Remaining scope

Day 10 retains full mixed block aggregation, callback/history edge cases,
complete one-shot and block allocation sweeps, and permitted reentrancy and
independent-context checks. Day 9 makes no claim over those surfaces.
