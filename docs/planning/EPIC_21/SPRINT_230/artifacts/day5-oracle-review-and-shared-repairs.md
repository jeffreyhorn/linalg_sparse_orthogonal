# Day 5: Oracle Review and Shared MINRES Repairs

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

The Day 3 and Day 4 oracle corpus is accepted as the implementation authority
for Sprint 230. The seven cancellation and block discrepancies recorded on
Day 4 are repaired and their tests now state positive contract expectations.
The repair changes no public ABI and does not import MINRES recurrence rules
into CG, GMRES, or BiCGSTAB.

## Oracle review

The review checked the following properties directly in
`tests/test_minres_contract_helpers.h` and
`tests/test_minres_breakdown_helpers.h`:

- every frozen dense matrix is symmetric by construction;
- nonsingular, semidefinite, singular-consistent, and singular-inconsistent
  cases have analytically identifiable rank and solution behavior;
- power-of-two scale fixtures separate true-residual, dot-product overflow,
  positive underflow, QR breakdown, and Lanczos closure without decimal
  threshold ambiguity;
- expected status, completed updates, flags, preconditioner calls, callback
  calls, and history counts are fixture constants rather than solver-derived
  values;
- Day 3 general dense true residuals are accumulated independently in
  `long double`, while Day 4 extreme-scale diagonal residuals force binary64
  product rounding and use an independent scaled norm so MSVC, GCC, and Apple
  Clang evaluate the same public residual model; and
- every residual comparison rejects NaN and infinity before applying its
  absolute-plus-relative bound.

The Day 3 mutation test rejects wrong status, iteration count, convergence,
breakdown, stagnation, callback count, progress count, history count,
independent residual, published residual, callback iteration, progress step,
progress total, solver/phase identity, and NaN trace samples. The converted
Day 4 tests additionally reject each historical D4-01 through D4-07 behavior:
restoring the old scalar cancellation return or the old generic block adapter
causes the corresponding positive assertion to fail.

## Shared-helper boundary

Only mechanically identical contracts are shared:

- `s229_iter_history_published_count` clamps a recorded sample count to caller
  capacity; and
- `s229_iter_terminal_result` publishes the common result fields after the
  solver has already made its solver-specific numerical decision.

Lanczos state, breakdown classification, recurrence ordering, and true
residual decisions remain owned by `src/sparse_iterative_minres.c`. Block
MINRES now has a dedicated ordered adapter in
`src/sparse_iterative_block.c`; the generic GMRES/BiCGSTAB adapter remains
unchanged.

## Repairs and mutation evidence

| ID | Repair | Positive evidence |
| --- | --- | --- |
| D4-01 | Initial cancellation publishes the finite initial residual, zero completed updates, and zero stored samples. | Exact residual/count/flag assertions fail against the pre-repair return. |
| D4-02 | Post-update cancellation publishes the latest recurrence estimate and retained sample count. | Published residual must equal the first stored sample and count must equal one. |
| D4-03 | Block MINRES advances a bounded global history cursor between columns. | Two samples occur in column order; untouched sentinel slots prove capacity discipline. |
| D4-04 | Every `B` and initial `X` column is checked before solving column zero. | A NaN in column one returns `BADARG` with all six `X` entries unchanged. |
| D4-05 | A selected numeric failure stops at the failing middle column and publishes NaN aggregate residual. | Exact preconditioner count and untouched final column reject later work. |
| D4-06 | A propagated preconditioner error stops at the failing middle column. | Exact callback count and untouched final column reject later work. |
| D4-07 | Cancellation stops at the cancelling middle column. | Exact progress count and untouched final column reject later work. |

The scalar core also now checks successful preconditioner output vectors
element by element before dot products. This is an initial shared-validation
repair, not a claim that the complete Day 6 option and initialization audit is
complete.

## Focused validation

Both 32-bit and 64-bit isolated builds passed the same five owner binaries:

```text
test_minres               54 tests, 1,133 assertions
test_iterative           115 tests, 1,556 assertions
test_block_solvers        33 tests,   536 assertions
test_stagnation           47 tests,   322 assertions
test_cross_solver_oracle   1 test,     42 assertions
total                    250 tests, 3,589 assertions
```

The increased MINRES assertion count comes from converting discrepancy probes
to exact positive state, no-mutation, and fail-fast checks.

The repository-wide gates also passed after the repair:

```text
make format  PASS
make lint    PASS
make test    PASS (All tests passed.)
```

## Remaining scope

Day 6 still owns a systematic initialization/zero-budget audit and exact
precedence evidence. Later days own recurrence ordering, lifecycle allocation
failure, public documentation, sanitizers, and hosted compiler acceptance.
