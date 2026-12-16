# Day 4: Breakdown, Scale, and Block MINRES Oracle

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

The independent MINRES corpus now distinguishes initial breakdown, QR
breakdown, accepted lucky Lanczos closure, unresolved singular closure,
extreme finite scale, cancellation, and ordered block aggregation. The new
fixtures execute without changing production solver code, and the observed
contract violations are retained explicitly for Day 5 repair.

The executable owner is `tests/test_minres_breakdown_helpers.h`. Its three
tests are registered in `tests/test_minres.c` and share the existing
`test_minres` binary:

- `test_minres_day4_breakdown_and_scale_contract_oracle`;
- `test_minres_day4_cancellation_discrepancy_probe`; and
- `test_minres_day4_block_discrepancy_probe`.

The Make dependency for `test_minres` names both Sprint 230 helper headers, so
editing either oracle forces a rebuild.

## Scalar terminal corpus

Every scalar case below runs through both one-shot MINRES and one explicitly
prepared reusable handle unless noted otherwise.

| Case | Frozen construction | Expected and observed terminal |
| --- | --- | --- |
| Initial zero beta | Identity; nonzero RHS; zero-output preconditioner | `NOT_CONVERGED`, zero updates, `breakdown=1`, true residual 1 |
| Positive-underflow beta | `b=0x1p-500`; preconditioner scales by `0x1p-100` | Positive finite vectors whose inner product underflows to zero; same initial-breakdown terminal |
| Negative inner product | Identity; preconditioner returns `-r` | `BADARG` after one preconditioner call |
| Non-finite preconditioner | Identity; successful callback writes NaN or infinity | `NUMERIC`, zero updates, NaN residual |
| QR breakdown | Zero 1x1 matrix with unit RHS | `NOT_CONVERGED`, zero updates, `breakdown=1`, true residual 1 |
| Lucky closure | `0x1p-1010 * diag(1,1+0x1p-46)` with equal scaled RHS and `tol=0x1.008p-47` | One completed update; recurrence remains above tolerance while independent residual qualifies; `OK`, `converged=1`, `breakdown=1` |
| Unresolved singular closure | `0x1p-1010 * diag(1,0)` with second RHS component scaled by `0x1p-50` | One completed update; finite independent residual remains above `0x1p-60`; `NOT_CONVERGED`, `breakdown=1` |
| Huge/tiny zero budget | Identity with RHS `0x1p600` and `0x1p-600` | Finite initial residual 1, no preconditioner call, `NOT_CONVERGED` |
| Overflowed recurrence product | Identity with RHS `0x1p600` and identity preconditioner | Initial true residual remains finite but `r^Tz` overflows; `NUMERIC`, zero updates, NaN residual |
| Final verification failure | Callback replaces a matrix diagonal with NaN after the only update | `NUMERIC`, one completed update, NaN residual; covered in both scalar routes |

The true residual checks evaluate the frozen diagonal coefficients and vectors
without calling production SpMV or inferring correctness from production
status. Each product is explicitly rounded to binary64 before subtraction,
then the numerator and denominator use independent scaled sum-of-squares
accumulation. This matches the public binary64 residual model without relying
on nonportable `long double` width or expression-contraction behavior.

The `0x1p-1010` scale is deliberate. The rotation denominator remains above
the library's absolute floor, while the next Lanczos norm is below it. That
separates a completed update followed by Lanczos closure from a pre-update QR
breakdown on every reviewed IEEE-double compiler.

## Ordered block corpus

The block probe freezes these independent expectations:

1. A three-column normal mixture contains one initially converged column, one
   one-step convergence, and one one-step exhaustion. The aggregate must be
   `NOT_CONVERGED`, one maximum update, maximum true residual `sqrt(0.1)`, and
   two globally concatenated callback/history samples.
2. A scaled two-column closure mixture contains one lucky closure and one
   unresolved closure. The aggregate is `NOT_CONVERGED`, one maximum update,
   OR-reduced `breakdown=1`, and the unresolved column's true residual.
3. A NaN in a later caller vector is rejected before column zero mutates.
4. Numeric failure, propagated preconditioner error, and cancellation in a
   middle column stop before any later-column work.

All block matrices and RHS vectors are frozen constants. Per-column residuals
use the same independent, explicitly rounded binary64 diagonal oracle and
scaled norm. Callback and preconditioner call counts identify forbidden
later-column execution without depending on an ABI column identifier.

## Pre-repair discrepancy ledger

| ID | Surface | Frozen rule | Unmodified observation | Day 5 repair target |
| --- | --- | --- | --- | --- |
| D4-01 | Scalar cancellation at step 0 | Publish the finite initial estimate 1 | Status/count are correct, but residual remains reset to 0 | Publish latest finite estimate before returning cancellation |
| D4-02 | Scalar cancellation after one update | Publish one history sample and latest recurrence estimate | Update count and backing history value survive, but result count/residual remain 0 | Publish retained history count and estimate |
| D4-03 | Block normal mixture | Concatenate two samples in column order and publish count 2 | Each scalar restarts at history index zero; aggregate count is 0 | Add a global bounded history cursor |
| D4-04 | Block caller validation | Validate every `B`/`X` entry before column zero | A later NaN returns `BADARG` only after valid columns have been solved | Prevalidate the complete block |
| D4-05 | Block numeric failure | Stop at the failing middle column | The third column is solved and the preconditioner is called after failure | Fail fast and preserve aggregate state through the failing column |
| D4-06 | Block preconditioner error | Propagate and stop at the failing middle column | The third column is solved before the earlier callback status is returned | Fail fast on propagated hard errors |
| D4-07 | Block cancellation | Stop at the cancelling middle column | Progress and solution mutation continue into the third column | Fail fast on cancellation |

The discrepancy probes assert that these seven violations remain observable;
they do not redefine them as accepted behavior. Day 5 must convert each probe
to a positive contract assertion as the corresponding implementation repair
lands.

## Baseline result

The isolated 32-bit and 64-bit focused runs passed identically:

```text
test_minres
Tests run:    54
Tests failed: 0
Assertions:   1119
```

Compared with Day 3, Day 4 adds three tests and 163 assertions. No solver
source, public header, tolerance, or status behavior was changed.

The repository quality gates passed after registration:

```text
make format  PASS
make lint    PASS
make test    PASS
```

## Remaining scope

Day 5 must independently review the oracle authority and begin the shared
repairs. Allocation-failure lifecycle accounting, reusable-capacity monotonic
growth, and final public documentation remain later planned work and are not
claimed complete here.
