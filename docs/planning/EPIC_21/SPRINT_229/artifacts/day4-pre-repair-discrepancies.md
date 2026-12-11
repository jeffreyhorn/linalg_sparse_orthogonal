# Day 4 Pre-Repair CG Discrepancies

## Method

The Day 4 probes compare observed status-qualified behavior with the Day 2 frozen contract. Conforming rows are ordinary assertions. Known differences are counted explicitly against frozen expectations and asserted as a fixed pre-repair discrepancy set, preventing accidental omission while avoiding a replacement contract based on current behavior.

## Confirmed differences

| ID | Surface | Frozen expectation | Pre-repair observation | State / owner |
| --- | --- | --- | --- | --- |
| D4-01 | Assembled scalar CG | A negative finite `r^Tz` returns `SPARSE_ERR_BADARG`. | Negative identity preconditioning solves the identity system and returns `SPARSE_OK`. | Closed Day 6 for one-shot and reusable-handle paths. |
| D4-02 | Matrix-free scalar CG | Same negative-inner-product rejection as assembled CG. | Same acceptance and successful solve as assembled CG. | Closed Day 7 with exact operator/preconditioner call regressions. |
| D4-03 | Block CG | Negative finite per-column `r^Tz` is invalid and aggregates as `SPARSE_ERR_BADARG`. | Both columns are accepted and the aggregate returns `SPARSE_OK`. | Closed Day 8 with initial and late-recurrence classification tests. |
| D4-04 | Block CG | A zero preconditioner direction above tolerance sets aggregate breakdown. | The solve exhausts the budget without setting `result.breakdown`. | Closed Day 8 with explicit broken-column state and aggregate breakdown publication. |
| D4-05 | Block CG | Partial breakdown stops when no active column can make further progress; completed shared updates remain 1 in the mixed fixture. | Empty shared iterations continue to the full budget, so `iterations=3`. | Closed Day 8 with active-column accounting and productive shared-step counting. |
| D4-06 | Block CG | Any per-column breakdown sets aggregate `result.breakdown`. | `result.breakdown` remains zero. | Closed Day 8 with aggregate breakdown retention through final verification. |
| D4-07 | Block CG | One aggregate pre-update verbose callback and progress event are emitted for the productive shared step. | Both option callbacks are ignored. | Closed Day 8 with one event per attempted productive shared step and cancellation tests. |
| D4-08 | Block CG | One post-update aggregate history sample is written for the productive shared step. | History is ignored and `residual_history_count=0`. | Closed Day 8 with maximum post-update residual history and short-buffer tests. |
| D4-09 | Block CG validation | NaN tolerance returns `SPARSE_ERR_BADARG` before numerical work. | Block CG accepted NaN and returned `SPARSE_ERR_NOT_CONVERGED`. | Closed Day 5 by shared finite-tolerance validation; regression also covers both infinities. |
| D4-10 | Block CG stagnation | `stagnation_window` participates in shared-step termination and aggregate reporting. | The option is not consumed by block CG. | Closed Day 8 with aggregate stagnation tracking before recurrence preparation. |

## Confirmed conforming behavior

- Assembled, matrix-free, and block initial convergence precede dangerous unused recurrence products.
- Assembled, matrix-free, and block post-update convergence suppresses dangerous next-recurrence preconditioner calls.
- Matrix-free zero budget performs initial and final residual evaluation without preconditioning.
- Scalar zero-output and non-finite preconditioners receive breakdown and numeric classifications respectively.
- Block non-finite preconditioner output receives numeric classification on the first affected column.
- Mixed block initial and budget cases retain finite aggregate residual information.
- A partial block breakdown does not erase the exact solution produced for an independent good column.

## Day 5 review input

Day 5 should review whether D4-05 termination is best represented by a separate active-column state or by marking broken columns inactive, and should keep hard callback/preconditioner-error output guarantees narrow. Repairs must update the fixed discrepancy counts rather than delete the probes.

## Day 8 closure

The fixed probes now require zero discrepancies. Block CG has distinct active, converged, and broken column states; performs no empty shared iterations; publishes one callback/progress event per attempted productive shared step; records one maximum post-update residual sample per completed shared step; and preserves aggregate breakdown and stagnation through final true-residual verification. Initial and late negative products remain hard `SPARSE_ERR_BADARG` returns, while zero products remove only the affected column and contribute aggregate breakdown.

