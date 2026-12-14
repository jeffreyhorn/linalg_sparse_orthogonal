# Day 4 Scale, Matrix-Free, and Block CG Oracle

## Scope

Day 4 extends the Day 3 assembled oracle to numerical-ordering boundaries, matrix-free call traces, block aggregation, and classified preconditioners. The executable additions remain inside the maintained `test_iterative` and `test_block_solvers` binaries, so the frozen Make/CMake target inventory is unchanged.

## Extreme-scale and matrix-free cases

`tests/test_cg_scale_mf_helpers.h` adds counted dense operators and counted preconditioners. The following expectations are independent constants rather than values learned from production CG:

| Case | Authority | Frozen expectation |
| --- | --- | --- |
| Near initial convergence | `b=2^600`, `x0=b-2^560`, identity operator | Relative residual `2^-40`; zero updates and zero preconditioner calls at tolerance `2^-30`; matrix-free operator called only for initial and final verification. |
| Zero budget | `diag(1,2)`, `b=(1,2)`, `x0=0` | `NOT_CONVERGED`, zero updates, residual 1, zero preconditioner calls, two matrix-free operator calls. |
| Post-update convergence | `[[1,2^-40],[2^-40,1]]`, `b=(2^60,0)` | One completed update and one stateful-preconditioner call; no unused second call whose scaled product would overflow; three operator calls. |
| Subnormal structure | Identity plus the smallest positive subnormal off-diagonal | Exact one-step finite solve, proving subnormal stored values do not trigger non-finite classification. |

The near-initial and post-update fixtures specifically make any unnecessary recurrence preparation dangerous: their supplied preconditioners would create an overflowing unused product. Exact invocation counts therefore establish ordering, not merely the final status.

## Preconditioner classifications

Assembled and matrix-free scalar CG both execute positive-definite, zero-output, negative-inner-product, and non-finite preconditioners with exact call counts. Block CG executes zero-output, negative-inner-product, and non-finite variants over two columns.

- Positive identity preconditioning converges normally.
- Zero output produces a finite zero recurrence direction and scalar breakdown.
- Non-finite output produces `SPARSE_ERR_NUMERIC` with a NaN reported residual.
- Negative finite `r^Tz` is compared against the frozen `SPARSE_ERR_BADARG` rule and retained as a pre-repair discrepancy.
- A stateful anisotropic preconditioner proves that post-update convergence suppresses a dangerous second invocation.

## Block aggregation cases

`tests/test_cg_block_contract_helpers.h` adds these independent block expectations:

1. A one-row two-column solve combines a tolerance-qualified `2^100` initial guess with an active `2^-100` column. Only the active column is preconditioned; the aggregate completes one update, reports a finite accepted residual, preserves the first initial guess, and solves the second column.
2. A two-row diagonal zero-budget solve combines one exactly converged column with one active column. It performs no preconditioning, retains both initial columns, reports zero updates, and returns a finite aggregate residual of 1.
3. A semidefinite diagonal operator combines a zero-direction column with an identity-direction column. The good column reaches its exact solution even though the aggregate remains `NOT_CONVERGED` with residual 1. This proves one failed column does not erase the valid output and residual information from another.
4. A synthetic observability comparison measures the same partial-breakdown run against the frozen iteration, breakdown, callback, progress, and history rules and records the differences without redefining the final contract.

## Focused result

The 32-bit pre-repair run passed:

- `test_iterative`: 102 tests, 1,060 assertions;
- `test_block_solvers`: 24 tests, 247 assertions.

The exact pre-repair differences are maintained separately in `day4-pre-repair-discrepancies.md` for the repair days.

