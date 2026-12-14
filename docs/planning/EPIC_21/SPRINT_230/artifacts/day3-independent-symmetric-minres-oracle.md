# Day 3: Independent Symmetric MINRES Oracle

**Date:** 2026-12-13

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

Sprint 230 now has an executable core oracle for ordinary assembled MINRES.
Twelve frozen systems execute through both public scalar routes:

- `sparse_solve_minres`;
- `sparse_solve_minres_with_handle` using one explicitly prepared reusable
  handle.

The oracle owns its expected matrices, right-hand sides, initial guesses,
solutions, statuses, completed-update counts, flags, trace counts,
preconditioner counts, and residual bounds. It never calls production MINRES,
production SpMV, or another solver to derive an expected value.

## Implementation

| File | Responsibility |
| --- | --- |
| `tests/test_minres_contract_helpers.h` | Frozen fixtures, dense matrix builder, long-double residual authority, counted preconditioner/callbacks, route runner, matchers, and mutation tests |
| `tests/test_minres.c` | Registers the core oracle and mutation-sensitivity tests before historical MINRES tests |
| `Makefile` | Makes `test_minres` depend explicitly on the new helper header |

CMake already compiles `tests/test_minres.c` with the tests directory on its
include path, so no new test executable or CTest count was needed.

## Frozen fixture corpus

| Fixture | Matrix class | Expected terminal | Updates | Independent authority |
| --- | --- | --- | ---: | --- |
| `zero-rhs` | Identity | Converged canonical zero | 0 | Exact zero RHS rule |
| `already-converged` | SPD 2x2 | Converged initial guess | 0 | Frozen `b=A*x_exact` constants |
| `zero-budget` | Identity | Not converged | 0 | Exact initial relative residual 1 |
| `identity-one-step` | Identity 3x3 | Converged | 1 | Exact solution equals RHS |
| `negative-one-dimensional` | Negative definite 1x1 | Converged | 1 | Scalar equation `-2x=4` |
| `one-step-budget` | SPD diagonal 2x2 | Not converged | 1 | Analytic first MINRES update `x=(0.6,0.6)` and residual `sqrt(0.1)` |
| `diagonal-two-step` | SPD diagonal 2x2 | Converged | 2 | Exact solution `(1,0.5)` |
| `tridiagonal-three-step` | SPD tridiagonal 3x3 | Converged | 3 | Frozen exact solution `(1,2,3)` |
| `symmetric-indefinite-diagonal` | Nonsingular indefinite 2x2 | Converged | 2 | Exact diagonal solve |
| `kkt-three-step` | Symmetric-indefinite KKT 3x3 | Converged | 3 | Frozen exact solution `(1,-1,2)` |
| `consistent-semidefinite` | Positive semidefinite singular 2x2 | Converged | 1 | Exact consistent solution `(0.5,0)` |
| `consistent-singular-indefinite` | Singular indefinite 3x3 | Converged | 2 | Exact consistent solution `(1,0,1)` |

The singular fixtures are deliberately consistent on Day 3. Unresolved
singular systems, QR breakdown, lucky closure, extreme scale, and mixed block
columns belong to the Day 4 extension.

## Independent residual authority

For each observed `x`, the oracle computes

```text
r_i = b_i - sum_j A_ij * x_j
relative_residual = sqrt(sum_i r_i^2 / sum_i b_i^2)
```

using long-double products and accumulation over the frozen dense matrix. The
calculation does not call `sparse_matvec` and rejects non-finite observations
before applying an absolute-plus-relative comparison. A successful solve must
have an independent residual no greater than its fixture tolerance. A normal
non-converged solve must match its separately derived finite expected residual.

The reported `result.residual_norm` must also be finite and agree with the
independent result within the fixture's bounded comparison rule.

## Trace and lifecycle authority

Every fixture runs with a counted identity preconditioner, verbose callback,
progress callback, and residual-history buffer.

The oracle asserts:

- no preconditioner or callbacks for zero RHS, initial convergence, or zero
  budget;
- one progress call and one post-update verbose/history sample per completed
  ordinary update;
- zero-based callback iteration and progress step;
- `progress.total == max_iter` and exact `"minres"`/`"MINRES"` identities;
- callback residual equals the corresponding history sample;
- the exact preconditioner count, including initial application and the
  `beta_new` application required by each completed ordinary update;
- no stale convergence, breakdown, stagnation, or history state when the same
  prepared handle is reused across all fixtures.

The one-shot and handle routes use the same fixture object and matcher. No
route-specific tolerance or expected outcome hides a discrepancy.

## Mutation sensitivity

`test_minres_day3_oracle_rejects_mutations` starts from a conforming synthetic
identity observation and proves that the oracle rejects each of these changes:

1. wrong return status;
2. one extra completed iteration;
3. false `converged=0` on accepted success;
4. stale `breakdown=1`;
5. stale `stagnated=1`;
6. missing verbose callback;
7. missing progress callback;
8. missing history sample;
9. a false-convergence independent residual;
10. a NaN independent residual;
11. a NaN reported residual;
12. wrong callback iteration;
13. wrong progress step;
14. wrong solver identity; and
15. a non-finite callback/history comparison.

These checks demonstrate that the oracle is not merely replaying permissive
historical assertions.

## Baseline result

The focused isolated 32-bit and 64-bit Make runs both passed with identical
counts:

```text
test_minres
Tests run:    51
Tests failed: 0
Assertions:   956
```

Both new tests passed in both widths. The historical suite previously
contained 49 tests and 752 assertions; Day 3 adds 2 tests and 204 assertions
without changing solver source or tolerance behavior.

The repository quality gates also passed after the corpus was registered:

```text
make format  PASS
make lint    PASS
make test    PASS
```

## Remaining scope

Day 3 intentionally does not claim breakdown, extreme-scale, cancellation,
allocation-failure, or block-adapter closure. Day 4 must extend the same
independent authority to those cases and retain any pre-repair mismatch against
the Day 2 contract.
