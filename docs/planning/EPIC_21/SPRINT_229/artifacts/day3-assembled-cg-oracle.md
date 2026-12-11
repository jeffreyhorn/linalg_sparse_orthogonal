# Day 3 Assembled CG Oracle

## Purpose

Sprint 229 Day 3 turns the frozen scalar portion of the Day 2 contract into an executable oracle for the assembled one-shot and reusable-handle CG entry points. The oracle is part of `test_iterative`, so it runs through the maintained Make and CMake test surfaces without changing the repository's frozen CTest target count.

The production CG implementation is not used to derive expected answers. Matrices, right-hand sides, initial guesses, exact solutions, terminal statuses, and completed iteration counts are constants in `tests/test_cg_contract_helpers.h`. Final relative residuals are recomputed directly from those dense fixture constants with long-double accumulation rather than through `sparse_matvec()` or a CG helper.

## Fixture table

| Fixture | Contract boundary | Expected status | Completed updates | Independent final relative residual |
| --- | --- | --- | ---: | ---: |
| `zero-rhs` | Canonical zero system before recurrence setup | `SPARSE_OK` | 0 | 0 |
| `already-converged` | Exact nonzero initial guess before preconditioning | `SPARSE_OK` | 0 | 0 |
| `zero-budget` | Finite initial residual with no update budget | `SPARSE_ERR_NOT_CONVERGED` | 0 | 1 |
| `identity-one-step` | Exact post-update convergence | `SPARSE_OK` | 1 | 0 |
| `one-step-budget` | One completed update followed by budget exhaustion | `SPARSE_ERR_NOT_CONVERGED` | 1 | 1/3 |
| `diagonal-two-step` | Two distinct eigenvalues and exact two-step solve | `SPARSE_OK` | 2 | 0 |
| `tridiagonal-four-step` | Four-dimensional structured SPD solve | `SPARSE_OK` | 4 | 0 |
| `ill-conditioned-two-step` | Power-of-two condition ratio of 1024 | `SPARSE_OK` | 2 | 0 |

The tridiagonal fixture uses

```text
A = tridiag(-1, 4, -1)
x = [1, 2, 3, 4]^T
b = [2, 4, 6, 13]^T
```

and the ill-conditioned fixture uses `diag(1, 2^-10)` with exact solution `[1, 1]^T`. Binary powers keep the fixture's scale relationship exactly representable.

## Observed contract

Every fixture is executed twice:

1. through `sparse_solve_cg()`, which owns a temporary handle; and
2. through `sparse_solve_cg_with_handle()` using one explicitly prepared four-row handle reused across all fixture dimensions.

For each execution the oracle verifies:

- exact return status, convergence flag, completed iteration count, and absence of unexpected stagnation or breakdown;
- exact identity-preconditioner invocation count;
- one pre-update verbose callback and one progress callback per completed update, with zero-based steps, the requested budget, and the `CG`/`cg` identifiers;
- one post-update residual-history entry per completed update;
- finite callback and history residual values;
- independently recomputed finite true residual and agreement with `result.residual_norm`; and
- the analytically expected final solution vector.

Initial convergence and zero budget therefore prove that preconditioning, callbacks, progress, and history are skipped. Exact post-update convergence proves there is no extra preconditioner call for an unused recurrence.

## Mutation sensitivity

`test_cg_assembled_contract_oracle_rejects_mutations` starts from the exact one-step observation and demonstrates that the contract matcher rejects each of these independent mutations:

- incrementing the completed iteration count;
- adding an unused preconditioner/recurrence preparation call;
- adding an extra callback;
- dropping the post-update history sample; and
- substituting an incorrect independently computed residual.

This makes the Day 3 completion criteria executable rather than relying only on inspection of a passing production run.

## Verification

The initial 32-bit focused probe passed with 99 tests and 1,024 assertions, including both new Day 3 tests. The final quality and width checks are recorded in `WORKING_NOTES.md` after formatting and full-suite validation.

