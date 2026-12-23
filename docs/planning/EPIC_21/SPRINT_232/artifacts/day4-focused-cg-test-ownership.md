# Sprint 232 Day 4: Focused CG Test Ownership

Date: 2026-12-19. Scope: execute the frozen test migration, add independent
structural/numerical controls, and reconcile build/selector discovery.

Source remains an uncommitted Sprint 232 working tree based on merged PR #256,
`4a726b9d`. The final verification receipt binds local outcomes to file hashes;
no new clean-head hosted result is claimed.

## Execution ownership

The 118 legacy registrations in the Day 2 map are preserved exactly once:

- **61 move to `tests/test_cg_contract.c`.**
- **57 remain in `tests/test_iterative.c`.**

Token comparison of every legacy test definition against its baseline passes,
with comments/formatting ignored and string literals preserved. The map's
GMRES-versus-CG comparison, shared argument validation, scalar-alias and generic
handle tests remain integration cases even where they call CG. Block, thread,
stagnation, cross-solver, MINRES and BiCGSTAB owners remain separate.

The focused CG executable additionally registers two Day 4 invariant groups,
so it runs 63 framework groups; the retained iterative executable runs 57.
These are group counts, not 63 independent new solver implementations or all
library behavior. The original oversized test source is substantially smaller;
current file sizes and source hashes are recorded in the final receipt.

## Helper ownership and dependency direction

| File | Responsibility |
| --- | --- |
| `test_iterative_shared_helpers.h` | One source owner for common builders, RHS functions and callbacks, with shared typedefs and inline support functions. No test registrations. Owner preludes supply its established public/framework includes. |
| `test_cg_contract_helpers.h` | Existing independent CG dense oracle and mutation controls, now included only by the focused CG owner/dependencies. |
| `test_cg_scale_mf_helpers.h` | Existing extreme-scale and matrix-free contract checks, now CG-owned. |
| `test_cg_handle_helpers.h` | CG-only lifecycle tests, trace types and callbacks extracted from the mixed handle header. Explicit oracle/scale includes make include order safe under formatting. |
| `test_iterative_handle_helpers.h` | Retained GMRES, MINRES and generic-handle cases; no second copy of the moved CG lifecycle tests. |
| `test_cg_frozen_invariants.h` | Independent Day 2 rational matrix inputs, scalar-route checks and finite/corruption controls. |

Function-pointer dependencies were considered as identifier references, not
only syntactic calls. This preserves callbacks and their context types during
the split. A first compile exposed include-order dependence in the CG lifecycle
header; explicit dependencies fixed it before acceptance. No legacy assertion
was weakened to make the move pass.

## Independent frozen corpus

The C invariant table is transcribed from the six checked-in Day 2 rational
fixtures and records that JSON's digest. Expected solutions and residuals are
not computed by replaying CG. Cases cover zero RHS with a nonzero initial
vector, already converged input, zero budget, one-step budget exhaustion,
diagonal convergence and a four-row SPD tridiagonal solve.

Each case executes one-shot assembled, prepared/reused-handle and matrix-free
CG. The handle path executes twice. Thus the single corpus group makes 24
selected solves across six fixtures, distinct from its framework group count.
It checks:

- public shape, nonzero count and original physical matrix entries;
- status, completed iterations, convergence, stagnation and breakdown flags;
- finite iterate, reported residual and independently recomputed true residual;
- expected vector and residual agreement, including the one-step `1/3` norm;
- post-update history count/finiteness and callback/progress sequence/totals;
- preconditioner call count, including skipped work for initial convergence
  and zero budgets;
- reuse after restoring the same initial guess without changing the matrix.

The Python compatibility suite also parses the C input table and compares every
active rational matrix/vector value, budget, tolerance, status and expected
residual to the frozen JSON. A digest comment alone is not treated as proof
that the two corpora still match.

Oracle reads are bounded by the frozen expected iteration count rather than an
untrusted reported count. A second group supplies NaN, infinity and a large
finite corrupt solution to the independent residual oracle; nonfinite values
cannot pass merely because a floating comparison is NaN-blind. Existing legacy
numeric-failure, cancellation, callback-error and allocation-recovery groups
remain unchanged and execute through the new owner.

## Build and selector registration

Make now lists the focused executable in `TEST_SRCS`; both iterative and CG
rules explicitly depend on their respective helper owners and common framework/
solver support. `cg-contract-gate` builds/runs the focused scalar owner, block
owner and thread owner. MINRES still executes its retained iterative handle
owner.

CMake adds `add_sparse_test(test_cg_contract)`. The stable alias name
`cg_contract_iterative` now launches `test_cg_contract`; block and thread aliases
are unchanged. `minres_contract_handles` continues to launch `test_iterative`.
The CG/MINRES registration guards check the new prerequisites and owners.

Linux, Apple-Clang and MSVC CG jobs build the new scalar target and run the
existing label. Their provenance steps now execute the registration guard and
the CTest discovery regression suite, with explicit nonzero handling in
PowerShell. No workflow or upload step was added, and existing guarded
publication/receipt scope is unchanged.

## Identity-based CTest discovery

Windows no longer pins `EXPECTED_WINDOWS_CTEST_COUNT` to a replacement integer.
Its existing discovery step still prints the observed count, then runs:

```sh
python scripts/check_ctest_discovery.py --build-root build --configuration Release --require-built
```

The guard derives executable identities from the reviewed explicit Make test
list and focused alias-to-owner mappings from CMake. It compares actual CTest
JSON names in both directions, rejects duplicate or disabled identities, checks
available executable owners, and requires all executables when requested. It
runs CTest with the build directory as cwd rather than introducing a dependency
on the newer `--test-dir` flag in this helper.

For the present source, both local configurations discover 70 identities: 63
executable owners plus seven aliases. This is an observation, not a new pinned
total. A same-count substitution fails. Wrong alias commands, missing built
executables, disabled identities and duplicates also fail the six-test regression
suite. Windows checks the actual built Release surface; focused local trees may
allow unbuilt unrelated executables while still checking the complete name set.

This is a bounded declaration parser for the project's explicit source/alias
forms, not arbitrary CMake evaluation or the later workflow registry. Unsupported
expressions fail rather than being guessed. Future platform-specific exclusions
need explicit inventory treatment; they must not be hidden by dropping names or
changing a total. Whole-workflow/suite completeness remains Days 8–12.

## Verification and evidence limits

The [final verification receipt](day4-verification.json) records actual local
quality results, source/fixture hashes and raw receipt hashes. Required
format/lint/test passed, including all 63 runtime executables; focused and
sanitizer checks passed at both widths. Earlier initial
compile logs are development diagnostics, not accepted final runs.

Focused local execution covers both index widths and both build systems,
including CG and retained mixed owners, CG/MINRES aliases, independent invariants
and inherited failure recovery. ASan+UBSan runs include the new scalar owner and
retained iterative, block, thread and MINRES owners, with local leak detection
explicitly disabled. This is not TSan or native Windows execution evidence.

Frozen tool cases, import contracts, legacy ownership checks, workflow guards,
API-doc reader/input/policy/differential/mutation checks and the local-only guard
remain acceptance controls. Portable PowerShell parses the 12 owned snippets;
that is parser evidence, not execution of the Windows workflow or MSVC compiler.

No numerical production behavior or public API change is intended. The required
formatter may adjust wrapping in earlier working files; semantic/token checks
and frozen public inputs distinguish that from a contract change. No golden
fixture was rewritten to bless the test move. Normalizer extraction, broader
registry enforcement, new hosted acceptance, release approval and performance
claims remain outside this day.

## Day 5 handoff

The selected C responsibility now has its own implementation and focused
executable test owner. Day 5 must close the C seam's allocation/retry and
compatibility packet using final source-bound evidence, inspect remaining shared
dependencies and begin the already planned evidence-tool boundary work. Full
sprint and R21-06/10 acceptance remain open until their later required gates.
