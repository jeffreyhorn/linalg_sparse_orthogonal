# Sprint 230 Working Notes

**Branch:** `sprint-230`

**Base commit:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

**Scope:** Close MINRES numerical status, iteration, breakdown, true-residual,
callback/history, reusable-handle, and block-aggregation behavior as one
independently verified solver-family contract.

**Current decision:** Day 14 local implementation and verification are
complete. The final tree passes strict formatting/lint, direct and CMake suites
at both index widths, the focused MINRES gate, ASan, UBSan, allocation-failure,
and documentation checks. The contract audit found no remaining in-scope
discrepancy. Final merge acceptance remains intentionally conditional on the
six focused hosted compiler/width cells running against the eventual committed
exact head; an uncommitted working tree cannot supply that provenance.

## Day-by-day ledger

| Day | Work and decision | Evidence | Open condition |
| --- | --- | --- | --- |
| 1 | Traced all three public MINRES routes through validation, workspace ownership, preconditioning, Lanczos/QR recurrence, callbacks, history, final verification, aggregation, and cleanup. Classified current behavior and passed five owner binaries in both index widths. | [Day 1 MINRES surface and contract inventory](artifacts/day1-minres-surface-and-contract-inventory.md) | Day 2 must freeze finite-option validation, initial/late breakdown classification, completed-step counting, callback/history semantics, cancellation publication, reusable capacity metadata, and block hard-error/aggregation rules. |
| 2 | Froze validation precedence; finite tolerance; initial and zero-budget exits; negative, zero, underflowed, and non-finite preconditioner classification; completed-update accounting; lucky and unresolved breakdown; callback/history/cancellation publication; true-residual verification; monotonic handle capacity and failure recovery; and deterministic fail-fast block aggregation. Drafted a 31-row executable oracle schema. | [Day 2 numerical and lifecycle contract](artifacts/day2-minres-numerical-and-lifecycle-contract.md), [oracle schema](artifacts/day2-minres-oracle-schema.tsv) | Day 3 must encode the one-shot/reusable core corpus, pin exact fixture values and counts, and prove mutation sensitivity without using production MINRES as its authority. |
| 3 | Added a 12-fixture independent symmetric oracle spanning trivial, initial, budget, SPD, negative 1D, tridiagonal, indefinite, KKT, semidefinite, and singular-consistent systems. Ran identical expectations through one-shot and prepared-handle routes; independently accumulated residuals in long double; pinned callback/history/preconditioner counts; and proved 15 representative mutations are rejected. | [Day 3 independent symmetric MINRES oracle](artifacts/day3-independent-symmetric-minres-oracle.md), `tests/test_minres_contract_helpers.h` | Day 4 adds unresolved and lucky breakdown, extreme-scale, invalid-preconditioner, cancellation, and mixed block cases and records pre-repair discrepancies. |
| 4 | Added power-of-two initial/QR/lucky/unresolved breakdown fixtures, huge/tiny and overflow classification, final-verification numeric failure in both scalar routes, cancellation publication probes, and ordered block mixtures for normal aggregation, lucky/unresolved closure, late invalid input, numeric failure, callback error, and cancellation. Retained seven exact pre-repair discrepancies without weakening the contract. | [Day 4 breakdown, scale, and block oracle](artifacts/day4-breakdown-scale-block-oracle.md), `tests/test_minres_breakdown_helpers.h` | Day 5 reviews oracle authority, converts accepted discrepancies into shared implementation repairs, and flips each repaired probe to a positive conformance assertion. |
| 5 | Accepted the oracle after symmetry, rank, scale, finite-comparison, and mutation review. Repaired scalar cancellation publication, full-block prevalidation, globally bounded history concatenation, and fail-fast numeric/cancellation/preconditioner terminals. Converted D4-01 through D4-07 into positive assertions while keeping MINRES block semantics out of the generic GMRES/BiCGSTAB adapter. | [Day 5 oracle review and shared repairs](artifacts/day5-oracle-review-and-shared-repairs.md), `src/sparse_iterative_minres.c`, `src/sparse_iterative_block.c` | Day 6 performs the complete initialization and zero-budget precedence audit and closes any remaining initial-terminal gaps. |
| 6 | Closed initialization precedence across scalar, prepared-handle, and block routes. Rejected non-finite tolerances; pinned finite-vector validation, overflow-safe zero-RHS canonicalization, exact and near initial convergence, zero-budget exhaustion, and negative/zero/underflow/non-finite initial preconditioner products with exact observability counts. | [Day 6 initialization and zero-budget closure](artifacts/day6-initialization-and-zero-budget.md), `tests/test_minres_initialization_helpers.h` | Day 7 repairs post-update recurrence ordering, terminal breakdown, final true-residual verification, and completed-iteration clamping. |
| 7 | Replaced loop-attempt publication with an explicit completed-update count; moved budget exhaustion ahead of unused recurrence preparation; preserved pre-update QR breakdown at zero; and pinned first/second-attempt numeric failure, final-verification failure, and independently derived exhaustion residuals in both scalar routes. | [Day 7 recurrence and final verification closure](artifacts/day7-recurrence-and-final-verification.md), `tests/test_minres_recurrence_helpers.h` | Day 8 aligns every public route and MINRES-specific documentation, then starts the reusable-handle terminal-state matrix. |
| 8 | Aligned one-shot, prepared-handle, and independent-column block contracts; corrected the global breakdown summary so MINRES lucky closure is solver-specific; documented callback/history, cancellation, classification, aggregation, and fail-fast rules; and proved one prepared handle recovers after six terminal classes. | [Day 8 public surfaces and initial handle reuse](artifacts/day8-public-surfaces-and-handle-reuse.md), `include/sparse_iterative.h`, `tests/test_minres_handle_reuse_helpers.h` | Day 9 exhaustively proves handle preparation, growth, dimension alternation, allocation-failure atomicity, and cleanup. |
| 9 | Closed zero/explicit preparation, exact and smaller reuse, underprepared first use, growth, alternating dimensions, owner/slab failure injection, failed-growth atomicity, retry, and idempotent cleanup. Repaired shrinking `n_capacity` metadata and strengthened every Day 8 terminal with retained owner/slab assertions. | [Day 9 handle preparation, growth, and reuse](artifacts/day9-handle-preparation-growth-and-reuse.md), `src/sparse_iterative_workspace_internal.c`, `tests/test_iterative_handle_helpers.h`, `tests/test_minres_handle_reuse_helpers.h` | Day 10 closes mixed block, callback, history, complete allocation, and permitted reentrancy lifecycles. |
| 10 | Matched mixed block aggregates against independent columns; pinned progress/callback ordering and bounded/null/short histories; swept every scalar and two-column block allocation boundary with repeated retries and canaries; and proved nested callback work on distinct reusable handles. Retained the documented no-concurrent-MINRES-claim boundary. | [Day 10 block, observability, allocation, and reentrancy closure](artifacts/day10-block-observability-allocation-and-reentrancy.md), `tests/test_minres_lifecycle_helpers.h` | Day 11 registers named Make/CTest selectors, complete helper prerequisites, and hosted discovery assertions. |
| 11 | Registered the three-owner MINRES gate under Make and CTest; guarded helper prerequisites and required fixture registration; added exact-head, compiler-identified, bounded 32/64-bit GCC, Apple Clang, and MSVC jobs; and proved named discovery plus verbose execution locally. | [Day 11 focused portability gate](artifacts/day11-focused-portability-gate.md), `tests/test_minres_contract_gate_registration.py`, `CMakeLists.txt`, `.github/workflows/{ci,macos-ci,windows-ci}.yml` | Day 12 executes and retains accepted exact-head hosted compiler-matrix evidence. |
| 12 | Dispatched the six-cell exact-head matrix, retained compiler/configuration/discovery/execution evidence and log hashes, diagnosed two superseded platform failures, removed a pre-environment MSVC probe, and made the extreme-scale diagonal residual oracle explicitly binary64 and underflow-safe. All six cells pass at one exact candidate. | [Day 12 hosted compiler matrix](artifacts/day12-hosted-compiler-matrix.md), PR #255, `tests/test_minres_breakdown_helpers.h` | Day 13 reviews the complete contract, public guidance, and acceptance evidence without broadening the bounded claims. |
| 13 | Audited all six hosted cells and log identities; corrected misplaced and incomplete MINRES guidance; passed dual-width direct/CMake suites, strict lint, docs, UBSan, ASan, allocation, and focused thread checks; and repaired an ASan-detected loop-local history-buffer lifetime in the allocation probe. | [Day 13 portability evidence and quality audit](artifacts/day13-portability-evidence-and-quality-audit.md), `include/sparse_iterative.h`, `README.md`, `docs/maintainer_guide.md`, `tests/test_minres_lifecycle_helpers.h` | Day 14 reruns the final quality sequence and six exact-head hosted cells; the unrelated full TSan nested-dissection tail remains supplemental. |
| 14 | Repeated the complete local closure sequence, audited every status-qualified assertion, and assembled the contract, test, rollback, limitation, and provenance handoff. Both direct and CMake paths pass at 32/64 bits; CTest discovers and passes 69/69 tests per width; ASan and UBSan pass. | [Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md) | After the sprint is committed, run the six named hosted MINRES cells at that exact SHA and retain their URLs/log hashes before merge acceptance. |

## Current implementation owners

| Concern | Owner |
| --- | --- |
| Public declarations and documented result/error promises | `include/sparse_iterative.h` |
| One-shot and reusable-handle numerical core | `src/sparse_iterative_minres.c` |
| Public handle creation, prepare, and free | `src/sparse_iterative.c` |
| MINRES vector-slab allocation and views | `src/sparse_iterative_workspace_internal.c` and `.h` |
| Block per-column dispatch and aggregate result | `src/sparse_iterative_block.c` |
| Shared finite, residual, history, callback, stagnation, and numeric-result helpers | `src/sparse_iterative_internal.h` |
| Direct scalar, preconditioned, numerical, and block tests | `tests/test_minres.c` |
| Handle lifecycle and allocation-failure tests | `tests/test_iterative.c`, `tests/test_iterative_handle_helpers.h` |
| Callback, history, stagnation, and breakdown tests | `tests/test_stagnation.c` |
| Build registration | `Makefile`, `CMakeLists.txt` |

## Frozen Day 2 decisions

1. `tol` is finite and nonnegative. NaN and either infinity are `BADARG`.
2. A finite negative preconditioned inner product is invalid-preconditioner
   `BADARG`; non-finite output/product is `NUMERIC`; zero or positive
   underflow is breakdown.
3. `iterations` counts finite solution updates. QR breakdown before an update
   does not count it; Lanczos closure after an update retains it.
4. A satisfying final true residual makes breakdown lucky success while
   retaining `breakdown=1`; otherwise it is unresolved `NOT_CONVERGED`.
5. Progress runs before an attempted update. Verbose callback and one history
   sample follow each completed update. History contains recurrence estimates,
   is capacity-clamped, and need not be monotonic or equal the final residual.
6. Cancellation retains completed count, latest estimate, flags, and stored
   history, but makes no final true-residual claim. Other callback errors remain
   hard-error output unspecified.
7. Reusable capacity metadata is monotonic; growth is allocate-before-free;
   every terminal class leaves the handle reusable.
8. Block MINRES validates the entire input, visits columns in order, continues
   through normal `OK`/`NOT_CONVERGED` outcomes, fails fast on hard/numeric
   errors, concatenates history globally, and aggregates maximum iteration and
   true residual plus OR-reduced flags.

## Day 3 implementation queue

1. Encode empty, zero-RHS, exact/near initial, zero-budget, one-step, and
   budget-exhaustion fixtures for one-shot and handle routes.
2. Add independently checked diagonal, tridiagonal, symmetric-indefinite, KKT,
   singular, and semidefinite matrices without calling production MINRES to
   derive expected results.
3. Accumulate true residuals in long double from frozen dense coefficients and
   reject non-finite observed values before tolerance comparisons.
4. Capture exact progress, verbose, history, matrix-vector, and preconditioner
   counts for the selected core rows.
5. Add mutation probes for wrong status, off-by-one count, stale flags, omitted
   trace events, and NaN-blind residual acceptance.

All five items are complete. The executable owner is
`tests/test_minres_contract_helpers.h`; its two registered tests run first in
`test_minres`.

## Day 4 implementation queue

1. Add exact initial zero/underflow/negative/non-finite preconditioner cases.
2. Add unresolved singular, QR-breakdown, lucky-closure, and final-verification
   numeric-failure fixtures with independently derived status and residual.
3. Add hexadecimal power-of-two large/tiny cases that distinguish finite
   scaled residuals from overflowing recurrence products.
4. Add ordered block mixtures covering initial convergence, exhaustion,
   breakdown, numeric failure, cancellation, and callback error.
5. Produce a pre-repair discrepancy ledger without weakening the Day 2
   contract or converting expected mismatches into passing semantics.

All five items are complete. The retained discrepancy IDs are D4-01 through
D4-07 in the Day 4 artifact.

## Day 5 implementation queue

1. Review symmetry, rank, scale separation, status-qualified assertions, and
   NaN/Inf rejection in both Sprint 230 helper headers.
2. Repair scalar cancellation publication for the initial and post-update
   paths, then convert D4-01 and D4-02 to positive assertions.
3. Prevalidate full block caller vectors before column zero and convert D4-04
   to a positive no-mutation assertion.
4. Introduce bounded global block-history concatenation and convert D4-03 to
   exact ordered samples and count.
5. Fail fast on numeric failure, cancellation, and propagated callback errors;
   preserve aggregate state through the failing column and convert D4-05
   through D4-07 to positive assertions.

All five items are complete. D4-01 through D4-07 are now positive contract
assertions; the review and repair evidence is retained in the Day 5 artifact.

## Day 6 implementation queue

1. Audit scalar and block validation precedence against every Day 2 row.
2. Pin finite-vector, zero-RHS canonicalization, initial convergence, and
   zero-budget call/write counts for one-shot and prepared-handle routes.
3. Confirm no preconditioner or unused Lanczos product runs after an accepted
   initial terminal.
4. Close any remaining negative, zero, underflowed, or non-finite initial
   preconditioner classification gaps.
5. Retain exact 32-bit and 64-bit focused output for all initialization cases.

All five items are complete. Both widths pass 253 focused tests and 3,877
assertions; no accepted initial terminal invokes the deliberately overflowing
preconditioner.

## Day 7 implementation queue

1. Audit alpha, beta, rotation, direction, solution, recurrence-residual, and
   preconditioned-product checks in execution order.
2. Count each finite completed solution update exactly once before evaluating
   later metrics.
3. Skip recurrence preparation after convergence, budget exhaustion,
   cancellation, or breakdown when it cannot affect the accepted result.
4. Route normal terminals through fresh true-residual verification and
   classify non-finite verification consistently.
5. Clamp final numeric-failure iteration counts to completed work and the
   iteration budget, including the inherited PR #241 regression.

All five items are complete. Both widths pass 254 focused tests and 3,972
assertions. The second-attempt mutation specifically rejects the former
attempt-index publication by requiring one completed iteration, not two.

## Day 8 implementation queue

1. Recheck accepted recurrence and terminal semantics through one-shot and
   prepared-handle public entry points.
2. Verify block per-column execution, aggregate status, maximum residual,
   iteration count, breakdown, and stagnation against the frozen oracle.
3. Align verbose callbacks, progress cancellation, history publication, and
   propagated preconditioner errors with their status-qualified guarantees.
4. Audit public documentation so MINRES-specific behavior is not attributed
   to CG, GMRES, or BiCGSTAB.
5. Start prepared-handle reuse coverage across success, exhaustion,
   breakdown, numeric failure, cancellation, and callback error.

All five items are complete. Both widths pass 255 focused tests and 4,059
assertions. The retained-handle matrix runs a known-good recovery immediately
after each selected terminal and uses fresh caller-owned state on every run.

## Day 9 implementation queue

1. Exercise zero-initialized and explicitly initialized handles, exact and
   smaller reuse, underprepared first use, growth, and alternating dimensions.
2. Inject owner and workspace allocation failures at every reachable prepare
   and growth boundary.
3. Prove failed growth preserves usable capacity and permits same-size retry
   followed by successful growth.
4. Extend terminal-class reuse with pointer/capacity and caller-state leak
   assertions.
5. Verify `free(NULL)`, repeated free, and restoration to empty state.

All five items are complete. Both widths pass 257 focused tests and 4,195
assertions. Failed initial and growth allocations preserve their documented
state, immediate retries succeed, and smaller prepares no longer shrink
`n_capacity` metadata.

## Day 10 implementation queue

1. Exercise mixed block outcomes from zero RHS and initial convergence through
   exhaustion, lucky/unresolved breakdown, numeric failure, cancellation, and
   preconditioner error.
2. Compare aggregate iterations, residual, flags, and status precedence with
   independent per-column records.
3. Close callback ordering, progress fields, bounded/null/short history,
   cancellation timing, and status-qualified publication.
4. Sweep every reachable one-shot and block allocation boundary, prove the
   upper bound with an armed success probe, retry, and retain caller canaries.
5. Exercise nested callback work and independent concurrent handles wherever
   the reviewed public contract permits them.

All five items are complete. Both widths pass 261 focused tests and 4,470
assertions. The retained Day 4 hard-error corpus plus the new mixed normal
aggregate closes every requested block outcome. Nested distinct-handle work is
covered; simultaneous MINRES handle use remains intentionally outside the
public guarantee.

## Day 11 implementation queue

1. Define focused Make and CTest selectors for the MINRES oracle, lifecycle,
   block aggregation, and relevant allocation cases.
2. Complete explicit helper prerequisites so any owner change rebuilds its
   executable.
3. Register named tests in both build systems without relying on aggregate
   counts alone.
4. Specify bounded exact-head GCC, Apple Clang, and MSVC focused lanes with
   compiler identity, index width, configuration, and timeout.
5. Add discovery and execution assertions with fixture-specific failures.

All five items are complete. The Make gate and both local CMake index widths
run the same three owners: 227 tests and 3,892 assertions per width. Forced
helper dependency probes rebuild the owning Make and CMake executables. Hosted
jobs are registered and bounded, but their exact-head results belong to Day
12.

## Day 12 implementation queue

1. Dispatch the exact-head GCC, Apple Clang, and MSVC MINRES matrices.
2. Retain compiler identities, index widths, configurations, discovery output,
   verbose fixture output, timeouts, and job URLs.
3. Investigate any platform-specific discrepancy against the frozen oracle.
4. Apply only evidence-backed portability corrections and rerun affected jobs.
5. Separate superseded attempts from the accepted exact-head evidence set.

All five items are complete. Candidate
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a` passed all six hosted cells. The
retained packet binds each compiler identity, exact-head job URL, three-test
inventory, verbose execution, and job-log digest, and keeps the two diagnostic
candidates outside the accepted evidence set.

## Day 13 implementation queue

1. Audit the complete frozen contract against implementation, public headers,
   owner tests, and the accepted Day 12 evidence.
2. Reconcile status-qualified output language and examples without extending
   MINRES guarantees to CG, GMRES, or BiCGSTAB.
3. Run the required quality and documentation checks and retain any remaining
   limitations for Day 14 closeout.

All three items are complete. The accepted Day 12 evidence is fully indexed;
all completed Day 13 checks pass. The full TSan target was stopped only in its
unrelated nested-dissection tail after all Sprint 230 owners passed. Day 14
will retain a focused clean TSan run and refresh the exact-head hosted matrix
because the owner test changed.

## Day 14 implementation queue

1. Repeat formatting, strict lint, full direct tests, CMake/CTest parity, and
   the focused MINRES gate at both supported index widths.
2. Repeat ASan, UBSan, allocation-failure, documentation, and focused thread
   checks after the Day 13 correction.
3. Audit assertions for invalid input, numeric failure, normal breakdown,
   cancellation, callback error, successful completion, and block aggregate
   outcomes against only their documented publication guarantees.
4. Publish the changed-contract summary, test inventory, commands, limits,
   rollback notes, and deferred findings.
5. Bind the six hosted focused cells to the eventual committed exact head.

Items 1 through 4 are complete. Item 5 is a merge-acceptance action that must
follow the sprint commit: GitHub Actions cannot check out or identify the
current uncommitted working tree. The Day 14 packet therefore records the
exact command and evidence requirements without reusing the superseded Day 12
candidate as final provenance.

## Baseline commands

```sh
make BUILDDIR=build/sprint230-day1-idx32 SPARSE_IDX_BITS=32 \
  build/sprint230-day1-idx32/test_minres \
  build/sprint230-day1-idx32/test_iterative \
  build/sprint230-day1-idx32/test_block_solvers \
  build/sprint230-day1-idx32/test_stagnation \
  build/sprint230-day1-idx32/test_cross_solver_oracle

make BUILDDIR=build/sprint230-day1-idx64 SPARSE_IDX_BITS=64 \
  build/sprint230-day1-idx64/test_minres \
  build/sprint230-day1-idx64/test_iterative \
  build/sprint230-day1-idx64/test_block_solvers \
  build/sprint230-day1-idx64/test_stagnation \
  build/sprint230-day1-idx64/test_cross_solver_oracle
```

The Day 1 baseline was `test_minres` (49 tests, 752 assertions), `test_iterative`
(115 tests, 1,556 assertions), `test_block_solvers` (33 tests, 536
assertions), `test_stagnation` (47 tests, 322 assertions), and
`test_cross_solver_oracle` (1 test, 42 assertions): 245 tests and 3,208
assertions per width.

## Claim boundary

Day 13 preserves the frozen MINRES contract and audits the Day 12 hosted GCC,
Apple Clang, and MSVC evidence at both supported index widths. Local quality
results do not replace the Day 14 exact-head hosted refresh after the owner-test
fix. This sprint does not promote unrelated workflow jobs, claim simultaneous
use of one reusable MINRES handle, or extend MINRES semantics to other Krylov
families.
