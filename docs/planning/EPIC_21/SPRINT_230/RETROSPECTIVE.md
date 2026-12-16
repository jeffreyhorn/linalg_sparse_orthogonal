# Sprint 230 Retrospective

**Sprint:** 230 - MINRES Breakdown and Residual Contract

**Duration:** 14 planned days on branch `sprint-230`

**Status:** **Complete locally for the scoped MINRES contract.** One-shot,
prepared-handle, and independent-column block MINRES now share one documented
validation, completed-update, breakdown, true-residual, callback/history,
allocation, recovery, and aggregation model. The independent corpus, both
index widths, direct and CMake paths, maintained sanitizers, allocation checks,
and final local quality sequence pass. Final merge acceptance remains
conditional on the six focused hosted compiler/width cells passing against the
eventual PR-head commit; the earlier six-cell packet is source-bound supporting
evidence, not a substitute for that final rerun.

## Source and Definition of Done

The [Epic 21 project plan](../PROJECT_PLAN.md) and [sprint plan](PLAN.md)
allocate 140 estimated hours across six items and fourteen days. These are
planning estimates, not measured labor. The [working notes](WORKING_NOTES.md)
and [Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md)
reconcile the contract, implementation owners, commands, test inventory,
evidence boundary, rollback condition, and residual risk. The branch began at
`615403dc66f94c50914380e5bafa2eb3de72dc6d`. Candidate
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a` passed the first complete six-cell
hosted matrix; the final retrospective commit is the authoritative identity
for the complete sprint diff and must receive its own exact-head hosted run.

Completion required one explicit MINRES-only contract across initial exits,
completed updates, preconditioner classification, QR/Lanczos breakdown, final
true-residual verification, callbacks/history, cancellation, reusable state,
and block aggregation. It also required an independent mutation-sensitive
oracle, exhaustive selected allocation/retry evidence, both widths, build
registration, sanitizers, and public guidance. It did not require shared-handle
concurrent execution, coupled block Lanczos, equivalent behavior from another
Krylov family, a performance improvement, or platform support beyond the
maintained hosted cells.

| Item | Planned | Retrospective state |
| --- | ---: | --- |
| 230.1 Public Contract | 18 h | Completed. Froze validation precedence, finite tolerance, zero RHS, initial convergence, zero budget, preconditioner classification, completed-update counts, normal and unresolved breakdown, final verification, observability, cancellation, handle reuse, and block aggregation. |
| 230.2 Symmetric Oracle | 28 h | Completed. Added analytical, power-of-two, long-double, indefinite, semidefinite, singular, exact-breakdown, extreme-scale, cancellation, and mixed-column authorities for one-shot, handle, and block paths. Mutation probes reject stale fields, wrong status/count, NaN-blind comparison, and trace or aggregation defects. |
| 230.3 Recurrence And Exit Repair | 30 h | Completed. Closed seven accepted cancellation/block discrepancies, repaired completed-step accounting and exit ordering, skipped unused recurrence work, and unified normal final true-residual verification without exporting MINRES semantics to other solvers. |
| 230.4 Handle And Block Lifecycle Tests | 24 h | Completed. Proved preparation, exact/smaller reuse, growth, dimension alternation, allocation-failure atomicity, retries, terminal recovery, block fail-fast behavior, bounded history, canaries, cleanup, and nested work on distinct handles. |
| 230.5 Portability Proof | 22 h | Implemented and supporting evidence complete. Named Make/CTest gates pass locally and candidate `1c18f6d2` passed GCC, Apple Clang, and MSVC at both widths. Because Day 13 changed a frozen owner test, the final PR head must repeat all six cells before merge acceptance. |
| 230.6 Quality Closure | 18 h | Completed locally. Format, strict lint, full direct and CMake suites at both widths, ASan, UBSan, focused TSan owners, allocation-failure, generated API coverage, and patch checks pass. |
| **Total** | **140 h** | **All planned implementation work is complete; final source-bound hosted acceptance is a post-commit merge gate.** |

## What Went Well

1. **The contract preceded implementation repair.** Days 1 and 2 separated
   invalid input, computed numeric failure, zero/underflow breakdown, lucky
   closure, unresolved breakdown, budget exhaustion, cancellation, and generic
   callback errors before changing control flow. That prevented incidental
   result values from becoming accidental API guarantees.
2. **The numerical authority is independent and mutation-sensitive.** Frozen
   dense coefficients, analytical ranks, hexadecimal power-of-two fixtures,
   scaled norms, forced binary64 rounding, and long-double residuals avoid
   using production MINRES as its own oracle. Explicit mutations reject wrong
   statuses, off-by-one updates, stale flags, missing events, NaN samples, and
   incorrect aggregate state.
3. **Breakdown is now a normal, reviewable solver outcome.** Zero or
   positive-underflowed preconditioned products and Lanczos/QR closure set the
   breakdown diagnostic; fresh true-residual verification determines lucky
   success versus unresolved `SPARSE_ERR_NOT_CONVERGED`. Finite negative
   products remain invalid-preconditioner `BADARG`, while non-finite values are
   `NUMERIC`.
4. **Completed-work accounting replaced loop-attempt accounting.** Solution
   updates are counted exactly once before later stagnation, breakdown, budget,
   or numeric decisions. Initial and pre-update terminals remain at zero, and
   final-verification numeric failures are clamped to work actually completed.
5. **Unused recurrence products no longer reject accepted outcomes.** Initial
   convergence and zero budget precede Lanczos initialization; convergence and
   exhaustion after an update precede another preconditioner or recurrence
   product. Extreme-scale fixtures preserve this ordering across compilers.
6. **Block behavior received its own contract instead of generic adaptation.**
   MINRES prevalidates all columns, visits them in order, continues through
   normal outcomes, fails fast on hard errors, concatenates bounded history,
   and publishes maximum iterations/residual plus OR-reduced flags only where
   documented. GMRES and BiCGSTAB retain their separate adapter.
7. **Reusable-handle proof covers failure, not just repeated success.** Zero
   and explicit preparation, exact and smaller reuse, underprepared first use,
   growth, alternating dimensions, owner/slab allocation failure, failed-growth
   atomicity, retry, six terminal classes, and idempotent cleanup all preserve
   the documented owner and capacity state.
8. **Focused registration made portability evidence precise.** The Make gate
   and three CTest selectors bind the exact owner binaries and helper
   prerequisites. Hosted jobs print source and compiler identity, assert
   exactly three discovered tests, select one index width, and use explicit
   timeouts instead of relying on aggregate counts.
9. **Sanitizers found a real test-harness defect.** ASan exposed a pointer to a
   loop-local residual-history buffer in the allocation sweep. Extending that
   buffer's lifetime fixed the owner test; rerun ASan, UBSan, focused TSan, and
   all normal paths pass without implicating solver storage.
10. **Documentation remained solver-specific.** A Day 13 audit moved
    accidentally misplaced MINRES prose out of the CG section and clarified
    unresolved-breakdown, callback/history, cancellation, and block behavior
    in the MINRES API, README, and maintainer guidance without extending those
    promises to other Krylov solvers.

## What Did Not Go Well

1. **Existing behavior was less coherent than the public surface suggested.**
   Cancellation publication, block history, whole-block validation, hard-error
   fail-fast behavior, completed-step counts, and recurrence ordering required
   seven initial discrepancy repairs plus later initialization and exit audits.
2. **Public guidance was initially attached to the wrong solver.** Detailed
   MINRES semantics had been inserted in the CG documentation while the actual
   MINRES section remained incomplete. The late correction was necessary but
   invalidated the first exact-head hosted packet as final evidence.
3. **Cross-compiler floating-point assumptions surfaced late.** MSVC treats
   `long double` as binary64 and compilers may contract expressions
   differently. The extreme-scale oracle initially failed despite compatible
   solver behavior; explicit binary64 rounding and scaled accumulation were
   needed to make the independent public-residual model portable.
4. **Windows provenance setup initially failed before compiler discovery.** A
   bare `cl` probe ran before the MSVC environment was active. Removing that
   probe and retaining CMake's compiler identification as the authority fixed
   the hosted lane without weakening source or compiler provenance.
5. **Status-qualified testing required repeated restraint.** Generic hard
   errors do not promise every result field, cancellation does not promise a
   fresh true residual, and block failure does not promise unvisited-column
   state beyond documented canaries. Several assertions had to be deliberately
   narrowed to avoid converting implementation residue into contract.
6. **Full validation is expensive.** The focused gate is small, but dual-width
   direct/CMake suites, full ASan and UBSan, TSan owners, documentation, and
   the unrelated nested-dissection tail consume most of the closeout window.
   Isolated build trees and dedicated Days 13-14 remained necessary.
7. **Final hosted proof cannot exist before the final commit.** The Day 12
   matrix is valid for its candidate, but a frozen owner changed afterward.
   Reusing those URLs as final evidence would violate the exact-head rule, so
   PR-head CI remains an explicit merge condition rather than a retrospective
   claim.

## Final Metrics and Supported Claim

| Measure | Final audited result |
| --- | --- |
| Planned effort | 140 estimated hours; all fourteen days and six items accounted for, actual hours not tracked |
| Public MINRES surfaces | Assembled one-shot, prepared reusable-handle, and independent-column block MINRES |
| Frozen oracle schema | 31 contract rows plus analytical, power-of-two, rank, residual, trace, cancellation, block, allocation, and lifecycle authorities |
| Focused CTest owners | `minres_contract_core`, `minres_contract_handles`, and `minres_contract_observability` |
| Focused inventory | Final review head: 228 tests per width. The 32-bit run has 3,929 assertions (MINRES 63/1,937; iterative handle 118/1,670; observability 47/322); the 64-bit run has one additional byte-overflow assertion, for 3,930 total |
| Broader focused lifecycle inventory | Five owner binaries, 261 tests and 4,470 assertions at both widths after Day 10 |
| Accepted repairs | Seven Day 4 discrepancies converted to positive conformance assertions; later initialization, recurrence, capacity, and PR-review findings also closed |
| Block allocation boundary | Four reachable allocations, failure indices 0-3 repeated with immediate retry, armed success at index 4 |
| Scalar allocation boundary | Two reachable allocations, both repeatedly failed/retried, armed success at index 2 |
| Full CMake surface | 69 discovered and 69/69 passed independently at 32 and 64 bits |
| Supporting hosted matrix | Six cells at candidate `1c18f6d2`: GNU 15.2.0, Apple Clang 21.0.0, and MSVC 19.44.35230.0 at 32/64 bits, each 3/3 |
| Final hosted requirement | Repeat the same six cells at the retrospective/PR-head commit; retain job URLs and immutable log hashes before merge |
| Sanitizers | Full maintained ASan and UBSan pass; focused TSan thread, iterative, MINRES, block, and observability owners pass |
| Documentation | MINRES-specific API, README, and maintainer guidance aligned; all 18 checked-in public headers have generated reference/source coverage |
| Public ABI and ownership | No public structure layout, symbol, caller ownership, or matrix ownership change; declarations document verified behavior |
| Final local quality | Format, strict compile, clang-tidy, cppcheck, direct suites, CMake parity, focused gates, allocation failure, docs, links, and whitespace pass |

The supported sentence is: **“For the maintained assembled one-shot,
prepared reusable-handle, and independent-column block MINRES entry points,
Sprint 230 establishes the documented status-qualified initialization,
completed-update, preconditioner, breakdown, true-residual,
callback/history, block-aggregation, and handle-recovery contract on the
independent corpus across both index widths and the recorded compiler cells.”**

Until the final PR-head matrix passes, the last phrase refers to the retained
source-bound candidate matrix and is not a merge-acceptance claim for the
complete retrospective commit. The result does not establish equivalent
behavior for CG, GMRES, BiCGSTAB, another Krylov solver, coupled block MINRES,
concurrent mutation of one handle, universal compiler coverage, performance,
release readiness, external-library superiority, or state-of-the-art status.

## Daily Evidence

- [Day 1 MINRES surface and contract inventory](artifacts/day1-minres-surface-and-contract-inventory.md)
- [Day 2 numerical and lifecycle contract](artifacts/day2-minres-numerical-and-lifecycle-contract.md)
  and [oracle schema](artifacts/day2-minres-oracle-schema.tsv)
- [Day 3 independent symmetric MINRES oracle](artifacts/day3-independent-symmetric-minres-oracle.md)
- [Day 4 breakdown, scale, and block oracle](artifacts/day4-breakdown-scale-block-oracle.md)
- [Day 5 oracle review and shared repairs](artifacts/day5-oracle-review-and-shared-repairs.md)
- [Day 6 initialization and zero-budget closure](artifacts/day6-initialization-and-zero-budget.md)
- [Day 7 recurrence and final-verification closure](artifacts/day7-recurrence-and-final-verification.md)
- [Day 8 public surfaces and initial handle reuse](artifacts/day8-public-surfaces-and-handle-reuse.md)
- [Day 9 handle preparation, growth, and reuse](artifacts/day9-handle-preparation-growth-and-reuse.md)
- [Day 10 block, observability, allocation, and reentrancy closure](artifacts/day10-block-observability-allocation-and-reentrancy.md)
- [Day 11 focused portability gate](artifacts/day11-focused-portability-gate.md)
- [Day 12 hosted compiler matrix](artifacts/day12-hosted-compiler-matrix.md)
- [Day 13 portability evidence and quality audit](artifacts/day13-portability-evidence-and-quality-audit.md)
- [Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md)

## Residual Handoff

Sprint 231 may reuse the status-qualified vocabulary, independent residual and
mutation patterns, exact call-count fixtures, allocation/retry harnesses,
focused registration, and source-bound hosted evidence discipline. It must not
infer MINRES recurrence or breakdown behavior for the planned 64-bit
input-to-solve route; that route needs its own conversion, bounds, installed
consumer, and direct-solver authority.

Future MINRES changes to implementation, public declarations, focused tests,
Make/CMake registration, or hosted gates should rerun `make
minres-contract-gate`, both index-width CTest surfaces, maintained sanitizers,
and all six focused hosted cells at one exact source head. The implementation,
oracle, public guidance, and focused aliases should be reverted together if
the contract repair is rolled back; a partial rollback would leave executable
and documented guarantees inconsistent.

After this retrospective is committed and pushed, the complete PR-head CI
surface must pass before merge. The supporting Day 12 packet establishes the
scoped implementation candidate but does not replace final Linux, macOS, and
Windows source-bound acceptance or unrelated repository workflow checks.
