# Sprint 229 Retrospective

**Sprint:** 229 - CG Family Numerical Contract

**Duration:** 14 planned days on branch `sprint-229`

**Status:** **Complete for the scoped CG-family contract.** Assembled one-shot,
assembled reusable-handle, matrix-free, and block CG now share one documented
status, completed-update, residual, callback/history, recurrence, and final
verification model. The independent numerical and lifecycle corpus, allocation
and recovery checks, both index widths, maintained sanitizers, full local
quality paths, and six exact-head hosted compiler cells pass. The result is
specific to CG and does not establish the same behavior for MINRES, GMRES,
BiCGSTAB, or another Krylov family.

## Source and Definition of Done

The [Epic 21 project plan](../PROJECT_PLAN.md) and [sprint plan](PLAN.md) allocate
140 estimated hours across six items and fourteen days. These are planning
estimates, not measured labor. The [working notes](WORKING_NOTES.md) and
[Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md)
reconcile the contract, implementation, test ownership, exact commands, hosted
results, claim boundary, and rollback condition. The branch began at
`075a94c1fffa254174a6e8ebe24bd7f5a588befa`. The accepted source snapshot is
commit `df7c1e77794afd1ab38b6416c2c14a97369213d5` with tree
`5533847f84c507a970b20c5300e0eabeee603efc`; the final closeout commit created
after PR-head guard correction is the authoritative identity for the complete
sprint diff.

Completion required one unambiguous initial, completed-step, recurrence,
terminal, and status-qualified output contract across every public CG surface;
an independent oracle that detects ordering and accounting regressions; tested
handle growth, failure recovery, reentrancy, and independent concurrency; and a
passing exact-head compiler/width matrix. It did not require shared-handle
concurrent mutation, equivalent contracts for other solvers, a performance
improvement, or support beyond the maintained platform boundaries.

| Item | Planned | Retrospective state |
| --- | ---: | --- |
| 229.1 Status Specification | 18 h | Completed. Froze finite option validation, initial and post-update convergence, zero budget, completed-step accounting, normal final verification, recurrence and preconditioner classification, callback/history timing, block aggregation, and status-qualified outputs. |
| 229.2 Independent CG Oracle | 26 h | Completed. Added a 25-row schema plus deterministic analytical, power-of-two, long-double residual, call-count, trace, block, allocation, and lifecycle authorities; mutation checks reject off-by-one, unused-recurrence, callback, stale-result, and aggregation defects. |
| 229.3 Full-Surface Repair | 32 h | Completed. Repaired assembled one-shot/reusable, matrix-free, and block control flow without forcing unlike ownership models into one helper; all nine accepted pre-repair discrepancies are closed. |
| 229.4 Handle, Failure And Thread Cases | 26 h | Completed. Proved exact/smaller reuse, atomic growth failure and retry, recovery after selected terminal classes, all selected one-shot/block allocation boundaries, nested callback work, and 256 concurrent independent-handle/matrix-free solves. |
| 229.5 Hosted Compiler Matrix | 20 h | Completed. Registered one Make gate and three exact CTest aliases, then passed exact-head GCC, Apple Clang, and MSVC jobs at both supported index widths with explicit source, compiler, discovery, and execution evidence. |
| 229.6 Quality Closure | 18 h | Completed. Format, strict lint, direct tests, docs, allocation-failure gate, clean Make/CMake parity, 32/64-bit CTest, ASan, UBSan, TSan, evidence hashes, links, and patch checks pass. |
| **Total** | **140 h** | **All six planned items and every Sprint 229 completion criterion closed within the CG-only claim boundary.** |

## What Went Well

1. **The contract was frozen before repairs.** Days 1 and 2 distinguished
   completed updates from loop attempts, pre-update callbacks from post-update
   history, normal terminals from hard errors, invalid preconditioners from
   recurrence breakdown, and per-column state from block aggregates. That made
   implementation changes reviewable against declared behavior rather than
   whatever an existing test happened to observe.
2. **The oracle was independent and mutation-sensitive.** Dense constants,
   exact power-of-two fixtures, long-double residual accumulation, counted
   operators/preconditioners, poisoned result structures, and explicit traces
   supply authority outside the production recurrence. Deliberate iteration,
   callback, history, result-publication, and block-aggregation mutations fail
   the corpus.
3. **Ordering defects were closed on every CG surface.** Initial convergence
   and zero budget now precede unused recurrence setup; post-update convergence
   precedes preparation of another recurrence; and completed work is counted
   before stagnation, late breakdown, or selected numeric failure. Extreme-scale
   cases specifically protect tolerance-qualified solutions from overflow in
   products that should never be evaluated.
4. **Shared helpers remained narrow.** Common code handles finite option
   validation, scaled residuals, bounded history publication, and complete
   normal-terminal assignment. Assembled, matrix-free, and block loops retain
   their own update, callback, operator, per-column, and aggregate ownership.
   This improved coherence without hiding meaningful semantic differences.
5. **Reusable-state testing went beyond successful repeats.** The same handle
   survives exact-capacity use, smaller systems, successful growth, failed
   growth, retry, dimension alternation, convergence, exhaustion, breakdown,
   invalid preconditioning, numeric failure, cancellation, allocation failure,
   and propagated preconditioner failure. Capacity metadata and existing
   storage remain recoverable after an interrupted growth.
6. **Failure and concurrency evidence matched the public boundary.** Every
   selected one-shot and block allocation boundary fails deterministically and
   retries successfully. Callbacks can invoke unrelated solver work, and 256
   concurrent solves with independent handles and contexts pass under the
   maintained thread harness. No unsupported shared-handle guarantee was added.
7. **Focused registration made hosted evidence precise.** `make
   cg-contract-gate` and the three `cg_contract` CTest aliases avoid reliance on
   aggregate test counts. Each final hosted log proves the exact SHA, intended
   width, compiler identity, exactly three discovered aliases, and a 3/3 result.
8. **A late public-header change triggered a real source-bound rerun.** The Day
   12 candidate evidence was not silently reused after Day 13 documentation
   changed the source tree. Day 14 committed the final head and repeated all six
   hosted cells, preserving the exact-head rule rather than weakening it for a
   documentation-only source change.
9. **The first complete PR-head run exposed two stale ownership guards.** The
   Windows validator still required the pre-alias CTest count of 63, and a
   selected-Cholesky mutation changed the first matching checkout in the whole
   workflow after the new CG job introduced an earlier match. The fixes update
   the count to 66 and scope the mutation to its owned job; both focused guard
   suites pass locally before the final push.

## What Did Not Go Well

1. **The pre-sprint CG behavior was fragmented.** Initial and post-update
   ordering, iteration accounting, negative versus zero products, callback and
   history publication, and block aggregation differed among three control
   loops. Nine accepted discrepancies required surface-specific repairs after
   the common vocabulary was established.
2. **The public contract had been too implicit.** Tests exercised many outcomes,
   but the header did not state completed-update counting, callback/history
   timing, final true-residual verification, preconditioner classification,
   block aggregation, or handle concurrency clearly enough for callers. The
   documentation closure arrived on Day 13 and consequently invalidated the
   earlier exact-head hosted packet.
3. **Failure guarantees needed repeated narrowing.** It was tempting to demand
   initialized residual/result fields after every error. That would have
   converted incidental values into API promises. The corpus and prose had to
   be revised to assert strong fields only for normal terminals and selected
   computed numeric failures, while preserving narrower ownership and recovery
   guarantees for validation, allocation, cancellation, and propagated errors.
4. **Block semantics were substantially more complex than scalar parity.** A
   shared update can advance several active columns while others converge,
   exhaust, break down, or fail. Defining productive shared iterations,
   maximum post-update history, callback timing, per-column truth, and aggregate
   precedence required a dedicated lifecycle matrix rather than mechanical
   reuse of scalar assertions.
5. **Complete validation remained expensive.** The focused owner tests are
   bounded, but full Make and CMake suites, both widths, three sanitizers,
   allocation failure, documentation, and six hosted compiler cells consumed
   most of the closure window. Reserving Days 13 and 14 for source binding and
   quality was necessary.
6. **Some portability boundaries remain intentionally open.** The matrix does
   not prove Windows ARM, Windows Makefile parity, every Unix compiler, or
   concurrent mutation of one reusable handle. Existing nonfatal CMake
   `-Wdouble-promotion` diagnostics also remain outside the maintained strict
   Make lint policy.

## Final Metrics and Supported Claim

| Measure | Final audited result |
| --- | --- |
| Planned effort | 140 estimated hours; all 14 days and six items accounted for, actual hours not tracked |
| Public CG surfaces | Assembled one-shot, assembled reusable-handle, matrix-free, and block CG |
| Frozen oracle schema | 25 status/lifecycle rows with analytical, power-of-two, long-double, trace, allocation, and classification authorities |
| Focused iterative owner | 114 tests, 1,513 assertions, zero failures/skips at both supported index widths |
| Focused block owner | 31 tests, 580 assertions, zero failures/skips at both supported index widths |
| Focused thread owner | 9 tests, 165 assertions, zero failures/skips; includes 256 concurrent independent solves |
| Focused registration | One Make gate; CTest aliases `cg_contract_iterative`, `cg_contract_block`, and `cg_contract_threads`, all labeled `cg_contract` with a 120-second timeout |
| Full CMake surface | 66/66 CTests pass at 32 bits and in an independent 64-bit build |
| Hosted matrix | Six exact-head cells: GCC, Apple Clang, and MSVC at 32 and 64 bits; each discovers exactly three aliases and passes 3/3 |
| Accepted source evidence | Commit `df7c1e77794afd1ab38b6416c2c14a97369213d5`; tree `5533847f84c507a970b20c5300e0eabeee603efc`; six retained log SHA-256 identities |
| Sanitizers | Maintained AddressSanitizer, UndefinedBehaviorSanitizer, and ThreadSanitizer paths pass on source-identical final content |
| Allocation and recovery | All three selected one-shot and all three block allocation boundaries failed/retried four times; handle growth failure is atomic and retryable |
| Public ABI and ownership | No ABI, caller-ownership, matrix-ownership, or default-option-layout change; public header now documents verified behavior |
| Final quality | Format, strict warning compile, clang-tidy, cppcheck, all direct tests, docs, focused gate, allocation-failure gate, CMake parity, links, and whitespace pass |
| PR-head guard correction | Windows ownership validator pins the 66-test surface; selected-Cholesky source mutation is job-scoped; both focused Python guard suites pass |

The supported sentence is: **“For the maintained assembled one-shot,
reusable-handle, matrix-free, and block conjugate-gradient entry points, Sprint
229 establishes the documented status-qualified convergence, completed-update,
residual, callback/history, recurrence, block-aggregation, and handle-recovery
contract on the independent corpus across both index widths and the recorded
GCC, Apple Clang, and MSVC focused cells.”**

It does not establish equivalent behavior for another Krylov family,
shared-handle concurrent mutation safety, Windows ARM support, Windows Makefile
parity, universal compiler coverage, a performance improvement, external-library
superiority, release readiness, or state-of-the-art status.

## Daily Evidence

- [Day 1 CG surface and contract inventory](artifacts/day1-cg-surface-and-contract-inventory.md)
- [Day 2 numerical and lifecycle contract](artifacts/day2-cg-numerical-and-lifecycle-contract.md)
  and [oracle schema](artifacts/day2-cg-oracle-schema.tsv)
- [Day 3 assembled CG oracle](artifacts/day3-assembled-cg-oracle.md)
- [Day 4 scale, matrix-free, and block oracle](artifacts/day4-scale-matrix-free-block-oracle.md)
  and [pre-repair discrepancy ledger](artifacts/day4-pre-repair-discrepancies.md)
- [Day 5 oracle review and shared-helper design](artifacts/day5-oracle-review-and-shared-helper-design.md)
- [Day 6 assembled CG repair](artifacts/day6-assembled-cg-repair.md)
- [Day 7 matrix-free CG repair](artifacts/day7-matrix-free-cg-repair.md)
- [Day 8 block CG repair and lifecycle matrix](artifacts/day8-block-cg-repair-and-lifecycle-matrix.md)
- [Day 9 handle preparation, growth, and reuse](artifacts/day9-handle-preparation-growth-and-reuse.md)
- [Day 10 allocation, callback, and reentrancy closure](artifacts/day10-allocation-callback-and-reentrancy-closure.md)
- [Day 11 focused registration and hosted gates](artifacts/day11-focused-registration-and-hosted-gates.md)
- [Day 12 hosted compiler matrix](artifacts/day12-hosted-compiler-matrix.md)
- [Day 13 hosted audit and quality closure](artifacts/day13-hosted-audit-and-quality-closure.md)
- [Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md)

## Residual Handoff

Sprint 230 may reuse the status-qualified vocabulary, independent-oracle
patterns, exact call-count fixtures, completed-update accounting method,
allocation/retry harnesses, focused registration pattern, and exact-head hosted
evidence discipline. It must independently freeze and prove MINRES semantics;
CG recurrence classification, iteration expectations, block aggregation, and
residual behavior do not automatically transfer.

Any later change to CG source, public declarations, focused tests, Make/CMake
registration, or hosted gates should rerun `make cg-contract-gate`, both
index-width CTest surfaces, and all six focused hosted cells at one exact source
head. The implementation and independent oracle should be reverted together if
the contract repair is rolled back; retaining the public prose or gate aliases
against an older implementation would create false assurance.

After this retrospective is committed and pushed, the complete PR-head CI
surface must pass before merge. The focused exact-head packet proves the scoped
CG contract but does not replace unrelated repository workflow, package,
consumer, or platform checks.
