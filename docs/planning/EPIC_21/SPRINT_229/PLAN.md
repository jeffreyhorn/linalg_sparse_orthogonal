# Sprint 229 Plan: CG Family Numerical Contract

**Sprint Duration:** 14 days

**Goal:** Complete one coherent CG status, iteration, residual, callback, history, and reusable-workspace contract across assembled one-shot, reusable-handle, matrix-free, and block entry points.

**Time budget:** 10 engineering hours per day, 140 hours total. No day exceeds 12 hours. Unattended sanitizer and hosted-CI elapsed time is separate from these estimates.

**Prerequisites:** Use the [Epic 21 Sprint 229 scope](../PROJECT_PLAN.md), Sprint 217's scaled-norm and finite-value diagnostics, the numerical regressions from PR #241, and the [Sprint 228 C quality baseline](../SPRINT_228/RETROSPECTIVE.md). Preserve the public ABI and both supported index widths unless a reviewed contract correction explicitly requires otherwise.

**Evidence rule:** Freeze the existing behavior before repairs. For each corpus case, retain the exact source SHA, entry point, index width, compiler and build settings, matrix and preconditioner definition, options, expected status, expected iteration count, callback/history trace, output guarantees, and independently recomputed true residual. Hosted claims require exact-head logs from the named compiler lanes.

**Claim boundary:** This sprint covers the conjugate-gradient family only: assembled one-shot, assembled reusable-handle, matrix-free, and block CG. It does not establish equivalent behavior for MINRES, GMRES, BiCGSTAB, or other Krylov solvers, and it makes no broad performance claim.

| Epic item | Project estimate | Planned days and hours |
| --- | ---: | --- |
| 229.1 Status Specification | 18 h | Days 1–2: 10 + 8 |
| 229.2 Independent CG Oracle | 26 h | Days 2–5: 2 + 10 + 10 + 4 |
| 229.3 Full-Surface Repair | 32 h | Days 5–8: 6 + 10 + 10 + 6 |
| 229.4 Handle, Failure And Thread Cases | 26 h | Days 8–11: 4 + 10 + 10 + 2 |
| 229.5 Hosted Compiler Matrix | 20 h | Days 11–13: 8 + 10 + 2 |
| 229.6 Quality Closure | 18 h | Days 13–14: 8 + 10 |
| **Total** | **140 h** | **14 days at 10 h each** |

---

## Day 1: Inventory the Complete CG Surface

**Title:** Inventory the Complete CG Surface

**Theme:** Establish the implementation, ownership, and observable-contract baseline before changing behavior.

**Time estimate:** 10 hours (229.1: 10 h)

### Tasks

1. Trace assembled one-shot, reusable-handle, matrix-free, and block CG from public declarations through implementation helpers, workspace allocation, callbacks, residual-history recording, and final verification.
2. Record each entry point's current validation order, initial residual calculation, zero-budget behavior, recurrence setup, convergence checks, breakdown checks, iteration accounting, and result initialization.
3. Map output ownership and guarantees for success, not-converged, numeric failure, bad arguments, allocation failure, and preconditioner failure, including per-column and aggregate block results.
4. Capture the current focused-test inventory and baseline commands for 32-bit and 64-bit index configurations in `WORKING_NOTES.md` and a day-one artifact.

### Deliverables

- CG entry-point and helper call graph.
- Baseline status, iteration, residual, callback, history, and ownership matrix.

### Completion Criteria

- Every supported CG entry point and reusable object has a named implementation and test owner.
- Known differences are classified as intentional, unspecified, or candidates for repair rather than silently treated as equivalent.

---

## Day 2: Freeze the Public Status Contract

**Title:** Freeze the Public Status Contract

**Theme:** Make every terminal path and observable side effect decidable before implementation work begins.

**Time estimate:** 10 hours (229.1: 8 h; 229.2: 2 h)

### Tasks

1. Specify initial convergence, zero iteration budget, completed-step convergence, recurrence breakdown, preconditioner rejection, computed numeric failure, and final true-residual verification semantics.
2. Define whether a completed step increments `iterations`, when callbacks fire, which residual enters history, and how history truncation and count reporting behave on every terminal path.
3. Freeze reusable-handle preparation, growth, reuse, and failure-recovery guarantees plus block per-column and aggregate status rules.
4. Define status-qualified output assertions: selected computed numeric failures require `converged=0` and `residual_norm=NaN`; invalid input and hard errors receive only documented guarantees; completed selected solves require an independent true-residual check.
5. Draft the oracle schema that binds each fixture to entry points, expected status, iteration count, callback/history sequence, output guarantees, and residual tolerance.

### Deliverables

- Reviewed CG numerical and lifecycle contract.
- Machine-readable or table-driven oracle schema.

### Completion Criteria

- Every inventoried terminal path has one unambiguous status and iteration rule.
- The specification distinguishes computed numeric failures from invalid-input and other hard-error guarantees.

---

## Day 3: Build the Assembled Scalar Oracle

**Title:** Build the Assembled Scalar Oracle

**Theme:** Establish an independent reference for ordinary and boundary assembled CG behavior.

**Time estimate:** 10 hours (229.2: 10 h)

### Tasks

1. Implement deterministic SPD fixtures covering diagonal, tridiagonal, ill-conditioned, exactly solvable, already-converged, and zero-right-hand-side systems.
2. Add independently computed residuals and hand-derived or reference-derived iteration expectations without calling the CG implementation under test as the oracle.
3. Cover zero and one-step budgets, exact post-update convergence, final-verification outcomes, callback counts, callback progress fields, and residual-history contents.
4. Run the assembled one-shot and reusable-handle interfaces against the same fixture definitions and report contract differences by entry point.

### Deliverables

- Core assembled scalar CG conformance corpus.
- Expected-status, iteration, trace, and true-residual records.

### Completion Criteria

- The corpus detects off-by-one iteration counts and convergence checks performed after unused recurrence work.
- Every successful or exhausted solve has an independently recomputed finite residual expectation.

---

## Day 4: Extend the Oracle to Scale, Matrix-Free, and Block Cases

**Title:** Extend the Oracle to Scale, Matrix-Free, and Block Cases

**Theme:** Exercise numerical ordering and aggregation where unused products or one failing column can distort results.

**Time estimate:** 10 hours (229.2: 10 h)

### Tasks

1. Add extreme-scale SPD cases for overflow-safe norms, tolerance-qualified initial guesses, tolerance-qualified post-update solutions, subnormal values, and finite vectors whose unused recurrence products overflow.
2. Add identity, diagonal, and structured matrix-free operators with call counters so initial convergence and zero-budget cases prove that no unnecessary recurrence work occurs.
3. Add block cases mixing initially converged, iterating, exhausted, numerically failed, and invalid-preconditioner columns; define per-column and aggregate expectations.
4. Add positive-definite, zero-output, negative-inner-product, non-finite, and stateful test preconditioners with explicit invocation counts.
5. Execute the corpus before repairs and retain a discrepancy report keyed to the frozen contract.

### Deliverables

- Extreme-scale, matrix-free, block, and preconditioner oracle extensions.
- Pre-repair discrepancy report for all CG surfaces.

### Completion Criteria

- Regressions cover initial and post-update convergence before unused recurrence products for all applicable CG paths.
- Block expectations prove that one column cannot erase valid status, iteration, or residual information from other columns.

---

## Day 5: Close the Oracle and Start Shared Repairs

**Title:** Close the Oracle and Start Shared Repairs

**Theme:** Review the test authority, then repair only semantics truly shared by the CG family.

**Time estimate:** 10 hours (229.2: 4 h; 229.3: 6 h)

### Tasks

1. Review corpus independence, tolerances, expected iteration counts, status-qualified assertions, deterministic seeds, and diagnostic quality; close all oracle-review findings.
2. Establish mutation checks that demonstrate failures when convergence ordering, iteration counting, callback timing, result initialization, or block aggregation is deliberately perturbed.
3. Identify the smallest shared helpers for scaled residual calculation, terminal result assignment, and completed-step accounting without forcing scalar and block contracts into one abstraction.
4. Begin repairs to shared validation and initialization paths, preserving public ABI and explicit ownership boundaries.

### Deliverables

- Accepted independent CG oracle and mutation evidence.
- Reviewed shared-helper design and initial implementation repairs.

### Completion Criteria

- The oracle fails for representative historical and deliberately introduced contract violations.
- Shared code is introduced only where assembled, matrix-free, reusable, and block semantics are demonstrably identical.

---

## Day 6: Repair Assembled One-Shot and Reusable CG

**Title:** Repair Assembled One-Shot and Reusable CG

**Theme:** Align the assembled scalar paths with the frozen convergence and lifecycle rules.

**Time estimate:** 10 hours (229.3: 10 h)

### Tasks

1. Correct validation and computation ordering so initial convergence and zero-budget outcomes are decided before unused preconditioning or recurrence products.
2. Check post-update convergence before preparing another recurrence while counting the completed step and preserving final true-residual verification.
3. Align one-shot and reusable-handle status, result initialization, callback/history, and iteration behavior where their public contracts match.
4. Preserve handle capacity, ownership, and reusable state across normal convergence, exhaustion, breakdown, and selected numeric-failure exits.
5. Run the scalar assembled oracle under both index widths and retain focused logs.

### Deliverables

- Contract-compliant assembled one-shot and reusable-handle CG paths.
- Focused 32-bit and 64-bit conformance results.

### Completion Criteria

- Assembled scalar paths pass every initial, completed-step, final-verification, callback, and history case.
- No tolerance-qualified finite solution is rejected because an unused recurrence quantity is non-finite.

---

## Day 7: Repair Matrix-Free CG

**Title:** Repair Matrix-Free CG

**Theme:** Match scalar numerical semantics without hiding operator-specific failures or extra calls.

**Time estimate:** 10 hours (229.3: 10 h)

### Tasks

1. Apply the frozen initial-convergence, zero-budget, post-update, recurrence, and final-verification ordering to matrix-free CG.
2. Ensure operator and preconditioner failures map to documented statuses without overwriting outputs beyond their stated guarantees.
3. Use call-counting fixtures to eliminate unnecessary matvec and preconditioner invocations after a terminal condition is known.
4. Align callback/history and iteration traces with assembled CG for equivalent operators while retaining matrix-free-specific diagnostics.
5. Run scalar differential cases through assembled and matrix-free forms and investigate every mismatch.

### Deliverables

- Contract-compliant matrix-free CG implementation.
- Assembled-versus-matrix-free differential report.

### Completion Criteria

- Equivalent assembled and matrix-free systems have matching status, iteration, callback, history, and residual outcomes where specified.
- Operator and preconditioner call counts prove terminal paths do not perform unused recurrence work.

---

## Day 8: Repair Block CG and Define Lifecycle Cases

**Title:** Repair Block CG and Define Lifecycle Cases

**Theme:** Preserve per-column truth while closing the full-surface implementation repair.

**Time estimate:** 10 hours (229.3: 6 h; 229.4: 4 h)

### Tasks

1. Correct per-column initial convergence, zero-budget, completed-step convergence, recurrence skipping, iteration counting, and final verification in block CG.
2. Implement the frozen aggregate status, convergence, maximum-iteration, residual, and numeric-failure rules without discarding successful-column evidence.
3. Verify callback and history behavior for mixed-progress columns, including short buffers and columns terminating at different points.
4. Run block columns independently through scalar CG and compare all contractually equivalent outcomes.
5. Enumerate handle preparation, growth, repeated-use, allocation-failure, callback, and thread cases needed for lifecycle closure.

### Deliverables

- Contract-compliant block CG path and scalar-versus-block differential evidence.
- Reviewed lifecycle and failure-case matrix.

### Completion Criteria

- Initially or newly converged block columns skip unused recurrence preparation and retain completed-step counts.
- Mixed block outcomes satisfy the documented per-column and aggregate rules.

---

## Day 9: Prove Handle Preparation, Growth, and Reuse

**Title:** Prove Handle Preparation, Growth, and Reuse

**Theme:** Make reusable storage behavior explicit and repeatable across changing solve demands.

**Time estimate:** 10 hours (229.4: 10 h)

### Tasks

1. Test explicitly prepared handles at exact capacity, overcapacity requests, smaller subsequent systems, and repeated same-shape solves.
2. Test underprepared handles that must grow, including successful growth, growth allocation failure, and retry after the allocator is restored.
3. Alternate convergence, exhaustion, breakdown, invalid-preconditioner, and numeric-failure cases on the same handle and then rerun a known-good solve.
4. Verify no stale vectors, counters, callback state, residual history, or block-column state leaks between solves.
5. Retain allocation counts and ownership assertions for each preparation and reuse transition.

### Deliverables

- Reusable-handle state-transition corpus.
- Preparation, growth, failure-recovery, and reuse evidence.

### Completion Criteria

- Prepared, underprepared, and grown handles remain reusable after both successful and failed solves.
- Failed growth preserves a documented, recoverable handle state without leaks or stale result data.

---

## Day 10: Close Allocation, Callback, and Reentrancy Failures

**Title:** Close Allocation, Callback, and Reentrancy Failures

**Theme:** Verify cleanup and isolation at every interruptible lifecycle boundary.

**Time estimate:** 10 hours (229.4: 10 h)

### Tasks

1. Inject allocation failure at every reachable one-shot, handle creation, handle growth, block workspace, and history-related allocation boundary.
2. Verify exact cleanup, output ownership, result guarantees, and successful retry after each injected failure.
3. Exercise callbacks that inspect progress, stop a solve where supported, invoke unrelated library work, and use distinct per-solve contexts.
4. Run concurrent independent handles and matrix-free contexts under the maintained thread test harness, checking for shared mutable state and callback leakage.
5. Add sanitizer-focused stress loops for repeated success/failure alternation and mixed block termination.

### Deliverables

- Allocation-failure ledger and cleanup proof.
- Callback, reentrancy, and independent-handle thread tests.

### Completion Criteria

- Every reachable injected allocation failure has deterministic status, documented outputs, zero leaks, and a passing retry.
- Independent solves do not share hidden callback, history, workspace, or result state.

---

## Day 11: Finish Lifecycle Closure and Define Hosted Gates

**Title:** Finish Lifecycle Closure and Define Hosted Gates

**Theme:** Close local failure evidence and turn the focused corpus into enforceable cross-compiler checks.

**Time estimate:** 10 hours (229.4: 2 h; 229.5: 8 h)

### Tasks

1. Resolve remaining lifecycle, reentrancy, callback, history, or cleanup findings and freeze the final focused test selection.
2. Define GCC, Apple Clang, and MSVC jobs with explicit compiler identity, index width, configuration, focused selectors, timeout, and exact-head provenance.
3. Register the CG conformance corpus in Makefile and CMake/CTest surfaces without relying only on aggregate test counts.
4. Add CI assertions that the named tests are discovered and executed, and retain failure output sufficient to identify entry point, fixture, expected status, and observed result.
5. Document platform exclusions narrowly and assign each one an owner and follow-up condition.

### Deliverables

- Closed lifecycle/failure corpus.
- Hosted compiler-matrix design and registered focused tests.

### Completion Criteria

- No unresolved handle, allocation, callback, history, reentrancy, or cleanup discrepancy remains in scope.
- Each hosted lane proves discovery and execution of the focused CG corpus at the exact candidate commit.

---

## Day 12: Execute the Hosted Compiler Matrix

**Title:** Execute the Hosted Compiler Matrix

**Theme:** Validate the contract under the project's enforced compiler and platform diversity.

**Time estimate:** 10 hours (229.5: 10 h)

### Tasks

1. Run or dispatch the focused corpus on GCC, Apple Clang, and MSVC using the reviewed configurations and both index widths where supported.
2. Retain exact-head job URLs or logs, compiler versions, CMake/Make configuration, test inventory, focused output, and failure diagnostics.
3. Investigate platform-specific floating-point, callback, thread, and iteration differences against the contract rather than weakening expectations globally.
4. Add narrowly scoped portability fixes or expectation clarifications only when supported by independent numerical evidence.
5. Rerun affected lanes after each correction and keep superseded evidence clearly separated from accepted exact-head results.

### Deliverables

- GCC, Apple Clang, and MSVC focused-CG evidence packet.
- Platform discrepancy and resolution log.

### Completion Criteria

- All required compiler lanes execute and pass the frozen focused corpus at one exact candidate commit.
- Any unsupported width or platform feature is explicit and does not become an implied portability claim.

---

## Day 13: Lock Hosted Evidence and Begin Quality Closure

**Title:** Lock Hosted Evidence and Begin Quality Closure

**Theme:** Convert cross-compiler results into auditable evidence and start repository-wide validation.

**Time estimate:** 10 hours (229.5: 2 h; 229.6: 8 h)

### Tasks

1. Verify exact-head provenance, test discovery, compiler identity, configuration, and retained logs for every accepted hosted result.
2. Run formatting, strict lint, the full direct test suite, CMake configure/build/CTest parity, and both supported index-width configurations.
3. Run maintained AddressSanitizer, UndefinedBehaviorSanitizer, thread-related, and allocation-failure checks applicable to the changed CG surfaces.
4. Update public API documentation with the frozen status, iteration, residual, callback/history, block aggregation, and reusable-handle guarantees.
5. Record unrelated failures separately without broadening the sprint's CG-only claims.

### Deliverables

- Audited exact-head hosted evidence index.
- Initial full-quality and sanitizer results.
- Updated public CG contract documentation.

### Completion Criteria

- Hosted evidence is source-bound, complete, and reproducible from recorded commands.
- All completed quality checks pass, or an in-scope failure has a concrete fix and rerun plan for Day 14.

---

## Day 14: Final Verification and Handoff

**Title:** Final Verification and Handoff

**Theme:** Close every in-scope finding and publish a bounded, reproducible CG contract result.

**Time estimate:** 10 hours (229.6: 10 h)

### Tasks

1. Fix any remaining in-scope quality, sanitizer, CMake parity, index-width, or documentation issue and rerun the affected checks from a clean build.
2. Execute the complete required quality sequence and the focused CG corpus one final time at the proposed exact head.
3. Review status-qualified assertions to confirm computed numeric failures, invalid inputs, hard errors, completed solves, and block aggregates are judged only by their documented guarantees.
4. Assemble the sprint evidence index, changed-contract summary, test inventory, exact commands, hosted links, known limits, and rollback notes.
5. Update `WORKING_NOTES.md` and prepare the retrospective handoff without extending conclusions to other Krylov families.

### Deliverables

- Passing final C quality, sanitizer, index-width, and CMake parity evidence.
- CG numerical-contract closeout packet and retrospective-ready handoff.

### Completion Criteria

- One-shot, reusable-handle, matrix-free, and block CG satisfy the frozen initial, completed-step, and final-verification rules on the independent corpus.
- Prepared, underprepared, and grown handles are proven reusable after success and failure, and all required hosted compiler checks pass at the exact head.
- Documentation states the verified CG guarantees and explicitly makes no claim for other Krylov families.
