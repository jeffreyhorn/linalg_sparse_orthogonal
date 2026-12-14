# Sprint 230 Plan: MINRES Breakdown and Residual Contract

**Sprint Duration:** 14 days

**Goal:** Close MINRES numerical status, iteration, breakdown, true-residual, callback/history, reusable-handle, and block-aggregation behavior as one independently verified solver-family contract.

**Time budget:** 10 engineering hours per day, 140 hours total. No day exceeds 12 hours. Unattended sanitizer and hosted-CI elapsed time is separate from these estimates.

**Prerequisites:** Use the [Epic 21 Sprint 230 scope](../PROJECT_PLAN.md), the [Sprint 229 CG oracle and status vocabulary](../SPRINT_229/RETROSPECTIVE.md), Sprint 217's finite-value and scaled-residual work, and the MINRES zero-budget and final-verification corrections reviewed in PR #241. Preserve the public ABI, static-package scope, and both supported index widths unless a reviewed contract correction explicitly requires otherwise.

**Evidence rule:** Freeze observed behavior before repair. Every accepted case must retain the exact source SHA, entry point, index width, compiler and build settings, matrix and preconditioner definition, options, expected status, completed-iteration count, callback/history trace, output guarantees, breakdown classification, and independently recomputed true residual. Hosted claims require exact-head evidence from the named compiler lanes.

**Claim boundary:** This sprint covers assembled one-shot MINRES, assembled reusable-handle MINRES, and the public block MINRES adapter. It does not establish equivalent behavior for CG, GMRES, BiCGSTAB, LOBPCG, or another Krylov solver, and it makes no broad performance claim.

| Epic item | Project estimate | Planned days and hours |
| --- | ---: | --- |
| 230.1 Public Contract | 18 h | Days 1–2: 10 + 8 |
| 230.2 Symmetric Oracle | 28 h | Days 2–5: 2 + 10 + 10 + 6 |
| 230.3 Recurrence And Exit Repair | 30 h | Days 5–8: 4 + 10 + 10 + 6 |
| 230.4 Handle And Block Lifecycle Tests | 24 h | Days 8–10: 4 + 10 + 10 |
| 230.5 Portability Proof | 22 h | Days 11–13: 10 + 10 + 2 |
| 230.6 Quality Closure | 18 h | Days 13–14: 8 + 10 |
| **Total** | **140 h** | **14 days at 10 h each** |

---

## Day 1: Inventory the Complete MINRES Surface

**Title:** Inventory the Complete MINRES Surface

**Theme:** Establish implementation, ownership, and observable behavior before changing numerical semantics.

**Time estimate:** 10 hours (230.1: 10 h)

### Tasks

1. Trace one-shot, reusable-handle, and block MINRES from public declarations through workspace preparation, Lanczos recurrence, preconditioning, callbacks, residual-history recording, and terminal verification.
2. Record current validation order, zero-dimension and zero-RHS handling, initial residual calculation, zero-budget behavior, recurrence initialization, breakdown tests, iteration accounting, and result publication.
3. Map ownership and status-qualified output behavior for success, exhaustion, initial and late breakdown, computed numeric failure, invalid preconditioners, allocation failure, cancellation, and callback errors.
4. Inventory existing MINRES, block-solver, handle, stagnation, and cross-solver tests under Make and CMake, including 32-bit and 64-bit index surfaces.
5. Capture the baseline commands, known discrepancies, and implementation/test owners in `WORKING_NOTES.md` and a day-one artifact.

### Deliverables

- MINRES entry-point, helper, workspace, and ownership call graph.
- Baseline status, iteration, residual, breakdown, callback, history, and test-registration matrix.

### Completion Criteria

- Every public MINRES route and reusable object has a named implementation and test owner.
- Observed differences are classified as specified, unspecified, or repair candidates rather than silently treated as equivalent.

---

## Day 2: Freeze the Public MINRES Contract

**Title:** Freeze the Public MINRES Contract

**Theme:** Make every terminal path and externally observable side effect decidable before implementation work.

**Time estimate:** 10 hours (230.1: 8 h; 230.2: 2 h)

### Tasks

1. Specify validation precedence, initial convergence, zero iteration budget, preconditioner rejection, initial zero-beta behavior, Lanczos breakdown, completed-step convergence, exhaustion, and final true-residual verification.
2. Define the distinction among a negative preconditioned inner product, an exact or underflowed zero inner product, non-finite recurrence values, and an accepted lucky breakdown.
3. Freeze completed-iteration counting, verbose/progress callback cadence, residual-history sampling and truncation, cancellation publication, and status-qualified result guarantees.
4. Define reusable-handle preparation, underprepared growth, failure atomicity, repeated reuse, and block per-column/aggregate rules without inheriting CG-specific guarantees accidentally.
5. Draft a table-driven oracle schema binding each fixture to status, iterations, flags, traces, preconditioner/operator counts, final residual, and output guarantees.

### Deliverables

- Reviewed MINRES numerical and lifecycle contract.
- Machine-readable or table-driven MINRES oracle schema.

### Completion Criteria

- Every inventoried path has an unambiguous status, count, residual, and breakdown rule.
- The contract distinguishes invalid preconditioners, selected computed numeric failures, normal breakdown, and other hard errors.

---

## Day 3: Build the Independent Symmetric Oracle

**Title:** Build the Independent Symmetric Oracle

**Theme:** Establish a solver-independent authority for ordinary SPD and symmetric-indefinite behavior.

**Time estimate:** 10 hours (230.2: 10 h)

### Tasks

1. Implement deterministic diagonal, tridiagonal, symmetric-indefinite, KKT, semidefinite, singular, one-dimensional, already-converged, and zero-RHS fixtures.
2. Derive expected solutions and independently accumulate true residuals in long double from frozen dense fixture data rather than production SpMV or MINRES output.
3. Cover zero- and one-step budgets, exact post-update convergence, normal exhaustion, callback fields, history samples, and final-verification outcomes.
4. Execute identical fixture definitions through one-shot and reusable-handle entry points and retain any contract discrepancy by route.
5. Add mutation checks proving the oracle rejects wrong statuses, off-by-one counts, stale flags, missing traces, false convergence, and non-finite reported residuals.

### Deliverables

- Core symmetric MINRES conformance corpus.
- Expected status, iteration, trace, solution, and true-residual records.

### Completion Criteria

- Expected outcomes do not depend on calling the MINRES implementation under test.
- Every selected completed solve has a finite independent true-residual expectation tied to its configured tolerance.

---

## Day 4: Extend the Oracle to Breakdown, Scale, and Block Cases

**Title:** Extend the Oracle to Breakdown, Scale, and Block Cases

**Theme:** Exercise the cases where Lanczos termination, scaling, or mixed columns can corrupt aggregate reporting.

**Time estimate:** 10 hours (230.2: 10 h)

### Tasks

1. Add exact initial and late Lanczos-breakdown fixtures, including accepted lucky breakdown, unresolved singular systems, zero-beta preconditioners, negative inner products, and non-finite preconditioner output.
2. Add hexadecimal power-of-two cases covering huge and tiny finite vectors, overflow-safe norms, underflow-sensitive products, and final residual numeric failure after budget exhaustion.
3. Build block cases mixing initially converged, normally converged, exhausted, broken-down, numerically failed, and callback-failed columns.
4. Define aggregate block status, maximum residual, iteration count, flags, callback/history behavior, and partial-output guarantees from independent per-column expectations.
5. Run the expanded corpus against the unmodified implementation and retain a discrepancy report keyed to the frozen contract.

### Deliverables

- Breakdown, extreme-scale, preconditioner, and mixed-column oracle extensions.
- Pre-repair discrepancy report for every public MINRES surface.

### Completion Criteria

- Initial, late, lucky, and unresolved breakdown cases are distinguishable by executable expectations.
- One failing block column cannot erase valid count, residual, status, or flag information from earlier columns.

---

## Day 5: Review the Oracle and Begin Shared Repairs

**Title:** Review the Oracle and Begin Shared Repairs

**Theme:** Accept the test authority, then repair only behavior genuinely shared across MINRES routes.

**Time estimate:** 10 hours (230.2: 6 h; 230.3: 4 h)

### Tasks

1. Review corpus independence, matrix symmetry, expected ranks, tolerance scaling, status-qualified assertions, exact iteration counts, and deterministic diagnostics.
2. Confirm every residual comparison rejects NaN and infinity explicitly and uses an absolute-plus-relative bound appropriate to the fixture scale.
3. Establish mutation evidence for unused recurrence work, wrong breakdown classification, stale result fields, count errors, and incomplete block aggregation.
4. Identify minimal shared helpers for scaled residuals, terminal result publication, and callback/history counts without importing CG-specific recurrence semantics.
5. Begin shared validation and result-publication repairs while preserving ABI and ownership boundaries.

### Deliverables

- Accepted MINRES oracle and mutation evidence.
- Reviewed shared-helper design and initial repairs.

### Completion Criteria

- The oracle fails for representative historical and deliberately introduced MINRES defects.
- Shared code is used only where one-shot, handle, and block contracts are demonstrably identical.

---

## Day 6: Repair Initialization and Zero-Budget Exits

**Title:** Repair Initialization and Zero-Budget Exits

**Theme:** Prevent unused Lanczos and preconditioner work from overriding valid initial outcomes.

**Time estimate:** 10 hours (230.3: 10 h)

### Tasks

1. Align input validation, finite-vector checks, initial true residual, and zero-RHS canonicalization with the frozen precedence.
2. Return initial convergence and zero-budget outcomes before preconditioner application, `v^Tz`, beta formation, or other unused recurrence products.
3. Classify negative, zero, underflowed, and non-finite initial preconditioned products according to the reviewed public contract.
4. Ensure initial terminal paths publish only documented result, callback, history, and preconditioner counts.
5. Run focused one-shot and handle initialization cases under both index widths and retain exact output.

### Deliverables

- Corrected MINRES validation and initialization path.
- Initial convergence, zero-budget, and initial-breakdown regression evidence.

### Completion Criteria

- A tolerance-qualified initial guess cannot be rejected by an unused recurrence product.
- A zero iteration budget reports the valid initial residual without invoking the preconditioner or Lanczos initialization.

---

## Day 7: Repair Recurrence Breakdown and Final Verification

**Title:** Repair Recurrence Breakdown and Final Verification

**Theme:** Make completed work, Lanczos termination, and final residual publication agree on every exit.

**Time estimate:** 10 hours (230.3: 10 h)

### Tasks

1. Audit alpha, beta, rotation, direction, solution, recurrence-residual, and preconditioned-product checks in execution order.
2. Count a completed update exactly once before evaluating later metrics or preparing another recurrence.
3. Stop recurrence preparation after convergence, exhaustion, cancellation, or breakdown when its products cannot affect the accepted result.
4. Route normal terminal conditions through fresh true-residual verification and classify non-finite final verification consistently.
5. Clamp final numeric-failure iteration counts to completed work and the iteration budget, including the PR #241 exhaustion regression.

### Deliverables

- Corrected MINRES recurrence and terminal-exit implementation.
- Exact-breakdown, completed-step, exhaustion, and final-verification regressions.

### Completion Criteria

- No exit reports an iteration that was not completed or discards a completed update.
- Final status and residual derive from the documented true-residual check for every normal terminal condition.

---

## Day 8: Complete Public-Surface Repairs and Start Lifecycle Closure

**Title:** Complete Public-Surface Repairs and Start Lifecycle Closure

**Theme:** Align all public routes, then begin proving retained state remains safe and reusable.

**Time estimate:** 10 hours (230.3: 6 h; 230.4: 4 h)

### Tasks

1. Apply accepted recurrence and terminal semantics consistently to one-shot and reusable-handle MINRES.
2. Repair the block adapter's per-column execution and aggregate status, maximum residual, iteration count, and breakdown/stagnation publication as required by the oracle.
3. Align verbose callbacks, progress cancellation, residual-history publication, and propagated preconditioner errors with status-qualified guarantees.
4. Confirm public documentation describes MINRES behavior specifically and does not broaden CG or other solver guarantees.
5. Begin prepared-handle reuse checks across success, exhaustion, breakdown, numeric failure, cancellation, and callback error.

### Deliverables

- Repaired one-shot, handle, and block MINRES public surfaces.
- Initial reusable-handle terminal-state matrix.

### Completion Criteria

- All public MINRES routes pass their applicable frozen oracle rows.
- Documentation and tests distinguish native MINRES behavior from the independent-column block adapter and other solver families.

---

## Day 9: Prove Handle Preparation, Growth, and Reuse

**Title:** Prove Handle Preparation, Growth, and Reuse

**Theme:** Close retained-workspace ownership and failure atomicity across changing dimensions.

**Time estimate:** 10 hours (230.4: 10 h)

### Tasks

1. Exercise zero-initialized and explicitly initialized handles, exact-capacity reuse, smaller solves, underprepared first use, growth, and alternating dimensions.
2. Inject owner and workspace allocation failures at every reachable preparation and growth boundary.
3. Prove failed growth preserves previously usable capacity and permits immediate same-size retry followed by successful growth.
4. Reuse one handle after every selected terminal class and verify no recurrence vector, result flag, callback context, history count, or preconditioner state leaks.
5. Confirm `free(NULL)`, repeated free, and empty-state restoration remain safe and documented.

### Deliverables

- Handle state-transition and allocation-failure corpus.
- Capacity, ownership, cleanup, and retry evidence.

### Completion Criteria

- Prepared, underprepared, and grown handles remain reusable after successful and failed solves.
- Allocation failures are atomic with respect to retained usable workspace and caller ownership.

---

## Day 10: Close Block, Callback, History, and Allocation Lifecycles

**Title:** Close Block, Callback, History, and Allocation Lifecycles

**Theme:** Prove mixed-column aggregation and caller-owned observability remain correct under failure and reentrancy.

**Time estimate:** 10 hours (230.4: 10 h)

### Tasks

1. Exercise mixed block outcomes, including zero RHS, initial convergence, exhaustion, lucky breakdown, unresolved breakdown, numeric failure, cancellation, and preconditioner error.
2. Verify aggregate iterations, maximum final residual, converged/breakdown/stagnated flags, and status precedence against independent per-column records.
3. Test callback ordering, phase and step fields, bounded and null history buffers, short histories, cancellation before and after completed work, and status-qualified publication.
4. Sweep every reachable one-shot and block allocation boundary, prove the upper boundary with an armed success probe, retry repeatedly, and retain caller-buffer canaries.
5. Exercise nested MINRES work from callbacks and independent concurrent handles where the reviewed contract permits it.

### Deliverables

- Closed block aggregation and observability corpus.
- Allocation, cleanup, retry, reentrancy, and independent-context evidence.

### Completion Criteria

- No unresolved block, callback, history, allocation, cleanup, or reentrancy discrepancy remains in scope.
- Hard-error tests assert only guarantees explicitly granted by the public contract.

---

## Day 11: Register the Focused Portability Gate

**Title:** Register the Focused Portability Gate

**Theme:** Make MINRES conformance discoverable and mandatory across maintained build systems and hosted lanes.

**Time estimate:** 10 hours (230.5: 10 h)

### Tasks

1. Define focused Make and CTest selectors for the MINRES oracle, handle lifecycle, block aggregation, and relevant thread/allocation cases.
2. Add explicit source/header prerequisites so helper changes rebuild every owning test executable.
3. Register named tests in Makefile and CMake without relying only on aggregate test counts.
4. Define GCC, Apple Clang, and MSVC jobs with compiler identity, index width, configuration, timeout, focused selectors, and exact-head provenance.
5. Add CI assertions proving the focused tests are discovered and executed with useful fixture-specific failure output.

### Deliverables

- Focused MINRES contract gate under Make and CMake/CTest.
- Reviewed hosted compiler-matrix design and discovery assertions.

### Completion Criteria

- Editing any MINRES oracle/helper source rebuilds and reruns its owner.
- Every required hosted lane has a named, bounded, exact-head focused execution path.

---

## Day 12: Execute the Hosted Compiler Matrix

**Title:** Execute the Hosted Compiler Matrix

**Theme:** Validate the frozen MINRES contract under maintained compiler and platform diversity.

**Time estimate:** 10 hours (230.5: 10 h)

### Tasks

1. Run or dispatch the focused corpus on GCC, Apple Clang, and MSVC with reviewed configurations and both index widths where supported.
2. Retain exact-head job URLs or logs, compiler versions, configuration, test inventory, focused output, and failure diagnostics.
3. Investigate platform-specific floating-point, breakdown, callback, history, and count differences against the oracle rather than weakening expectations globally.
4. Make narrowly scoped portability corrections only when supported by independent numerical evidence.
5. Rerun affected lanes after each correction and separate superseded evidence from accepted exact-head results.

### Deliverables

- GCC, Apple Clang, and MSVC focused-MINRES evidence packet.
- Platform discrepancy and resolution log.

### Completion Criteria

- All required compiler lanes execute and pass the frozen focused corpus at one exact candidate commit.
- Unsupported widths or platform features are explicit and do not become implied portability claims.

---

## Day 13: Audit Portability Evidence and Begin Quality Closure

**Title:** Audit Portability Evidence and Begin Quality Closure

**Theme:** Bind hosted results to source and begin repository-wide validation.

**Time estimate:** 10 hours (230.5: 2 h; 230.6: 8 h)

### Tasks

1. Verify exact-head provenance, test discovery, compiler identity, configuration, and retained logs for every accepted hosted result.
2. Run formatting, strict lint, the full direct test suite, CMake configure/build/CTest parity, and both supported index-width configurations.
3. Run maintained AddressSanitizer, UndefinedBehaviorSanitizer, thread-related, and allocation-failure checks applicable to changed MINRES surfaces.
4. Update public API and solver guidance with reviewed status, count, breakdown, residual, callback/history, block aggregation, and handle guarantees.
5. Record unrelated failures separately without broadening this sprint's MINRES-only claims.

### Deliverables

- Audited exact-head portability evidence index.
- Initial full-quality, sanitizer, index-width, and documentation results.

### Completion Criteria

- Hosted evidence is source-bound, complete, and reproducible from recorded commands.
- Every completed quality check passes, or an in-scope failure has a concrete Day 14 correction and rerun plan.

---

## Day 14: Final Verification and Handoff

**Title:** Final Verification and Handoff

**Theme:** Close every in-scope finding and publish a bounded, reproducible MINRES result.

**Time estimate:** 10 hours (230.6: 10 h)

### Tasks

1. Fix any remaining in-scope quality, sanitizer, CMake parity, index-width, portability, or documentation issue and rerun the affected checks from a clean build.
2. Execute the complete required quality sequence and focused MINRES contract gate one final time at the proposed exact head.
3. Audit status-qualified assertions so computed numeric failures, invalid preconditioners, normal breakdowns, hard errors, completed solves, and block aggregates are judged only by documented guarantees.
4. Assemble the evidence index, changed-contract summary, test inventory, commands, hosted links, known limits, rollback notes, and deferred out-of-scope findings.
5. Update `WORKING_NOTES.md` and prepare the retrospective handoff without extending conclusions to other Krylov families.

### Deliverables

- Passing final C quality, sanitizer, index-width, CMake parity, and hosted evidence.
- MINRES contract closeout packet and retrospective-ready handoff.

### Completion Criteria

- One-shot, reusable-handle, and block MINRES satisfy the frozen initial, completed-step, breakdown, and final-verification rules on the independent corpus.
- Prepared, underprepared, and repeatedly reused handles are proven safe after success and failure.
- Documentation states the verified MINRES guarantees and explicitly makes no claim for GMRES, BiCGSTAB, or other solver families.
