# Sprint 232 Plan: C And Evidence Tool Ownership with CI Inventory

**Sprint Duration:** 14 days

**Goal:** Close one C implementation/test ownership seam and one oversized evidence-tool ownership seam while preserving public compatibility, numerical invariants, evidence verdicts, and complete hosted test registration.

**Time budget:** 10 engineering hours per day, 140 hours total. No day exceeds 12 hours. Estimates include implementation, investigation, review, and documentation. Unattended CI elapsed time is separate from engineering effort.

**Scope source:** [Epic 21 Sprint 232](../PROJECT_PLAN.md#sprint-232-c-and-evidence-tool-ownership-with-ci-inventory) and [R21-06/10 closure tasks](../reviews/todo-codex-2026-11-23.md#6-consolidate-c-and-evidence-policy-ownership-sprint-232-r21-0610). The request names `EPIC_20/PROJECT_PLAN.md`, but the matching Sprint 232 section is in Epic 21.

**Prerequisites:** [Sprint 220 workflow-policy practices](../../EPIC_20/SPRINT_220/RETROSPECTIVE.md), [Sprint 221 external-evidence validation](../../EPIC_20/SPRINT_221/RETROSPECTIVE.md), [Sprint 229 CG contract](../SPRINT_229/RETROSPECTIVE.md), [Sprint 230 numerical test practices](../SPRINT_230/RETROSPECTIVE.md), and [Sprint 231 hosted/installed evidence inventory](../SPRINT_231/RETROSPECTIVE.md). Preserve the merged PR #256 parser, numerical-evidence, retention, diagnostic, and artifact-ownership regressions.

**C ownership boundary:** The planned seam is assembled and matrix-free CG, including its one-shot and reusable-handle entry points currently implemented in `src/sparse_iterative.c`, with matching CG cases currently owned by `tests/test_iterative.c`. Establish one bounded internal implementation owner, provisionally `src/sparse_cg_internal.c`, and one focused executable owner, provisionally `tests/test_cg_contract.c`. Keep shared workspace, handle, and other solver responsibilities with their existing owners. Day 1 records the precise dependency boundary; Day 2 freezes the symbol and test migration map. Public declarations, layouts, statuses, and numerical behavior remain compatible. Moving tests into an included helper while leaving execution ownership in the oversized source does not satisfy this seam's closure.

**Evidence-tool boundary:** Select `scripts/normalize_report_index.py` for extraction. Keep its command entry point and externally consumed Python imports compatible; move input parsing, evidence/provenance validation, and rendering into bounded internal modules with explicit dependencies. Freeze representative normalizer CLI, JSON/TSV/report outputs and exit codes, plus API-doc policy and external-validator compatibility fixtures. The latter tools are compatibility neighbors, not additional mandatory rewrites.

**Inventory boundary:** Declare maintained workflow paths, owned job/lane identities, affected suites, invocation routes, and dependency requirements in a machine-readable registry. Compare declarations with both discovered files and structured effective workflow steps. A matching count alone is insufficient. Explicitly record platform exclusions and indirect runners; comments, skipped commands, and unrelated jobs cannot establish registration.

**Evidence rule:** Record source SHA and dirty state, commands, environment/dependency identities, index width, fixture hashes, expected and observed outputs, test owners, and receipt locations. Bind final hosted acceptance to the exact final candidate and named lanes. Keep baseline snapshots, failed runs, and accepted final evidence separate; use fresh receipt destinations and retain failure logs. A previous-source pass cannot establish acceptance after extraction changes.

**Claim boundary:** This sprint closes the named C seam, selected normalizer responsibilities, and affected CI inventory. It does not close every large C/Python file, implement a general shell analyzer, approve external solver provenance or rights, establish release readiness, or make performance claims. A discovered behavior defect is recorded separately from mechanical extraction; changing frozen expectations requires an explicit contract decision.

| Epic item | Project estimate | Planned days and hours |
| --- | ---: | --- |
| 232.1 Compatibility Freeze | 20 h | Days 1–2: 10 + 10 |
| 232.2 C Ownership Extraction | 28 h | Days 3–5: 10 + 10 + 8 |
| 232.3 Evidence Module Extraction | 26 h | Days 5–8: 2 + 10 + 10 + 4 |
| 232.4 Inventory And Adversarial Contract | 26 h | Days 8–10: 6 + 10 + 10 |
| 232.5 CI Wiring | 20 h | Days 11–12: 10 + 10 |
| 232.6 Quality Closure | 20 h | Days 13–14: 10 + 10 |
| **Total** | **140 h** | **14 days at 10 h each** |

---

## Day 1: Inventory Owners and Compatibility Surfaces

**Title:** Inventory Owners and Compatibility Surfaces

**Theme:** Establish concrete extraction boundaries and current evidence before editing implementation.

**Time estimate:** 10 hours (232.1: 10 h)

### Tasks

1. Trace CG entry points, defaults, workspace access, shared helpers, callbacks, terminal verification, and cleanup in the current C implementation. Map matching tests in the oversized source and existing focused owners to prevent duplicate or orphaned ownership.
2. Record public symbols, headers, type layouts, internal callers, and Make/CMake source and test registration relevant to the proposed C seam.
3. Inventory normalizer parsing, manifest/provenance validation, freshness classification, rendering, entry-point behavior, and imported helper consumers; identify module boundaries and side effects.
4. Inventory affected Python suites, workflows, jobs, dependency pins, direct and indirect invocation paths, and manually maintained count assertions. Include inherited local-only and receipt-ownership guards.
5. Capture baseline commands and results; start `WORKING_NOTES.md` and an artifact mapping each responsibility to its current and planned owner.

### Deliverables

- C/test dependency map, public compatibility inventory, and named extraction map.
- Evidence-tool caller/output map and initial workflow/suite inventory.

### Completion Criteria

- Both selected seams have concrete owners, dependencies, and bounded exclusions.
- Every affected public entry point, import consumer, and hosted execution route has an identified compatibility check.

---

## Day 2: Freeze Independent Contracts and Baselines

**Title:** Freeze Independent Contracts and Baselines

**Theme:** Define observable equivalence before moving responsibilities.

**Time estimate:** 10 hours (232.1: 10 h)

### Tasks

1. Freeze the CG symbol/test migration map and status-qualified contract for initial convergence, zero budget, success, exhaustion, breakdown, numeric failure, cancellation, callbacks/history, and reusable-handle recovery.
2. Pin tiny independent matrix/solution fixtures and finite-aware residual checks. Reuse established CG oracle practices while avoiding expected values derived from the recurrence being extracted.
3. Freeze normalizer accepted/rejected real and synthetic inputs, exit codes, diagnostics, JSON/TSV schemas, ordering, rendered claims, and freshness/provenance outcomes. Identify any volatile fields and restrict normalization to named nondeterministic values.
4. Capture golden fixtures for selected API-doc policy inputs and external-evidence validation outcomes; include missing, stale, contradictory, malformed, and blocked evidence cases.
5. Create a reproducible baseline adapter that works in shallow CI without depending on an unavailable historical Git object. Record fixture origins, hashes, and expected intentional differences, if any.

### Deliverables

- Public C compatibility contract and independent invariant corpus.
- Frozen CLI/import/output fixtures and differential comparison procedure.

### Completion Criteria

- Passing and failing behavior is decidable independently of module layout.
- No planned extraction requires silently changing a numerical result, evidence verdict, diagnostic, public symbol, or claim.

---

## Day 3: Extract the C Implementation Owner

**Title:** Extract the C Implementation Owner

**Theme:** Give the selected CG responsibility one internal implementation home.

**Time estimate:** 10 hours (232.2: 10 h)

### Tasks

1. Move the frozen CG implementation seam into the named internal module, preserving public entry points and compatible internal interfaces.
2. Keep shared workspace/result utilities with their designated owners; introduce only the internal declarations required by the extracted module and avoid circular dependencies or duplicated implementations.
3. Register the new source in Make and CMake, including static archive, analysis, sanitizer, and relevant alternate build paths discovered on Day 1.
4. Compare public symbols and compile existing public-header consumers; execute focused CG controls at both index widths.
5. Record what left the original implementation and any residual cross-module dependencies.

### Deliverables

- Bounded internal CG module and minimal dependency declarations.
- Make/CMake source registration and initial compatibility results.

### Completion Criteria

- The original oversized source no longer implements the selected CG seam.
- Public symbols and declarations remain compatible, and both build systems link the new owner without duplicate definitions.

---

## Day 4: Establish the Focused C Test Owner

**Title:** Establish the Focused C Test Owner

**Theme:** Move executable test ownership alongside the implementation responsibility.

**Time estimate:** 10 hours (232.2: 10 h)

### Tasks

1. Move the selected CG cases out of `tests/test_iterative.c` into the focused test executable; preserve unrelated solver coverage and explicitly map shared fixtures.
2. Register the focused owner in Make and CMake/CTest, updating affected focused selectors and platform discovery contracts without relying on a new hard-coded total.
3. Add independent structural/numerical assertions for tiny SPD systems, true residuals, finite outputs, callback/history sequences, and status-qualified failure outputs.
4. Verify one-shot, matrix-free, and reusable-handle routes, initial and post-update convergence, zero budgets, repeated solves, and recovery after an injected failure.
5. Compare the migration map with discovered tests so every moved case has one execution owner and no case was lost in a helper include.

### Deliverables

- Focused CG test executable and complete old-to-new test ownership map.
- Independent invariant checks and updated build/selector registrations.

### Completion Criteria

- The oversized test source no longer owns the selected responsibility.
- Both widths execute the independent corpus through the new owner; existing non-CG tests remain registered.

---

## Day 5: Close C Extraction and Set the Tool Module Boundary

**Title:** Close C Extraction and Set the Tool Module Boundary

**Theme:** Finish the first ownership seam before broadening implementation work.

**Time estimate:** 10 hours (232.2: 8 h; 232.3: 2 h)

### Tasks

1. Exercise allocation failure and cleanup/retry at the moved C ownership transitions; preserve borrowed callback/preconditioner lifetime and reusable workspace behavior.
2. Run focused Make/CMake parity and sanitizer checks for the extracted owner, plus the independent invariant corpus at both widths. Record unavailable sanitizer facilities explicitly.
3. Complete the C seam's symbol/header compatibility and ownership review; remove transitional duplicate code and obsolete test registration.
4. Establish the normalizer's internal module dependency direction and a thin compatible command adapter, retaining imports used by tests and other tools.
5. Record a closure checklist for the C seam and an implementation map for parser, validation, and renderer extraction.

### Deliverables

- Locally verified C implementation/test ownership closure packet.
- Evidence-tool module/interface map and compatible adapter skeleton.

### Completion Criteria

- The C seam has one implementation owner, one focused executable owner, preserved public behavior, and passing focused parity/sanitizer evidence.
- The normalizer's proposed modules have explicit inputs/outputs and no import-time CLI execution.

---

## Day 6: Extract Evidence Input Parsing

**Title:** Extract Evidence Input Parsing

**Theme:** Separate representation parsing from evidence policy decisions.

**Time estimate:** 10 hours (232.3: 10 h)

### Tasks

1. Move the selected normalizer input readers, configuration parsing, and representation conversion into a bounded internal parsing module.
2. Preserve field presence, source locations where available, duplicate handling, ordering, path semantics, and malformed-input diagnostics from the frozen contract.
3. Keep data loading and parsing separate from freshness promotion, claim generation, and output writing; preserve supported CLI and import invocation modes.
4. Run parser fixtures and CLI differential checks against the frozen baseline, including truncated records, empty fields, malformed schemas, and native path separators.
5. Document module responsibility and remove the superseded parser implementation from the oversized script.

### Deliverables

- Bounded input parsing module and compatible imports.
- Parser compatibility results with per-fixture diagnostics.

### Completion Criteria

- Parsing has a single implementation owner and no policy/rendering side effects.
- Frozen input acceptance, rejection, field interpretation, and ordering remain unchanged.

---

## Day 7: Extract Evidence Validation and Rendering

**Title:** Extract Evidence Validation and Rendering

**Theme:** Make provenance decisions and public output generation independently maintainable.

**Time estimate:** 10 hours (232.3: 10 h)

### Tasks

1. Extract bounded validation responsibilities for required fields, selected identities, source/run provenance, freshness, and claim restrictions using the Day 2 fixtures.
2. Extract rendering of the selected JSON/TSV/report outputs into a module that consumes validated data and preserves established ordering and public wording.
3. Keep command orchestration and compatibility exports in the existing normalizer entry point; avoid parallel implementations or module imports that execute subprocesses unexpectedly.
4. Run full normalizer differential fixtures, including malformed inputs and failed validation, and compare exit codes, diagnostic stages, schemas, and rendered claims.
5. Review module dependencies and remove replaced validation/rendering bodies from the oversized owner.

### Deliverables

- Bounded validation and renderer modules with a thin command adapter.
- Frozen-output and import-consumer differential results.

### Completion Criteria

- Parser, validator, and renderer responsibilities have named module owners with explicit dependencies.
- Accepted/rejected evidence semantics and public output remain compatible; an extraction is not used to promote previously blocked evidence.

---

## Day 8: Close Tool Compatibility and Declare CI Inventory

**Title:** Close Tool Compatibility and Declare CI Inventory

**Theme:** Connect smaller ownership surfaces to an explicit execution contract.

**Time estimate:** 10 hours (232.3: 4 h; 232.4: 6 h)

### Tasks

1. Complete normalizer compatibility checks against real retained inputs and supported imported helpers; ensure tests use copies and never merge new receipts into historical bundles.
2. Run neighboring API-doc policy and external-validator fixtures, preserving existing fail-closed decisions and diagnostic contracts.
3. Define the inventory registry schema: workflow path, stable job/lane identity, suite owner, direct/indirect invocation, dependency environment, platform scope, and evidence expectations.
4. Populate the affected inventory, including the new C owner, normalizer suites, policy/differential/mutation suites, external-evidence regressions, and local-only guard.
5. Specify completeness checks against discovered maintained workflows and owned test files, plus a review procedure for deliberate additions, renames, and removals.

### Deliverables

- Evidence-tool compatibility closure results.
- Declared CI registry and machine-checkable completeness specification.

### Completion Criteria

- The selected oversized evidence tool no longer owns extracted responsibilities in duplicate.
- Registry entries name actual suites and lanes; an omitted workflow or affected suite can be detected without trusting a manually edited count.

---

## Day 9: Enforce Inventory Completeness

**Title:** Enforce Inventory Completeness

**Theme:** Prove that declared coverage corresponds to effective workflow execution.

**Time estimate:** 10 hours (232.4: 10 h)

### Tasks

1. Implement registry validation using existing structured workflow-reading facilities, with explicit job/step and matrix-lane scope.
2. Compare discovered maintained workflow identities and affected suite owners with declarations in both directions; reject missing files, unregistered additions, duplicate identities, and stale references.
3. Match direct commands and declared runner indirection to the correct interpreter/dependency environment. Require executable step ownership rather than a substring in a comment or unrelated job.
4. Replace affected literal workflow-name sets and test-count assertions with identity/completeness checks; preserve legitimate platform subsets and focused CTest-only selectors.
5. Add deletion, rename, missing command, duplicate entry, skipped/inert registration, and undeclared-suite mutations with a restored positive control.

### Deliverables

- Executable inventory validator and migrated brittle assertions.
- Workflow/suite completeness mutation tests.

### Completion Criteria

- Removing or renaming a required workflow/suite, or removing its execution route, produces a clear failure.
- Equal totals cannot conceal a missing owner, and a valid reviewed inventory update can restore a pass.

---

## Day 10: Complete Adversarial Evidence and Diagnostic Contracts

**Title:** Complete Adversarial Evidence and Diagnostic Contracts

**Theme:** Preserve meaningful rejection behavior through both ownership changes.

**Time estimate:** 10 hours (232.4: 10 h)

### Tasks

1. Exercise stale/sentinel/missing source identities, mismatched manifest/study/summary provenance, malformed inputs, missing required rows, and contradictory status/claim fields against the selected frozen surfaces.
2. Check diagnostic consistency across collection drivers and audits, including qualified missing-library forms and rejection of unrelated compiler/linker failures.
3. Retain success-then-failure receipt isolation and artifact ownership mutations, including first-line inline uploads, altered upload paths, and changed workflow/job identities.
4. Run policy, differential, and mutation suites, checking expected rule/location/exit behavior and verifying that fixtures reach the intended rejection stage.
5. Restore valid fixtures after each mutation and record any genuine pre-existing defect separately rather than weakening a golden expectation to conceal it.

### Deliverables

- Adversarial compatibility matrix and stable diagnostic expectations.
- Fresh retained test receipts distinguishing expected rejection from harness failure.

### Completion Criteria

- Every named mutation has a meaningful expected rejection and a passing restored control.
- Neither stale evidence nor a disabled/unregistered check can be interpreted as fresh passing evidence.

---

## Day 11: Wire Linux CI from the Declared Inventory

**Title:** Wire Linux CI from the Declared Inventory

**Theme:** Make every affected suite part of an enforced hosted execution route.

**Time estimate:** 10 hours (232.5: 10 h)

### Tasks

1. Register the new C source/test owner in Linux Make and CMake quality/runtime paths and the relevant width/sanitizer selections.
2. Wire affected normalizer, inventory, policy, differential, mutation, external-evidence, and local-only checks into the declared Linux jobs.
3. Install existing pinned Python dependencies in an isolated environment and invoke all dependency-sensitive suites and guards with that interpreter; pin any newly justified dependency rather than relying on runner state.
4. Verify exact-source checkout, meaningful nonzero failures, appropriate resource limits, fresh receipt destinations, and compact failure-artifact retention.
5. Execute the registry against the changed workflow and reproduce suite-omission failures before accepting the restored configuration.

### Deliverables

- Linux CI wiring and registry-to-step execution proof.
- Dependency/interpreter and omission-control results.

### Completion Criteria

- Every affected required Linux suite and local-only guard has an enforced invocation with its dependencies available.
- CI fails when a required invocation is removed; logging a test name alone cannot satisfy registration.

---

## Day 12: Wire macOS CI and Reconcile Portable Owners

**Title:** Wire macOS CI and Reconcile Portable Owners

**Theme:** Keep the ownership contract coherent across supported compiler and consumer lanes.

**Time estimate:** 10 hours (232.5: 10 h)

### Tasks

1. Register the affected Python suites and local-only guard in the macOS Apple-Clang lanes using the pinned dependency environment and declared registry.
2. Check Make/CMake registration of the focused C owner on macOS and both configured widths, preserving existing enforced versus supplemental lane distinctions.
3. Update Windows MSVC CMake source/test discovery for the moved portable C owner and run the existing Windows workflow/PowerShell guards. Do not claim Windows Make or pkg-config execution parity.
4. Reconcile maintained workflow inventory changes, matrix jobs, supported platform exclusions, installed-consumer surfaces, and exact named artifact ownership.
5. Document direct reproduction commands, dependency setup, owner locations, registry maintenance, and where historical acceptance differs from current-source checks.

### Deliverables

- macOS enforced suite wiring and portable C ownership reconciliation.
- Updated maintainer guide and CI inventory proof for named lanes.

### Completion Criteria

- Linux and macOS execute every affected required Python suite and guard under the intended interpreter.
- The C extraction remains discoverable in the Windows CMake surface, and platform exclusions are explicit rather than hidden in totals.

---

## Day 13: Run Integrated Quality and Compatibility Gates

**Title:** Run Integrated Quality and Compatibility Gates

**Theme:** Validate the combined extraction against independent behavior and build-system contracts.

**Time estimate:** 10 hours (232.6: 10 h)

### Tasks

1. Run `make format && make lint && make test` using an isolated ordinary build tree; investigate and repair failures before recording acceptance.
2. Run reviewed Make/CMake discovery and execution parity, the new focused C owner at both index widths, and affected public/installed-consumer compatibility checks.
3. Run focused supported sanitizer configurations and the independent invariant corpus, distinguishing unavailable leak/thread/platform facilities from passes.
4. Execute affected Python suites, the frozen differential matrix, inventory mutations, API-doc policy/differential/mutation suites, local-only guard, and documentation checks with the pinned interpreter.
5. Inspect exported symbols, public headers, module ownership maps, test migration coverage, and final normalizer output/diagnostic equivalence. Record all commands and source identities.

### Deliverables

- Integrated quality, parity, sanitizer, compatibility, and policy test matrix.
- Documentation check results and remaining-discrepancy ledger.

### Completion Criteria

- Required local gates pass for the same candidate, with no lost test owner, public compatibility break, or unexplained output drift.
- Remaining unavailable checks are explicitly bounded and cannot be counted as acceptance evidence.

---

## Day 14: Verify Final Hosted Evidence and Close the Ownership Seams

**Title:** Verify Final Hosted Evidence and Close the Ownership Seams

**Theme:** Close complete capabilities with source-bound evidence and maintainable handoff.

**Time estimate:** 10 hours (232.6: 10 h)

### Tasks

1. Select the final candidate and reconcile exact-head Linux/macOS checks and the affected Windows CMake surface with registry expectations. Re-run affected evidence after repairs rather than relabeling older passes.
2. Inspect retained receipts for source identity, suite/lane completeness, fixture hashes, diagnostic outcomes, dependency/build settings, and distinct failure/success retention. Record missing hosted evidence as pending.
3. Verify that the original oversized C implementation/test pair no longer owns the selected seam and that the normalizer's extracted parsing/validation/rendering responsibilities have one owner each.
4. Complete R21-06/10 sprint closure mapping, the maintainer reproduction guide, working notes, and a day-fourteen handoff artifact with local/hosted outcomes and explicit exclusions.
5. Prepare the retrospective and PR handoff material, including residual risks and any separately tracked defects. Leave merge, release, external evidence approval, and future sprint work to their own authorized actions.

### Deliverables

- Final source-bound acceptance matrix and ownership/CI inventory closure packet.
- Updated working notes, maintainer guidance, and retrospective/PR handoff inputs.

### Completion Criteria

- The named C seam has one bounded internal module and focused executable test owner, independent invariants, unchanged public compatibility, and passing required parity/sanitizer proof.
- The selected tool preserves frozen accepted/rejected behavior and public outputs; all affected tests have checked CI execution owners.
- Exact-head hosted evidence supports every claimed platform result. Missing checks remain pending; documentation alone does not close the sprint.

---

## Sprint Completion Checklist

Local qualification is complete. Final sprint acceptance remains pending exact published-candidate hosted results and receipt inspection; the unchecked hosted criterion below remains required. See [Day 14 handoff](artifacts/day14-closure-handoff.md).

- [x] Compatibility fixtures, independent invariants, baseline adapter, and source identities are frozen before extraction.
- [x] The named C implementation/test ownership seam is fully removed from the oversized original pair and registered in both build systems.
- [x] Normalizer parsing, validation, and rendering have bounded owners; compatible CLI/import/output behavior is verified.
- [x] The declared inventory checks discovered workflows, owned suites, effective commands, dependencies, and explicit platform subsets in both directions.
- [x] Required C quality, Make/CMake parity, both-width focused tests, sanitizers, Python policy/differential/mutation suites, local-only guard, and docs checks pass.
- [ ] Named exact-head hosted gates and fresh retained receipts support acceptance; historical evidence and independent human approvals remain distinct.
- [x] Each day is estimated at 10 hours; item totals reconcile to the 140-hour project allocation.
