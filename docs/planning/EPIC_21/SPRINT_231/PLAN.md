# Sprint 231 Plan: One Complete 64-Bit Input-to-Solve Route

**Sprint Duration:** 14 days

**Goal:** Close R21-05 for one named Matrix Market input, CSC conversion, direct factorization and solve, and installed static-consumer route using genuine 64-bit indices, with independent numerical checks and safe rejection of invalid or unrepresentable inputs.

**Time budget:** 10 engineering hours per day, 140 hours total. No day exceeds 12 hours. Estimates include implementation, test investigation, evidence review, and documentation; unattended hosted runs are not engineering hours.

**Scope source:** [Epic 21 Sprint 231](../PROJECT_PLAN.md#sprint-231-one-complete-64-bit-input-to-solve-route) and [R21-05 closure tasks](../reviews/todo-codex-2026-11-23.md). The request names `EPIC_20/PROJECT_PLAN.md`, but the matching Sprint 231 section is in Epic 21.

**Prerequisites:** Sprint 219 installed index-width guards and static-package metadata; [Sprint 229](../SPRINT_229/RETROSPECTIVE.md) and [Sprint 230](../SPRINT_230/RETROSPECTIVE.md) numerical/failure test practices; existing Matrix Market, CSC, Cholesky, and installed-consumer tests.

**Route boundary:** On Days 1–2, freeze the exact public call sequence and direct backend. Prefer Matrix Market loading followed by checked CSC conversion and an explicit CSC Cholesky factor/solve path for SPD fixtures, subject to confirming the maintained interfaces. The converted matrix must feed the factorization: separate conversion and solve tests do not establish an end-to-end route. Record any required CSC-to-matrix bridge and prove that its values and indices reach the chosen backend. Preserve the public ABI and static-first package contract.

**Evidence rule:** Retain the source SHA, commands, compiler/platform, build flags, configured/header/runtime index widths, fixture definition or hash, status, structural checks, independent solution/residual checks, and artifact locations for each accepted case. Keep 32-bit controls separate from genuine 64-bit observations. Re-run affected evidence after repairs; earlier-source results do not establish final-source acceptance.

**Claim boundary:** Moderate real matrices prove execution with 64-bit types. Synthetic metadata proves checked arithmetic and rejection without huge allocations. Neither proves practical solves beyond 32-bit dimensions, all-algorithm 64-bit readiness, arbitrary matrix capacity, shared-library ABI support, or performance superiority.

| Epic item | Project estimate | Planned days and hours |
| --- | ---: | --- |
| 231.1 Route Inventory | 20 h | Days 1–2: 10 + 10 |
| 231.2 Overflow Rejection | 28 h | Days 3–5: 10 + 10 + 8 |
| 231.3 Numerical Route | 26 h | Days 5–8: 2 + 10 + 10 + 4 |
| 231.4 Installed Consumers | 24 h | Days 8–10: 6 + 10 + 8 |
| 231.5 Hosted Scope | 22 h | Days 10–12: 2 + 10 + 10 |
| 231.6 Quality Closure | 20 h | Days 13–14: 10 + 10 |
| **Total** | **140 h** | **14 days at 10 h each** |

---

## Day 1: Inventory the Input-to-Solve Route

**Title:** Inventory the Input-to-Solve Route

**Theme:** Identify every representation and index transition in one complete computation.

**Time estimate:** 10 hours (231.1: 10 h)

### Tasks

1. Trace Matrix Market parsing, matrix construction, CSC conversion, selected direct factorization, solve, and cleanup through public entry points and implementation owners.
2. Map dimensions, coordinates, nonzero counts, column pointers, row indices, permutations, loop counters, and allocation sizes; record every narrowing conversion and external/backend index restriction.
3. Inventory existing width-functional, parser, CSC, Cholesky, allocation-failure, package, and hosted tests, distinguishing connected routes from independent component checks.
4. Capture clean 32-bit and 64-bit baseline builds and record typedef, generated-header, and runtime archive width identities.
5. Start `WORKING_NOTES.md` and a day-one artifact with known gaps, baseline commands, and ownership.

### Deliverables

- Route call graph, representation map, and index/allocation audit table.
- Baseline test and package inventory for both widths.

### Completion Criteria

- Every stage has an identified implementation and test owner.
- The audit identifies where parsed data reaches the actual direct backend and where integer conversions need proof.

---

## Day 2: Freeze the Route and Acceptance Contract

**Title:** Freeze the Route and Acceptance Contract

**Theme:** Define a bounded, executable meaning of complete 64-bit support.

**Time estimate:** 10 hours (231.1: 10 h)

### Tasks

1. Freeze the exact public parse/convert/factor/solve call sequence, backend selection, ordering settings, and any representation bridge discovered on Day 1.
2. Specify accepted Matrix Market formats, symmetry expansion, duplicate/zero semantics, supported matrix class, and exclusions from the selected route.
3. Define status-qualified guarantees for malformed input, arithmetic overflow, allocation failure, conversion failure, non-SPD input, successful solve, and cleanup/retry.
4. Design deterministic fixture expectations for CSC contents, known solutions, and independently computed true residuals with finite-value checks and scale-appropriate tolerances.
5. Freeze the positive/negative test matrix, installed-consumer matrix, named hosted lanes, and evidence schema.

### Deliverables

- Route specification and fixture/acceptance matrix.
- Width and platform evidence schema linked to R21-05.

### Completion Criteria

- A single connected route has decidable success and failure expectations.
- The plan distinguishes index-range rejection, byte-size overflow, allocation failure, and numerical failure without requiring impossible allocations.

---

## Day 3: Add Bounded Parser and Metadata Negatives

**Title:** Add Bounded Parser and Metadata Negatives

**Theme:** Exercise wide integer boundaries before memory allocation or index use.

**Time estimate:** 10 hours (231.2: 10 h)

### Tasks

1. Add tiny input files with malformed, negative, zero, out-of-range, truncated, and excessively large dimension/nonzero/coordinate fields.
2. Cover boundaries around the 32-bit index limit, the configured index maximum, text-conversion overflow, and host `size_t` capacity.
3. Test checked dimension increments, element-count multiplication, byte-size multiplication, and symmetry-expansion counts using bounded fixtures or focused arithmetic tests.
4. Ensure cases with representable but enormous metadata stop through an intentional bounded test mechanism; never rely on host OOM or overcommit behavior.
5. Record observed statuses, allocation attempts where measurable, output-pointer state, and cleanup against the Day 2 contract.

### Deliverables

- Parser/metadata negative corpus and baseline discrepancy report.
- Bounded execution strategy for every large-metadata fixture.

### Completion Criteria

- Boundary tests complete deterministically with small resource use.
- Expectations distinguish genuine 64-bit representability from safe rejection before impossible allocation or buffer access.

---

## Day 4: Repair Checked Arithmetic and CSC Boundaries

**Title:** Repair Checked Arithmetic and CSC Boundaries

**Theme:** Remove unsafe conversions and allocation arithmetic from the selected route.

**Time estimate:** 10 hours (231.2: 10 h)

### Tasks

1. Repair confirmed parser/count narrowing and overflow defects using existing checked helpers where suitable.
2. Audit and repair CSC column-pointer counts, prefix sums, scatter offsets, row-index checks, and allocation byte sizes before use.
3. Cover malformed compressed structures at public boundaries, including nonmonotone pointers, inconsistent terminal counts, and invalid coordinates, according to the maintained API contract.
4. Verify partial-allocation cleanup and documented output states on each repaired failure path.
5. Execute parser and CSC negatives in isolated 32-bit and 64-bit builds and preserve regression evidence.

### Deliverables

- Minimal route arithmetic/validation repairs and focused regressions.
- Updated index-conversion audit with each defect tied to a test.

### Completion Criteria

- All selected counts and byte sizes are checked before allocation, pointer arithmetic, or narrowing.
- Both widths reject invalid inputs with the documented status and safe cleanup.

---

## Day 5: Close Failure Paths and Seed the Numerical Oracle

**Title:** Close Failure Paths and Seed the Numerical Oracle

**Theme:** Establish safe recovery and an independent numerical authority.

**Time estimate:** 10 hours (231.2: 8 h; 231.3: 2 h)

### Tasks

1. Complete route-specific overflow and malformed-input coverage through backend preparation and workspace allocation.
2. Use supported allocation-failure hooks at reachable parse/convert/factor stages; verify cleanup and a subsequent successful route execution.
3. Review the negative corpus for accidental huge allocations, undefined behavior, and tests that pass without reaching their intended guard.
4. Prepare deterministic moderate SPD matrices with known solutions and independently construct right-hand sides from frozen fixture data.
5. Define an independent residual evaluator that rejects NaN/infinity and does not call production SpMV or factorization as its authority.

### Deliverables

- Closed negative/failure matrix with recovery evidence.
- Initial independent numerical fixture definitions.

### Completion Criteria

- Each selected unsafe-arithmetic risk has a passing regression or a documented, demonstrated existing guard.
- Failure tests do not leave state that prevents a valid retry; numerical expectations are independent of the tested route.

---

## Day 6: Implement the Connected Numerical Route Test

**Title:** Implement the Connected Numerical Route Test

**Theme:** Prove that loaded and converted data reaches a real direct solve.

**Time estimate:** 10 hours (231.3: 10 h)

### Tasks

1. Execute the frozen public call sequence from Matrix Market file through CSC conversion and the selected direct factor/solve backend.
2. Check dimensions, counts, pointer endpoints, row indices, and values against fixture expectations before factorization.
3. Assert backend selection and exercise any required representation bridge with asymmetric value patterns within a symmetric SPD matrix so index/value corruption is observable.
4. Compare the solution and true residual with independent expectations, explicitly requiring finite outputs.
5. Bind the test to compile-time, header, and archive index-width checks; register it in the maintained Make and CMake test surfaces.

### Deliverables

- Executable end-to-end route regression and discovery registration.
- First positive 64-bit route evidence.

### Completion Criteria

- The test fails if conversion data is disconnected from the solve or the selected backend is bypassed.
- A genuine 64-bit build produces the independently expected solution and residual.

---

## Day 7: Establish Numerical Parity Across Widths

**Title:** Establish Numerical Parity Across Widths

**Theme:** Verify structure and numerical results without overstating matrix capacity.

**Time estimate:** 10 hours (231.3: 10 h)

### Tasks

1. Expand moderate fixtures across diagonal, banded, permuted, symmetric-storage, and representative maintained SPD input cases within the frozen format scope.
2. Run identical fixture definitions in independent 32-bit and 64-bit build directories and compare logical CSC structure, status, solution, and independent residual.
3. Add non-SPD or singular controls for the chosen direct backend with status-qualified output assertions.
4. Demonstrate that wrong solutions, non-finite residuals, incorrect CSC entries, and width-identity mismatches fail the oracle.
5. Resolve route discrepancies and retain per-case evidence including fixture hashes and source identity.

### Deliverables

- Positive/negative numerical corpus and both-width comparison report.
- Evidence that the route oracle detects structural and numerical corruption.

### Completion Criteria

- Both widths agree within declared numerical tolerances on every accepted moderate fixture.
- The report explicitly separates 64-bit execution from untested very-large-matrix capacity.

---

## Day 8: Freeze Numerical Closure and Build Installed Consumers

**Title:** Freeze Numerical Closure and Build Installed Consumers

**Theme:** Carry the verified route across the package boundary.

**Time estimate:** 10 hours (231.3: 4 h; 231.4: 6 h)

### Tasks

1. Review numerical and failure coverage against the route audit and close remaining selected-route omissions.
2. Freeze a small maintained downstream program that performs the complete route and independent checks using installed public interfaces.
3. Install static packages to fresh prefixes for both index widths; stage the consumer and fixture outside the source/build trees.
4. Verify installed headers, generated width configuration, archive identity, and supported package metadata before compiling the consumer.
5. Define Make/pkg-config and CMake package-discovery invocations with no source-tree include paths or fallback libraries.

### Deliverables

- Numerical closure checklist.
- Installed route consumer, fixture, and clean-prefix harness design.

### Completion Criteria

- The consumer proves the same connected computation as the in-tree route test.
- Its build can resolve only the intended installed package and records the resulting widths.

---

## Day 9: Prove Installed Static Consumers at Both Widths

**Title:** Prove Installed Static Consumers at Both Widths

**Theme:** Verify package usability and index agreement through both maintained build systems.

**Time estimate:** 10 hours (231.4: 10 h)

### Tasks

1. Run clean-prefix Make installs and pkg-config consumer compile/link/execute checks at 32 and 64 bits.
2. Run clean-prefix CMake installs and downstream package-target compile/link/execute checks at both widths.
3. Verify typedef, installed generated-header, and runtime archive widths agree before exercising the input/CSC/solve route.
4. Inspect build/link commands for source/build-tree leakage and verify static-only artifacts and metadata against the existing package contract.
5. Retain install, discovery, compilation, execution, and independent residual results for each matrix cell.

### Deliverables

- Four passing install/consumer cells: Make and CMake at both widths.
- Static artifact and width-propagation evidence.

### Completion Criteria

- Every supported consumer cell runs the complete route from an isolated installed prefix.
- Passing compilation alone cannot satisfy numerical or package acceptance.

---

## Day 10: Close Package Negatives and Register Hosted Coverage

**Title:** Close Package Negatives and Register Hosted Coverage

**Theme:** Make width mistakes fail and ensure the new regressions have automated callers.

**Time estimate:** 10 hours (231.4: 8 h; 231.5: 2 h)

### Tasks

1. Test opposite-width consumer definitions against each installed package, requiring the intended compile-time width diagnostic.
2. Exercise existing stale/opposite-width Make-tree and stamp checks, and verify CMake width propagation and clean reconfiguration behavior.
3. Preserve missing-archive and missing-configuration negatives; ensure failures originate at the intended package guard rather than an unrelated missing fixture/header.
4. Register the route and package tests in named hosted Linux/macOS lanes and identify the maintained Windows CMake subset.
5. Update only affected test-count/inventory guards and inspect Make/CTest discovery for effective test execution.

### Deliverables

- Passing installed-package negative matrix.
- Hosted registration and platform scope table.

### Completion Criteria

- Deliberate width mismatches fail before execution with expected diagnostics.
- Each selected regression has a maintained automated caller; Windows scope does not imply Make/pkg-config parity.

---

## Day 11: Collect Linux and macOS Route Evidence

**Title:** Collect Linux and macOS Route Evidence

**Theme:** Verify the selected route on named maintained compiler lanes.

**Time estimate:** 10 hours (231.5: 10 h)

### Tasks

1. Run the selected route and supported installed-consumer checks on hosted Linux/GCC and macOS/Apple Clang at both widths.
2. Verify workflow selection, effective commands, source SHA, compiler versions, build flags, and width identity from logs.
3. Collect positive, malformed/overflow, and package mismatch outcomes with independent numerical checks.
4. Diagnose and repair portability defects within the route; repeat affected cells after changes.
5. Record unavailable or failed lanes explicitly, with no promotion based on local results alone.

### Deliverables

- Source-bound Linux/macOS evidence matrix and retained log references.
- Resolved portability defects or clearly identified acceptance blockers.

### Completion Criteria

- Both index widths have passing evidence for each claimed Linux/macOS surface.
- The evidence identifies exactly which route, package path, and source revision were exercised.

---

## Day 12: Verify the Maintained Windows Subset

**Title:** Verify the Maintained Windows Subset

**Theme:** Complete supported platform evidence with precise exclusions.

**Time estimate:** 10 hours (231.5: 10 h)

### Tasks

1. Run the connected route under hosted MSVC/CMake at both maintained index widths, including parser and overflow negatives that are portable to Windows.
2. Exercise the supported CMake installed static-consumer path and width-mismatch checks; record package surfaces outside maintained Windows support.
3. Check Windows temporary-file lifetimes, path quoting, integer/text conversions, and assumptions about `long` and `size_t`.
4. Resolve platform failures and reconcile the Linux/macOS/Windows evidence table against the frozen acceptance matrix.
5. Identify any source changes requiring refreshed hosted evidence before final closure.

### Deliverables

- Windows subset evidence and cross-platform reconciliation.
- Explicit unsupported algorithm, format, capacity, and packaging exclusions.

### Completion Criteria

- Every claimed Windows cell has passing results bound to the tested source.
- Missing or failed observations remain visible blockers rather than inferred passes.

---

## Day 13: Complete Quality and Sanitizer Verification

**Title:** Complete Quality and Sanitizer Verification

**Theme:** Validate arithmetic, ownership, and registration beyond the focused route.

**Time estimate:** 10 hours (231.6: 10 h)

### Tasks

1. Run `make format && make lint && make test` after C/header changes, repairing failures and rerunning affected checks.
2. Run the reviewed CMake configure/build/discovery/execution parity path and check maintained test-count guards.
3. Exercise selected parser, conversion, solve, and failure/retry cases under supported ASan/UBSan configurations at both widths where available; document unavailable combinations.
4. Use isolated build directories for width and instrumentation changes, and restore a clean normal-build context before final checks.
5. Audit public width documentation, package examples, test registration, and evidence references against observed behavior.

### Deliverables

- Full C quality, CMake parity, and sanitizer results.
- Final defect/coverage reconciliation and documentation corrections.

### Completion Criteria

- Required quality checks pass and selected sanitizer runs show no invalid access, leak, or undefined arithmetic.
- Every source change is covered by relevant refreshed tests; no registered route test is silently omitted.

---

## Day 14: Close R21-05 and Publish the Handoff

**Title:** Close R21-05 and Publish the Handoff

**Theme:** Deliver one complete, evidence-backed route and an honest capability statement.

**Time estimate:** 10 hours (231.6: 10 h)

### Tasks

1. Reconcile all six Epic items against the route specification, fixtures, failure cases, installed matrices, hosted results, and quality evidence.
2. Refresh any required results affected by late repairs and distinguish final-source observations from earlier baseline evidence.
3. Document the exact supported Matrix Market/CSC/direct-solve sequence, both-width install commands, expected mismatch diagnostics, and known platform limits.
4. Complete `WORKING_NOTES.md` and the final verification/handoff artifact with source identities, reproducible commands, evidence locations, and any remaining blockers.
5. Prepare retrospective inputs and the Sprint 232 ownership/evidence handoff; mark R21-05 closed only if every selected-route completion condition is met.

### Deliverables

- Final acceptance matrix, capability documentation, and reproducible handoff packet.
- Completed sprint working notes and retrospective inputs.

### Completion Criteria

- One named 64-bit input/CSC/direct-solve route passes independent positive and bounded negative checks, including supported installed consumers.
- Typedef, header, and archive widths agree; opposite-width consumers reject as designed; claimed platform results are traceable to the relevant source.
- Full required quality and parity checks pass, with sanitizer coverage and exclusions recorded.
- Documentation makes no all-algorithm, arbitrary huge-matrix, or performance claim; unresolved acceptance blockers prevent closure.

---

## Sprint Completion Checklist

- [x] 231.1: Connected route, index conversions, allocation sizes, and owners inventoried.
- [x] 231.2: Invalid/unrepresentable metadata rejects safely under bounded resource use; selected failure paths recover.
- [x] 231.3: Moderate real 64-bit route and 32-bit controls pass independent structural and numerical checks.
- [x] 231.4: Clean-prefix static consumers pass supported Make/CMake matrices; opposite-width negatives fail as expected.
- [x] 231.5: Named hosted Linux/macOS lanes and maintained Windows subset have source-bound evidence and explicit exclusions.
- [x] 231.6: Required C quality, reviewed CMake parity, sanitizer checks, and width documentation audit complete.
- [x] R21-05 closure is limited to the named route and supported installed/platform surfaces.

Closed on tested code/test candidate `13020130b0a7fb0a9741c9148ce157f1ecbae070`;
see the [Day 14 verification/handoff](artifacts/day14-final-verification-and-handoff.md)
and [acceptance matrix](artifacts/day14-final-acceptance.json). Local Apple leak
detection is unavailable and explicitly excluded. This is scoped technical
closure, not independent human review, merge/release approval or acceptance of
a later changed source revision.

**Total estimate:** 140 hours across 14 days; maximum daily estimate: 10 hours.
