# Sprint 232 Working Notes

## Scope and evidence discipline

Follow [PLAN.md](PLAN.md) and [Epic 21 Sprint 232](../PROJECT_PLAN.md#sprint-232-c-and-evidence-tool-ownership-with-ci-inventory). Close one scalar-CG implementation/test ownership seam, one normalizer ownership seam, and the affected declared CI inventory. Preserve numerical behavior, public source/ABI compatibility, evidence verdicts, diagnostic contracts and claim boundaries.

Record inspected source identities, actual commands, dependencies, expected and observed outcomes, and retained receipt hashes. A source inspection, failed guard, CTest discovery total, local execution, or historical hosted pass has a different meaning; none substitutes for exact final-candidate acceptance.

## Current sprint status

Current acceptance instructions use the [review candidate manifest](artifacts/day14-review-candidate.json),
[review qualification](artifacts/day14-review-qualification.json) and
[review handoff](artifacts/day14-review-handoff.md). The original Day 14 manifest
and machine records below remain historical; they do not bind the review-modified head.

**Days 1–13 complete:** ownership inventory, compatibility freeze, scalar CG implementation/test extraction, local C ownership closure, normalizer ownership/compatibility and static CI execution-contract enforcement are locally verified. Day 1's inherited guard failure is repaired in Day 2; INSTALL claim-boundary wording is repaired in Day 8, with original failure receipts retained. Day 10 adds adversarial evidence/diagnostic closure and fresh installed-package checks. Day 11 adds Linux source/resource/receipt enforcement and omission controls. Day 12 adds Apple Clang shared-suite wiring and portable C/Windows discovery reconciliation. Day 13 adds integrated quality/compatibility gates and a repaired Make helper isolation contract. Day 14 local reconciliation and handoff are prepared; its final hosted acceptance remains pending. All declared routes are registered and statically checked; actual hosted execution and exact final-source acceptance remain unverified. R21-06/10 remains open.

The sprint's 10-hour daily figures are planning estimates, not measured elapsed work. This record reports completed tasks and observations rather than claiming 10 hours of execution.

## Day 1 — Inventory Owners and Compatibility Surfaces

**Date:** 2026-12-19

**Baseline source:** `4a726b9d`, merged PR #256, on branch `sprint-232`. Runtime/test/workflow inputs match HEAD; the sprint plan and Day 1 artifacts are uncommitted documentation additions. This is not a clean published Sprint 232 candidate.

### Work completed

1. Mapped scalar CG's assembled workspace solver, one-shot wrapper, reusable-handle wrapper, matrix-free solver and explicit handle prepare entry point. The proposed implementation home is `src/sparse_cg_internal.c`; the five definitions currently span 449 lines in `src/sparse_iterative.c`.
2. Identified shared defaults, zero-system handling, timing, generic handle lifetime, workspace reserve/capacity, result/history/numeric helpers, stagnation state, and callback/cleanup dependencies. Shared responsibilities remain shared rather than being duplicated inside the new CG owner.
3. Recorded four public CG symbols, public option/result/progress/handle field declarations, source/header hashes and both-width static symbol observations. The internal workspace API and public callback signatures remain compatibility inputs.
4. Inventoried 118 registrations in `test_iterative.c`, including 62 CG-named candidates, and the existing stagnation, block, threads, cross-solver, MINRES and BiCGSTAB owners. Mixed cases and the shared CG/MINRES handle helper require exact Day 2 migration decisions, not name-based wholesale movement.
5. Mapped Make/CMake source/test lists, CG aliases, the MINRES alias that also executes `test_iterative`, special helper prerequisites and the existing registration guards. The new focused test executable is planned as `test_cg_contract.c`; it is not implemented yet.
6. Mapped normalizer definitions, parsing/discovery, row construction, hosted provenance checks, freshness classification, rendering, main/exit behavior, file/Git side effects and four Python import consumers. The maintained script path and compatible helper imports must survive extraction.
7. Captured all five maintained workflows, 31 job definitions, 121 structured run steps, 15 uploads and 168 policy inputs. Recorded affected suite references, direct versus indirect routes, dependency pins and brittle count assertions as inventory observations, not future hard-coded contracts.
8. Captured fresh local CMake baselines, normalizer CLI controls, Python suite outcomes and source-list consistency, and retained the raw logs under ignored `build/sprint232-day1-evidence/`.

### Deliverables

- [Ownership and compatibility inventory](artifacts/day1-ownership-and-compatibility-inventory.md): reviewed dependency/migration boundaries, compatibility surfaces, CI routes, findings and reproduction commands.
- [Machine-readable source inventory](artifacts/day1-owner-and-ci-inventory.json): source hashes, all selected C registrations, proposed CG symbol ranges/call candidates, public type declarations, normalizer definitions/import consumers/options/TSV fields, structured workflow jobs/run steps/uploads and suite-reference candidates.
- [Baseline results and receipt hashes](artifacts/day1-baseline-results.json): exact source identity, environment, C build commands/symbols, CLI controls, Python outcomes and 37 local receipt hashes.

### Verification performed

| Check | Observed result | Scope |
| --- | --- | --- |
| Fresh CMake Release, `SPARSE_IDX_BITS=32` | Seven selected owner executables passed | Iterative, stagnation, block, MINRES, BiCGSTAB, cross-solver oracle and threads. |
| Fresh CMake Release, `SPARSE_IDX_BITS=64` | Same seven owners passed | Actual 64-bit compile definition retained. |
| Existing `cg_contract` aliases | 3/3 passed at each width | Aliases execute whole existing owners, not a new focused executable. |
| CTest discovery | 69 registrations at each width | Discovery includes unbuilt/unexecuted tests; not a full-suite pass. |
| Static public CG symbols | Four expected public symbols found at both widths | No shared-library or cross-platform binary-layout claim. |
| `make source-list-check` | PASS, 49 library sources | Current lists only; extraction has not changed them. |
| Normalizer CLI | Source-only generate/check passed, 114 rows and 22 columns | Invalid selected-target combination correctly returned 2; unknown family returned 1. |
| Python/guard baseline | 17/18 passed | One inherited failure, S232-D1-01, retained explicitly. |
| Source identity check | 40 inspected source-file hashes match HEAD | Documentation-only working additions excluded from runtime inputs. |

Local C baselines used macOS 15.7.9 x86_64, Apple Clang 17.0.0 and CMake 4.4.4, with separate build/TMPDIR paths by width. Policy baselines used the existing isolated `build/sprint231-day10-workflow-venv/bin/python`, verified as Python 3.14.5 with PyYAML 6.0.3; `API_DOCS_PYTHON` selected that interpreter for the shell guard. The system Python lacks PyYAML.

The passing Python checks include the full normalizer and canonical benchmark freshness regression scripts, selected-comparison and Windows workflow guards, installed/Windows harness controls, index-route and MINRES registration guards, API-doc reader/input/policy/differential/local-only/mutation suites, external-evidence regression/self-test and the local-only shell guard. See the JSON for the individual commands and return codes.

No maintained C/header or implementation/test Python files changed, so the full C format/lint/test chain was not needed for these documentation artifacts. Full-suite, sanitizer, installed-consumer, hosted and performance acceptance are not claimed from this baseline. Existing compiler warnings are not a warning-free quality result.

### Findings carried forward

**S232-D1-01 — Stale CG registration assertion (reproduced).** `test_cg_contract_gate_registration.py` exits 1 because its old exact sentence omits the word `their` now present in the header's solver-specific counting description. The guard fails before its workflow checks. Keep the result red; Day 2 must decide a robust compatibility assertion, and the implementation/CI work must repair and run it without changing the intended CG-specific contract. Dedicated hosted CG CTest jobs do not currently invoke this Python script, so runtime alias passes do not establish guard execution.

**CI coverage gaps (source inspection).** The full normalizer regression script has no automated caller in the inspected maintained surfaces. The canonical-freshness regression script has a local Make target but not an inspected hosted caller for that target. External-evidence tests/self-test are explicit in Linux but lack equivalent direct macOS wiring. The later registry must distinguish regression suites from generators/checkers and discover both missing declarations and missing execution routes.

**Shared ownership decisions (Day 2).** Keep the one default object used beyond CG, generic handle/workspace ownership, timer, result and stagnation helpers shared. Resolve access to the currently file-static zero-system helper before moving CG. Split or retain mixed solver tests deliberately; moving the entire handle helper header would duplicate or misplace MINRES tests.

**Output compatibility (Day 2).** The normalizer emits TSV, not JSON. Freeze its 22-field order, imported helpers, diagnostics/exit classes, claim/freshness semantics and explicitly volatile fields. JSON/schema fixtures belong to the neighboring external-evidence tool and remain compatibility controls rather than a second rewrite target.

### Day 1 completion and next action

Both selected seams now have named current/planned owners, bounded exclusions, known compatibility checks, mapped CI routes and actual baseline outcomes. Day 1 inventory criteria are met despite the explicitly unresolved inherited guard failure. Sprint acceptance remains open.

Next: perform Day 2's exact C/test migration and public compatibility freeze, independent invariant selection, CLI/output golden capture and shallow-checkout-safe baseline adapter. Do not begin extraction or weaken failing assertions before that contract is recorded.

## Day 2 — Freeze Independent Contracts and Baselines

**Date:** 2026-12-19

**Status:** Complete locally. The production C and evidence-tool implementations remain unchanged. The compatibility adapter, fixtures/tests and assertion repair are uncommitted working changes, not exact-head hosted acceptance.

### Work completed

- Froze the five-definition implementation move, shared helper decisions, public symbols/types and status-qualified CG contract in the [compatibility freeze](artifacts/day2-compatibility-freeze.md).
- Mapped every legacy registration: 61 move to the focused CG executable, 57 remain with mixed/other-solver coverage. The [migration map](artifacts/day2-c-and-test-migration-map.json) also records definition locations and inspected helper dependencies. Existing integration owners remain separate.
- Pinned six independent rational matrix/vector/status/budget cases and finite-aware oracle controls. Actual solver execution remains covered by existing both-width C owners; Python arithmetic checks are not mislabelled as C execution.
- Captured both-width public type size/alignment/field-offset observations using a strict-warning probe linked to each actual archive; the [layout record](artifacts/day2-public-layout-observations.json) includes probe source and limits.
- Added 18 frozen CLI cases, 11 import-name/signature contracts, exact output/diagnostic/TSV goldens, input/template hashes and neighboring policy/external-evidence fixtures under `tests/fixtures/sprint232_compatibility/`.
- Added `scripts/check_sprint232_compatibility.py` and seven focused tests. The adapter needs current HEAD only, validates fixture membership/hashes, asserts live TSV Git identity before narrow normalization, checks output-file presence and requires negative mutations to apply. It has no golden-update CLI.
- Repaired S232-D1-01 in the Python registration guard by checking the current solver-specific sentence after whitespace collapse. The public header is unchanged. Wrapping passes; changed meaning fails.
- Executed the final adapter and tests in a depth-one local clone with exactly one commit, overlaying only the new working files. No old commit or raw external bundle was restored.

### Verification performed

- All 18 frozen tool cases match locally and in the shallow clone.
- All seven compatibility tests pass locally and in the shallow clone, including corruption controls for verdicts, diagnostics, TSV order, nonfinite vectors, legacy ownership and inert input mutation.
- The repaired CG registration guard passes. This resolves the recorded Day 1 failure without changing numerical behavior.
- Existing `cg_contract` CTest aliases pass 3/3 at each width. Public-layout probes compile/run at 32 and 64 bits with `-Wall -Wextra -Werror` on the local Apple-Clang host.
- Selected-comparison workflow guard and API-doc policy, differential and mutation suites pass.
- Source/receipt hashes, commands, outcomes, shallow-clone identity and exclusions are in [day2-verification.json](artifacts/day2-verification.json). Raw receipts remain in ignored `build/sprint232-day2-evidence/`.

The normalizer's native output is TSV; JSON fixtures/reporting belong to neighboring external-evidence checks and the adapter. Accepted blocked/planned records remain blocked/planned, not solver passes. Synthetic hosted fixtures do not establish provenance, rights, timing or hosted acceptance. No maintained C/header file changed, so the full C format/lint/test chain was not required for this step.

### Next action

Day 3: move the frozen implementation definitions into `src/sparse_cg_internal.c`, keep shared ownership and the public facade intact, register the new source in Make/CMake and run the relevant both-width compatibility checks. Do not rewrite goldens to conceal an extraction regression. Test-executable ownership moves follow on Day 4; CI inventory enforcement and hosted rollout are still pending.

## Day 3 — Extract the C Implementation Owner

**Date:** 2026-12-19

**Status:** Complete locally. Working-tree source hashes, not a clean published commit or new hosted result, identify the tested extraction.

### Work completed

- Moved the frozen five definitions into the 462-line `src/sparse_cg_internal.c`. The original `src/sparse_iterative.c` is now 1,257 lines and contains no duplicate selected CG definitions.
- Preserved generic handle/workspace lifetime, shared default object/accessor, result/history/numeric helpers, timer and stagnation tracking. The existing zero-system helper remains implemented once in the old owner, with a private declaration and non-static linkage for the new caller.
- Replaced only the two moved direct default-object references with calls to its existing shared accessor. Token comparison verifies all five definitions against the baseline with that allowance; the remaining old-owner code also matches after the single planned storage-class change.
- Registered the new source once in Make, CMake and `build-metadata/library_sources.txt`, in matching order. `make source-list-check` passes with 50 sources. Inspection confirms analysis/instrumented routes inherit membership from those lists.
- Preserved public headers and all prior global text symbols, adding only the named internal helper global. Both Make archives contain 50 unique objects and one CG owner; no duplicate public CG symbols are present.
- Installed fresh both-width CMake packages and compiled/ran the maintained public-header IC/MINRES example and iterative-reuse consumer from those prefixes. CG one-shot and reuse statuses/residuals qualify; incidental timing columns are not performance evidence.

### Verification performed

- Required `make format && make lint && make test` passed in isolated `build/sprint232-day3-make`, with strict compilation, clang-tidy's 50 sources, cppcheck's 114 files and all 62 runtime owners. Source-list checking also passed in the chain.
- Fresh CMake Release at both widths passed 10/10 selected CTests per width: seven distinct owner executables plus three existing CG aliases.
- Separate 64-bit Make build passed iterative, block-solver and thread owners.
- Fresh ASan+UBSan at each width passed iterative, block, thread and MINRES owners, 4/4 each. Leak detection is explicitly disabled locally; TSan/leak proof is not claimed.
- All 18 frozen tool cases and seven compatibility tests passed; CG and MINRES registration guards passed. Legacy test ownership is still the pre-extraction mode because Day 4 has not moved the test executable.
- Installed public-header bytes match the source header. CMake's install-time `ranlib` changes only the specific archive-index timestamp; all other archive bytes, including object payloads, match. Separate build/installed archive hashes are retained.

The [extraction artifact](artifacts/day3-c-implementation-extraction.md) explains ownership, source membership, compatibility and exclusions. [day3-verification.json](artifacts/day3-verification.json) records source hashes, mechanical comparison, commands/outcomes, consumer and archive checks, and local receipt hashes. Raw logs remain under ignored `build/sprint232-day3-evidence/`. Earlier source-bound evidence is not rewritten.

### Next action

Day 4: establish `tests/test_cg_contract.c` as the focused executable owner, migrate the 61 selected tests and their CG-only support, preserve the 57 mixed/other-solver cases, and update both build registrations and selectors without losing MINRES or integration coverage. Normalizer extraction, registry enforcement and new hosted acceptance remain pending.

## Day 4 — Establish the Focused C Test Owner

**Date:** 2026-12-19

**Status:** Complete locally, with tested working-tree hashes. No new hosted MSVC/Linux/macOS result is claimed for the changed files.

### Work completed

- Moved all 61 frozen CG registrations to `tests/test_cg_contract.c`; retained all 57 mixed/other-solver registrations in `tests/test_iterative.c`. Every legacy test definition remains token-equivalent and has exactly one declared execution owner.
- Reduced the original test source from 3,246 to 1,683 lines. The focused source has 1,292 lines. CG-only lifecycle definitions live in `test_cg_handle_helpers.h`; the existing mixed handle helper now retains GMRES/MINRES/generic cases. Common builder/RHS/callback support has one shared header owner with no test registrations.
- Added two invariant groups using the six Day 2 rational fixtures. The C corpus exercises 24 one-shot/prepared-reuse/matrix-free solves and checks matrix structure/values, finite solution and true residual, status/iteration fields, history, callback/progress order and skipped recurrence preparation. Oracle reads are bounded by frozen expected counts.
- Added the nonfinite/large-finite oracle controls and a Python binding test that compares the C table's rational data, budgets, statuses and tolerances with the frozen JSON. The CG executable now has 63 groups; the retained executable has 57. No legacy assertion or golden expectation was weakened.
- Registered the new executable in Make/CMake, updated explicit helper prerequisites and `cg-contract-gate`, and retargeted `cg_contract_iterative` to the new owner. MINRES handle aliases still execute the retained iterative owner. CG/MINRES registration guards now reflect this split.
- Updated existing Linux/macOS/Windows CG provenance steps to run the registration and discovery regressions and build the new scalar owner. No workflow or upload step was added; guarded publication scope is unchanged.
- Replaced the Windows fixed CTest total with `check_ctest_discovery.py`: derive explicit owners and aliases from maintained declarations, compare actual identities/commands, reject duplicates/disabled tests, and require binaries in the full Windows build. Its six regression tests include an equal-count substitution and wrong alias owner.

### Verification performed

- Required `make format && make lint && make test` passed in isolated `build/sprint232-day4-make`, including 50 library sources in strict compilation/clang-tidy, cppcheck's 115 files and all 63 runtime executables. Source-list consistency passed as well.
- Both-width CMake selection passed 14/14 CTests: eight distinct owners and six CG/MINRES aliases. The final focused binary passed all 63 groups at each width, with zero failures/skips and 1,893 assertions.
- ASan+UBSan passed five owners at each width; the final bounded invariant source was rebuilt/rerun successfully. Local leak detection is explicitly disabled; this is not TSan or leak acceptance.
- The separate 64-bit Make CG gate and retained iterative owner passed. This covers the new scalar owner, block/thread integration and the retained mixed cases outside CMake.
- Full 32-bit CMake build plus strict `--require-built` discovery passed for all 70 identities. Partial 32/64 discovery checks also passed; 70 is observed, not a replacement literal gate.
- Eight compatibility tests and all 18 frozen tool cases passed. CG/MINRES registration, discovery regressions, Windows/selected-comparison guards, API-doc reader/input/policy/differential/mutation suites and the local-only guard passed.
- Portable PowerShell parsed all 12 owned snippets successfully. Parsing and Windows-style path unit controls are not native MSVC execution.

The [Day 4 artifact](artifacts/day4-focused-cg-test-ownership.md) explains ownership and scope. [day4-test-ownership-map.json](artifacts/day4-test-ownership-map.json) records the 118 preserved definitions/owners and two additional groups. [day4-verification.json](artifacts/day4-verification.json) binds outcomes to source hashes and 34 local receipt hashes under ignored `build/sprint232-day4-evidence/`.

This is the bounded CTest discovery contract needed by the changed owner, not the later complete workflow/suite registry. Earlier day receipts remain historical. Required formatting may adjust wrapping in earlier working files; no numerical production behavior or public API change is intended.

### Next action

Day 5: close the C seam's allocation/cleanup/retry and compatibility packet, inspect remaining shared dependencies, and start the planned evidence-tool module boundary. Whole-workflow inventory enforcement, normalizer extraction and final-source hosted acceptance remain future gates.

## Day 5 — Close C Extraction and Set the Tool Module Boundary

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. The tested source is the uncommitted working tree based on `4a726b9d`; final file hashes identify it. This is not new hosted acceptance.

### Work completed

- Closed the selected C seam with five unique definitions in `sparse_cg_internal.c`, one focused executable owner, unchanged shared responsibilities and no additional production change today. All 118 legacy test bodies remain token-equivalent and execute through exactly one declared owner.
- Added a prepared-handle stagnation-allocation regression: three failure/retry cycles retain the workspace owner, allocation address and capacity. A checked-allocation probe verifies that successful retries allocate only the stagnation buffer.
- Added a matrix-free two-site allocation sweep: workspace and stagnation allocation each fail three times, preserve canaries/history, and recover using the same caller-owned operator/preconditioner/callback contexts. The successful retry consumes both allocation sites, publishes finite history and satisfies an independent finite residual/solution check.
- Retained existing one-shot three-site allocation sweeps, capacity-growth recovery, terminal-class handle reuse, matrix-free callback errors and reentrant callback isolation. New allocation-error checks do not extend unspecified public result guarantees.
- Audited all 18 maintained public headers against HEAD and both-width static symbols against the pre-extraction baseline. Headers are unchanged; all original text symbols remain unique. The only added private global remains the shared trivial-system helper introduced on Day 3.
- Added `scripts/report_index_cli.py` as an injected command-dispatch boundary. The maintained script preserves direct and Python-module invocation, existing helper imports, domain diagnostics/exit status, parser exits and unexpected exceptions. Importing either module does not dispatch the CLI or inspect evidence/Git.
- Mapped all 68 current normalizer definitions into 11 planned module owners with signatures, calls, contract globals, explicit interfaces and an acyclic dependency direction. All function/class bodies, signatures and defaults remain AST-equivalent to HEAD. Actual parser/validator/render extraction remains Days 6–7.

### Verification performed

| Check | Final result |
| --- | --- |
| Required Make quality checks | `make format`, source-list consistency, `make lint` and `make test` passed using the isolated Day 4 Make tree and a fresh Day 5 TMPDIR. Strict library compilation/clang-tidy covered 50 sources; cppcheck covered 115 files. All 63 runtime executables completed without failure; the existing framework opt-in test retains three intentional skips. |
| Focused CMake, both widths | 14/14 CTests at each width, including eight owners and six CG/MINRES aliases. |
| Focused scalar owner, both widths | 65 groups, 2,124 assertions, zero failures/skips. Includes the six frozen systems through 24 entry-point invocations and the two new cleanup groups. |
| Separate 64-bit Make CG gate | Scalar CG, block and threads passed: 65, 33 and 10 groups respectively. |
| ASan+UBSan, both widths | Five owners passed at each width. Final test sources rebuilt; leak detection explicitly disabled. No TSan or leak acceptance. |
| Final test refinements | Final canary/finite-value assertions compiled/executed under Make/CMake/sanitizers; an additional cppcheck run of the final focused test owner passed. |
| Normalizer compatibility | Eight compatibility tests and all 18 frozen CLI cases passed; full normalizer, canonical benchmark freshness and selected-comparison workflow regressions passed. |
| Adapter boundary | Six tests passed, covering passive imports, compatible helpers, script/module help, dispatch, domain diagnostics and exception propagation. Actual module invocation also checked 114 source-only rows successfully. |
| Registration and discovery | CG/MINRES guards, six discovery regressions, strict full-built 32-bit discovery and partial 64-bit discovery passed. The observed 70 identities remain declaration-derived. |

The draft prepared-handle regression initially used a nonexistent field name; compilation rejected it, and the test now uses the existing `internal_state`. Draft invocation assertions also incorrectly expected identical argparse help wrapping/program names and misspelled an existing option; those test expectations were corrected while preserving real CLI behavior. Failed draft logs remain separately named; final checks pass. No golden fixture was changed.

### Deliverables and handoff

- [C closure and tool interfaces](artifacts/day5-c-closure-and-tool-boundary.md): transition-by-transition ownership checklist, explicit module interfaces, compatibility limits and reproduction scope.
- [Normalizer implementation map](artifacts/day5-normalizer-module-map.json): all 68 definitions assigned once, planned module dependencies and the existing 11 imported contracts preserved.
- [Verification receipt](artifacts/day5-verification.json): final outcomes, source hashes and 37 retained local receipt hashes under ignored `build/sprint232-day5-evidence/`. Earlier day receipts were not rewritten.

Day 6: extract the bounded evidence input readers/configuration parsing using the frozen contracts and module map. Keep parsing separate from freshness decisions/rendering, retain facade imports and both invocation modes, and remove replaced bodies only after compatibility checks pass. Complete CI registration/inventory and final-source hosted acceptance remain later gates; R21-06/10 remains open.

## Day 6 — Extract Evidence Input Parsing

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. The source remains an uncommitted working tree based on `4a726b9d`; final hashes identify the tested inputs. No hosted acceptance is inferred.

### Work completed

- Moved 14 input readers/converters, path-discovery and explicit Git helpers into the 151-line `scripts/report_index_inputs.py`. TSV/manifest loading, configuration conversions and input path handling now have one implementation owner.
- Added `scripts/report_index_contract.py` as the passive leaf owner for the error class, repository-root anchor and generated prefixes. The maintained facade re-exports the same functions/constants and shares error identity with the input owner in both script and package modes.
- Removed the superseded parser/error definitions from `normalize_report_index.py`. All 68 original function/class bodies, signatures and defaults remain AST-equivalent across their current owners; 53 original definitions remain in the 2,135-line facade. No policy or writer was moved prematurely.
- Preserved field/order/duplicate behavior, malformed-record error precedence and locations, native file/decoding exceptions, configuration escaping, glob resolution/deduplication, native separators, Git fallback values and invocation-directory independence.
- Added 38 checked-in representation fixtures with explicit expected results/diagnostics and a fixture identity manifest. The fixtures also match the actual pre-extraction snapshot, whose SHA-256 matches the Day 5 source receipt. Existing Day 2 CLI/evidence goldens remain untouched.
- Added eight input-owner test groups covering the fixtures, owner/error identity, absence of duplicate/reverse dependencies, package imports, file/encoding errors, path roots/separators, explicit subprocess calls/fallbacks and passive imports. Updated the dispatch module's documentation to reflect the new parsing owner.

### Verification performed

| Check | Final result |
| --- | --- |
| Input-owner tests | Eight groups passed; all 38 representation cases matched fixed expectations and the Day 5 implementation, including exact diagnostics, error causes and field order. |
| Dispatch adapter tests | Six groups passed, including direct-script and Python-module invocation. |
| Frozen compatibility | Eight groups passed, including all 18 CLI/evidence cases, unchanged output/diagnostic/ordering controls and 11 imported signatures. |
| Full normalizer regressions | Passed. |
| Canonical benchmark freshness | All downstream checks passed. |
| Selected-comparison workflow guard | Passed. |
| Real CLI checks | Direct script, package invocation and absolute-script invocation from `/private/tmp` each validated 114 source-only rows. |
| Extraction audit | All 68 original definitions preserved once and AST-equivalent; shared error identity preserved; 11 selected C/header hashes unchanged from Day 5. |
| Historical evidence | All 37 Day 5 raw receipt hashes still match. No earlier day artifact was rewritten. |
| Whitespace check | `git diff --check` passed. |

No C/header file changed today, so the full C format/lint/test chain and sanitizer runs were not repeated. Day 5's successful results remain historical. The new native-path tests ran on macOS, not native Windows. Existing permissive representation behavior is deliberate compatibility: no new CSV strictness, manifest duplicate rejection, required-field policy or freshness promotion was introduced.

### Deliverables and handoff

- [Input parsing ownership and interfaces](artifacts/day6-input-parser-extraction.md).
- [Per-fixture compatibility and current owner map](artifacts/day6-parser-compatibility.json).
- [Final verification and hashes](artifacts/day6-verification.json): 34 source/fixture inputs and 14 retained local receipts under ignored `build/sprint232-day6-evidence/`.
- Parser fixtures: `tests/fixtures/sprint232_parser/`; regression runner: `tests/test_report_index_inputs.py`.

Day 7: extract bounded selected/hosted validation, freshness policy, row construction and rendering using the historical Day 5 dependency plan and actual Day 6 owners. Preserve facade imports, schema/order, diagnostics and validation-before-output behavior; remove replaced definitions only after differential checks pass. Whole-CI suite registration/inventory, final-source hosted acceptance and R21-06/10 closure remain later gates.

## Day 7 — Extract Evidence Validation and Rendering

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. Tested inputs remain uncommitted changes based on `4a726b9d`; final source hashes identify them. No new hosted or external-evidence acceptance is claimed.

### Work completed

- Moved all 52 non-command definitions remaining in the Day 6 facade into eight owners: selected metadata, hosted provenance, row model, corpus rows, generated-family rows, row orchestration, freshness policy and TSV rendering.
- Kept the original `main` in the maintained entry point and explicitly re-exported original helper and constant names for existing consumers. The facade is now 372 lines; the largest internal owners are 547 and 539 lines.
- Moved the remaining shared constants/defaults into the leaf contract. All 25 constant expressions and all 68 original function/class bodies, signatures and defaults remain unchanged. Every original definition has one implementation owner; facade exports reference the same objects.
- Verified the actual import graph is acyclic and internal owners never import the facade. Both script and package namespaces preserve error identity and passive imports. Explicit file/Git operations occur only when called.
- Preserved selection completeness, hosted source/run/baseline/ABI/summary provenance checks, claim restrictions, freshness decisions, validation-before-output ordering, public diagnostics, and the 22-field TSV schema/quoting/order. Existing blocked/deferred evidence is not promoted by the extraction.
- Added eight module-boundary test groups for single ownership/exports, import dependencies, passive imports, exact TSV bytes and immutable inputs, stable sorting, rejection behavior, retained states and output protection on validation failure.
- Isolated the input import-side-effect test in a fresh interpreter so it no longer reloads a shared error class underneath cached validators. Updated the command-adapter documentation to reflect the completed ownership boundaries.

### Verification performed

| Check | Final result |
| --- | --- |
| Module-boundary tests | Eight groups passed, including both import namespaces and validation-before-output protection. |
| Combined report-index unit discovery | All 22 tests passed in one process: eight input, six dispatch and eight module-boundary tests. |
| Frozen compatibility | Eight groups passed, including all 18 CLI/evidence cases, rejected/check-only output absence and 11 imported signatures. |
| Full normalizer regression | Passed. |
| Canonical benchmark freshness | All 35 downstream checks passed. |
| Selected-comparison workflow guard | Passed. |
| Real invocation/output | Package and outside-repository direct invocation each checked 114 source-only rows; direct rendering wrote 114 rows with the frozen 22-column header. |
| Structural compatibility audit | All 68 original definitions preserved once with equivalent AST bodies/signatures/defaults; all 25 constant expressions and compatible exported identities preserved; actual import graph acyclic. |
| Historical/source preservation | Both pre-extraction snapshots match Day 6 hashes; 11 selected C/header inputs and all 14 Day 6 raw receipts remain unchanged. Day 2/6 fixture sets were not recaptured. |
| Whitespace check | `git diff --check` passed. |

A draft module test had an unmatched closing parenthesis; syntax checking caught it, it was corrected, and individual/combined final suites passed. The draft failure is retained separately in the local evidence directory.

No C/header changed today. Full C quality and sanitizer runs were not repeated; Day 5's passing results remain historical. Local Python tests do not establish native Windows/Linux or final-source hosted acceptance. The selected output is TSV; neighboring external-evidence JSON schemas/tooling remain unchanged.

### Deliverables and handoff

- [Validation/rendering extraction and explicit interfaces](artifacts/day7-validation-and-rendering-extraction.md).
- [Actual module ownership/dependency map](artifacts/day7-module-ownership.json): owners, source lines, AST digests, observed sizes and leaf-first import order.
- [Final verification](artifacts/day7-verification.json): 44 source/fixture inputs and 19 retained local receipts under ignored `build/sprint232-day7-evidence/`.
- Boundary runner: `tests/test_report_index_modules.py`; existing input/dispatch and frozen-compatibility runners remain maintained.

Day 8: close the supported tool/import compatibility seam and declare affected CI suite ownership and routes. Include the input, dispatch and module-boundary runners, preserve exact source/provenance/claim requirements, and avoid fixed aggregate-count assertions. Sprint-wide inventory enforcement and final-source hosted acceptance remain later gates; R21-06/10 stays open.

## Day 8 — Close Tool Compatibility and Declare CI Inventory

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. Working-tree hashes identify the tested inputs; this is not a new hosted candidate. The inventory is declared and membership-checked, with effective execution deliberately unverified until Day 9.

### Work completed

- Compared the real retained Day 7 source index and canonical benchmark inputs using new copies. The 114-row/22-column source index round-trips exactly; source-only CLI output matches the pre-extraction command and retained bytes. The six-file copied canonical directory produces five benchmark-family rows that match the reference command exactly.
- Compared actual CLI status, stderr and TSV bytes; only invocation-owned output paths are normalized in stdout. All seven original retained files keep their hashes, and no new receipt is merged into a historical bundle. The reference source hash matches Day 5's recorded pre-extraction implementation.
- Replayed all frozen compatibility/import contracts and neighboring API-doc policy/external-validator fixtures without changing accepted/rejected evidence semantics or recapturing goldens.
- Restored the equivalent explicit historical phrase “was blocked before either solver ran” in INSTALL's Sprint 215 reference. The inherited claim-doc guard required that phrase; current Sprint 222 local-execution/blocked-acceptance wording is unchanged. The guard remains strict and now passes; the original failure is retained.
- Declared five maintained workflows, 31 stable job identities and 26 affected suite owners in `build-metadata/ci_suites.json`. The schema records direct/indirect commands, real job/step identities, matrix selectors, conditions, dependency environments, platform scope, support files and evidence expectations.
- Recorded 53 observed command/CTest candidates and ten planned routes. Missing callers are explicit planned work, including the new input/dispatch/module/frozen compatibility tests and existing local-only regressions. No workflow caller was added or coverage promoted today.
- Added an independent affected-file scope, JSON schema, machine-readable phased completeness specification and review procedure for additions, renames, removals and new ownership families.
- Added a bounded catalog preflight and five regression groups. Actual workflow/job/suite sets are compared in both directions; missing, duplicate, stale, renamed and newly added owners fail without relying on aggregate totals. Execution/matrix/environment semantics remain a separate Day 9 obligation.

### Verification performed

| Check | Final result |
| --- | --- |
| Retained input compatibility | Exact retained source roundtrip and two old/current CLI comparisons passed; seven originals unchanged. |
| Normalizer boundary tests | All 22 tests passed together. |
| Frozen compatibility | Eight groups, all 18 CLI/evidence cases and 11 imported signatures passed. |
| Structured API-doc fixtures | Reader 20, input 8, policy 50, differential 6 and mutation 4 groups passed; local-only guard fixture runner and shell entry point passed. |
| Additional API fixtures | Coverage and routing fixture scripts passed. |
| External evidence | Self-test, all 67 validator tests and 19 pilot-wrapper tests passed; no external comparison was collected or promoted. |
| External claim docs | Five groups passed after the dated INSTALL wording repair. |
| CG/discovery guards | CG registration and six CTest-discovery regression groups passed. |
| Catalog | Schema/membership preflight and five regression groups passed; report explicitly says `effective_execution_verified=false` and lists ten planned routes. |
| Historical preservation | All 44 Day 7 source/fixture hashes and 19 raw receipt hashes remain unchanged, as do the seven retained originals. |
| Whitespace | `git diff --check` passed. |

Policy/catalog checks used the verified existing Python 3.14.5 environment with PyYAML 6.0.3. Other fixture runners used the maintained Python entry points. No C/header or workflow changed today, so full C quality/sanitizer checks were not repeated. Earlier full normalizer/C results remain historical, separate from today's copied-input and fixture runs.

### Deliverables and handoff

- [Tool closure and CI inventory packet](artifacts/day8-tool-closure-and-ci-inventory.md).
- Catalog/schema/scope/specification and review instructions under `build-metadata/`, starting at `CI_SUITE_CATALOG.md`.
- Membership checker: `scripts/check_ci_suite_catalog.py`; regression runner: `tests/test_ci_suite_catalog.py`.
- [Final verification](artifacts/day8-verification.json): 54 source/fixture inputs and 42 retained local receipts under ignored `build/sprint232-day8-evidence/`.

Day 9: enforce effective matrix/conditions and executable step ownership, validate interpreter/dependency/history setup, resolve Make/CMake runtime indirection, register the planned callers and replace affected brittle assertions. Add missing/inert/disabled/duplicate route mutations with restored positive controls. Membership success and observed candidates remain insufficient for CI execution coverage; native-platform and exact final-source hosted acceptance remain later gates. R21-06/10 stays open.

## Day 9 — Enforce Inventory Completeness

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. The source/workflow changes remain uncommitted, based on `4a726b9d`; hashes identify the tested working tree. `execution_contract_verified=true` describes static definitions, while `hosted_execution_verified=false` explicitly preserves the separate hosted gate.

### Work completed

- Extended the catalog checker from bidirectional identity/reference validation to required executable routes. The bounded `ci_suite_execution.py` owner uses structured workflow/job/step boundaries, validated scalar metadata and explicit matrix selectors; internal checks reject unresolved forms rather than guessing execution.
- Enforced named job/step ownership, root working directory, top-level command/interpreter matching, failure propagation, preceding dependency setup/pins and checkout history. Comments, echo text, false branches, early exits, unrelated jobs, environment/directory overrides and failure-ignoring steps do not satisfy routes.
- Resolved the maintained phony Make regression recipe and focused CMake/CTest aliases to runtime owners. Configure/build roots, toolchain/configuration and index width must match; disabled/commented/inactive aliases, missing builds and discovery-only execution fail.
- Required the focused C jobs' exact-candidate checkout/SHA environment and executable comparison. The existing provenance checks remain part of the execution contract.
- Registered all ten planned callers in the existing Linux dependency-managed step and added the catalog checker there. No workflow/job or artifact upload was added. The affected scope now explicitly includes the changed MINRES registration guard.
- Replaced focused CG/MINRES total-count discovery on all three platforms with `check_ctest_discovery.py --label ... --require-built`. Windows retains Release and explicit native exit checking; the helper uses CTest's working directory for compatibility before `--test-dir`.
- Replaced the reader's literal workflow-name/upload totals, the policy-input aggregate total and the differential caller-job set with declared identity comparisons. Upload action/input identities are now declared and checked across every maintained job. Fixture-local counts and legitimate focused/platform subsets remain preserved.
- Added negative/restored controls for omitted/renamed/unregistered identities, missing/inert/disabled commands, wrong environments, source provenance, matrix/condition drift, CTest/Make indirection and publication ownership. Coordinated workflow renames and new suite/caller/declaration updates restore a pass.

### Verification performed

| Check | Final result |
| --- | --- |
| Static execution contract | Five workflows, 31 jobs, 27 suite owners and 69 required routes validated; no planned callers remain. Counts are observed, not acceptance criteria. |
| Catalog regressions | Full 20-group execution/membership suite passed; the final five-group membership run also covers duplicate upload identities. Every negative control restores a positive tree. |
| Full normalizer/canonical callers | Full normalizer regression and actual `make bench-canonical-report-freshness-tests` caller passed, including all 35 canonical checks. |
| Normalizer boundary/frozen compatibility | All 22 boundary tests and eight compatibility groups passed, including all 18 frozen CLI/evidence cases and 11 imported signatures. |
| Reader/policy contracts | Reader 20, policy-input 8, policy 50, differential 6 and mutation 4 groups passed; local-only fixtures and shell guard passed. |
| Newly registered neighboring fixtures | API coverage/routing and external claim-document guard passed; the latter retains all five groups. |
| Registration/discovery | CG/MINRES registration guards and seven discovery groups passed. Actual CG and MINRES label discovery with built-owner checks passed at both widths. |
| Focused local C runtime | Six focused CG/MINRES aliases passed at each width in verified existing CMake trees, with fresh Day 9 temporary directories. |
| Windows command surface | PowerShell ownership/mutation guard passed and all 12 owned snippets parsed with portable PowerShell; no native MSVC execution is inferred. |
| Preservation | All 42 Day 8 raw receipt hashes and 23 selected C/header/normalizer production hashes remain unchanged. Frozen goldens were not recaptured. |
| Whitespace | `git diff --check` passed. |

A draft CMake condition scanner rejected valid multiline nesting; it was corrected and verified against positive registrations and inactive-label controls. Matrix include behavior and case-insensitive string comparisons were checked against GitHub's official documentation; typed boolean/numeric comparisons remain unsupported and fail closed. The draft failure and intermediate passing runs remain separate from final receipts.

No C/header changed on Day 9. Full C format/lint/test and sanitizer checks were not repeated; Day 5's full results remain historical. Canonical caller tests may refresh ordinary live report output, while copied historical Day 8 bundles and their receipts remain unchanged. No external numerical comparison, performance result or release acceptance is promoted by this work.

### Deliverables and handoff

- [Execution-contract implementation, mutations and scope](artifacts/day9-ci-execution-contract.md).
- Updated registry/schema/scope/specification and current `build-metadata/CI_SUITE_CATALOG.md` instructions.
- Executable validator: `scripts/check_ci_suite_catalog.py` with `scripts/ci_suite_execution.py`; focused identity helper: `scripts/check_ctest_discovery.py`.
- [Final verification](artifacts/day9-verification.json): 62 source/fixture inputs and 36 retained local receipts under ignored `build/sprint232-day9-evidence/`.

Day 10: complete the planned adversarial evidence and diagnostic matrix using the enforced registry, checking the intended rejection stage and restored controls. Later Linux/platform wiring review and exact final-source hosted acceptance remain separate gates; required-route static checks are not a general shell/Actions interpreter or proof that hosted machines passed. R21-06/10 stays open.


## Day 10 — Complete Adversarial Evidence and Diagnostic Contracts

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. The tested working tree remains uncommitted, based on `4a726b9d`. Hashes bind the fixtures, drivers, workflow declarations and local receipts; hosted execution remains unverified.

### Work completed

- Added a six-group adversarial runner with 41 named observations. Copied frozen hosted fixtures exercise sentinel/empty/stale source identities, manifest/study/summary disagreement, malformed input, missing required rows and contradictory status/claim fields. Assertions distinguish field/record rejection on stderr from freshness/selection rejection on stdout, require exit 1 and restore byte-identical passing controls.
- Added 22 handwritten archive diagnostic cases. Reproduced an inherited false positive separately: a command trace naming the selected Windows archive plus an unrelated LNK1181, and a Unix malformed-object failure containing the expected archive path, both previously satisfied the negative control.
- Tightened the existing driver classifiers to require qualified missing-file diagnostics for the expected archive. Windows retains native LNK1104/LNK1181 and CMake direct/imported-target missing-file forms. Unix requires the exact archive path and same-line missing-file phrase, plus a nonzero process exit. Command/echo traces, unrelated compiler/linker errors and library-name impostors reject.
- Exercised Windows diagnostic agreement through the existing audit's imported classifier, without modifying the historical audit. Unix has no corresponding audit text-classifier entry point; the report marks that coverage not applicable rather than implying a pass.
- Retained success-then-failure evidence isolation for both installed-route harnesses. Tested zero-exit and unrelated-error subprocess controls and rejection of report destination reuse, preserving the original successful report hash.
- Added exact rule/job/step/line/column controls for first-line and flow-mapping generated-API uploads. Existing catalog and Windows guards retain altered upload paths, extra inline uploads and workflow/job identity mutations.
- Registered the adversarial runner in the existing Linux dependency-managed step, and declared the existing installed-route harness callers/support files in the inventory. No jobs or artifact uploads were added.

### Verification performed

| Check | Final result |
| --- | --- |
| Adversarial matrix | Six groups, 41 observations passed; valid controls restored. Existing report destination rejects with exit 2 and unchanged hash. |
| Fresh installed packages | Native macOS Make/CMake at both widths passed: four cells, six consumer observations, 26 package-negative checks. Real missing-archive link diagnostics satisfy the strengthened classifier. |
| Installed-route harnesses | Unix eight and Windows nine groups passed; Windows harness execution here is Python fixture coverage, not MSVC execution. |
| Static execution inventory | Five workflows, 31 jobs, 30 suites and 73 required routes passed; zero planned routes. Hosted execution remains false. |
| Catalog mutations | All 20 groups passed, including identity, receipt ownership, environment, matrix and runtime-caller controls. |
| Frozen/boundary contracts | Eight compatibility groups (18 CLI/evidence cases and 11 imported signatures) and all 22 report-index boundary groups passed. |
| API policy contracts | Reader 20, policy-input eight, policy 50, differential six and mutation four groups passed; local-only fixtures and shell guard passed. |
| Workflow ownership | Selected-comparison guard and Windows PowerShell ownership/mutation guard passed; all 12 owned snippets parsed with portable PowerShell. |
| External fixture contracts | Validator self-test, 67 validator groups and 19 pilot-wrapper groups passed; no external evidence collected or promoted. |
| Preservation | All 36 Day 9 receipt hashes and 23 selected C/header/normalizer production hashes remain unchanged; no frozen goldens recaptured. |
| Whitespace | `git diff --check` passed. |

Initial passing development runs remain separate from the final report. Importing harness modules instead of TestCase classes removed an initial test-loader duplication; this was a harness correction, not a product failure. The pre-fix diagnostic reproduction is separately retained with the old source hashes.

No C/header changed today. Full format/lint/test and sanitizer checks were not repeated; Day 5's full C results remain historical. The fresh installed-route run compiles the unchanged library and maintained downstream consumers in a unique work root and does not clean historical build evidence.

### Deliverables and handoff

- [Adversarial compatibility matrix and diagnostic repair](artifacts/day10-adversarial-contracts.md).
- Runner: `tests/test_sprint232_adversarial.py`; stable diagnostic inputs: `tests/fixtures/sprint232_adversarial/missing-archive-diagnostics.json`.
- [Final verification and source/receipt hashes](artifacts/day10-verification.json), with local raw receipts under ignored `build/sprint232-day10-evidence/`.

Day 11: review Linux Make/CMake, width and sanitizer execution wiring from the declared inventory. Exact final-source hosted results and native Windows execution remain separate gates; R21-06/10 stays open.


## Day 11 — Wire Linux CI from the Declared Inventory

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. Static Linux wiring and local replay are verified against hashed, uncommitted inputs based on `4a726b9d`. No exact final-source hosted result is asserted.

### Work completed

- Preserved all affected Linux normalizer, ownership/import, compatibility, inventory, API policy/differential/mutation/local-only, external-evidence and timing-fixture callers in their declared steps. The catalog has 36 required Linux routes represented by 27 distinct invocations; overall observed inventory remains five workflows, 31 jobs, 30 suites and 73 routes.
- Added exact candidate checkout and executable HEAD comparison to the main Linux check job, Make compile-quality job and CMake parity job. Existing focused GCC width jobs retain their source guards and 32/64 matrices.
- Kept the pinned isolated PyYAML environment and added explicit interpreter/version reporting and assertion. Dependency-sensitive suites and the shell guard use its interpreter; stdlib-only canonical Make and external fixtures retain their maintained entry points. No dependency was added.
- Bounded the main job at 90 minutes, Python checks at 15, external fixtures at five, and Make runtime/UBSan/ASan steps at 20 each. Make quality and CMake parity jobs each have a 20-minute cap; focused GCC limits remain unchanged.
- Added a fresh source-bound receipt directory and compact failure-only source/catalog/adversarial artifacts. Upload requires successful fresh setup and occurs before Make cleanup. CMake failure artifacts contain only selected configure/CTest logs. Both use run/attempt names and seven-day retention; registry upload declarations match exactly. No new jobs or API/external raw-evidence uploads were added.
- Added the Linux execution-contract leaf and catalog support dependencies. Checks cover source guards, resource bounds, quality/runtime calls, receipt freshness/ownership/order, extracted C implementation/test membership in Make/CMake/manifest and sanitizer test prerequisites.
- Added omission controls for every distinct required Linux invocation, with rejection and restored positives. Additional controls cover source/limit/receipt mutations and removal of extracted owners or sanitizer test prerequisites. CLI omission/echo controls require exit 1, the intended rule, no traceback and no passing output file.

### Verification performed

| Check | Final result |
| --- | --- |
| Catalog execution contract | All 73 declared routes pass static validation; hosted execution remains false. |
| Catalog regressions | Full 23-group suite passes, including all 27 Linux omission/restoration controls; final targeted source/C-owner/coordinated-rename controls also pass. |
| Source/freshness shell controls | Local source setup succeeds once; reused destination and wrong expected SHA reject with exit 1. Prior source receipt remains unchanged, and mismatch creates no destination. |
| Dependency environment | Offline requirements revalidation confirms existing isolated PyYAML 6.0.3; actual interpreter/version assertion passes. CI retains fresh venv creation and requirements installation. |
| Linux Python callers | Actual check block replay passes with the existing local venv and fresh Day 11 output paths; includes canonical Make, full normalizer, boundary/frozen/adversarial, API policy/differential/mutation/local-only and timing fixtures. Catalog regression runs separately with its own retained log. |
| External fixtures | Existing stdlib self-test, 67 validator groups and 19 pilot-wrapper groups pass without external collection. |
| C owner wiring | Source-list consistency and CG/MINRES registration/discovery guards pass. Six Make dry expansions cover 32/64-bit test/UBSan/ASan inclusion and flags; built-owner CMake CG/MINRES discovery passes at both widths in unchanged existing native caches. |
| Neighboring workflow guards | Selected-comparison, PowerShell ownership/portable parsing and Unix installed-route harness pass; no MSVC execution inferred. |
| Preservation | Day 10 C/header/normalizer/frozen-fixture hashes and all 289 retained Day 10 receipt hashes remain unchanged. |
| Whitespace | `git diff --check` passes. |

The first full catalog run caught a new guard's fixed workflow filename, which rejected a valid coordinated workflow rename. The guard now resolves Linux ownership through the registry; the initial failing receipt is retained separately and final restored-rename controls pass. A later ordering regression hid the established disabled/failure rule; Linux checks now run after per-route validation, preserving the original diagnostic expectations. Missing ownership jobs/steps and invalid duration values produce named rejection rules rather than uncaught lookup/conversion errors. The mutation harness now restores in `finally`, including an assertion failure, and the missing Make test-owner case expects its established earlier CTest rule. A paired-timing fixture required disposable Git worktree access blocked by the local sandbox; its permission-scoped rerun passes without modifying this branch. Initial failed receipts remain separate from successful reruns.

No C/header changed today. Full C format/lint/test and sanitizer runtimes were not repeated; Day 5's full results remain historical. Make expansion is static wiring evidence, and existing CMake discovery is native macOS registration evidence, not Linux GCC execution. Local replay may refresh ordinary canonical output but does not rewrite copied historical bundles.

### Deliverables and handoff

- [Linux wiring, dependency, source and receipt contract](artifacts/day11-linux-ci-wiring.md).
- Linux leaf: `scripts/ci_suite_linux.py`, invoked by the existing execution checker; omission controls remain owned by `tests/test_ci_suite_catalog.py`.
- [Final verification and retained receipt hashes](artifacts/day11-verification.json), with raw local receipts under ignored `build/sprint232-day11-evidence/`.

Day 12: reconcile macOS CI and portable owners against the declared inventory. Exact final-source hosted checks and native platform execution remain later gates. Static wiring does not promote performance, external numerical or release evidence; R21-06/10 stays open.


## Day 12 — Wire macOS CI and Reconcile Portable Owners

**Date:** 2026-12-19

**Status:** Complete locally on `sprint-232`. The source/workflow tree remains uncommitted, based on `4a726b9d`. Static execution contracts and native Apple Clang focused results are verified; exact final-source hosted and native MSVC acceptance remain separate gates.

### Work completed

- Added all shared Linux required Python/Make callers to the existing enforced Apple Clang suite step under the pinned venv. Normalizer/boundary/frozen/adversarial, catalog, API coverage/routing/policy/differential/mutation/local-only, claim, selected-workflow, timing and external-evidence fixtures now have explicit Apple Clang routes. The canonical Make caller retains its stdlib entry point; no dependency was added.
- Added exact candidate checkout/HEAD comparison, fresh source-bound compact reports and failure-only run/attempt artifacts before cleanup. The macOS job is bounded at 90 minutes and the Apple Clang suite step at 30. Homebrew GCC remains supplemental C coverage with its original matrix choices; installed-consumer jobs remain separate contracts.
- Added a portable contract leaf that requires shared Apple Clang declarations even if both a caller and its declaration disappear. It checks selected matrix/source/receipt boundaries, the unconditional portable CMake test owner and Windows built-owner discovery. Coordinated shared-suite additions now update both Linux and macOS callers/declarations.
- Strengthened the full reviewed Windows MSVC Release discovery step with an explicit built `cg_contract` label check and immediate native failure guard. The existing full identity inventory and selected 32/64 focused jobs remain intact. No Windows Make or pkg-config execution parity is claimed.
- Reconciled all named jobs, matrix cells, artifact uploads and installed-consumer surfaces in the registry. Observed totals are five workflows, 31 jobs, 30 suites and 87 required routes; Linux/macOS each have 36 routes represented by 27 distinct invocations. These are observations, not acceptance totals.
- Updated the maintainer guide with current implementation/test/normalizer/CI owners, pinned-environment setup, focused reproduction commands, scope/exclusions and historical-versus-current-source evidence meaning. Updated the catalog guide and completeness implementation map.

### Verification performed

| Check | Final result |
| --- | --- |
| Catalog/static contracts | All 87 required routes pass; hosted execution remains false. |
| Catalog regressions | All 26 groups pass, including 27 Linux and 27 macOS omission/restoration controls, paired caller/declaration removal, dependency/matrix and Windows exclusion mutations. Initial targeted three-group portable controls also pass. |
| CLI/source/freshness controls | Omitted and echo-only macOS callers return exit 1 with the intended command rule and no passing decision file; restored control returns zero. Local source setup rejects destination reuse and wrong expected SHA without changing the original receipt. |
| Native Make CG gates | Fresh isolated Make trees pass `cg-contract-gate` with Apple Clang at 32 and 64 bits. Existing mutex-disabled thread cases retain their explicit conditional skip. |
| Native CMake CG owners | Three owners build, built-owner discovery passes, and all three CG aliases execute successfully at each width in existing native caches with unchanged C inputs. |
| macOS Python caller replay | Full shared step passes with the verified existing pinned venv and fresh Day 12 outputs; catalog tests run separately. Paired timing fixtures pass all 18 groups with disposable-worktree access, without collecting timing evidence. |
| Windows/installed guards | Selected-comparison, installed-route registration, Unix/Windows installed-route harnesses and existing PowerShell ownership/mutation guard pass. All 12 owned snippets plus the modified full Windows consumer-discovery block parse portably; no MSVC execution inferred. |
| Documentation | `make docs-check` generates ignored local API pages and passes coverage; `make support-docs-guard` passes. No generated API artifacts are published or retained as release evidence. |
| Preservation | Day 11 C/header/normalizer/frozen-fixture hashes and all 74 retained Day 11 receipts remain unchanged. No frozen expected outputs are recaptured. |
| Whitespace | `git diff --check` passes. |

Local dependency setup revalidates the existing isolated Python 3.14.5/PyYAML 6.0.3 environment offline; CI retains fresh venv creation and requirements installation. Native results are on this macOS/Apple Clang machine. The full Windows reviewed consumer job remains idx32, while its focused/selected configurations explicitly cover both widths; this is not a full-library, all-platform 64-bit support promotion.

No C/header changed today, so full C format/lint/test and sanitizer runs were not repeated. Day 5 full results and earlier installed-consumer evidence remain historical. Day 12 supplies new focused native CG results and current wiring/guard proof, not broad numerical/performance/release acceptance.

### Deliverables and handoff

- [Portable CI ownership and lane reconciliation](artifacts/day12-portable-ci-ownership.md).
- Updated `docs/maintainer_guide.md`, current catalog guide and completeness map.
- Portable execution leaf: `scripts/ci_suite_portable.py`; controls remain owned by `tests/test_ci_suite_catalog.py`.
- [Final source identities and receipt hashes](artifacts/day12-verification.json), with raw local evidence under ignored `build/sprint232-day12-evidence/`.

Day 13: run integrated quality, Make/CMake parity, both-width compatibility, supported focused sanitizers, frozen tool contracts and documentation gates. Exact final-source hosted closure remains separate; R21-06/10 stays open.


## Day 13 — Run Integrated Quality and Compatibility Gates

**Date:** 2026-12-19

**Status:** Complete locally. Required direct and reviewed quality gates, focused matrices and post-repair helper checks pass for the hashed inputs. The working tree remains uncommitted on `sprint-232`, based on `4a726b9d`; exact final-source hosted acceptance remains separate.

### Work completed

- Ran the required `make format && make lint && make test` sequence in a fresh ordinary Make tree with an independent writable temporary root. Formatting changes no maintained C/header content; all 63 executable owner identities match declarations and pass. Actual reviewed Make/CMake aggregate commands are also executed rather than inferred from discovery totals.
- Built fresh idx64 CMake focused owners and executed all 14 selected raw/alias tests. Fresh ordinary CMake parity covers the default width; full built-owner discovery is compared by identity. This is selected idx64 coverage, not a full-library idx64 promotion.
- Ran five LLVM ASan/UBSan owner tests at each width with leak detection enabled, plus idx32 LLVM TSan CG/thread owners. All selected tests pass. Intentional leak and data-race controls verify detector operation with expected exits 23 and 66, distinct from successful project tests. Existing OpenMP/mutex-disabled branches remain conditional skips.
- Collected fresh Make/CMake installed packages at both widths: six maintained route observations and 26 package-negative checks. Added six installed-only CG consumer cells using pkg-config and CMake imported targets; all four moved public entry points, including explicit handle preparation, link and run correctly. Link traces select the intended installed archives; installed files remain unchanged.
- Replayed the affected pinned-environment Python matrix, full catalog mutations, frozen and adversarial contracts, external/timing fixtures, local-only policy and documentation guards. There is no external numerical collection, timing acceptance or generated API publication.
- Rechecked all 118 legacy test bodies and registrations against the pinned migration source; each also appears as a passing case exactly once in its intended full-Make owner. All 18 public headers remain byte-identical. Both-width native static symbol/layout observations match the baseline, with only the documented new private helper global.
- Audited all five moved implementation bodies, accounting narrowly for two calls through the unchanged pre-existing defaults accessor; all other tokens match. All 68 normalizer definitions, including the error class, match their recorded AST owners. Added a reproducible ownership audit with a pinned Git baseline and fresh output requirement.
- Compared actual retained source/canonical inputs with the pre-extraction normalizer: the 114-row source index round-trips exactly, both old/current CLI runs agree on status/stderr/TSV bytes, and five normalized benchmark-family rows match. Seven historical input hashes remain unchanged; compatibility does not renew their freshness acceptance.

### Repaired inherited isolation defect

The LDLT native-parity helper hardcoded `build/test_ldlt_csc`, even when the reviewed Make wrapper received another `BUILDDIR`. Its complete current owner already passed in the isolated full suite, but this extra helper could validate an unrelated default binary. The regression reproduces that false positive with a successful default and failing selected owner.

The Python runner now builds and executes the configured owner, preserving `build` as the default. Existing helper-guard execution adds real-process default, relative and absolute failing/restored selection controls. The actual isolated binary satisfies the unchanged 13-marker and 100-test/3556-assertion contract, and the complete helper guard is rerun after repair. No numerical C/header, baseline summary or dependency changes. This remains a separately maintained Unix reviewed-Make guard, without a new Windows Make claim or a new Sprint 232 suite family.

### Verification performed

| Check | Local result |
| --- | --- |
| Required Make sequence | Format, lint and all 63 unique executable owners pass. |
| Actual reviewed Make aggregate | Passes; changed Python helper and complete helper suite are checked again after repair. |
| Actual reviewed CMake aggregate | All 70 declared identities are built and all 70 tests pass. |
| Focused idx64 | All 14 selected tests pass with built CG/MINRES owner discovery. |
| Sanitizers | ASan/UBSan/leaks: five owners per width pass. TSan idx32: two owners pass. Positive detector controls reject the intentional violations. |
| Installed consumers | Maintained six-consumer/26-negative matrix and six CG-specific consumer cells pass. |
| Python contracts | Full 26-group catalog suite, 27 Linux and 27 macOS omission/restoration controls, frozen 18-case/11-signature compatibility, normalizer/boundary/adversarial and neighboring fixtures pass. |
| Docs/workflow guards | API coverage and freshness, support docs, portable PowerShell, selected-workflow and installed-route guards pass. |
| Source/output audits | 118 legacy bodies and runtime case ownership, five implementation bodies, 18 public headers, both-width native layout/symbol sets and 68 normalizer definition owners pass; retained old/current CLI output equivalence passes. |
| Preservation | No maintained C/header content changes; prior Day 12 receipts and frozen expected outputs are retained. |

Early audit attempts incorrectly assumed identical direct defaults references and omitted the error class; the final audit checks the documented accessor adaptation and all definition kinds. The initial API freshness invocation lacked its pinned interpreter and correctly failed; the environment-corrected command passes unchanged policy. The installed-CG probe was corrected to use the documented installed include namespace. The intentional TSan control uses explicit non-aborting exit behavior on Darwin. These attempts remain distinct from final accepted receipts; no frozen expectation was weakened.

### Deliverables and handoff

- [Integrated gate matrix and interpretation](artifacts/day13-integrated-quality.md).
- [Reproducible pinned ownership audit](artifacts/day13-audit-ownership.py).
- [Remaining-discrepancy ledger](artifacts/day13-discrepancy-ledger.json) and [final source/receipt verification](artifacts/day13-verification.json).
- Raw local receipts under ignored `build/sprint232-day13-evidence/`; all native results are host-local and source-hash bound.

Day 14: reconcile the final candidate, exact-head hosted Linux/macOS and affected native Windows results, retained source-bound receipts and selected R21-06/10 closure. Missing hosted/native facilities remain pending rather than inferred from local tests. No release, timing or external-evidence acceptance is granted here.


## Day 14 — Reconcile the Candidate and Prepare the Closure Handoff

**Date:** 2026-12-19

**Status:** Local qualification and handoff complete; Sprint 232 acceptance and R21-06/10 closure remain pending exact published-candidate hosted evidence.

The [closure packet](artifacts/day14-closure-handoff.md), [finding map](artifacts/day14-finding-closure.json), [verification record](artifacts/day14-verification.json), [retrospective inputs](artifacts/day14-retrospective-inputs.md) and [PR handoff draft](artifacts/day14-pr-handoff.md) reconcile the selected seams without claiming project-wide decomposition or release acceptance.

The local candidate is `s232-sha256:aebf9281cbe26a0569fd1f176f44c9753eb8f99ff15577a927e19a8a2a0c6496`: 118 changed/new Git-visible inputs, no deletions, relative to pinned base `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`. Its manifest explicitly excludes closure narratives and Day 14 packet files; it is neither a published SHA nor a release archive. Eleven verifier controls cover matching/drifting inputs, added files, excluded notes, immutable commit snapshots and report reuse. Matching content never grants hosted acceptance.

All 303 Day 13 indexed source hashes and 419 raw receipts matched at reconciliation start. The omitted freeze/source-list bindings are explicitly repaired here: the Day 2 manifest and adapter are unchanged, all 20 fixture and 18 contract-input hashes match, and the current 50-source Make/CMake/manifest lists agree. Original Day 13 records remain intact. Numerical C/header, normalizer and CI behavior inputs are unchanged; heavy Day 13 C quality/parity/sanitizer proof is reused by verified identity. The maintainer-guide handoff paragraph changed and its affected documentation guards were replayed.

Fresh checks passed: eight compatibility groups; 18 frozen CLI cases; six adversarial groups with 41 observations; the ownership audit of five implementation definitions, 118 legacy test bodies, 18 public headers and 68 normalizer definitions; source-list parity; API-doc freshness, support and claim documentation guards; 12 owned PowerShell snippets; and 87 static CI routes. These are local observations, not hosted results.

Read-only `gh` queries returned no PR or workflow-run records for `sprint-232`. The [hosted matrix](artifacts/day14-hosted-matrix.json) lists 40 declared job/matrix cells, including 19 selected acceptance cells, all pending. Explicit-head focused jobs and default PR-merge consumer jobs retain their actual source semantics; a run's head SHA alone does not establish the compiled source. Publication, exact-source checks, raw artifact inspection and any independent acceptance remain future steps. Ignored local evidence must be supplied as bytes or independently reproduced.

No commit, push, PR creation, merge, release or performance acceptance was performed. The 14 daily ten-hour allocations total 140 estimated hours; these are not elapsed-time claims.


## Retrospective and publication preparation

The requested [Sprint 232 retrospective](RETROSPECTIVE.md) now records the six-item outcome, ownership changes, compatibility and local quality evidence, lessons and residual handoff in the established sprint format. All relative retrospective links, candidate identity, Day 14 packet/raw hashes and all 419 Day 13 receipt hashes were verified before publication. No tested behavior input changed; prior local C gates remain source-bound evidence rather than new executions. Publication is authorized separately from the Day 14 checkpoint above. The resulting commit and PR will identify the published snapshot; hosted checks, receipt inspection and R21-06/10 final acceptance remain pending.


## PR #257 review — Preserve allocation-failure execution coverage

**Date:** 2026-12-21

Fetched all pages of inline review comments, review summaries and PR conversation comments with `gh`. The two inline requests are `discussion_r4991263951` (the moved CG owner lost its CTest allocation label) and `discussion_r4991263966` (the maintained Make allocation gate omitted the moved owner).

- Added `iterative;allocation_failure` labels to the raw `test_cg_contract` CTest owner, retaining the existing labels on `test_iterative`. Focused CG aliases keep their existing selection semantics.
- Added the CG executable to both the prerequisites and execution recipe of `iterative-allocation-failure-gate`, preserving CG/GMRES/MINRES recovery coverage and failure propagation.
- Extended the already hosted CG registration guard to require both raw-owner labels and the Make gate's two prerequisites and executions. Three isolated missing-label/prerequisite/recipe mutations reject, and each restoration passes.

Fresh native checks pass: the Make allocation gate executes all 57 retained iterative cases and all 65 current CG cases; fresh idx32 and idx64 CMake builds each select the exact five allocation-failure identities and pass all five. Structured CTest discovery confirms the moved CG owner and both labels. The registration guard, full 26-group CI catalog suite and whitespace checks pass. Logs and discovery/control receipts are retained under ignored `build/pr257-review-1/`.

No C/header files changed in this revision, so the conditional full format/lint/test sequence is not repeated; the affected build/selection paths and Python guard are executed directly. The original Day 14 candidate manifest remains historical evidence for its recorded inputs. These build/guard edits require the new published commit's hosted checks; prior manifest matching and earlier hosted results are not relabeled as proof for this revision. R21-06/10 final acceptance remains pending.


## PR #257 follow-up — Exclude here-document input from CI execution proof

**Date:** 2026-12-21

Fetched every page of inline comments and review summaries and checked all review-thread states. The new here-document finding appears in review summary `6444671488`, without a new inline comment. The allocation label thread is resolved; the Make allocation-gate thread remains open despite the implemented and previously replied-to fix in `1402efd6`. That two-owner prerequisite/recipe is retained and its registration and runtime are checked again.

A real Bash reproduction prints a here-document containing a command but never executes that command. The old checker nevertheless counts it as an executable invocation. POSIX command extraction now removes here-document bodies before command matching and before joining command continuations. It handles ordinary/quoted delimiters, tab stripping, multiple documents and nested control-flow bodies. Unsupported operators/delimiters and unterminated documents reject. Actual invocations after a completed document remain available. Terminators are compared without stripping carriage returns from body data; unsupported carriage returns in command lines reject rather than changing shell interpretation.

The regression corpus exercises nine body variants, restored real invocations, quoted operator text/comments, malformed/unsupported inputs and a CR-bearing delimiter lookalike. Linux and Apple Clang workflow mutations replace a required suite invocation with quoted or tab-stripping here-document data; each rejects with `CI_EXEC_COMMAND`, and each restoration passes. The initial regression setup incorrectly assumed the Linux step name on macOS; selecting the unique step containing the declared invocation fixes that setup failure without weakening the checker.

Validation passes: the final full 28-test catalog suite, focused parser/platform controls, the live 87-route execution contract, CG registration guard, re-executed Make allocation gate (57 iterative and 65 CG cases), support-docs guard and whitespace checks. Real Bash controls confirm that ordinary and CR-bearing delimiter payloads remain inert. Final receipts are retained in ignored `build/pr257-heredoc-review/`; superseded attempts remain separate.

No C/header files changed, so the conditional full C format/lint/test sequence is not repeated. This revision changes the registry execution checker and requires its new published head's hosted checks; original Day 14 manifest/result identities remain historical. No broader shell interpretation, hosted acceptance or R21-06/10 closure is claimed.


## PR #257 follow-up — Execution, failure propagation and Linux coverage

**Date:** 2026-12-21

Fetched all pages of inline comments, reviews and PR conversation comments. Review summary `6445912903` reports new critical execution-validation gaps but has no associated inline comment. Both original allocation-failure threads are already resolved and have direct fix replies; no unrelated duplicate reply is posted to them.

Before repair, four isolated catalog mutations incorrectly report execution-contract success: a suite after `exec true`, a suite after `set -n`, disabled `errexit`, and removal of both a suite's Linux route and workflow caller while its macOS route remains. The retained pre-repair observations identify these false positives. Real-process controls independently show early exit/parse-only modes skipping a marker, disabled `errexit` concealing `false`, and Python help/CTest discovery exiting successfully without test execution.

The checker now admits only the maintained runner wrappers, executable names, safe shell-option changes and literal suite runtime arguments. It validates prerequisite wrappers too, normalizes executable words and leading environment assignments, rejects command/lookup overrides and unsupported dynamic expressions/control flow, and prohibits startup-hook, assertion-disabling and interpreter-resolution environment overrides (including case variants). POSIX branches reject. PowerShell permits only the maintained terminating source/native-exit guards and source-identity assignment; command interpolation, other assignments, block comments, here-strings and argument expressions reject. This deliberately tightens the supported language rather than guessing that arbitrary shell text executes safely.

Direct Python/shell suite arguments and CTest runtime options are checked independently of editable route strings. Coordinated workflow/declaration edits to use help, discovery or test exclusion cannot establish a runtime owner. The existing adversarial report destination remains an explicit supported argument. Shared CTest mutation fixtures update every corresponding declaration so rejection proves runtime semantics, rather than an unrelated missing-command mismatch.

An independent Linux baseline requires shared main-job callers, both focused CG/MINRES widths and the installed-route job. The Windows harness is the named Windows-only exception. Removing a declaration together with a caller, or dropping one focused width, does not redefine coverage. Reviewed workflow renames and properly registered new shared suites retain their existing positive controls.

Validation passes on the final checker: all 35 catalog groups, targeted parser/platform controls, the unchanged live 87-route catalog, CG registration guard, support-documentation guard, seven real-process controls and whitespace checks. Raw logs, pre-repair false positives and final source/receipt fingerprints are retained under ignored `build/pr257-execution-review/`. Intermediate setup/fixture corrections remain separate from the final run: the literal API-doc interpreter assignment is parsed as a command prefix, and shared CTest declarations are mutated consistently.

No C/header files changed, so the conditional full C format/lint/test sequence is not repeated. This is static execution-contract hardening, not new hosted acceptance. Original Day 14 candidate/results remain historical; the new published source still requires its hosted checks and retained-receipt inspection. R21-06/10 final acceptance, release and performance approval remain separate.


## PR #257 follow-up — Protect Make execution controls

**Date:** 2026-12-21

Fetched all pages of inline comments and reviews. Summary `6449546670` identifies the Make environment gap without a new inline thread; both original allocation-failure comments already have direct fix replies and are resolved.

Before repair, both the main Linux job and reviewed Make compile job can carry `MAKEFLAGS=-n` and still receive a successful static execution-contract result. Independent tiny Make controls confirm that `-n` exits zero without executing a recipe and `-i` exits zero after a recipe fails. Removing each override restores ordinary execution and failure propagation.

The shared protected-name policy now includes `MAKEFLAGS`, `MFLAGS`, `GNUMAKEFLAGS`, `MAKEFILES`, `MAKEOVERRIDES`, `MAKE`, `MAKELEVEL`, `MAKE_RESTARTS`, `MAKESHELL`, `SHELL` and `.SHELLFLAGS`, regardless of value. Workflow/job/step environment declarations are checked across all declared jobs, including the reviewed Make/CMake jobs without Python suite routes. Required callers and prerequisites reject protected shell bindings and exports, with consistent casing and literal treatment of dotted names.

Literal workflow-script bindings and multiline environment exports also reject. Required suite and reviewed Make jobs prohibit unresolved `GITHUB_ENV` mutation, covering computed Make-control names in setup steps. The existing unrelated canonical CPU metadata collectors remain accepted. This does not attempt to infer the behavior of arbitrary external programs or grant hosted execution acceptance.

Regression controls cover every protected name, case variants, shell assignment/export forms, Linux workflow/main/compile/CMake scopes, macOS job/Make-step scopes, routed script exports and both literal and computed setup exports. Each workflow mutation rejects and passes after restoration. Benign `TEST_MAKEFLAGS`, `XSHELLFLAGS` and ordinary configuration remain accepted. An initial fixture incorrectly expected a dotted name to be a valid POSIX inline assignment; that form is now tested through its valid environment-key channel, while all ordinary identifier prefixes retain their assignment checks.

The final full 38-group catalog suite, three focused regression groups, unchanged live 87-route catalog, CG registration guard, support-docs guard and whitespace checks pass. Raw receipts, pre-repair false positives, real Make failure/success controls and final source fingerprints are retained under ignored `build/pr257-make-env-review/`; superseded attempts remain separate.

No C/header files changed, so the conditional full C format/lint/test sequence is not repeated. Original Day 14 inputs/results remain historical. The new published head requires its own hosted results and receipt inspection; R21-06/10 final acceptance, release and performance approval remain separate.


## PR #257 follow-up — Shell-function imports and effective CMake lanes

**Date:** 2026-12-21

Fetched every page of inline comments and review summaries. Summary `6451095270` contains the two new findings without new inline comments; the two original allocation-failure threads already have direct fix replies and are resolved.

Both gaps reproduce before repair. The catalog accepts a `BASH_FUNC_python3%%` environment binding whose function exits the Bash step before the Python suite. A real child-shell control confirms zero exit with no suite marker; removing the binding restores ordinary execution. It also accepts an idx64 configure containing a later `-DSPARSE_IDX_BITS:STRING=32`. A small CMake project confirms that the later definition selects 32, and a restored single definition selects 64. These controls do not modify repository CMake/C sources or claim new numerical coverage.

Shell environment validation now reserves every `BASH_FUNC_` name regardless of suffix/value at workflow, job and step scope, and rejects literal legacy function initializers. Normalized inline bindings and function exports also reject. The modern `%%` encoding is demonstrated on the local shell; alternate encodings are conservatively prohibited rather than claimed to execute identically on every shell. Ordinary compiler configuration and unrelated environment data remain accepted.

Focused CMake proof now parses a bounded option vocabulary. Compact/separated cache definitions and supported types normalize to variable identity, so duplicates reject even with the same value. Configure source/build-tree, generator/architecture and build configuration/parallelism/target options are unique; unknown hooks and native passthroughs cannot establish a witness. The expected width comes independently from the matrix cell. Configuration must match the declared source/tree/compiler or generator and precede an owner build with the runtime configuration; a later configure requires a new build. Reordered overrides, alternate tree spellings and unrelated witnesses reject instead of being skipped by a prefix search. Valid unique typed/separated definitions still pass.

Verification passes on final inputs: all 44 catalog groups, six focused groups, the unchanged live 87-route catalog, CG registration, support-docs and whitespace checks. Mutation/restoration controls cover exported-function scopes, all three platform configure styles, typed/separated conflicting definitions, build configuration, reordered/late configuration and tree aliases. Independent real Bash/CMake controls qualify the failure and restored-success interpretations. Raw observations, logs and source fingerprints are retained under ignored `build/pr257-shell-cmake-review/`.

No C/header files changed; the conditional full C format/lint/test sequence is not repeated. Original Day 14 inputs/results remain historical, and this static qualification does not assert new hosted compiler execution. The published head still requires its hosted results and receipt inspection before final R21-06/10 acceptance or any release decision.

## PR #257 follow-up — Refresh the source-bound acceptance packet

**Date:** 2026-12-23

Inline comment `5019767757` identifies seven review-modified inputs that no longer match the original Day 14 candidate. The original manifest and machine qualification/finding/hosted-matrix records are preserved byte-for-byte. The unchanged verifier still accepts that historical manifest at original publication `254115d99f95745ff60935540832b9a00317bb98` and rejects it at review source `7f6adb7e7f1c3a2ec6da801870faf3eeb14166f0`.

The new `artifacts/day14-review-candidate.json` uses the same pinned base and exclusions. It binds 118 changed/new inputs with no deletions to content identifier `s232-sha256:b3feac75cf28c7f9201ed0465c0afda2525b514b7780b51bc561eb1658e8c779`. Eight inputs differ from the historical candidate: the seven reviewed inputs plus the maintainer guide's current acceptance pointers. The review handoff and qualification record distinguish fresh source qualification from historical full-library C proof. Current maintainer, retrospective and handoff instructions now select this follow-up manifest; old machine records remain explicitly historical.

Fresh checks pass: all 44 catalog regression groups (523.244 seconds), the live static catalog's 87 validated routes, CG gate registration, the actual Make allocation gate (57 iterative and 65 CG tests, including workspace-allocation recovery), and five allocation-failure CTests at each index width in distinct newly configured trees. API documentation freshness, support-docs and five external-claim documentation tests also pass. Seven unchanged-verifier CLI controls cover historical/current matches, stale snapshots, valid-fingerprint source tampering, output-reuse rejection and restored success. Source deltas and raw logs are retained under ignored `build/pr257-candidate-refresh/`; their hashes are recorded in `artifacts/day14-review-qualification.json`.

Only documentation and qualification artifacts change in this follow-up; no C/header files change, so the conditional full C format/lint/test sequence is not repeated. The new manifest identifies source content rather than its own publication SHA. After committing, compare the immutable publication with that manifest and retain the separate identity receipt. The historical hosted matrix remains a declaration inventory only: actual publication jobs and raw artifacts still require inspection. Hosted execution and sprint acceptance remain false, and R21-06/10 remain open.

## PR #257 follow-up — Exclude imported-target command traces

**Date:** 2026-12-23

Fetched every page of review comments and reviews. New inline comment `5036175909` reports that the Windows missing-archive classifier searches imported-target messages before removing command traces. An echoed imported-target error can therefore qualify an unrelated linker failure. The three earlier inline issues already have direct fix replies.

A new regression reproduces the false positive with five trace/echo prefixes. Trace filtering now precedes both the multiline imported-target search and the per-line linker/direct-missing-file searches. The regression accepts genuine multiline diagnostics, rejects trace-only output and traces followed by an unrelated library failure, and accepts a genuine diagnostic following a trace. The hosted receipt audit, which uses the same classifier, also explicitly tests the imported-target positive and echoed-error confounder.

Fresh checks pass: all ten Windows harness tests, eight Unix harness tests, six Sprint 232 adversarial groups, eight frozen compatibility groups, live static validation of 87 CI routes, and the support-docs guard. These local parser/audit checks do not claim native MSVC execution. No C/header files changed, so the conditional full C format/lint/test sequence is not repeated.

The current review manifest and qualification are refreshed for the two changed Python inputs, using the same base/exclusions and 119 input paths (the harness now also differs from the pinned base). The earlier review packet remains available at immutable commit `5677a4d60b3ed35872d4542e5ed43334c38cae47`; its unchanged CI/build checks retain their original identities. The new identity is `s232-sha256:138f11ec9d6b22574b713b8a1f773b2a6fdaffa7d32f00dcd3f454eec8681835`. The unchanged verifier accepts the prior packet at its own publication, rejects the new packet at that prior head, and accepts the restored current tree. Raw logs and controls are retained under ignored `build/pr257-archive-trace-review/` and hashed in the current qualification. The original Day 14 manifest remains untouched. Actual hosted results and raw artifacts still require independent inspection; sprint acceptance and R21-06/10 closure remain pending.
