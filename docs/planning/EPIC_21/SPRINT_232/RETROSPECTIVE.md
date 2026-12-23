# Sprint 232 Retrospective

**Sprint:** 232 - C And Evidence Tool Ownership with CI Inventory

**Duration:** 14 planned days on branch `sprint-232`, approximately 140 estimated hours.

**Status:** **Local implementation and qualification complete; hosted acceptance pending.**
The selected scalar-CG implementation/test seam and report-index normalizer have
bounded owners, preserved compatibility and passing local evidence. The declared
CI registry checks execution ownership rather than manual workflow counts.
R21-06 and R21-10 remain open until the published candidate's required hosted
results and retained receipts are inspected. This retrospective does not waive
those requirements or establish merge, release or performance acceptance.

## Source and Definition of Done

The [Epic 21 project plan](../PROJECT_PLAN.md), [sprint plan](PLAN.md) and
[working notes](WORKING_NOTES.md) define one bounded C implementation/test
extraction, one evidence-tool extraction and the affected CI inventory. Each
planned day is ten hours. The item allocation totals 140 hours; these are
estimates, not measured labor or elapsed calendar time.

The branch began at merged PR #256, commit
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`. The original Day 14 qualification bound
the implementation to historical content identifier
`s232-sha256:aebf9281cbe26a0569fd1f176f44c9753eb8f99ff15577a927e19a8a2a0c6496`.
The [historical candidate manifest](artifacts/day14-candidate.json) covers 118 changed/new
Git-visible inputs, with no deletions, relative to that pinned base. Unchanged
tracked content comes from the base. Explicit exclusions cover closure
narratives and Day 14 packet files; ignored runtime evidence is hashed separately.
This content identifier is not a published commit or release archive.

For current PR acceptance after the review fixes, use the
[review candidate manifest](artifacts/day14-review-candidate.json) and
[source-bound review qualification](artifacts/day14-review-qualification.json).
The [current review handoff](artifacts/day14-review-handoff.md) owns the runnable
acceptance instructions. The original manifest and machine records remain
historical; their earlier results are not relabeled as results for the review fixes.

The current publication commit must match the review manifest using the
[candidate verifier](artifacts/day14-verify-candidate.py). Its matching result
does not establish hosted execution. The [Day 14 handoff](artifacts/day14-closure-handoff.md),
[verification record](artifacts/day14-verification.json),
[finding map](artifacts/day14-finding-closure.json) and
[hosted matrix](artifacts/day14-hosted-matrix.json) preserve that distinction.
The original Day 14 GitHub observations preceded publication and reported no
branch PR/run records; they are historical observations, not assertions that
publication can never create those records.

Completion requires a single bounded implementation/test owner for the selected
C seam, independent invariants, unchanged public source/static compatibility,
Make/CMake parity and supported sanitizer proof. The normalizer must preserve
frozen accepted/rejected behavior and public outputs. Every affected suite must
have a checked execution owner and actual required hosted evidence. Local
success, declarations and documentation alone cannot satisfy the last condition.

| Item | Planned | Retrospective state |
| --- | ---: | --- |
| 232.1 Compatibility Freeze | 20 h | Locally qualified. Frozen public behavior, independent CG invariants, normalizer cases, diagnostic signatures, historical inputs and migration ownership precede extraction. |
| 232.2 C Ownership Extraction | 28 h | Locally qualified. Five scalar-CG definitions and 61 matching cases moved into named owners; 57 legacy cases retain their intended owner. Shared defaults and handle lifetime remain shared. |
| 232.3 Evidence Module Extraction | 26 h | Locally qualified. Parsing, validation, selection, row assembly, freshness and rendering have named modules, with compatible facade/import/CLI contracts and 68 reconciled definition digests. |
| 232.4 Inventory And Adversarial Contract | 26 h | Locally qualified. Thirty declared suites and 87 routes have bidirectional ownership checks, dependency/matrix enforcement and malformed/provenance/omission controls. |
| 232.5 CI Wiring | 20 h | Wiring qualified locally. Shared suites are registered in Linux and Apple Clang lanes with pinned dependencies; affected Windows discovery and publication scope are checked. Actual published-candidate execution remains pending. |
| 232.6 Quality Closure | 20 h | Required local quality, parity, supported sanitizers, installed consumers, Python contracts and docs checks pass. Final hosted checks and receipt inspection remain pending. |
| **Total** | **140 h** | **Selected local work qualified; Sprint 232 and R21-06/10 final acceptance remain open.** |

## What Went Well

1. **Compatibility was frozen before ownership changed.** The migration map
   names the five implementation definitions and all 118 legacy test bodies.
   Frozen CLI cases, diagnostic signatures and historical input hashes provide
   a reference independent of the extracted layout.
2. **The C change closes a concrete seam.** Scalar CG now lives in
   `src/sparse_cg_internal.c`, with `tests/test_cg_contract.c` as its focused
   executable owner. The original mixed-solver pair no longer defines that
   selected responsibility. Shared defaults, workspace and lifetime helpers
   were not copied into competing owners.
3. **Behavioral preservation has more than a textual witness.** Independent
   six-system invariants, finite residual checks, both-width native compatibility,
   installed-only consumers and runtime case ownership supplement the body and
   registration audit. A narrow defaults-accessor substitution is explicit.
4. **The normalizer kept a compatible entry point.** Extracted responsibilities
   retain the established facade and import surface. Frozen definition digests,
   rejection diagnostics and old/current output comparisons support a maintenance
   change without silently accepting new evidence semantics.
5. **Inventory now checks identities and executable ownership.** Declared
   suites are reconciled with discovered workflows, effective commands,
   dependencies and matrix widths. Omission/restoration controls show that a
   missing caller fails instead of merely changing an expected count.
6. **The compiler boundary stayed explicit.** Shared Python coverage uses the
   Linux and Apple Clang lanes; supplemental GCC and native MSVC/CMake consumers
   retain their respective roles. Default PR-merge jobs are not mislabeled as
   explicit-head source proof.
7. **Detectors and negative controls were qualified.** Intentional leak/race
   failures establish detector operation. Package rejection and restored-success
   cases remain distinct from harness failures or missing dependencies.
8. **Closeout separates source identity from acceptance.** The final candidate
   verifier rejects drift, added inputs, report reuse and wrong immutable
   snapshots while explicitly leaving hosted acceptance false.

## What Did Not Go Well

1. **Inherited test assumptions needed repair.** Existing count assumptions,
   workflow selection and helper behavior were not sufficient for a checked
   registry. The initial guard failure and subsequent repairs remain recorded
   rather than relabeled as first-attempt passes.
2. **A parity helper could validate the wrong build tree.** The LDLT native
   behavior runner hardcoded `build/test_ldlt_csc`, ignoring selected
   `BUILDDIR`. It now builds and executes the requested owner. A successful
   default binary cannot hide a failing relative or absolute selected path.
3. **Ownership auditing needed precise adaptation rules.** Initial checks
   assumed unchanged direct defaults references and omitted the error class.
   The final audit accounts narrowly for the unchanged accessor/initializer and
   all 68 definition kinds, rather than weakening the compatibility contract.
4. **Environment errors complicated evidence collection.** An initial API
   freshness invocation lacked its pinned interpreter; an installed CG probe
   used the wrong include namespace. Corrected invocations pass, with failed
   attempts retained separately from accepted receipts.
5. **The Day 13 hash index omitted indirect proof inputs.** Frozen fixtures,
   the replay adapter and source-list metadata required explicit reconciliation.
   Day 14 verifies the unchanged Day 2 manifest/adapter and all fixture/contract
   bindings, then replays affected checks without rewriting older records.
6. **Local breadth is not cross-platform execution.** No matching published
   Sprint 232 PR/head existed at the Day 14 checkpoint. Native MSVC and hosted
   Linux/macOS acceptance cannot be inferred from local parsing, declarations,
   hashes or earlier sprint results.
7. **Retained raw evidence is not automatically reviewable in a PR.** Ignored
   `build/` receipts are described and hashed, but their bytes must be preserved
   and supplied or their commands rerun independently. A hash listing is not
   independent artifact inspection.

## Final Local Metrics and Supported Claim

| Measure | Recorded result and boundary |
| --- | --- |
| C ownership | Five selected implementation definitions; 61 migrated and 57 retained cases; all 118 bodies and intended registrations reconciled |
| Observed owner sizes | Scalar implementation 462 lines; retained implementation 1,257; focused test 1,294; retained test 1,683; sizes are observations, not acceptance gates |
| Public compatibility | Eighteen unchanged public headers; both-width native static symbols/layouts; installed consumers exercise all four moved public CG entry points |
| Normalizer | Compatible 372-line facade/orchestrator; 68 reconciled definition digests; 18 frozen CLI cases and 11 diagnostic signatures |
| Real-input comparisons | Old/current status, stderr and TSV equivalence for the 114-row source index and five benchmark-family rows; seven historical input hashes preserved |
| Full local runtime/parity | Sixty-three Make executable owners and 70 built/executed CTest identities pass |
| Selected idx64 | Fourteen focused raw/alias CTest identities pass; full-library idx64 is not claimed |
| Supported sanitizers | ASan/UBSan/leaks: five owners per width; TSan: two idx32 owners; intentional violation controls exit 23 and 66 respectively |
| Installed proof | Six maintained route observations, 26 package-negative checks and six CG-specific installed consumer cells pass locally |
| Inventory | Thirty suites, five workflows, 31 declared jobs, 87 checked routes; 27 Linux and 27 macOS omission/restoration controls |
| Day 14 replay | Eight compatibility groups; 18 frozen cases; six adversarial groups with 41 observations; ownership, source-list, documentation and 12-snippet PowerShell guards pass |
| Receipt preservation | All 303 Day 13 indexed sources match at reconciliation start; all 419 raw receipts remain intact; later guide/notes changes are identified explicitly |
| Additional freeze bindings | Twenty fixture files and 18 contract inputs verified; adapter/manifest match Day 2; 50 library source identities agree |
| Candidate controls | Eleven matching/drift/report-reuse/immutable-snapshot observations; content matching never grants hosted acceptance |
| Hosted acceptance | Forty declared job/matrix cells enumerated; 19 selected acceptance cells pending at the publication handoff |

The supported claim is: **“Sprint 232 gives the selected scalar-CG and
report-index responsibilities named maintenance owners, preserves their frozen
local compatibility contracts, and statically enforces affected CI execution
ownership, with required local qualification recorded against identified inputs.”**

This does not close every oversized source/tool, prove arbitrary YAML or shell
interpretation, establish full-library/all-platform idx64, exercise every optional
backend/OpenMP/mutex branch, establish shared/dynamic ABI, or grant performance,
external-solver, ranking or release claims. Existing timing and merge policies
remain in force.

## Daily Evidence

- [Day 1 ownership and compatibility inventory](artifacts/day1-ownership-and-compatibility-inventory.md)
- [Day 2 compatibility freeze](artifacts/day2-compatibility-freeze.md)
- [Day 3 C implementation extraction](artifacts/day3-c-implementation-extraction.md)
- [Day 4 focused CG test ownership](artifacts/day4-focused-cg-test-ownership.md)
- [Day 5 C closure and tool boundary](artifacts/day5-c-closure-and-tool-boundary.md)
- [Day 6 parser extraction](artifacts/day6-input-parser-extraction.md)
- [Day 7 validation/rendering extraction](artifacts/day7-validation-and-rendering-extraction.md)
- [Day 8 tool closure and inventory](artifacts/day8-tool-closure-and-ci-inventory.md)
- [Day 9 execution contract](artifacts/day9-ci-execution-contract.md)
- [Day 10 adversarial contracts](artifacts/day10-adversarial-contracts.md)
- [Day 11 Linux wiring](artifacts/day11-linux-ci-wiring.md)
- [Day 12 portable ownership](artifacts/day12-portable-ci-ownership.md)
- [Day 13 integrated quality](artifacts/day13-integrated-quality.md)
  and [discrepancy ledger](artifacts/day13-discrepancy-ledger.json)
- [Day 14 source-bound handoff](artifacts/day14-closure-handoff.md)
  and [finding map](artifacts/day14-finding-closure.json)

## Actions and Residual Handoff

1. Compare the immutable publication snapshot with the
   [current review candidate manifest](artifacts/day14-review-candidate.json) and
   retain the resulting identity report separately from execution proof.
2. Reconcile the published candidate's 19 selected hosted cells with the
   declared matrix. Inspect actual source checkout, compiler, width, test
   execution, run/attempt and scoped raw receipt contents. Keep PR-merge
   consumer results distinct from explicit-head jobs.
3. Preserve and inspect raw evidence or reproduce the local commands. Refresh
   affected proof after implementation, build, fixture, dependency or registration
   changes; do not recycle older URLs as proof of new source.
4. Resolve R21-06/10 final selected-scope acceptance only after those checks.
   Any new failing gate remains a repair task, not grounds for loosening frozen
   diagnostics, skipping an owner or claiming the sprint is closed.
5. Carry the freeze-first ownership maps, independent invariants and declared
   execution registry into future maintenance. Broader decomposition, capability
   promotion and release decisions remain separate work.

This retrospective prepares the publication/review handoff. It records completed
local work and outstanding acceptance rather than presenting pending hosted
evidence as a completed result.
