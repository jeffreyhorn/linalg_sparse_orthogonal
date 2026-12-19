# Sprint 231 Working Notes

## Scope and evidence discipline

Use [PLAN.md](PLAN.md) and the Sprint 231 section of [Epic 21](../PROJECT_PLAN.md). Close one named Matrix Market -> CSC -> direct solve -> installed static-consumer route. Moderate actual matrices establish execution with 64-bit types; bounded synthetic cases establish rejection arithmetic. Neither establishes arbitrary huge-matrix or all-algorithm support.

Record source identity and distinguish local execution, source inspection, and hosted evidence. Preserve existing package compatibility and public ABI. Do not mark later days or R21-05 complete from component-only tests.

## Current sprint status

All 14 planned days and items 231.1–231.6 are complete in the selected scope.
R21-05 is technically closed on candidate
`13020130b0a7fb0a9741c9148ce157f1ecbae070`; see the
[Day 14 final packet](artifacts/day14-final-verification-and-handoff.md).
Earlier daily results below remain historical, including their then-open
requirements. The [retrospective](RETROSPECTIVE.md) now accompanies the closeout
packet. PR #256 is the single Sprint 231 review vehicle; its publication head
needs its own CI. Independent human review and merge/release approval remain
separate actions.

**PR #256 review follow-up (2026-12-17):** The parser and parity comparator
repairs described below change tested runtime/evidence inputs. Earlier candidate
acceptance packets remain historical; they do not certify this later review-fix
head. Its hosted checks must refresh before merge.

## Day 1 — Inventory the Input-to-Solve Route

**Date:** 2026-12-16

**Status:** Complete: implementation/test ownership, representation and arithmetic inventory, known gaps, and fresh local baselines recorded. No production implementation changes.

**Source baseline:** `0c537c86642c69936241ae70c84055b84a1ee591`, merged PR #255, on branch `sprint-231`.

### Work completed

- Traced parser construction, public CSC export/reconstruction, forced CSC Cholesky dispatch, symbolic analysis, factor storage/elimination, factor writeback, solve, and cleanup.
- Identified a public installed-consumer-compatible route using `sparse_from_csc` as the bridge between `SparseCsc` and the `SparseMatrix` factor API. Internal `CholCsc` is a distinct representation; the solve must consume the reconstructed matrix.
- Audited index text conversion, symmetry expansion, checked allocations, raw CSC byte products, signed pointer-length additions, symbolic prefix sums, panel workspaces, solve vectors, optional permutation allocation, and external dense `int` boundaries.
- Recorded the older heuristic converter's hard-coded `INT32_MAX` limit separately from the symbolic converter used by public forced-CSC dispatch.
- Inventoried Make/CMake component tests, installed package scripts, allocation-hook limits, and hosted Linux/macOS/Windows scope. Existing 64-bit component tests do not prove the complete connected route.

### Verification performed

Fresh CMake Release builds at 32 and 64 bits on Darwin x86_64 / Apple Clang 17.0.0, CMake 4.4.4. Built and ran `test_idx_width`, `test_idx_width_functional`, `test_sparse_io`, `test_csr`, and `test_chol_csc` in each build.

- 32-bit: 5/5 CTest executables passed; typedef/header/archive identity 32/32/32.
- 64-bit: 5/5 CTest executables passed; typedef/header/archive identity 64/64/64.
- Framework case counts: width-functional 5, I/O 26, CSR/CSC 19, CSC Cholesky 92, with zero failures/skips at both widths. The standalone width executable separately passed its identity check.
- Commands, compiler flags, assertion counts, retained log hashes, fixture identities, and local evidence locations are recorded in the [Day 1 artifact](artifacts/day1-route-and-index-inventory.md).
- Documentation-only additions do not require the full C format/lint/test chain. Full-suite, sanitizer, package, and hosted acceptance are not claimed from this selected baseline.
- The successful baseline builds retain existing compiler warnings, including float-to-double promotions; no warning-free quality claim is made.

### Findings carried forward

1. Matrix Market numeric tokens are scanned directly into `idx_t`; oversized text needs an explicit range-validation contract and bounded regression.
2. CSC export and internal factor allocation evaluate signed `dimension + 1` before casting; several raw byte products require guard review.
3. CSC validation traverses pointer arrays before proving impossible count/byte sizes; future boundary tests must stop before accessing tiny synthetic buffers.
4. Shared allocation failure hooks do not intercept every raw allocation, so lifecycle claims must identify the actual exercised sites.
5. Installed examples currently solve inserted matrices with LU; the proposed route and both-width Windows package coverage remain future work.

### Day 1 completion criteria

- [x] Every selected public stage and transitive representation has an implementation and test-module owner.
- [x] Parsed-data flow into the selected backend and the required CSC reconstruction bridge are documented.
- [x] Index/count conversions, allocation boundaries, restrictions, and proof candidates are recorded.
- [x] Fresh local component baselines establish configured, header, typedef, and archive widths at both widths.
- [x] Known gaps and reproducible commands are retained without extending the evidence claim.

**Next:** Day 2 freezes the exact call sequence, formats, statuses, independent numerical oracle, bounded negative matrix, installed consumers, and platform acceptance requirements. R21-05 remains open.

## Day 2 — Freeze the Route and Acceptance Contract

**Date:** 2026-12-16

**Status:** Complete: `s231-route-v1` specification and its minimum 38-case acceptance matrix are frozen for implementation. Execution acceptance and R21-05 remain open.

**Source reviewed:** `0c537c86642c69936241ae70c84055b84a1ee591`; only Sprint 231 documentation has changed over this source.

### Work completed

- Froze width preflight -> Matrix Market load -> public CSC export -> diagnostic reconstruction -> forced symbolic CSC Cholesky -> public solve -> independent verification. The original loaded matrix and CSC are released before factorization to make the reconstruction data dependency explicit.
- Fixed route settings to no reordering, built-in dense kernel, and NULL callbacks. Acceptance requires completed successful factor/solve statuses as well as CSC selection telemetry.
- Defined selected real/integer/pattern input cases, symmetry expansion, unsorted records, last-write duplicate reduction, final-zero removal, and format/backend/algorithm exclusions.
- Separated parse/index-range errors, invalid compressed structures, unrepresentable storage arithmetic, deliberate allocation failures, factor failures, and solve failures. Identified target repairs separately from current behavior, including zero-dimension parse classification and pre-traversal storage guards.
- Specified independent 4x4 sparse/dense, 64x64 tridiagonal, identity-pattern, zero-RHS, and finite non-SPD/shape controls. Structural comparisons are exact; numerical comparisons require finite values and absolute-plus-relative forward/backward bounds that permit accumulation-order differences near zero.
- Defined bounded metadata tests and allocation-site witnesses without huge allocation attempts; helper-only evidence cannot substitute for public route or package execution.
- Froze both-width local/hosted and installed-static consumer requirements for Linux GCC, macOS Apple Clang, and the Windows MSVC CMake subset, including missing-archive and opposite-width negatives. Missing platform observations leave requirements open.
- Defined observation fields covering source/build/width identity, fixture bytes, statuses, independent diagnostics, failure site/retry, installed discovery, and retained logs/hashes.

### Artifacts

- [Route and acceptance contract](artifacts/day2-route-and-acceptance-contract.md)
- [Minimum route case matrix](artifacts/day2-route-case-matrix.tsv): 38 unique cases, all marked `planned`.

### Verification performed

- Checked all TSV fields, case ID uniqueness, width values, category coverage, and planned execution dispositions.
- Verified mathematical fixture RHS values, sparse CSC arrays, SPD properties using exact rational LDL pivots, and the 190-entry tridiagonal pattern independently of production code.
- Verified contract-relative links and reviewed status/output rules against maintained public declarations and implementation flow.
- Documentation only; no C/header changes and no repeated full quality run. No new route, installed consumer, sanitizer, or hosted execution is represented as passed.

### Day 2 completion criteria

- [x] One exact connected public route and its backend/ownership settings are fixed.
- [x] Selected input and duplicate/symmetry/zero semantics are specified.
- [x] Terminal statuses, ownership guarantees, cleanup/retry, and error-class distinctions are decidable.
- [x] Numerical/structural expectations are independent, finite-aware, and scale-qualified.
- [x] Positive/negative cases, installed matrices, named platform owners, and evidence schema are defined.

**Next:** Day 3 adds bounded parser/metadata regressions from the frozen matrix, records current discrepancies, and avoids impossible allocations. Implementation of the remaining route and package cases stays with their planned days.

## Day 3 — Add Bounded Parser and Metadata Negatives

**Date:** 2026-12-16

**Status:** Complete, including both-width focused checks and the full required C quality sequence. Parser repairs were brought forward to keep the new regressions passing.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus the uncommitted Day 3 implementation/test changes; source file hashes and retained log hashes are in the artifact.

### Work completed

- Added `test_mm_metadata_helpers.h` to the maintained I/O owner, with three test groups covering malformed metadata, text/index boundaries, and checked count/storage arithmetic. The final corpus performs 49 bounded negative loads and a valid retry after each.
- Exercised both dimensions, declared count, and each coordinate with 32-bit limits, 64-bit limits, one-past-limit text, and a 100-digit token. Added header-only/comment-only, truncated, negative/zero, out-of-shape, lexical-suffix, and overlong-coordinate controls.
- Verified NULL error publication using a real sentinel object, cleanup/retry, and the state of a specific shared allocation hook with a freed one-byte probe. Huge representable metadata is stopped by arithmetic guards or deliberate checked-allocation failure before enormous storage is allocated.
- Tested checked unsigned addition, multiplication, pointer/index/value byte counts, symmetry expansion, and size-to-index boundaries independently. These helper checks do not substitute for later CSC API guards.
- Registered a 120-second CTest timeout and explicit Make helper-header dependencies without adding a new test executable or changing inventory counts.
- Captured pre-repair failures: zero dimensions returned allocation errors at both widths; some out-of-range 64-bit tokens reached allocation handling. Corrected an initial harness expectation because `INT64_MAX` row-header bytes already reject before the hook.
- Brought the minimal parser repair forward from Day 4: checked decimal index accumulation, bounded full coordinate tokens, explicit missing/nonpositive dimension rejection, and public error-class documentation. Existing CSC allocation/arithmetic repair remains Day 4 scope.

### Artifacts and focused verification

- [Day 3 corpus, discrepancy report, and bounded execution strategy](artifacts/day3-bounded-metadata-regressions.md).
- Both widths: I/O owner passes 29 test groups and 1,077 assertions, zero failures/skips; CTest applies the 120-second timeout.
- Both widths: all five selected CTest executables pass with matching typedef/header/archive width identity. These are local Apple Clang observations, not new hosted or installed-route evidence.
- `make format && make lint && make test` passed (exit 0), including strict compilation, clang-tidy, cppcheck, and the full default 32-bit Make runtime suite. Log hash is retained in the Day 3 artifact. `git diff --check` passed.

### Day 3 completion criteria

- [x] Small parser/metadata corpus covers selected malformed/index-range boundaries and records initial discrepancies.
- [x] Size arithmetic is exercised without signed overflow in the test itself or an impossible allocation.
- [x] Representable-but-impractical cases stop through explicit guarded/hook paths with cleanup/retry witnesses.
- [x] Error output state, actual status, and applicable hook behavior are retained at both widths.

**Next:** Day 4 audits and repairs CSC export/reconstruction and factor pointer-length/byte arithmetic, while retaining these parser regressions. The complete numerical route and R21-05 acceptance remain open.

## Day 4 — Repair Checked Arithmetic and CSC Boundaries

**Date:** 2026-12-16

**Status:** Complete; final combined Day 4/5 focused, sanitizer, and full C quality checks passed.

### Work completed

- Repaired public CSC pointer/count/byte preflight and checked partial allocations; bounded scatter writes by declared `nnz` and checked final count and row bounds.
- Added pre-traversal CSC storage checks, adjacent-pointer validation without a signed terminal-loop increment, and sorted-row checking without an empty-column `start+1` overflow.
- Repaired internal factor pointer lengths, capacity/growth storage checks, and symbolic pointer-copy sizing; used checked helpers for public solve vectors.
- Added four CSC-boundary groups and three factor-boundary groups in new owner-specific helper headers. Registered Make dependencies and 120-second CTest timeouts without changing executable counts.
- Covered impossible idx64 metadata with early rejection, representable idx32 pointer length through bounded shell failure, small malformed pointer/row arrays, export/reconstruction partial failures, factor allocation failures, and transactional grow/retry.
- Recorded symbolic prefix/scatter and panel/workspace reasoning, plus explicit CSR/heuristic/external-backend exclusions in the [Day 4 audit](artifacts/day4-csc-arithmetic-and-cleanup.md).

### Verification

- Initial Day 4 regular checks passed all three affected owners at both widths: I/O 29 groups, CSR/CSC 23, CSC Cholesky 95.
- Initial concurrent sanitizer runs interfered through shared `tf_tmp` filenames; reruns with distinct temporary directories passed all three owners at both widths. No ASan/UBSan memory or undefined-behavior diagnostic was observed. Leak detection is disabled on this host and no leak-detector claim is made.
- Final combined Day 4/5 verification and source/log hashes are retained in the Day 5 artifact.

### Day 4 completion criteria

- [x] Selected allocation lengths/bytes and export offsets are checked before use; remaining valid-route invariants are documented.
- [x] Both widths reject applicable malformed/impossible inputs with qualified status and NULL output checks.
- [x] Partial allocation and growth failure paths have cleanup/retry regressions.

## Day 5 — Close Failure Paths and Seed the Numerical Oracle

**Date:** 2026-12-16

**Status:** Complete within the documented selected-route and intercepted-allocation scope; the numerical fixture/oracle is ready for Day 6.

### Work completed

- Reviewed the bounded metadata/CSC corpus and allocation-hook reachability, including the distinction between helper-only proof and public-array rejection. No OOM or impossible allocation is used.
- Added a forced-CSC factor allocation sweep with a 128-attempt bound. At both widths, budgets 0–34 fail with ALLOC and budget 35 succeeds; each failure is followed by a successful fresh factor/solve.
- Tested public solve workspace failure before output writes and successful reuse of the same valid factor after resetting the hook.
- Added the deterministic `s231_spd_sparse_4.mtx` fixture and `test_idx_route_oracle_helpers.h` with independent constants, finite-aware long-double residual/forward bounds, and mutation controls.
- Registered the oracle seed in the maintained CSR/CSC owner and added its Make header prerequisite. Verified fixture bytes/RHS/SPD independently with exact Python/Fraction arithmetic.
- Documented the 35-position sweep's fixed small-matrix scope and remaining raw/slab/panel injection limits; the full connected numerical route remains Day 6 work.

### Artifacts and verification

- [Day 5 failure closure and oracle seed](artifacts/day5-failure-closure-and-oracle-seed.md), including fixture identity, numerical bounds, coverage limits, and final log references.
- Regular both-width focused checks pass: I/O 29 groups, CSR/CSC 24, CSC Cholesky 96; zero failures/skips.
- Final both-width ASan+UBSan focused checks pass with isolated temporary directories and leak detection disabled.
- Freshly relinked identity executables report typedef/header/archive 32/32/32 and 64/64/64.
- Full C quality passed: formatting, strict compilation, clang-tidy, cppcheck, and the default 32-bit full Make test suite. The final log includes the Day 5 oracle and failure sweep. Final `make format-check` and `git diff --check` passed. Source/log hashes and reproduction commands are retained in the Day 5 artifact.

### Day 5 completion criteria

- [x] Selected negative/failure coverage has status, cleanup, bounded allocation, and retry witnesses, with exclusions stated.
- [x] Mathematical fixture and RHS expectations are independent of production numerical kernels.
- [x] Residual authority explicitly rejects NaN/Inf and wrong solutions while allowing harmless near-zero rounding differences.
- [x] Source/fixture/evidence identity and verification scope are documented.

**Next:** Day 6 connects Matrix Market loading, checked CSC export/reconstruction, forced symbolic CSC factorization, and public solve into the same independent numerical test. Installed and hosted route acceptance and R21-05 remain open.

## Day 6 — Implement the Connected Numerical Route Test

**Date:** 2026-12-16

**Status:** Complete; connected positive and mutation controls pass through both-width CMake, fresh 64-bit CMake, dedicated 64-bit Make, both-width sanitizers, and the full default C quality sequence.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus the uncommitted Sprint 231 implementation/test changes; no additional production-library changes on Day 6.

### Work completed

- Implemented the complete public route in `test_idx_route_helpers.h`: width preflight, Matrix Market load, exact CSC checks, checked reconstruction, original-object release, forced no-reorder CSC factorization, public solve, and independent verification.
- Required successful statuses for every stage, typedef/header/archive/requested width agreement, reconstructed values matching the independent matrix, actual CSC selection, unchanged RHS, finite numerical acceptance, and environment restoration.
- Forced the built-in dense kernel while preserving the caller's previous environment. The loaded matrix and exported arrays are freed before factorization, so the solve consumes only the reconstructed data.
- Added a live CSC-value perturbation that changes the solved system and fails the original oracle, plus a live linked-list control that solves correctly but fails route acceptance. Added wrong-width/status, missing-release, NaN, and unexecuted-record rejection controls.
- Registered the oracle seed and two route groups in the maintained `test_idx_width_functional` executable; added explicit Make helper dependencies and a 120-second CTest timeout without changing executable counts.
- Extended the existing fresh 64-bit CMake harness to require the three new case names, so its existing Linux/macOS hosted callers will exercise them on their next run. No new hosted result is claimed.
- Made intended precision promotions explicit in the shared oracle and route helper; the independent mathematical expectations and tolerances are unchanged.

### Focused verification

- Both regular CMake widths pass eight groups: 182 assertions at idx32 and 186 at idx64, zero failures/skips. Runtime identities agree at 32/32/32 and 64/64/64.
- The fresh 64-bit CMake harness passes cache/header/compiler-definition checks and all eight cases. A separate 64-bit Make tree also passes the functional owner.
- Both ASan+UBSan configurations pass the functional owner with isolated temporary directories and leak detection disabled.
- Observed solution at both widths: `[1.0000000000000004,-2.0000000000000009,3,-1]`; independent infinity-norm residual `3.99680e-15`, accepted by the frozen forward/backward bounds.
- Full formatting/lint/test sequence passed, including strict compilation, clang-tidy, cppcheck, and the complete default 32-bit runtime suite. Final formatting, shell syntax, and diff checks passed.
- [Day 6 route artifact](artifacts/day6-connected-input-to-solve-route.md) retains settings, commands, proof controls, source/log hashes, and verification scope. No full 64-bit suite, new hosted, or installed-consumer acceptance is implied.

### Day 6 completion criteria

- [x] One public input/CSC/reconstruction/factor/solve computation is executable through maintained Make and CMake test owners.
- [x] Exact structural checks and independent finite solution/residual checks guard accepted results.
- [x] Live controls detect a disconnected CSC value dependency and a numerically correct backend bypass.
- [x] Actual 64-bit types, generated headers, archive identity, and positive numerical execution have local evidence.

**Next:** Day 7 extends deterministic fixture breadth and numerical parity across widths. Installed consumers, named hosted observations, arbitrary huge-matrix capacity, and R21-05 closure remain unclaimed.

## Day 7 — Establish Numerical Parity Across Widths

**Date:** 2026-12-16

**Status:** Complete; the full C quality chain, complete numerical comparison, fresh-pair harness, and both-width focused/sanitizer checks pass.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted Sprint 231 work. Day 7 adds test/fixture/tooling coverage; no additional production numerical repair was required.

### Work completed

- Expanded the connected public route to 13 positive cases: sparse general; lower/upper symmetric storage; integer and pattern encodings; diagonal, dense, and banded matrices; a physically permuted fixture; duplicate/final-zero semantics; zero RHS; and maintained 100x100 `nos4` input.
- Added four negative cases: indefinite, zero, nonsymmetric, and rectangular matrices. They require NOT_SPD or SHAPE at factorization, no solve attempt, and no numerical-output claim.
- Built independent synthetic expectations from mathematical constants/formulas and a separate bounded reference reader for the frozen `nos4` file. True residual/forward checks use finite-aware long-double accumulation and the frozen scale-qualified tolerances.
- Added generalized oracle corruption controls for non-finite residual/backward error, wrong/non-finite solutions, and wrong CSC pointer/index/value data. Day 6 backend/width and live data-dependency controls remain active.
- Added a complete-record parity comparator requiring exactly the 17 named IDs, correct width/shape/count/status/backend, exact logical CSC signatures, and finite numerical observations. Tests cover 19 rejection variants and a verified near-zero accumulation-order mutation.
- Extended the existing fresh selected-width CMake script to run a 32-bit control, Python parity tests, and complete 32/64 comparison. Both configurations use isolated temporary files; CTest invocations use the maintained pre-3.20-compatible command form. Existing workflow callers and CTest counts remain unchanged.
- Independently checked all fixture formulas, all 13 SPD matrices through dense Cholesky, and all 17 canonical signatures against both width logs. Recorded file SHA-256 values, counts, expected outcomes, and comparison results.

### Artifacts and focused verification

- [Day 7 numerical corpus and width parity](artifacts/day7-numerical-corpus-and-width-parity.md).
- [Fixture identities and independent structural checks](artifacts/day7-fixture-manifest.json).
- [Complete width-comparison results](artifacts/day7-width-comparison.json).
- Regular and ASan+UBSan functional-owner runs pass at both widths: 11 groups, 14,809 assertions at idx32 and 14,813 at idx64, zero failures/skips. Leak detection remains disabled on this host. Reconstructed dimensions/count and all entries are checked before allowing factorization.
- Fresh CMake pair, dedicated 64-bit Make functional owner, and direct Python parity tests pass. All 17 structure signatures/statuses agree; all 13 observed cross-width solution deltas are zero within the declared acceptance bounds.
- Largest observed scaled backward error is `1.3320634122970637e-16`; `nos4` forward error is `5.258016244624741e-13` at both widths.
- Full C formatting/lint/test verification passed, including strict compilation, clang-tidy, cppcheck, and the default 32-bit runtime suite. Initial cppcheck alias-analysis findings in restored-array corruption controls were fixed with separate malformed objects; no suppression or tolerance relaxation was added. Final focused cppcheck, format, shell, Python parity, and diff checks passed. Final source/log hashes are retained in the Day 7 artifact.

### Day 7 completion criteria

- [x] Every selected moderate positive fixture passes both widths against independent structure, solution, and residual expectations.
- [x] Negative numerical/shape cases have qualified statuses and no accepted solution output.
- [x] Corruption and incomplete/mismatched observation sets cannot silently satisfy the comparison.
- [x] Source/fixture/log identity and case-level results are retained without a huge-matrix, installed, or new hosted-platform claim.

**Next:** Day 8 reviews numerical closure and stages installed consumers for the same route. The measured positive dimensions are 4–100, and negative controls are 2x2/2x3; genuine 64-bit type execution does not prove practical dimensions beyond 32-bit range. R21-05 remains open until installed/platform/quality closure requirements are met.

## Day 8 — Freeze Numerical Closure and Build Installed Consumers

**Date:** 2026-12-16

**Status:** Complete; installed proof, rejection controls, and the full C quality chain pass.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted Sprint 231 work. Day 8 adds a standalone downstream consumer and local installation harness; no new production numerical changes.

### Work completed

- Reconciled the numerical/input/arithmetic/failure obligations with maintained Day 3–7 owners and logs. Recorded the selected-scope closure checklist and the remaining package/platform obligations without promoting R21-05 prematurely.
- Added `tests/installed_idx_route_consumer/main.c`, a public-only C11 implementation of the same frozen connected route. It checks width before index use; exact CSC and reconstructed values; release of original objects before factorization; successful explicit CSC backend; unchanged RHS; and independent finite solution and true residual bounds.
- Added a standalone CMake project with exact-version discovery restricted to the selected absolute prefix, plus README instructions for fresh Make/pkg-config and CMake consumers.
- Added `tests/test_installed_idx_route.py`, which stages source and fixture outside the checkout, builds fresh CMake static packages at both widths, validates the installed contract before compilation, checks metadata and actual compile/link paths, and executes both imported-target and restricted pkg-config consumers.
- The pkg-config path checks exact metadata and links the explicit installed archive, preventing fallback to a different system library. Caller include/library flags are cleared.
- Added real opposite-requested-width, altered-fixture, and wrong-backend rejection controls at both widths. A separate CMake missing-prefix configure check rejects with the expected package-discovery diagnostic.

### Evidence and verification

- [Day 8 numerical closure and installed route](artifacts/day8-installed-route-and-numerical-closure.md) records the checklist, reproduction, consumer/package identities, numerical observations, and scope limits.
- Final retained external proof: `/private/tmp/s231-day8-proof`, including staged files, packages, build/link logs and source-bound `evidence.json`. Compact manifest/build/run/control logs are also retained in ignored `build/sprint231-day8-evidence/`.
- All four CMake-producer observations pass: imported-target and pkg-config consumers at 32 and 64 bits. Requested/typedef/header/archive widths agree; true residual is `3.99680288865056355e-15`, forward error `8.88178419700125232e-16`, and scaled backward error `9.29489043872224080e-17` in every observation.
- The strict consumer compile rejected an early staged width-report format mismatch; the maintained `%zu` report and final fresh proof pass. No oracle tolerance was changed.
- Standalone formatting check, Python compilation and the existing three-group parity comparator tests pass. Full `make format && make lint && make test` passes: strict compilation, clang-tidy, cppcheck across 113 C files including the standalone consumer, and all 62 default-width runtime owners. The final runtime log SHA-256 is `8d1d390c08c61d618726713b299506c6c1a2ee587359dbe0fc568a76de219819`.

### Day 8 completion criteria

- [x] The installed consumer proves the same connected public computation and independent acceptance bounds as the in-tree route.
- [x] Both fresh-width packages are validated before consumer compilation and report matching actual widths.
- [x] Selected-prefix discovery and inspected compile/link commands prevent source-tree and alternate-library fallback.
- [x] Required full C quality chain has completed successfully.

**Next:** Day 9 runs and retains the complete Make-produced/pkg-config and CMake-produced/imported-target matrix. Day 8's additional pkg-config runs against CMake-produced packages do not count as Make installs. Broader package negatives, hosted registration/observations, practical huge-matrix support, and final R21-05 closure remain unclaimed.

## Day 9 — Prove Installed Static Consumers at Both Widths

**Date:** 2026-12-16

**Status:** Complete; all four required installed consumer cells and two supplemental discovery controls pass.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted Sprint 231 work. Day 9 changes Python tooling/tests, documentation and evidence; the Day 8 C consumer and production C/headers are unchanged.

### Work completed

- Extended the maintained external-staging harness to create fresh Make and CMake static packages at both widths, with separate library builds and prefixes. Added producer selection for focused reruns while requiring complete, unique selected observation sets.
- Ran Make/pkg-config and CMake/imported-target consumers at 32 and 64 bits. Also preserved both CMake/pkg-config observations from Day 8, for six successful executions across four independent packages.
- Validated every static prefix before consumer compilation, checked generated/header/export width propagation and installed metadata, and verified requested/typedef/header/runtime archive widths before index-bearing calls.
- Retained exact pkg-config discovery queries and compiled with their unmodified verified Libs flags. Linker tracing proves the selected installed archive was consumed. Corrected recognition of Apple archive-member traces, with GNU/Apple positive and wrong-path negative regression controls.
- Inspected CMake's staged-source compile database and explicit archive link path. Hashed all installed files before compilation and after execution; inventories remain unchanged. Make packages contain 21 files, CMake packages 25, including the same 19 public headers each.
- Added finite numerical-record and complete-matrix guards plus five regression groups. Guards remain effective under Python optimization; zero and scale-qualified boundary controls pass.

### Evidence and verification

- [Day 9 installed static consumer matrix](artifacts/day9-installed-static-consumer-matrix.md) records the implementation, complete matrix, reproduction, verification and scope.
- [Source-bound machine-readable observations and inventories](artifacts/day9-installed-width-matrix.json) retain six results, all installed-file hashes and hashes of discovery/build/link/runtime evidence.
- Final external proof: `/private/tmp/s231-day9-verified`; compact copies and tool identity: ignored `build/sprint231-day9-evidence/`. Raw `evidence.json` SHA-256: `ae68e5a4c5160dd26a34eff3253c6449f63a5fed28431775a281ea966491aa14`.
- Every positive execution selects CSC successfully, reports matching widths and version 2.2.0, and has residual `3.99680288865056355e-15`, forward error `8.88178419700125232e-16`, and scaled backward error `9.29489043872224080e-17`. All 12 existing width/input/backend rejection controls pass across the four packages.
- All five new harness regression groups pass normally and under `-O`; the existing 26 static-package tests and three parity comparator groups pass. Python compilation and whitespace checks pass.
- The full C quality chain passed on Day 8. All 87 library C/header identities in its manifest and the standalone consumer hash match the Day 9 proof; no C quality rerun or new hosted-platform acceptance is claimed today.

### Day 9 completion criteria

- [x] Fresh Make/pkg-config installs execute the complete connected route at both widths.
- [x] Fresh CMake/imported-target installs execute that same route at both widths.
- [x] Every execution requires actual width agreement, successful forced CSC completion and independent finite numerical acceptance.
- [x] Static package metadata, inventories and actual compile/link paths are checked and retained for all cells.

**Next:** Day 10 closes the package negative matrix and registers maintained hosted callers. Named hosted observations, native Windows subset proof, practical huge-matrix capacity and final R21-05 acceptance remain unclaimed.

## Day 10 — Close Package Negatives and Register Hosted Coverage

**Date:** 2026-12-16

**Status:** Complete for local package negatives, CI registration and scoped discovery. New hosted execution remains pending; native PowerShell is unavailable on this Mac.

**Source:** Base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted Sprint 231 changes. No C source/header or numerical tolerance changed on Day 10.

### Work completed

- Added mandatory opposite compile-width, missing archive (validator and isolated object-link), missing pkg-config/CMake configuration, and mixed-archive pre-use checks to the same installed connected-route harness. Required 24 diagnostic-qualified rejections across the four fresh packages.
- Exercised both actual connected CMake consumer caches across opposite-width rebinding and clean rebuilds, then restored the original prefixes and verified both solves. Required exact installed-file inventory recovery and refreshed final executable/log identity after rebuilding.
- Re-ran existing Make width/stale-tree/stamp safeguards (28 passes) and CMake install/export/mismatch/cache safeguards (20 passes).
- Registered exact-source Linux/GCC and macOS/Apple Clang selected jobs to run the functional width pair, installed positive/negative matrix, Make safeguards and harness/registration tests. Added retained raw functional receipts and compact installed receipts on success or failure, plus run/attempt-named artifacts.
- Made the existing Windows MSVC/CMake job's idx32 choice explicit and required discovery of the portable route/width/I/O/CSC/factor owners. Preserved the unchanged 69-test count and CMake-only installed subset; no native Windows or Make/pkg-config parity claim.
- Added/extended registration and harness guards. Updated only affected workflow inventories: 163 policy inputs, 14 artifact uploads; no workflow filename or CTest alias changes.

### Evidence and verification

- [Day 10 package negatives and hosted registration](artifacts/day10-package-negatives-and-hosted-registration.md) records the negative matrix, scope table, commands and limits.
- [Machine-readable package/registration matrix](artifacts/day10-package-and-registration-matrix.json) retains six positive observations, 26 package checks, source/registration identity and 78 receipt hashes.
- Final raw proof: `/private/tmp/s231-day10-final`; compact logs: ignored `build/sprint231-day10-evidence/`. Raw manifest SHA-256: `92efce04c7d5087bc858c7c2cd322c30349029747538160d82bf67180f5d4ddd`.
- All six positive executions retain matching widths, CSC success and finite independent numerical acceptance. All 24 negative checks and both cache recovery checks pass; original 12 input/backend/requested-width controls also pass.
- Fresh 32/64 functional pair and its complete 17-case parity comparison pass. Make discovery contains 62 runtime owners; CTest registers 69 tests. Focused discovery and actual execution of the four built route/parser/CSC/factor owners pass. Discovery is not promoted to execution of unrelated unbuilt local targets.
- Seven harness regression groups pass normally and under `-O`, including required-package-matrix and failure-receipt retention controls. Registration guard, Python compilation, shell syntax and whitespace checks pass.
- All six structured workflow suites and the local-only policy guard pass with the new artifact paths. Required pinned PyYAML was installed into a workspace virtual environment after sandbox network access was unavailable.
- Windows PowerShell structural validation passes; native validation returns unavailable (exit 2) because `pwsh` is absent. Its log is retained as unavailable, not pass evidence. Native and new hosted observations remain later-day work.
- Library/consumer C identities still match the preceding full C quality evidence; no C quality rerun or new numerical repair is claimed today.

### Day 10 completion criteria

- [x] Opposite compile widths fail with the intended header diagnostic before execution.
- [x] Missing archive/configuration and mixed-archive checks fail at their intended guard and recover cleanly.
- [x] Maintained Make stamp/stale-tree and CMake width/cache safeguards pass.
- [x] Linux/macOS selected regressions have hosted callers with retained receipts; the maintained Windows subset is explicit.
- [x] Only affected workflow inventories changed; Make/CTest registration and focused execution were inspected.

**Next:** Day 11 collects exact-source hosted Linux/macOS observations. Day 12 completes the maintained Windows route/package subset and native validation. Registration, local passes and unavailable tooling do not close R21-05 or prove practical matrices beyond 32-bit capacity.

## Day 11 — Collect Linux and macOS Route Evidence

**Date:** 2026-12-16 (hosted completion on 2026-12-17 UTC)

**Status:** Complete for the named Linux/GCC and macOS/Apple Clang surfaces, both widths. Windows and final sprint acceptance remain open.

**Accepted source:** `dca752f7247ccd54e425be2ff051ef67782a4fde` on `sprint-231`. Publishing a checkpoint and opening [draft PR #256](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/256) was necessary because no remote branch/PR/run existed for the uncommitted Days 1–10 work. The PR remains a draft.

### Work completed and repairs

- Published checkpoint `b92bb313` to run the hosted gates. Inspection found missing dedicated malformed/overflow coverage at both widths in the selected jobs, despite passing numerical/package checks.
- Published `2ff43aa6`: build and execute the parser, CSR/CSC and CSC factor bounds/recovery owners at each width, require all 11 named groups, retain their raw logs and guard the registration. Earlier narrower receipts are retained but not promoted.
- Both selected jobs passed there, but the broader Linux compile-quality gate exposed a glibc clang-analyzer classification/EOF diagnostic in the scanner.
- Published `dca752f7` after full local quality passed: explicit empty-token rejection, NUL-bounded whitespace scanning, ASCII decimal digit bounds and six new EOF/truncated-token regressions. No analyzer suppression, valid-input contract change or numerical tolerance relaxation.
- Re-ran both hosted selected jobs on the repaired SHA; all steps pass. The final Linux reviewed compile-quality job also passes, confirming the earlier analyzer failure is resolved.
- Downloaded exact artifacts and authenticated job/run metadata/logs. Independently checked ZIP digests, source/fixture hashes, compiler/build flags, actual width identity, complete case/package sets and raw required bounds logs. Added a reproducible receipt audit and corruption/scope controls.

### Hosted evidence and verification

- [Day 11 hosted Linux/macOS report](artifacts/day11-hosted-linux-macos-evidence.md) records the source history, repairs, scope, job URLs, digests, commands and limits.
- [Platform matrix](artifacts/day11-hosted-platform-matrix.json), [Linux receipt audit](artifacts/day11-linux-hosted-audit.json), [macOS receipt audit](artifacts/day11-macos-hosted-audit.json), and [audit program](artifacts/day11-audit-hosted-receipts.py).
- Linux: GCC 15.2.0, x86_64/glibc 2.43; run `49947054242`, selected job `153949282630`, artifact `17067623116`. ZIP digest `c99390dbf7864b3ae495f05bac751b39680fbd05492b64239d12aae9bf3c98f1`.
- macOS: 26.7.3 arm64, Apple Clang 21.0.0; run `49947054286`, selected job `153949284969`, artifact `17067862789`. ZIP digest `4ebeb1844470df9e8ba7087659c2606a68b6821475b015c34b6eef69130d76f0`.
- Each width on each host passes 13 positive and four qualified factor/shape cases, plus three bounds owners (29/24/96 groups) with all 11 named Sprint 231 guards. Each host passes six installed observations, 24 package rejections, two cache recoveries and the existing requested-width/input/backend controls.
- Both ZIPs contain 268 inspected receipt files. Source/head/attempt, clean tree, source blobs, fixture identities, compile definitions, actual typedef/header/archive widths, log hashes and package inventories agree. Binaries are omitted from compact receipts; no binary-content verification is inferred from their recorded hashes alone.
- Independent 70-digit decimal residual/forward checks accept all printed positive functional solutions. Cross-host structures/statuses agree; maximum solution delta is `1.6200374375330284e-12` (`nos4`) at each width, within the frozen bound.
- Auditor controls reject wrong source, wrong digest, missing package checks, rehashed NaN metrics and the green initial artifact lacking bounds receipts. Raw bundles/metadata/logs remain in ignored `build/sprint231-day11-hosted/`.
- Full local `make format && make lint && make test` passes after the C change, all 62 runtime owners included; fresh both-width functional/bounds runs pass. Full-quality log SHA-256: `7574d009cd5d0f58ecfd8c398d8d77f3b4f54ac02a513616100c3e15967a123a`.
- Final Linux reviewed compile-quality job `153949282990` passes. Python compilation and whitespace validation pass. No full-PR or final-source acceptance beyond this checkpoint is asserted.

### Day 11 completion criteria

- [x] Actual hosted Linux and macOS jobs pass the selected functional, rejection and installed surfaces at both widths.
- [x] Accepted evidence is bound to the repaired source SHA, effective commands, compilers, flags, widths and verified artifact digests.
- [x] Missing coverage and the analyzer portability issue were repaired and affected hosted evidence refreshed.
- [x] Local, superseded, unavailable and out-of-scope surfaces are kept separate from accepted named hosted observations.

**Next:** Day 12 verifies the maintained native Windows route/installed subset, including idx64. Days 13–14 complete quality/final-source reconciliation and Sprint/R21-05 closure. Draft PR #256 and these Day 11 observations do not establish merge/release readiness or huge-matrix capacity.

## Day 12 — Verify the Maintained Windows Subset

**Date:** 2026-12-16 (hosted completion on 2026-12-17 UTC)

**Status:** Complete for native MSVC/CMake at both widths and same-source selected-platform reconciliation. Final sprint acceptance remains open.

**Accepted source:** `7b8ff8c5c0325ef5db6c7eab0a53afca1032d401`. Published two checkpoint commits to obtain actual hosted Windows observations; [PR #256](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/256) remains a draft. Day 12 audit/report additions remain local pending the later sprint closeout.

### Work completed and repairs

- Added a native Windows driver and exact-head `windows-2022` selected job that build/run the functional, parser, CSC and factor owners at idx32 and idx64. Required actual type/header/archive widths and Release definitions; preserved existing CTest names/counts.
- Exercised the standalone CMake installed static consumer and five qualified package negatives at each width: opposite compile width, missing archive validator/link, missing configuration and mixed archive before index use. Both installed packages recover exactly and solve again.
- Required LLP64 probes (`long` 4 bytes, `size_t` 8), temporary directories and fixture paths containing spaces, canonical source bytes and retained failure receipts. Windows sparse.pc remains metadata-only; no Windows Make/pkg-config execution claim.
- First native run failed a harness diagnostic qualification: the deliberately missing archive emitted LNK1181. Added that filename-qualified native diagnostic and regression controls. Also registered the exact owned route artifact in the PowerShell guard, preserving rejection of broad uploads and report-freshness bypasses.
- Refreshed Windows, Linux and macOS selected jobs on the repaired source. Downloaded their ZIPs, metadata and logs, verified hashes/provenance, and independently inspected numerical and package receipts.

### Evidence and verification

- [Windows subset and platform reconciliation](artifacts/day12-windows-subset-and-platform-reconciliation.md), [platform matrix](artifacts/day12-platform-reconciliation.json), [Windows audit program](artifacts/day12-audit-windows-receipts.py), and [Windows](artifacts/day12-windows-hosted-audit.json), [Linux](artifacts/day12-linux-hosted-audit.json), [macOS](artifacts/day12-macos-hosted-audit.json) audit receipts.
- Windows run `49953098882`, selected job `153969583071`, artifact `17069594236`: all 17 cases and 11 named bounds groups per width, two installed widths and 10 package rejections pass. Native MSVC 19.44.35230.0 / VS 2022 x64 Release, CMake 3.31.6, actual LLP64 confirmed.
- Native PowerShell ownership job `153969582964` passes parsing all 12 owned snippets. Local tooling remains unavailable; no local native pass is inferred from transport controls.
- Same-source Linux job `153969583242` and macOS job `153969583365` pass. Each retains six installed observations, 24 package rejections and two cache recoveries plus both-width functional/bounds coverage.
- Downloaded ZIP digests match authenticated GitHub metadata. All source/fixture inventories match Git blobs; 245 Windows receipts and 268 receipts per Unix host inspected. Raw copies remain in ignored `build/sprint231-day12-hosted/7b8ff8c5/`.
- Independent decimal recomputation accepts all printed positive functional vectors. Three-way structures/statuses agree; largest solution delta `1.7053025658242404e-12` (macOS/Windows `nos4`) is within the frozen bound. Five rehashed semantic audit mutations reject.
- Seven native-harness groups pass normally and under `-O`; registration and PowerShell guard controls pass. Six workflow suites/local-only guard pass with 168 policy inputs and 15 uploads. Local both-width CMake install/test-project hook checks pass. No production C/header, C test or consumer C changed since Day 11's full C quality run.
- Binary bytes are absent from compact receipts; recorded hashes are inventory evidence. Installed consumers check vectors internally but print metrics only. Receipt inspection is not independent human approval or practical huge-matrix proof.

### Day 12 completion criteria

- [x] Both native Windows widths execute the claimed connected numerical and portable rejection owners on the named source.
- [x] Installed static CMake consumers and width/archive/configuration negatives pass with exact recovery.
- [x] Windows LLP64, spaced paths, source line endings and temporary-file lifetime assumptions are exercised.
- [x] Linux/macOS/Windows evidence is reconciled at one source; superseded failures and unsupported packaging/capacity surfaces remain explicit.
- [x] Source changes requiring affected hosted evidence refresh are identified.

**Next:** Day 13 completes quality/sanitizer checks; Day 14 reconciles the final source and closes the sprint. These selected jobs do not establish full-PR, merge/release or final R21-05 acceptance.

## Day 13 — Complete Quality and Sanitizer Verification

**Date:** 2026-12-16

**Status:** Complete for full local quality/parity, supported both-width ASan/UBSan execution and documentation reconciliation. Leak detection is explicitly unavailable; final source/sprint acceptance remains Day 14.

**Tested code/build source:** `7b8ff8c5c0325ef5db6c7eab0a53afca1032d401`. No C, public header, C test, consumer C or build wiring changed today. All 238 tracked C/header/build/version inputs match that revision. Day 12 reports remain preserved; Day 13 documentation and evidence additions are also uncommitted.

### Work completed

- Ran the complete `make format && make lint && make test` chain in a fresh normal idx32 Make tree: strict production compilation, clang-tidy, cppcheck across 113 C files and all 62 runtime owners pass. Formatting introduced no C/header drift.
- Ran the reviewed CMake configure/clean-build/discovery/execution path in an isolated tree: all 69 tests pass. Independently checked exact name parity against 62 Make owners plus seven focused selectors; all four route owners retain 120-second timeouts.
- Built and executed the functional, I/O, CSR/CSC and CSC Cholesky owners under combined ASan+UBSan at both widths. All 11 required bounds/recovery groups run, including parser/count arithmetic, malformed CSC, partial allocation cleanup, growth failure and solve retry.
- Retained actual compiler flags, generated/cache identities, linked ASan runtime, raw output and source fingerprints. Both instrumented width runs use distinct temporary directories; no normal Make tree was rebuilt with sanitizer flags.
- After sanitizer execution, ran the normal idx32 selected owners and a fresh non-instrumented Release idx64 selected build. All pass with no sanitizer flags in normal compile commands/build stamp. Independent decimal numerical checks and width/instrumentation comparisons pass.
- Audited public width/loader wording, package examples, registration and evidence links. Corrected stale `INSTALL.md` statements that limited Windows proof to idx32 and described the earlier hosted width registration as not green. The replacement names the tested Sprint 231 source and exact maintained route/platform scope; generic LU smoke remains distinct from the CSC Cholesky proof.

### Evidence and verification

- [Quality, sanitizer and documentation report](artifacts/day13-quality-sanitizer-and-documentation.md) and [machine-readable verification matrix](artifacts/day13-quality-sanitizer-matrix.json).
- Local host: Darwin x86_64, Apple Clang 17.0.0, CMake 4.4.4, Make 3.81; clang-format/clang-tidy 22.1.5 and cppcheck 2.20.0. Normal Make uses `-O2`; reviewed CMake keeps its default build type; focused normal idx64 uses Release.
- ASan+UBSan uses Debug plus `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`, halt-on-error settings and the built-in dense backend. Four owners, 160 framework groups, zero failed/skipped groups per width; 37,872 idx32 and 37,888 idx64 assertions. No detected invalid access or undefined behavior.
- Each width executes 13 positive and four qualified factor/shape cases. All printed positive solutions pass independent 70-digit decimal residual/forward checks; normal/sanitized maximum solution delta is zero at each width. Canonical structures/statuses and width-pair comparisons agree.
- An explicit `detect_leaks=1` capability probe aborts before owner execution with `AddressSanitizer: detect_leaks is not supported on this platform.` The supported runs use `detect_leaks=0`; no leak-detector, full sanitized suite, Linux/Windows sanitizer or all-allocator claim is made.
- Full Make execution has four reported framework skips outside the selected route: three intentional framework skip/default-opt-in controls and one guarded ND environment-weight case whose fixture did not distinguish the policies. All 62 owners execute; no selected route group is omitted. These skips remain visible in the matrix.
- Registration, source-list, installed/native harness controls, corpus comparator, static-package deferral and Windows documentation claim guards pass. No runtime defect required a code repair or affected hosted rerun today.
- Raw evidence remains in ignored `build/sprint231-day13-evidence/`; source-controlled matrix retains receipt/source hashes and actual selected compile commands. Full-quality log SHA-256: `79b6c8cd1d5e93ccb17bc1fe55ea6829a012bb17f1caccdb72834a6b465740f2`. CMake parity log SHA-256: `04e83432020b86dec080a786a9b5e7db6cda2653e42f3fba78abc5b07c156888`.

### Day 13 completion criteria

- [x] Full required local C quality and reviewed CMake parity pass.
- [x] Both-width selected supported ASan/UBSan runs pass; unavailable leak detection and untested configurations are explicit.
- [x] Normal and instrumented build/temporary contexts remain isolated; normal selected execution passes after instrumentation.
- [x] Exact registration/name parity, all selected bounds owners and public/package documentation are reconciled against observed behavior.
- [x] No code/build-input drift requires new hosted observations; the documentation correction passes relevant guards.

**Next:** Day 14 completes the final-source six-item acceptance matrix and reproducible handoff, then decides R21-05 closure. Draft PR #256 stays a draft. Day 13 does not claim universal idx64 algorithms, practical huge-matrix capacity, performance, merge approval or release readiness.

## Day 14 — Close R21-05 and Publish the Handoff

**Date:** 2026-12-16 (final hosted observations on 2026-12-17 UTC)

**Status:** Complete. R21-05 and items 231.1–231.6 are technically closed for the selected `s231-route-v1` computation and supported installed/platform surfaces. No independent human review, merge/release approval or later changed-source acceptance is claimed.

**Accepted code/test candidate:** `13020130b0a7fb0a9741c9148ce157f1ecbae070`. The six late regression/gate files were committed and pushed to refresh the existing draft PR's hosted proof. All other Day 12–14 closeout documentation/evidence additions remain uncommitted. Local final execution preceded that checkpoint commit; retained prepublication hashes match its published inputs exactly.

### Work completed and late findings

- Reconciled all six Epic items and all 38 frozen case IDs/width sets against actual owners, fixtures, error classes, recovery, installed matrices, named jobs and quality evidence. Preserved the historical Day 2 `planned` matrix and added a separate final case mapping.
- Found missing direct nonempty-loader allocation sweep coverage. Added `test_s231_mm_allocation_recovery` to the maintained I/O owner: general and symmetric fixtures fail checked budgets 0–8 with NULL outputs and consumed hook, succeed at 9, and load correctly after every reset/retry against independent entries. The loop is bounded; raw allocators and huge allocations remain excluded.
- Added the frozen solve-before-factor BADARG witness on the actual reconstructed matrix in the connected route helper. No hard-error solution buffer is treated as numerical evidence. No production implementation, ABI or tolerance repair was required.
- Required the new loader group in Unix and native Windows gates/registration checks. Required named bounds/recovery groups increase from 11 to 12, I/O groups from 29 to 30; CTest owner names/counts and workflow inventories stay unchanged.
- Reran final full C quality, reviewed CMake parity, both-width ASan+UBSan and selected native Make idx64 execution after the final test edits. Superseded earlier Day 14 runs are retained under non-`final-*` filenames and do not substitute for the final source.
- Proved the connected CMake consumers at both widths after moving installed prefixes: original paths absent, moved archive named by actual link command, finite numerical acceptance and exact restoration of installed inventories. This is CMake target relocation, not automatic pkg-config relocation.
- Published checkpoint `13020130`, then downloaded and audited three refreshed source-bound hosted artifacts plus native PowerShell metadata/logs. Source, clean tree, run/attempt, ZIP digest, safe members, widths, compile flags, required groups and package matrices agree.
- Added the public route guide with precise ownership/status sequence, both-width install/staging commands, Windows Release commands, mismatch diagnostics and exclusions. Updated README/INSTALL, the plan checklist, Epic closeout record and R21-05 status. Prepared Sprint 232 ownership/compatibility and retrospective inputs.

### Final verification and evidence

- [Final verification/handoff](artifacts/day14-final-verification-and-handoff.md), [acceptance matrix](artifacts/day14-final-acceptance.json), [38-case mapping](artifacts/day14-case-reconciliation.tsv), [reproducible verifier](artifacts/day14-verify-final-packet.py), [handoff/retrospective inputs](artifacts/day14-sprint232-handoff-and-retrospective-input.md), and [public route guide](../../../index_width_route.md).
- Final `make format && make lint && make test` passes on the final test bytes: strict production compilation, clang-tidy, cppcheck across 113 C files and all 62 default Make owners. Four full-suite framework skips outside the route remain explicit; all selected groups execute without failures/skips.
- Final reviewed CMake configure/clean-build/discovery/execution path passes 69/69 entries, preserving 62 Make owners plus seven focused selectors. Fresh native Make idx64 selected owners pass as well; no full idx64 suite claim.
- Final ASan+UBSan runs pass four owners / 161 groups at each width, with 38,766 idx32 and 38,782 idx64 assertions, including both late witnesses. Independent decimal checks accept all printed positive solutions. Apple leak detection remains unsupported and disabled; no LSan, all-allocator or full sanitized-suite claim.
- Final Linux run `49959344796`, job `153990447707`, artifact `17074095539`; ZIP digest `b5b946010a1713df9d57ef637bf72fd21aafb08b3d26ee2308004d30ec27b5dd`.
- Final macOS run `49959344797`, job `153990446967`, artifact `17071789308`; ZIP digest `8cbf29cbb1e3c1ef23226ff521932b45f5295e30e86de9d4762b24606ba442d9`.
- Final Windows run `49959344805`, job `153990446879`, artifact `17072972948`; ZIP digest `634bda472f446c3c7a0a01859b4432b42ae95eef262e0f61ab6c5122a34e0d07`. Native PowerShell ownership job `153990446697` passes all 12 snippets.
- All three hosts pass both widths, 17 functional cases and 12 required named bounds groups, including both loader sweep fixtures. Each Unix host passes six installed observations, 24 package rejections and two cache recoveries; Windows passes its two CMake widths and ten package rejections, with LLP64 `long=4`, `size_t=8`.
- Source-controlled final audits retain all 268 Linux, 268 macOS and 245 Windows receipt hashes. The final matrix verifies 246 code/build/gate inputs against the candidate. Three-way structures/statuses agree; largest solution delta `1.7053025658242404e-12` is within the frozen bound. A superseded-source control rejects attempted old-source acceptance after late edits.
- Documentation generation/coverage (18 public headers), six workflow suites, local-only guard, support/static-package/Windows claim boundaries, registration and harness controls pass. Raw local receipts remain in ignored `build/sprint231-day14-evidence/`; hosted downloads in `build/sprint231-day14-hosted/13020130/`.

### Day 14 completion criteria

- [x] Every selected Epic item and all 38 frozen requirements have explicit, qualified positive/negative witnesses.
- [x] Genuine 64-bit execution, configured/header/archive identity and supported installed/platform observations pass on the final test candidate.
- [x] Late missing coverage received maintained regressions, full local checks and refreshed three-platform receipts.
- [x] Full required quality/parity, supported sanitizer checks and documentation reconciliation pass with explicit exclusions.
- [x] Final capability guide, reproducible evidence packet and Sprint 232/retrospective inputs are prepared.
- [x] R21-05 closes only for the named route; no selected-scope implementation/evidence blocker remains on this candidate.

**Handoff:** Prepare the retrospective and remaining documentation commit when requested. Any later runtime/build/fixture/oracle/consumer edits require relevant refreshed observations. The draft PR and this scoped closure do not establish practical huge-matrix capacity, universal 64-bit algorithms, Windows Make/pkg-config execution parity, shared ABI, performance, independent human review or release readiness.

## Retrospective and Publication

Prepared [RETROSPECTIVE.md](RETROSPECTIVE.md) from the fourteen daily artifacts,
working notes and final acceptance packet, following the preceding sprint
retrospective format. It accounts for all six items and 140 planned hours,
records implementation/portability/coverage lessons and final metrics, and
preserves the Sprint 232 handoff and capability limits. Planned hours are not
represented as measured labor.

This closeout publishes the retained Day 12–14 audits/reports, public route guide,
support/plan updates and retrospective. Runtime/build/gate inputs remain identical
to audited candidate `13020130b0a7fb0a9741c9148ce157f1ecbae070`; the final
verifier and relevant documentation guards are checked again before publication.
The existing checkpoint PR #256 is updated with the detailed complete-sprint
description rather than creating a duplicate. Earlier candidate jobs remain
valid source-bound evidence, not a claim that the new publication SHA has
already passed CI. Normal PR-head CI and independent review precede merge.

## PR #256 Review Follow-up — Residual Bounds and Binary Index Tokens

The paginated review fetch found two inline findings: an unbounded finite
reported residual in `compare_idx_route_results.py`, and numeric-prefix
acceptance before an embedded NUL in a coordinate token. Both reproduce with
the new regressions against the preceding implementation.

- The comparator now bounds reported true residual by
  `1e-12 * max(1, A_inf*x_inf + b_inf)` using independent frozen fixture norm
  bounds and the finite printed solution. It does not trust the reported
  backward error to establish the scale. The decimal `nos4` norms round upward
  to accommodate binary64 rounding. Mutations of `1e-8` and `1e200` reject for
  all 13 positive cases at either width, while the independent sparse-fixture
  boundary and near-zero rounding controls remain accepted as appropriate.
- Coordinate token parsing now requires the cursor to reach `token + length`.
  Binary-safe `fwrite` fixtures retain embedded NUL bytes, including hidden
  suffixes, NUL terminators and leading NULs in each coordinate position. All
  six reject as PARSE with NULL output and a subsequent successful valid load.
  Valid leading-plus/zero-padded tokens remain covered by the retry controls.

Evidence is retained in ignored `build/pr256-review-evidence/`. The intentionally
failing `before-*` logs are reproduction evidence, not accepted quality runs.
The original Day 11–14 receipts are not rewritten to attribute their passes to
the repaired source. The review-fix commit and fresh PR CI identify the new head.

Validation passes: `make format && make lint && make test` in the isolated
normal `build/pr256-review-make` tree (113 cppcheck C files, all 62 runtime
owners), five parity regression groups, both installed/native harness control
suites, registration and selected-comparison workflow guards. Fresh focused
CMake execution passes four owners at each width; ASan+UBSan also passes all
four at both widths with the existing explicit local leak-detection exclusion.
The comparator CLI rejects a real captured record with only residual changed
to `1e200`. Formatting and whitespace checks pass. New-head hosted acceptance
is pending the required push and subsequent CI, not inferred from older runs.

## PR #256 Second Review Follow-up — Complete Metadata and Fresh Receipts

The metadata reader now consumes a complete bounded record, rejects embedded
NULs and overlong records, and requires the three index fields to exhaust the
record apart from trailing whitespace. It cannot accept the numeric prefix of
a truncated count. Bounded binary fixtures exercise the review's NUL-hidden
suffix and 1,019-zero overflow count, requiring PARSE, NULL output and a valid
retry at both index widths.

Both installed-route retention helpers now create their destination exclusively;
an existing directory is rejected before any receipts are copied. Their CLIs
also reject reused destinations before creating the work root. Success-then-
early-failure regressions show that old receipts remain unchanged, while a
fresh failure destination contains only the new failure log and no success
manifest. Each harness control suite has eight passing tests.

Focused CMake runs pass all four selected owners at both widths. The I/O owner
also passes ASan+UBSan at both widths with local leak detection disabled as
previously documented. Separate temporary directories avoid cross-run fixture
collisions. Parity, gate registration and selected-comparison workflow guards
pass. Current logs are retained in ignored `build/pr256-review2-evidence/`;
historical Day 11–14 source-bound evidence remains historical and new-head
hosted acceptance requires subsequent CI.

The required `make format && make lint && make test` chain passed in isolated
`build/pr256-review2-make`: strict compilation, clang-tidy, cppcheck's 113 files,
and all 62 runtime owners. Both CLI reuse controls reject before work-root
creation. `git diff --check` passes.

## PR #256 Third Review Follow-up — Diagnostic Consistency and Upload Ownership

The December 19 review summary identified two additional gaps without creating
new inline review threads. The four earlier inline findings already have direct
commit-specific replies.

The Windows receipt audit now delegates archive-link diagnostic acceptance to
the same classifier as the native driver, accepting qualified LNK1104, LNK1181
and CMake missing-library diagnostics. It still requires the other independent
negative witnesses. The hosted-audit regression accepts all three driver forms
and rejects absent/unrelated failures and missing width-mismatch diagnostics.
The Windows harness suite now has nine passing tests.

The upload ownership parser now processes a step's first field, so an extra
`- uses: actions/upload-artifact@v4` cannot disappear from the upload count.
Regressions exercise all three owned Windows lanes, including quoted action
references, unsupported versions and unsupported flow mappings. Exactly one
legitimate upload beginning with `uses:` remains accepted, and its receipt path
and missing-file policy remain checked against the named artifact.

Validation passes: the complete Windows workflow-validator regression script,
both installed-route harness suites, selected-route registration and selected
comparison workflow guards. The actual PowerShell validator also parses all 12
owned snippets successfully using a temporary official PowerShell 7.7.1 macOS
x64 distribution whose archive digest matches GitHub's release metadata. This
is local parse evidence, not native Windows runtime or renewed historical
bundle acceptance. No C/header files changed in this follow-up. Logs are in
ignored `build/pr256-review3-evidence/`; whitespace checks pass.
