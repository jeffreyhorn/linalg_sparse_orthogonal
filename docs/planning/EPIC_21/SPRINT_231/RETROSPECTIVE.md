# Sprint 231 Retrospective

**Sprint:** 231 - One Complete 64-Bit Input-to-Solve Route

**Duration:** 14 planned days on branch `sprint-231`

**Status:** **Complete for the selected `s231-route-v1` contract.** One named
Matrix Market → public CSC → reconstructed matrix → forced no-reorder CSC
Cholesky → solve route has passing numerical, bounded rejection, allocation/
retry, installed-consumer and hosted compiler evidence at both index widths.
Items 231.1–231.6 and R21-05 are technically closed on the audited candidate.
This is not universal 64-bit algorithm coverage, practical huge-matrix proof,
independent human approval or release readiness. The closeout publication's
own PR-head CI remains a separate merge condition.

## Source and Definition of Done

The [Epic 21 project plan](../PROJECT_PLAN.md) and [sprint plan](PLAN.md)
allocate 140 estimated hours across six items and fourteen days, with no day
above ten hours. These are planning estimates, not measured labor or elapsed
calendar time. The [working notes](WORKING_NOTES.md),
[final verification/handoff](artifacts/day14-final-verification-and-handoff.md)
and [machine-readable acceptance matrix](artifacts/day14-final-acceptance.json)
record the implementation, owners, commands, source identities, evidence and
closure boundary.

The branch began at `0c537c86642c69936241ae70c84055b84a1ee591`, merged PR #255.
The accepted implementation/test candidate is
`13020130b0a7fb0a9741c9148ce157f1ecbae070`. Its final local runs preceded the
checkpoint commit; retained input hashes match the published bytes, and the
three hosted selected jobs check out that commit explicitly. Earlier Day 11
`dca752f7` and Day 12/13 `7b8ff8c5` packets remain historical evidence for their
own sources. They do not establish the late Day 14 regression witnesses.

This retrospective and the remaining closeout documents are published after
that candidate. Their publication commit identifies the complete sprint diff;
the runtime/build inputs remain checked against the audited candidate. Neither
the earlier green jobs nor source equivalence should be described as a completed
CI run on the new publication SHA.

Completion required genuine configured/header/archive width agreement, one
connected computation using installed public APIs, independent finite numerical
checks, safe representability and failure handling, both-width supported static
consumers, named Linux/macOS/Windows execution and required quality checks.
Component success, metadata-only checks, a 64-bit host or backend selection
telemetry alone could not satisfy that definition.

| Item | Planned | Retrospective state |
| --- | ---: | --- |
| 231.1 Route Inventory | 20 h | Completed. Mapped parsing, construction, public CSC, reconstruction, symbolic factor storage, elimination, materialization, solve and cleanup, including count conversions and allocator ownership. |
| 231.2 Overflow Rejection | 28 h | Completed in scope. Repaired checked text ranges, pointer/count/byte preflight, malformed CSC traversal ordering, growth atomicity and solve workspace handling; added bounded hook/retry witnesses without impossible allocations. |
| 231.3 Numerical Route | 26 h | Completed. Thirteen positive and four qualified failure cases execute at both widths; exact structures and independent residual/forward bounds are protected by corruption controls. |
| 231.4 Installed Consumers | 24 h | Completed for Unix Make/pkg-config, Unix CMake/imported target and native Windows CMake. Matching consumers succeed, opposite widths reject, missing components fail for the intended reason and restored packages solve again. Connected CMake consumers also pass after prefix relocation. |
| 231.5 Hosted Scope | 22 h | Completed on candidate `13020130`. Named GCC, Apple Clang and MSVC selected jobs each execute both widths; downloaded ZIP/source/flags/fixture identities and package matrices pass inspection. |
| 231.6 Quality Closure | 20 h | Completed in scope. Full default Make quality, reviewed CMake parity, selected both-width ASan/UBSan, documentation coverage, registration and claim guards pass. Unsupported local leak detection and unrelated skips remain explicit. |
| **Total** | **140 h** | **All selected implementation/evidence requirements closed; publication CI, independent review and merge/release approval remain distinct.** |

## What Went Well

1. **The public route was made concrete before it was tested.** The factor
   API accepts `SparseMatrix`, not public `SparseCsc`. Freeing the original
   loaded matrix and CSC after reconstruction made that bridge an executable
   data dependency and prevented a passing test from solving the wrong object.
2. **Representability was separated from capacity.** Literal boundary tokens,
   checked unsigned arithmetic, tiny arrays used only after proved early
   rejection and bounded allocation hooks exercised real failure conditions
   without relying on overcommit, OS OOM or a giant allocation succeeding.
3. **Status precedence became testable.** Nonpositive dimensions and oversized
   index text reject as PARSE; representable but impossible storage rejects as
   ALLOC; malformed backed CSC arrays reject as BADARG. The corpus preserves
   those distinctions rather than accepting any failure as sufficient.
4. **The numerical authority is independent and finite-aware.** Mathematical
   constants/formulas and the separate fixture reader define expectations.
   Corruption controls reject wrong vectors, status, backend, width and CSC
   contents, including NaN/Inf. External 70-digit decimal recomputation checks
   printed functional solutions without calling production SpMV or factorization.
5. **Installed proof executes the same computation.** A standalone public-only
   program loads the frozen file, checks CSC/reconstruction, forces the selected
   backend and solves. Generic inserted-matrix LU smoke is retained as a
   separate package check, not substituted for this route.
6. **Package failure causes are qualified.** Opposite definitions, mixed
   archives, missing archive/configuration and cache rebinding have intended
   diagnostics and restoration checks. Missing-archive linkage cannot be
   accidentally satisfied by an unrelated missing fixture or header failure.
7. **Native Windows proof tested LLP64 and filesystem behavior.** MSVC x64
   checks `long=4`, `size_t=8`, actual index widths, Release target definitions,
   temporary-file lifetimes and paths containing spaces. Its CMake/static
   surface remains distinct from Unix Make/pkg-config execution.
8. **Failures were retained rather than relabeled.** Narrower or failed
   checkpoints stayed superseded. Relevant source changes triggered fresh
   selected jobs and downloaded receipt inspection at a named candidate.
9. **The frozen-case ledger improved closeout.** Mapping all 38 requirements
   to direct witnesses exposed two remaining omissions that aggregate green
   owners had not revealed. The final candidate includes those regressions.

## What Did Not Go Well

1. **Component breadth initially hid missing connections.** Existing width,
   conversion, factor and installed smoke tests did not prove one data path
   from a file through reconstructed CSC input to the selected solve.
2. **Existing parsing did not provide a portable text-range contract.** Direct
   scanf conversions and zero-dimension classification required repair. An
   observed rejection on one width/compiler was not sufficient evidence of
   checked range handling on another.
3. **Arithmetic checks were uneven across representations.** Signed
   `dimension+1` expressions, raw byte products, CSC validation before storage
   preflight and solve workspace allocation needed consistent selected-path
   checks. Reusing one checked helper did not automatically close every caller.
4. **Temporary-file isolation surfaced through test interference.** Early
   simultaneous sanitizer runs shared helper filenames and failed I/O assertions.
   Distinct temporary directories resolved the collision; no production memory
   defect was inferred from those runs.
5. **Hosted coverage and portability needed repair after registration.** The
   initial selected jobs omitted dedicated bounds owners at both widths. Linux
   analyzer diagnostics then required explicit scanner EOF/NUL and ASCII-digit
   reasoning. Those fixes needed new source-bound runs, not just workflow edits.
6. **Native diagnostics and publication ownership were too narrowly assumed.**
   Windows emitted LNK1181 for a deliberately absent archive while the harness
   expected LNK1104. The receipt upload also needed a precisely owned exception
   in the existing PowerShell guard. Neither issue justified a broad allowance.
7. **Two requirement-level witnesses were found late.** Nonempty loader failure
   recovery had not swept every intercepted allocation, and solve-before-factor
   was not asserted on the actual reconstructed matrix. Day 14 added both,
   reran full local gates and refreshed all three hosted selected jobs.
8. **Documentation lagged verified support.** INSTALL still described selected
   hosted width work as not green and Windows as default-width-only. The final
   guide now names the tested scope without promoting unsupported algorithms.
9. **Evidence has real limits and retention cost.** Local Apple ASan rejects
   leak detection. Hosted compact receipts omit binary bytes and installed
   vectors. Fourteen-day artifact retention and ignored raw bundles require
   deliberate preservation for later independent review.

## Final Metrics and Supported Claim

| Measure | Final audited result |
| --- | --- |
| Frozen requirements | 38 original case IDs and width-applicability sets reconciled; historical Day 2 `planned` rows preserved |
| Functional corpus | 17 unique cases per width: 13 positive and four factor/shape failures; positive dimensions 4–100 |
| Required bounds/recovery groups | 12 at each width, including the late nonempty-loader sweep |
| Focused owner inventory | Functional 11, I/O 30, CSR/CSC 24, CSC Cholesky 96: 161 framework groups per width, no selected failures/skips |
| Final selected ASan+UBSan assertions | 38,766 at idx32; 38,782 at idx64; no detected invalid access or undefined behavior |
| Nonempty load sweep | Two small general/symmetric fixtures; observed budgets 0–8 fail, first success at 9, hook disposition and fresh retry checked each time; count is source-specific, not ABI |
| Other selected failure boundaries | Four export, six reconstructed-shell-array, four factor-storage and two growth failure positions; fixed scalar factor fixture succeeds at budget 35; same-factor solve-workspace retry passes |
| Unix installed proof, each final hosted job | Six observations across Make/pkg-config and CMake/imported-target/pkg-config at both widths; 24 package rejections and two cache recoveries |
| Windows installed proof | Two native MSVC/CMake widths and ten package rejections; LLP64 and spaced paths verified |
| Full local runtime/parity | 62 default Make owners; 69 CTest names/executions, including seven focused selectors; full idx64 suite not claimed |
| Full-suite framework skips | Three intentional skip/default-opt-in controls and one guarded ND environment-weight case outside this route; no skipped selected group |
| Final artifact inspection | 268 Linux, 268 macOS and 245 Windows receipt files; source/run/attempt, ZIP digests, safe members, flags, widths and inventories verified |
| Input identity | 246 code/build/gate input fingerprints checked against the accepted candidate |
| Cross-platform numerical agreement | Exact structures/statuses; maximum solution difference `1.7053025658242404e-12`, within the frozen bound |
| Documentation | All 18 checked-in public headers have generated coverage; public route guide, width support table, working notes and handoff aligned |
| Public compatibility | No public layout/signature change; static-only packages and default idx32 retained; numerical tolerances unchanged |

The supported sentence is: **“For the recorded Matrix Market/public-CSC/
reconstruction/forced no-reorder CSC Cholesky/solve route, Sprint 231 establishes
genuine 32/64-bit execution, independent finite numerical acceptance, bounded
metadata rejection and selected failure recovery through the supported installed
consumers on the named GCC, Apple Clang and MSVC jobs.”**

This does not establish arbitrary huge allocations, universal 64-bit algorithms,
other Matrix Market formats, reordering, external dense backends, the older
heuristic converter, shared-library ABI, Windows Make/pkg-config execution,
automatic pkg-config relocation, all-allocator failures, a general leak detector,
performance superiority or state-of-the-art status.

## Source-Bound Hosted Evidence

All rows below are candidate `13020130b0a7fb0a9741c9148ce157f1ecbae070`, attempt 1.

| Surface | Selected job | Artifact | Verified ZIP SHA-256 |
| --- | --- | --- | --- |
| Linux/GCC | [153990447707](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344796/job/153990447707) | `17074095539` | `b5b946010a1713df9d57ef637bf72fd21aafb08b3d26ee2308004d30ec27b5dd` |
| macOS/Apple Clang | [153990446967](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344797/job/153990446967) | `17071789308` | `8cbf29cbb1e3c1ef23226ff521932b45f5295e30e86de9d4762b24606ba442d9` |
| Windows/MSVC | [153990446879](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344805/job/153990446879) | `17072972948` | `634bda472f446c3c7a0a01859b4432b42ae95eef262e0f61ab6c5122a34e0d07` |

The [native PowerShell job](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344805/job/153990446697)
also passes its 12 owned snippets. The final
[Linux](artifacts/day14-linux-hosted-audit.json),
[macOS](artifacts/day14-macos-hosted-audit.json) and
[Windows](artifacts/day14-windows-hosted-audit.json) audits retain per-file hashes,
compiler configuration and numerical observations. The
[final verifier](artifacts/day14-verify-final-packet.py) reproduces the acceptance
decision without executing ZIP contents. Its superseded-source control rejects
attempted reuse of the earlier packet after the late test changes.

Recorded binary hashes are inventory evidence, not independent binary-content
inspection. Decimal recomputation uses printed functional vectors; installed
programs check their vectors internally and print metrics. Local raw logs and
downloaded bundles remain ignored, with paths and hashes in the handoff. Preserve
them before hosted retention expires if later independent inspection is needed.

## Daily Evidence

- [Day 1 route/index inventory](artifacts/day1-route-and-index-inventory.md)
- [Day 2 route and acceptance contract](artifacts/day2-route-and-acceptance-contract.md)
  and [frozen cases](artifacts/day2-route-case-matrix.tsv)
- [Day 3 bounded parser/metadata regressions](artifacts/day3-bounded-metadata-regressions.md)
- [Day 4 CSC arithmetic, validation and cleanup](artifacts/day4-csc-arithmetic-and-cleanup.md)
- [Day 5 failure closure and numerical seed](artifacts/day5-failure-closure-and-oracle-seed.md)
- [Day 6 connected route](artifacts/day6-connected-input-to-solve-route.md)
- [Day 7 corpus and width parity](artifacts/day7-numerical-corpus-and-width-parity.md)
- [Day 8 numerical closure and installed consumer](artifacts/day8-installed-route-and-numerical-closure.md)
- [Day 9 installed static width matrix](artifacts/day9-installed-static-consumer-matrix.md)
- [Day 10 package negatives and hosted registration](artifacts/day10-package-negatives-and-hosted-registration.md)
- [Day 11 hosted Linux/macOS evidence](artifacts/day11-hosted-linux-macos-evidence.md)
- [Day 12 native Windows and platform reconciliation](artifacts/day12-windows-subset-and-platform-reconciliation.md)
- [Day 13 quality, sanitizers and documentation](artifacts/day13-quality-sanitizer-and-documentation.md)
- [Day 14 final verification/handoff](artifacts/day14-final-verification-and-handoff.md),
  [case reconciliation](artifacts/day14-case-reconciliation.tsv) and
  [Sprint 232/retrospective inputs](artifacts/day14-sprint232-handoff-and-retrospective-input.md)

## Actions and Residual Handoff

Sprint 232 should freeze the final public/CLI/evidence behavior before selecting
one bounded C implementation/test responsibility and one oversized evidence tool
for extraction. The handoff names candidate files; it does not claim that an
extraction seam has already been selected or implemented.

1. Establish the case-to-owner ledger at the start of future work, then require
   semantic witnesses before calling aggregate owner coverage complete.
2. Replace brittle workflow-count assumptions with Sprint 232's declared checked
   registry while retaining fail-closed missing/renamed/provenance mutations.
3. Preserve the independent fixtures, finite-aware oracle, error precedence,
   ownership and retry invariants. Internal allocation counts may change if the
   complete bounded sweep and refreshed evidence remain valid.
4. Refresh affected compiler/width/package cells after runtime, build, fixture,
   oracle, consumer or registration changes. Do not promote old URLs as proof of
   changed source or infer a native result from local tooling transport tests.
5. Keep unsupported algorithm/capacity/package scope and leak-detector limits
   explicit. They are deferred capabilities, not unfinished parts silently
   included in this selected-route closure.

If a new exact-head failure contradicts the selected contract, preserve the
failing receipt, reproduce it under its compiler/width, repair the narrowest
cause and refresh affected proof. Do not relax the oracle or suppress a required
owner merely to recover green CI. Any rollback must keep implementation,
owner tests, package guidance and gate registration consistent.

After publication, PR #256 is the single Sprint 231 review vehicle. Its new head
must receive normal CI before merge. This retrospective closes the selected
technical work; it does not supply independent human approval or authorize a
merge, release or broader capability claim.
