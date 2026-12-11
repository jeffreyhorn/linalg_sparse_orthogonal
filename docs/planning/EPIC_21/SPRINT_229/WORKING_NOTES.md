# Sprint 229 Working Notes

**Branch:** `sprint-229`

**Base commit:** `075a94c1fffa254174a6e8ebe24bd7f5a588befa`

**Scope:** Complete one coherent CG status, iteration, residual, callback, history, and reusable-workspace contract across assembled one-shot, reusable-handle, matrix-free, and block entry points.

**Current decision:** Sprint 229 is complete at exact CG source head `df7c1e77794afd1ab38b6416c2c14a97369213d5`. The final clean local quality sequence passes, the already source-identical ASan/UBSan/TSan and full 32/64-bit CMake evidence remains green, and all six final-head Linux GCC, Apple Clang, and MSVC focused cells discover exactly three aliases and pass 3/3. The first complete PR-head run then exposed and locally closed two CI ownership-guard drifts: the Windows validator now expects the 66-test CMake surface, and the selected-Cholesky source mutation is scoped to its own job. No fixture, tolerance, ABI, or ownership rule was weakened; conclusions remain CG-specific.

## Day-by-day ledger

| Day | Work and decision | Evidence | Open condition |
| --- | --- | --- | --- |
| 1 | Traced all public CG declarations through their implementation and workspace owners; recorded validation, initial and post-update convergence, recurrence, iteration, callback/history, final verification, result, and cleanup behavior; classified known cross-surface differences; inventoried direct and secondary test owners; and passed the three focused owner suites in isolated 32-bit and 64-bit Make trees. | [Day 1 CG surface and contract inventory](artifacts/day1-cg-surface-and-contract-inventory.md) | Day 2 must freeze NaN tolerance handling, completed-step accounting on stagnation/late breakdown, block option semantics, callback-error outputs, block breakdown aggregation, and reusable-handle growth/failure guarantees before oracle or repair work. |
| 2 | Froze validation precedence; finite tolerance; initial, zero-budget, completed-step, breakdown, stagnation and final-verification rules; scalar and block callback/history sequences; status-qualified outputs; block aggregation; preconditioner classification; and reusable-handle recovery. Added a 25-row table-driven oracle schema with independent analytical, power-of-two, long-double, trace, allocation, and classification authorities. | [Day 2 numerical and lifecycle contract](artifacts/day2-cg-numerical-and-lifecycle-contract.md), [oracle schema](artifacts/day2-cg-oracle-schema.tsv) | Day 3 must encode the assembled one-shot/reusable subset, pin exact fixture values and iteration counts, and demonstrate that the oracle catches off-by-one and unused-recurrence mutations. |
| 3 | Added an eight-fixture assembled scalar oracle to `test_iterative`; ran every fixture through one-shot and reusable-handle paths; independently recomputed finite true residuals from dense constants; pinned exact status, update, callback, progress, history, preconditioner-call, and solution expectations; and added direct mutation-sensitivity checks. | [Day 3 assembled CG oracle](artifacts/day3-assembled-cg-oracle.md), `tests/test_cg_contract_helpers.h` | Day 4 extends the same authority to extreme scale, matrix-free operators, block aggregation, and invalid/stateful preconditioners. |
| 4 | Added counted extreme-scale and subnormal matrix-free fixtures; positive, zero, negative, non-finite, large-scale, and stateful preconditioners; mixed-initial, mixed-budget, and partial-breakdown block fixtures; and fixed pre-repair discrepancy probes. Confirmed useful block output/residual information survives another column's failure. | [Day 4 scale/matrix-free/block oracle](artifacts/day4-scale-matrix-free-block-oracle.md), [pre-repair discrepancies](artifacts/day4-pre-repair-discrepancies.md), `tests/test_cg_scale_mf_helpers.h`, `tests/test_cg_block_contract_helpers.h` | Day 5 reviews oracle independence and turns each fixed discrepancy into an accepted repair target without broadening hard-error output promises. |
| 5 | Accepted the oracle after reviewing independence, tolerances, deterministic construction, iteration authority, status-qualified assertions, and diagnostics. Added mutation checks for callback timing, result initialization, and block aggregation. Introduced only shared finite-option, history-clamp, and terminal-publication helpers, closing non-finite tolerance validation across CG surfaces. | [Day 5 oracle review and shared-helper design](artifacts/day5-oracle-review-and-shared-helper-design.md), updated [discrepancy ledger](artifacts/day4-pre-repair-discrepancies.md) | Days 6–8 repair the nine remaining surface-owned discrepancies without moving completed-step policy into a misleading common abstraction. |
| 6 | Repaired assembled one-shot/reusable CG recurrence classification and completed-step accounting. Added paired route regressions for initial negative/zero products, nonpositive curvature, post-update stagnation, late breakdown, selected numeric failure, exact callback/history counts, final verification, and handle recovery. | [Day 6 assembled CG repair](artifacts/day6-assembled-cg-repair.md), updated [discrepancy ledger](artifacts/day4-pre-repair-discrepancies.md) | Day 7 applies the same frozen scalar semantics to the independently owned matrix-free loop. |
| 7 | Repaired matrix-free CG recurrence classification and completed-step accounting while preserving hard operator/preconditioner error propagation. Added exact call-count regressions and an assembled-versus-matrix-free differential corpus covering convergence, stagnation, and breakdown. | [Day 7 matrix-free CG repair](artifacts/day7-matrix-free-cg-repair.md), updated [discrepancy ledger](artifacts/day4-pre-repair-discrepancies.md) | Day 8 repairs block active-column lifecycle, aggregation, and observability without changing either scalar loop. |
| 8 | Repaired block CG active-column lifecycle, productive shared-step accounting, aggregate callbacks/history/stagnation/breakdown, recurrence classification, cancellation publication, and final verification. Added scalar-column differential evidence and assigned every remaining lifecycle/failure case to Days 9–10. | [Day 8 block CG repair and lifecycle matrix](artifacts/day8-block-cg-repair-and-lifecycle-matrix.md), updated [discrepancy ledger](artifacts/day4-pre-repair-discrepancies.md) | Day 9 proves prepared-handle capacity, growth, failure recovery, and repeated-use transitions. |
| 9 | Proved exact/smaller prepare reuse without allocation, monotonic capacity metadata, atomic failed growth, successful retry, implicit solve growth, dimension alternation, and recovery after every selected terminal class. | [Day 9 handle preparation, growth, and reuse](artifacts/day9-handle-preparation-growth-and-reuse.md), `tests/test_iterative_handle_helpers.h` | Day 10 closes block/one-shot allocation interruption, callback reentrancy, cleanup stress, and independent concurrency. |
| 10 | Failed and retried all three one-shot and all three block allocation boundaries four times each; proved nested solver work from callbacks; ran 256 concurrent independent handle/matrix-free solves; and passed the full maintained UBSan suite. | [Day 10 allocation, callback, and reentrancy closure](artifacts/day10-allocation-callback-and-reentrancy-closure.md), `tests/test_iterative_handle_helpers.h`, `tests/test_cg_block_contract_helpers.h`, `tests/test_threads.c` | Day 11 registers a named focused contract surface and defines exact-head GCC, Apple Clang, and MSVC gates. |
| 11 | Froze the three owner executables, added a named Make gate and CTest aliases, proved exact 32/64-bit local discovery/execution, and added exact-head GCC, Apple Clang, and MSVC matrix jobs with explicit compiler, width, timeout, and diagnostics. | [Day 11 focused registration and hosted gates](artifacts/day11-focused-registration-and-hosted-gates.md), `tests/test_cg_contract_gate_registration.py`, `Makefile`, `CMakeLists.txt`, `.github/workflows/{ci,macos-ci,windows-ci}.yml` | Day 12 must execute the hosted matrices and retain exact-head URLs/logs; Day 11 makes no hosted-pass claim. |
| 12 | Passed local Apple Clang 17/GCC 15 preflight, committed candidate `0c665415`, opened draft PR #254, and accepted six exact-head Linux GCC, hosted Apple Clang, and MSVC 32/64-bit focused cells with exact three-alias discovery and execution. | [Day 12 hosted compiler matrix](artifacts/day12-hosted-compiler-matrix.md), [PR #254](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/254), ignored `build/sprint229-day12/` trees | Day 13 audits source binding and begins full quality closure; any later source/test change requires focused reruns. |
| 13 | Re-audited all six exact-candidate jobs and log hashes; published status, completed-update, callback/history, final-residual, block-aggregation, and handle-concurrency guarantees; passed full direct, lint, docs, sanitizer, allocation-failure, 32-bit CMake, and 64-bit CMake checks. | [Day 13 hosted audit and quality closure](artifacts/day13-hosted-audit-and-quality-closure.md), `include/sparse_iterative.h` | Day 14 must commit the final source head, rerun all six hosted focused cells because the public header changed, then execute the final clean closure sequence. |
| 14 | Committed final source head `df7c1e77`, reran and audited all six compiler/width cells, passed the final clean local quality and CMake sequence, reviewed status-qualified assertions, and published limits and rollback guidance. | [Day 14 final verification and handoff](artifacts/day14-final-verification-and-handoff.md), [PR #254](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/254) | None in Sprint 229 scope; prepare the retrospective without extending the result to other Krylov families. |

## Evidence ledger

| Evidence | Current state | Required next proof |
| --- | --- | --- |
| Public entry points | `sparse_solve_cg`, `sparse_solve_cg_with_handle`, `sparse_solve_cg_mf`, and `sparse_cg_solve_block`; lifecycle through `sparse_iter_handle_init`, `sparse_iter_handle_prepare_cg`, and `sparse_iter_handle_free` | Days 3–4 encode each applicable terminal path from the frozen Day 2 contract. |
| Assembled implementation | One-shot creates a temporary handle and delegates to `sparse_solve_cg_with_handle`, which delegates to `sparse_solve_cg_with_workspace_internal` | Day 3 proves one-shot/handle parity over eight deterministic fixtures and reused-handle state. |
| Matrix-free implementation | Independent scalar loop in `sparse_solve_cg_mf`; local four-vector workspace; callback errors propagated | Day 7 closes scalar parity and pins initial, attempted-update, and final-verification operator calls plus recurrence preconditioner calls. |
| Block implementation | Independent shared-SpMV loop in `sparse_cg_solve_block`; explicit active/converged/broken states; aggregate callbacks, progress, history, stagnation, breakdown, completed steps, and final verification | Day 8 closes every block discrepancy and matches independent scalar-column solutions and aggregate outcomes. |
| Scalar workspace | Reusable owner with four `n`-element double vectors: `r`, `z`, `p`, and `Ap`; high-water capacity is monotonic | Day 9 proves prepare, growth, failed-growth preservation, retry, on-demand resize, dimension alternation, and sequential terminal recovery. |
| Block workspace | One local contiguous double owner for four `n*nrhs` vectors plus three `nrhs` arrays, one integer state owner, and an optional stagnation tracker | Day 10 fails all three boundaries repeatedly, verifies output guarantees, and proves successful retry. |
| Caller ownership | `A`, `b`/`B`, `x`/`X`, options, preconditioner/operator contexts, result, and residual-history buffers remain caller-owned; callbacks borrow progress data | Day 2 must state output guarantees for every return class. |
| Initial convergence | Frozen before preconditioner and recurrence setup; zero budget also skips recurrence work and returns finite initial residual | Day 3 pins zero calls/history for ordinary assembled cases; Day 4 adds extreme-scale and other-surface regressions. |
| Post-update convergence | Frozen before another recurrence; every successful `x`/`r` update increments completed iterations exactly once | Day 3 rejects an off-by-one count and an extra preconditioner call after exact one-step convergence; later days add stagnation and late-breakdown cases. |
| Final verification | Required after every normal terminal condition; final true residual controls success/not-converged | Day 3 independently accumulates `b-Ax` in long double from dense fixture data for every successful/exhausted assembled run. |
| Result guarantees | Success/not-converged and selected numeric failures have strong status-qualified fields; hard errors retain only explicit ownership/lifecycle promises | Tests must not assert zeroed fields for generic hard errors. |
| Tolerance validation | Frozen finite and nonnegative; NaN and either infinity return `SPARSE_ERR_BADARG` before numerical work | Day 5 closes this across assembled/reusable, matrix-free, and block CG with one private validator and call-suppression regressions. |
| Completed-step accounting | Number of successful solution/residual updates for scalar paths and productive shared updates for block, including an update preceding stagnation or late breakdown | Days 6–8 close assembled/reusable, matrix-free, and block accounting. |
| Block observability | One aggregate pre-update callback/progress event and one maximum post-update history sample per productive shared step; per-column breakdown aggregates | Day 8 callback, short-history, cancellation, stagnation, and mixed-column tests close this contract. |
| Handle lifecycle | Capacity survives failed growth; every solve starts fresh; handle remains reusable after success, exhaustion, breakdown, numeric failure, cancellation, allocation, invalid preconditioning, and propagated preconditioner failure | Days 9–10 close sequential preparation/growth/reuse, interruption cleanup, nested callback work, and concurrent independent handles. |
| Preconditioner classification | Non-finite output/product is numeric failure; negative finite `r^Tz` is `BADARG`; zero finite product above tolerance is breakdown | Days 6–8 close initial and late classification across all CG surfaces with exact call and aggregate-state tests. |
| Oracle schema | 25 rows bind surfaces to status, completed iterations, flags, traces, calls, residual class, output rule, and independent authority | Day 5 review accepts the authority after adding poisoned-result, callback-timing, and block-aggregation mutations. |
| Test registration | `make cg-contract-gate` executes `test_iterative`, `test_block_solvers`, and `test_threads`; CTest aliases `cg_contract_iterative`, `cg_contract_block`, and `cg_contract_threads` share the exact `cg_contract` label and 120-second timeout | Day 12 retains hosted named-discovery and verbose-execution evidence for all compiler/width lanes. |
| Public CG documentation | `include/sparse_iterative.h` now states completed-update counting, callback/history ordering, initial and post-update recurrence suppression, final verification, preconditioner classification, block aggregation, matrix-free parity, and independent-handle concurrency | Day 14 confirms generated docs and hosted focused aliases at the proposed final source head. |
| Hosted source binding | Six Day 12 jobs and retained log digests are audited at candidate `0c665415`; every cell discovered exactly three aliases and passed 3/3 | Public-header changes after the candidate require a six-cell final-head rerun on Day 14. |
| Final source binding | Source commit `df7c1e77794afd1ab38b6416c2c14a97369213d5`, tree `5533847f84c507a970b20c5300e0eabeee603efc`; six final hosted logs independently show exact SHA, compiler, width, three aliases, and 3/3 pass | Closed; rerun only if CG source, declaration, focused test, registration, or gate changes. |
| 32-bit focused baseline | Day 10 raises `test_iterative` to 114/1,513 and `test_block_solvers` to 31/580; `test_threads` is 9/165; Day 1's unchanged `test_stagnation` baseline is 47/322 | Preserve during focused registration and hosted work. |
| 64-bit focused baseline | Isolated 64-bit trees match the 32-bit 114/1,513 iterative, 31/580 block, and 9/165 thread tests/assertions; unchanged stagnation owner retains its prior baseline | Preserve during focused registration and hosted work. |

## Day 1 verification

### Environment

- Host: Darwin 24.6.0, x86_64.
- Compiler: Apple Clang 17.0.0 (`clang-1700.6.4.2`).
- Make: GNU Make 3.81.
- CMake: 4.4.4.
- Source: `075a94c1fffa254174a6e8ebe24bd7f5a588befa` plus the uncommitted Sprint 229 planning documents.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make BUILDDIR=build/sprint229-day1-idx32 SPARSE_IDX_BITS=32 build/sprint229-day1-idx32/test_iterative build/sprint229-day1-idx32/test_block_solvers build/sprint229-day1-idx32/test_stagnation` | Exit 0; isolated focused binaries built with maintained Make flags. |
| `build/sprint229-day1-idx32/test_iterative` | Exit 0; 97 tests, 807 assertions, zero failures/skips. |
| `build/sprint229-day1-idx32/test_block_solvers` | Exit 0; 20 tests, 201 assertions, zero failures/skips. |
| `build/sprint229-day1-idx32/test_stagnation` | Exit 0; 47 tests, 322 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day1-idx64 SPARSE_IDX_BITS=64 build/sprint229-day1-idx64/test_iterative build/sprint229-day1-idx64/test_block_solvers build/sprint229-day1-idx64/test_stagnation` | Exit 0; isolated 64-bit focused binaries built. |
| `build/sprint229-day1-idx64/test_iterative` | Exit 0; 97 tests, 807 assertions, zero failures/skips. |
| `build/sprint229-day1-idx64/test_block_solvers` | Exit 0; 20 tests, 201 assertions, zero failures/skips. |
| `build/sprint229-day1-idx64/test_stagnation` | Exit 0; 47 tests, 322 assertions, zero failures/skips. |

### Completion state

- All supported CG entry points and the public reusable object have named implementation and test owners.
- Validation, convergence, recurrence, iteration, callback/history, final verification, result, output, and cleanup behavior is inventoried.
- Known differences are classified as current contract, unspecified behavior, or candidate repair.
- Both supported index-width focused baselines pass.
- Production C/header changes: none. The conditional full `make format && make lint && make test` chain is not triggered by Day 1.

## Day 2 verification

- Reconciled the Day 1 implementation inventory with the Epic completion language and public result/output boundaries.
- Froze one completed-update definition for scalar and block iteration counts.
- Froze finite nonnegative tolerance, preconditioner classification, normal final verification, callback/history ordering, cancellation behavior, block aggregate precedence, and reusable-handle recovery.
- Preserved narrow hard-error guarantees instead of requiring misleading residual/result values after invalid input, allocation, or propagated callbacks.
- Added 25 schema rows spanning trivial, convergence, budget, breakdown, stagnation, computed numeric, invalid preconditioner, cancellation, validation, handle lifecycle, and block aggregation cases.
- Day 2 changes only Markdown and TSV evidence. Documentation, TSV shape/uniqueness, and whitespace checks are the required validation; no C/header change triggers the full C-quality chain.

## Day 3 verification

### Implemented corpus

- Added `tests/test_cg_contract_helpers.h` and included its two tests in the maintained `test_iterative` executable.
- Encoded eight dense-authority SPD fixtures and ran each through assembled one-shot and reusable-handle CG.
- Reused one explicitly prepared four-row handle across fixture dimensions to detect stale Krylov state.
- Verified exact terminal status, convergence flags, completed-update counts, identity-preconditioner calls, verbose callback events, progress events, residual-history counts, finite trace values, final vectors, and independently recomputed residuals.
- Demonstrated that the oracle rejects synthetic off-by-one, unused recurrence, callback, history, and residual mutations.
- Kept the CTest target inventory unchanged; focused contract registration remains Day 11 work.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make BUILDDIR=build/sprint229-day3-probe SPARSE_IDX_BITS=32 build/sprint229-day3-probe/test_iterative && build/sprint229-day3-probe/test_iterative` | Exit 0; 99 tests, 1,024 assertions, zero failures/skips. |
| `make format && make lint && make test` | Exit 0; formatting, strict warning compile, clang-tidy, cppcheck, and all maintained Make test binaries passed. |
| `make BUILDDIR=build/sprint229-day3-idx64 SPARSE_IDX_BITS=64 build/sprint229-day3-idx64/test_iterative && build/sprint229-day3-idx64/test_iterative` | Exit 0; 64-bit oracle and full iterative suite passed with 99 tests and 1,024 assertions. |
| `make docs-check` | Exit 0; repository documentation checks passed. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Ordinary assembled scalar CG has one deterministic oracle shared by one-shot and reusable-handle entry points.
- Zero RHS, initial convergence, zero budget, one-step convergence, one-step exhaustion, two-eigenvalue, tridiagonal, and ill-conditioned fixtures have pinned executable expectations.
- Every successful or exhausted run has a finite independently recomputed relative residual.
- The oracle directly detects completed-count and unused-recurrence mutations required by the Day 3 completion criteria.
- Day 4 can extend the authority to extreme-scale, matrix-free, block, and invalid/stateful-preconditioner behavior without changing the Day 3 expected records.

## Day 4 verification

### Implemented corpus

- Added counted matrix-free identity, diagonal, and structured operators whose exact invocation totals expose recurrence work performed after convergence or budget exhaustion.
- Added power-of-two extreme-scale and smallest-subnormal fixtures so expected residuals and tolerance decisions do not depend on a second implementation of the product algorithm.
- Added positive, zero, negative, non-finite, large-scale, and stateful preconditioners with exact call accounting.
- Added mixed-column block fixtures for initial convergence, active work, zero budget, partial breakdown, and classified preconditioner output.
- Preserved successful column data and finite aggregate residual information when another block column fails.
- Encoded fixed pre-repair discrepancy totals rather than weakening the frozen Day 2 contract to match current behavior.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make BUILDDIR=build/sprint229-day4-probe SPARSE_IDX_BITS=32 build/sprint229-day4-probe/test_iterative build/sprint229-day4-probe/test_block_solvers && build/sprint229-day4-probe/test_iterative && build/sprint229-day4-probe/test_block_solvers` | Exit 0; 102 iterative tests with 1,068 assertions and 24 block tests with 247 assertions passed with zero failures/skips. |
| `make format && make lint && make test` | Exit 0; formatting, tooling checks, strict warning compilation, clang-tidy, cppcheck, and every maintained Make test binary passed. |
| `make BUILDDIR=build/sprint229-day4-idx64 SPARSE_IDX_BITS=64 build/sprint229-day4-idx64/test_iterative build/sprint229-day4-idx64/test_block_solvers && build/sprint229-day4-idx64/test_iterative && build/sprint229-day4-idx64/test_block_solvers` | Exit 0; the 64-bit build passed the same 102/1,068 iterative and 24/247 block tests/assertions. |

### Completion state

- All three CG implementations now have executable ordering probes showing tolerance-qualified initial and post-update convergence precedes unused recurrence setup.
- Matrix-free call counts distinguish initial residual evaluation, completed updates, and final verification.
- Mixed block columns retain valid solution and residual data when another column converges early, exhausts its budget, or breaks down.
- Current classification and observability differences remain explicit repair targets; no production source or public header changed on Day 4.

## Day 5 verification

### Review and implementation

- Reviewed every executable oracle source for independent expected values, residual authority, deterministic construction, tolerance choice, expected iteration ownership, status qualification, and diagnostic ownership.
- Seeded valid-run result structs with contradictory stale values so terminal publication must replace every contract field.
- Added explicit callback/progress sequence matching and mutations that shift zero-based event timing.
- Added an independent partial-breakdown aggregate record and mutations for iteration count, breakdown, maximum residual, and callback publication.
- Added one private CG option validator and regressions proving assembled, reusable, matrix-free, and block entry points reject NaN and both infinities before operator or preconditioner work.
- Shared complete normal-terminal result publication and history clamping while retaining surface-owned completed-step control flow.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day5-probe SPARSE_IDX_BITS=32 build/sprint229-day5-probe/test_iterative build/sprint229-day5-probe/test_block_solvers && build/sprint229-day5-probe/test_iterative && build/sprint229-day5-probe/test_block_solvers` | Exit 0; 103 iterative tests with 1,022 assertions and 25 block tests with 258 assertions passed. |
| `make BUILDDIR=build/sprint229-day5-idx64 SPARSE_IDX_BITS=64 build/sprint229-day5-idx64/test_iterative build/sprint229-day5-idx64/test_block_solvers && build/sprint229-day5-idx64/test_iterative && build/sprint229-day5-idx64/test_block_solvers` | Exit 0; the same 103/1,022 iterative and 25/258 block tests/assertions passed. |
| `make format && make lint && make test` | Exit 0; formatting, tooling checks, strict warning compilation, clang-tidy, cppcheck, and every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage checks passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- The independent CG oracle is accepted as the Sprint 229 repair authority.
- Representative convergence-ordering, completed-step, callback-timing, result-initialization, and block-aggregation mutations are rejected.
- Shared code exists only for finite option validation, scaled residuals, history clamping, and complete terminal publication.
- D4-09 is closed. Nine surface-specific discrepancies remain explicit and assigned to Days 6–8.

## Day 6 verification

### Repair and corpus

- Replaced assembled CG's overloaded loop-index accounting with an explicit completed-update counter while retaining zero-based pre-update callback and progress events.
- Classified negative finite initial and recurrence `r^Tz` as `SPARSE_ERR_BADARG`, zero/tolerance-zero products as breakdown, and nonpositive/tolerance-zero `p^T A p` as pre-update breakdown.
- Incremented the completed count immediately after a validated `x/r` update and history record, so stagnation, late breakdown, and selected numeric failures cannot discard completed work.
- Preserved initial/post-update convergence ordering, budget suppression of unused recurrence work, and final true-residual verification for every normal terminal.
- Ran initial classification, negative-curvature, stagnation, late-breakdown, late-numeric, callback/history, and reusable-recovery regressions through both assembled public routes.
- Closed D4-01 while retaining D4-02 for the independent matrix-free Day 7 repair.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed on the final tree. |
| `make BUILDDIR=build/sprint229-day6-idx32 SPARSE_IDX_BITS=32 build/sprint229-day6-idx32/test_iterative && build/sprint229-day6-idx32/test_iterative` | Exit 0; 105 tests, 1,131 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day6-idx64 SPARSE_IDX_BITS=64 build/sprint229-day6-idx64/test_iterative && build/sprint229-day6-idx64/test_iterative` | Exit 0; the same 105 tests and 1,131 assertions passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Assembled one-shot and reusable-handle CG satisfy every selected initial, completed-step, final-verification, callback, history, classification, and recovery case.
- The same prepared handle remains usable after negative-preconditioner rejection and after selected normal/numeric terminals.
- No tolerance-qualified finite assembled solution invokes an unused recurrence, and every successful finite update contributes exactly one reported iteration and at most one history entry.
- Day 7 can repair the matrix-free loop independently without changing assembled control flow or weakening hard-error result guarantees.

## Day 7 verification

### Repair and differential corpus

- Replaced matrix-free CG's overloaded loop-index accounting with an explicit completed-update counter while retaining zero-based pre-update callback and progress events.
- Classified negative finite initial and recurrence `r^Tz` as `SPARSE_ERR_BADARG`, zero/tolerance-zero products as breakdown, and nonpositive/tolerance-zero `p^T A p` as pre-update breakdown.
- Preserved operator-specific ownership: one initial residual call, one call per attempted update, and one final verification call for normal terminals only.
- Propagated operator failures at initial, direction, and final-verification calls and a late preconditioner failure without rewriting them as numerical statuses.
- Compared equivalent assembled and matrix-free convergence, stagnation, and breakdown cases across status, result fields, callbacks, progress, history, residual, solution, and preconditioner calls.
- Closed D4-02; all remaining discrepancy-ledger entries are block-owned Day 8 work.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day7-probe SPARSE_IDX_BITS=32 build/sprint229-day7-probe/test_iterative && build/sprint229-day7-probe/test_iterative` | Exit 0; 109 tests, 1,251 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day7-idx64 SPARSE_IDX_BITS=64 build/sprint229-day7-idx64/test_iterative && build/sprint229-day7-idx64/test_iterative` | Exit 0; the same 109 tests and 1,251 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed on the final tree. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Equivalent assembled and matrix-free systems now match every status-qualified scalar outcome selected by the differential corpus.
- Initial convergence, zero budget, post-update convergence, stagnation, breakdown, and budget exhaustion perform no known-unused recurrence work.
- Exact operator/preconditioner calls distinguish normal final verification from hard callback failures.
- Day 8 can repair block CG independently without changing the now-conforming scalar implementations.

## Day 8 verification

### Repair and differential corpus

- Replaced block CG's binary convergence marker with explicit active, converged, and broken column states.
- Counted only productive shared updates and retained the completed count before stagnation, late breakdown, selected numeric failure, and later cancellation.
- Added one aggregate pre-update progress/verbose event and one maximum post-update history sample per productive shared step, including short-buffer clamping.
- Classified initial and late negative finite `r^Tz` as `SPARSE_ERR_BADARG`, zero/tolerance-zero products as per-column breakdown, and non-finite products as numeric failure.
- Stopped for convergence, budget, no active columns, and stagnation before unused recurrence preparation.
- Preserved a normal final shared SpMV and maximum true-residual publication for convergence, exhaustion, breakdown, and stagnation.
- Compared a three-column block solve with three independent scalar solves and matched solutions, aggregate status, maximum completed count, and maximum residual.
- Enumerated handle preparation/growth/reuse cases for Day 9 and allocation/callback/cleanup/thread cases for Day 10.
- Closed D4-03 through D4-08 and D4-10; with D4-09 already closed, the discrepancy ledger has no open entries.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day8-probe SPARSE_IDX_BITS=32 build/sprint229-day8-probe/test_block_solvers && build/sprint229-day8-probe/test_block_solvers` | Exit 0; 30 tests, 339 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day8-idx64 SPARSE_IDX_BITS=64 build/sprint229-day8-idx64/test_block_solvers && build/sprint229-day8-idx64/test_block_solvers` | Exit 0; the same 30 tests and 339 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Initially or newly converged block columns skip recurrence preparation and retain the correct productive shared-step count.
- Mixed convergence, breakdown, stagnation, budget, cancellation, and selected numeric outcomes satisfy the frozen per-column and aggregate rules.
- Callback/progress/history traces remain exact when columns terminate at different points and when the history buffer is shorter than the completed count.
- Day 9 starts with an explicit, bounded reusable-handle transition matrix rather than an inferred lifecycle scope.

## Day 9 verification

### Preparation, growth, and reuse corpus

- Kept CG workspace `n_capacity` at its high-water value when exact or smaller dimensions are prepared.
- Proved exact-capacity and smaller prepares consume no allocation by leaving the allocation injector armed until the next real growth.
- Proved allocate-before-free growth leaves the old pointer, allocation capacity, and metadata intact after failure.
- Retried failed growth successfully and verified coherent 4-vector capacities at 4, 8, and 12 rows.
- Grew an underprepared handle through a larger solve, then alternated two- and five-row solves without shrinking or stale Krylov state.
- Reused one handle after exhaustion, breakdown, invalid preconditioning, computed numeric failure, propagated preconditioner failure, and cancellation.
- Finished with a fresh-context known-good solve and exact solution, count, residual, callback, progress, preconditioner, and bounded-history assertions.
- Kept caller-owned matrix, vector, option, result, history, and callback-context ownership unchanged.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make BUILDDIR=build/sprint229-day9-probe SPARSE_IDX_BITS=32 build/sprint229-day9-probe/test_iterative && build/sprint229-day9-probe/test_iterative` | Exit 0; 112 tests, 1,363 assertions, zero failures/skips. |
| `make BUILDDIR=build/sprint229-day9-idx64 SPARSE_IDX_BITS=64 build/sprint229-day9-idx64/test_iterative && build/sprint229-day9-idx64/test_iterative` | Exit 0; the same 112 tests and 1,363 assertions passed. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Explicitly prepared, underprepared, and grown CG handles remain reusable after successful and failed solves.
- Failed growth preserves a documented, directly asserted, recoverable handle state and succeeds on retry.
- Capacity, backing allocation, numerical vectors, result fields, history, and callback contexts do not leak stale state across sequential solves.
- Day 10 has a bounded remaining scope: allocation interruption cleanup, reentrant callbacks, repeated cleanup stress, and concurrent independent solves.

## Day 10 verification

### Allocation, callback, and concurrency closure

- Enumerated the real allocation topology and corrected the provisional per-vector model: one-shot CG allocates a temporary handle owner, one contiguous four-vector workspace, and an optional stagnation tracker; block CG allocates one consolidated double workspace, one integer state workspace, and an optional stagnation tracker.
- Injected each of those six boundaries four times, proved deterministic `SPARSE_ERR_ALLOC`, asserted caller-owned output/history behavior, reset the injector, and completed an exact retry.
- Ran a nested one-shot CG solve from each outer verbose callback while a separate progress context and history buffer remained active.
- Ran four threads for 64 solves each, alternating distinct prepared handles and distinct matrix-free contexts, with exact per-thread callback, progress, preconditioner, and operator counts.
- Retained the explicit exclusion on concurrent mutation of one shared handle.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| Focused 32-bit iterative, block, and thread build/execution in `build/sprint229-day10-probe` | Exit 0; 114/1,513 iterative, 31/580 block, and 9/165 thread tests/assertions passed. |
| Focused 64-bit iterative, block, and thread build/execution in `build/sprint229-day10-idx64` | Exit 0; identical test/assertion totals passed. |
| `make sanitize` | Exit 0; every maintained test passed under UndefinedBehaviorSanitizer with no diagnostic. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `git diff --check` | Exit 0; no whitespace errors. |

### Completion state

- Every reachable local one-shot, reusable-owner/growth, and block allocation interruption has a deterministic ownership rule and successful retry.
- Reentrant and concurrent independent solves do not share mutable callback, progress, history, result, operator, preconditioner, or workspace state.
- The local lifecycle/failure corpus is closed; Day 11 owns only focused registration and hosted-gate definition.

## Day 11 verification

### Focused registration and hosted-gate design

- Froze `test_iterative`, `test_block_solvers`, and `test_threads` as the focused owner corpus so existing fixture-level diagnostics remain authoritative.
- Added `make cg-contract-gate`, including a structural registration check and visible execution of all three owners.
- Added the CTest aliases `cg_contract_iterative`, `cg_contract_block`, and `cg_contract_threads`, all with the exact `cg_contract` label and 120-second timeout.
- Added dedicated GCC, Apple Clang, and MSVC jobs for both supported index widths, each with a 15-minute job timeout, exact-ref checkout, explicit SHA verification, compiler identity, named discovery, exact three-test assertion, and verbose focused execution.
- Updated the structured workflow policy inventory from 122 to 137 records and passed all reader, policy, differential, mutation, and local-only checks.
- Recorded narrow compiler, platform, concurrency, build-path, and solver-family exclusions with owners and follow-up conditions.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make cg-contract-gate` | Exit 0; registration passed, followed by 114/1,513 iterative, 31/580 block, and 9/165 thread tests/assertions. |
| 32-bit CMake configure/build plus `ctest -N -L '^cg_contract$'` | Exit 0; exactly three named aliases discovered. |
| 32-bit `ctest -V -L '^cg_contract$' --timeout 120` | Exit 0; all three aliases passed. |
| 64-bit CMake configure/build plus `ctest -N -L '^cg_contract$'` | Exit 0; exactly the same three aliases discovered. |
| 64-bit `ctest -V -L '^cg_contract$' --timeout 120` | Exit 0; all three aliases passed. |
| Structured workflow reader, input, policy, differential, local-only, and mutation suites | Exit 0; all tests passed with the new 137-record inventory. |
| `API_DOCS_PYTHON=/tmp/sprint229-day11-venv/bin/python bash scripts/check_api_docs_local_only.sh` | Exit 0; local-only workflow policy passed. |
| `make format` | Exit 0; all maintained C and header sources formatted. |
| `make lint` | Exit 0; tooling tests, strict warning compilation, clang-tidy, and cppcheck passed. |
| `make test` | Exit 0; every maintained Make test binary passed. |
| `make docs-check` | Exit 0; generated API coverage passed for all 18 checked-in public headers. |
| `make quality-review-cmake-compile` | Exit 0; clean CMake rebuild passed, 66 tests were discovered, and 62 Make tests plus four focused CTest-only selectors satisfied parity. |
| `cmake -E chdir build/quality-review-cmake ctest --output-on-failure -L '^cg_contract$' --timeout 120` | Exit 0; all three focused aliases passed on the final clean CMake tree. |

### Completion state

- No unresolved handle, allocation, callback, history, reentrancy, or cleanup discrepancy remains in Sprint 229 scope.
- Make and CMake provide explicit named focused entry points without depending on only a repository-wide test count.
- Every hosted lane is configured to prove exact-candidate discovery and execution with actionable owner diagnostics.
- Exact-head hosted pass evidence is intentionally deferred to Day 12.

## Day 12 verification

### Exact-head compiler matrix

- Configured and executed the frozen selector locally with Apple Clang 17.0.0 and GCC 15.2.0 at 32- and 64-bit index widths; every build discovered exactly three aliases and passed 3/3.
- Created exact-head candidate `0c665415c6abc4b9ce8396007c4817dc3932c27a`, pushed `sprint-229`, and opened draft PR #254 solely to trigger the reviewed hosted workflows.
- Verified all six hosted jobs checked out the candidate SHA, printed or configured the expected compiler identity, discovered `cg_contract_iterative`, `cg_contract_block`, and `cg_contract_threads` with `Total Tests: 3`, and passed 3/3.
- Accepted Ubuntu GCC 15.2.0, Apple Clang 21.0.0, and MSVC 19.44.35230.0 for both index widths.
- Read and SHA-256 hashed each completed job log; exact URLs and hashes are retained in the [Day 12 evidence packet](artifacts/day12-hosted-compiler-matrix.md).
- Observed no platform-specific numerical, callback, thread, iteration, status, or diagnostic discrepancy and made no portability repair or expectation relaxation.

### Hosted cells

| Cell | Run/job | Result |
| --- | --- | --- |
| Linux GCC 32 | `48420624678/148720581643` | Exact SHA; 3 discovered; 3/3 passed. |
| Linux GCC 64 | `48420624678/148720581569` | Exact SHA; 3 discovered; 3/3 passed. |
| macOS Apple Clang 32 | `48420624646/148720580903` | Exact SHA; 3 discovered; 3/3 passed. |
| macOS Apple Clang 64 | `48420624646/148720581008` | Exact SHA; 3 discovered; 3/3 passed. |
| Windows MSVC 32 | `48420624612/148720581158` | Exact SHA; 3 discovered; 3/3 passed. |
| Windows MSVC 64 | `48420624612/148720581159` | Exact SHA; 3 discovered; 3/3 passed. |

### Completion state

- Every required compiler/width lane executed and passed the frozen corpus at one exact candidate commit.
- Windows remains MSVC x64 Release only; no Windows ARM, Makefile-on-Windows, shared-handle concurrency, non-CG solver, or broad platform claim is implied.
- Day 13 can audit the retained identities and begin repository-wide closure. The Day 12 documentation update does not alter source, tests, build registration, or workflow behavior.

## Day 13 verification

### Evidence audit and public contract

- Re-read every accepted job's metadata and completed log and confirmed exact candidate SHA, compiler identity, index width, three named aliases, exact discovery count, and 3/3 execution result.
- Reconciled each retained SHA-256 digest with the Day 12 evidence table; no superseded or mixed-head result entered the accepted matrix.
- Documented the frozen CG completed-update count, callback/history order, convergence-before-unused-recurrence rule, final true-residual verification, recurrence classification, block aggregation, matrix-free boundary, handle recovery, and independent-handle concurrency in the public header.
- Kept the hosted evidence boundary explicit: candidate `0c665415` remains valid for the implementation/test/workflow tree, but the Day 13 header change requires a final-head hosted rerun on Day 14.

### Commands and outcomes

| Command | Outcome |
| --- | --- |
| `make sanitize` | Exit 0; every maintained test passed under UndefinedBehaviorSanitizer. |
| `make asan` | Exit 0; every maintained test passed under AddressSanitizer. |
| `make tsan` | Exit 0; every maintained test passed under ThreadSanitizer with no race diagnostic. |
| `make clean && make format && make lint && make docs-check && make cg-contract-gate && make iterative-allocation-failure-gate` | Exit 0; all strict quality, documentation, focused CG, and allocation-failure checks passed. |
| `make test` | Exit 0; every maintained direct Make test passed. |
| `make quality-review-cmake` | Exit 0; clean 32-bit configure/build/parity passed and all 66 CTests passed. |
| 64-bit CMake configure/build plus full CTest in `build/sprint229-day13-cmake64` | Exit 0; complete build passed and all 66 CTests passed. |
| `git diff --check` | Exit 0; no whitespace errors after evidence publication. |

### Completion state

- Hosted evidence is exact-candidate bound, complete, and reproducible from recorded job IDs, commands, and log digests.
- Full local quality and sanitizer closure passes across both supported index widths.
- Public CG documentation now states the guarantees proved by the independent corpus and does not extend them to other Krylov families.
- Day 14 has one explicit open condition: commit the final source head and rerun all six hosted focused cells before final acceptance.

## Day 14 verification

### Exact-head hosted closure

- Committed and pushed source head `df7c1e77794afd1ab38b6416c2c14a97369213d5` with tree `5533847f84c507a970b20c5300e0eabeee603efc`.
- Audited six completed final-head logs: Ubuntu GCC 15.2.0, Apple Clang 21.0.0, and MSVC 19.44.35230.0 at 32- and 64-bit index widths.
- Every log contains the exact SHA, intended width, all three named aliases, `Total Tests: 3`, and a 3/3 pass result.
- Retained final run/job URLs and SHA-256 log identities in the [Day 14 closeout packet](artifacts/day14-final-verification-and-handoff.md).

### Final quality sequence

| Command | Outcome |
| --- | --- |
| `make clean && make format && make lint && make test && make docs-check && make cg-contract-gate && make iterative-allocation-failure-gate && make quality-review-cmake` | Exit 0 on the committed source tree; strict lint, all direct tests, docs, focused CG, allocation failure, clean CMake parity, and 66/66 CTests passed. |
| Day 13 `make sanitize`, `make asan`, and `make tsan` | Exit 0 on the identical source tree before commit; every maintained test passed under each sanitizer. |
| Day 13 full 64-bit CMake build and CTest | Exit 0 on the identical source tree; 66/66 tests passed. |
| `git diff --check` | Exit 0 after the Day 14 evidence-only documentation update. |

### Completion state

- One-shot, reusable-handle, matrix-free, and block CG satisfy the frozen initial, completed-step, and final-verification rules on the independent corpus.
- Prepared, underprepared, and grown handles remain reusable after every selected success and failure class.
- Final local quality, sanitizers, both index widths, and all six hosted compiler cells pass at the accepted source content.
- Sprint 229 is closed with explicit CG-only limits, reproducible evidence, and rollback guidance.

### PR-head ownership-guard correction

- The first complete PR-head run showed that `scripts/validate_windows_powershell.py` still required the pre-Sprint Windows CTest count of 63 even though the three registered CG aliases correctly raise the reviewed surface to 66.
- The selected-Cholesky wrong-source mutation replaced the first matching checkout in the entire Windows workflow; the new earlier CG job therefore absorbed the mutation and left the owned Cholesky job unchanged.
- Updated the Windows validator and its mutation test to 66, and scoped the selected-Cholesky mutation to the selected Cholesky job block.
- `python3 tests/test_selected_comparison_workflow.py`, `python3 tests/test_validate_windows_powershell.py`, and the local structural `python3 scripts/validate_windows_powershell.py` path pass. Hosted PowerShell remains the authority for the `--require-pwsh` execution path.
