# Day 5 — C Ownership Closure and Normalizer Boundary

Date: 2026-12-19. Branch: `sprint-232`. Base: `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

This packet closes the selected scalar-CG extraction locally. It does not close the later normalizer extraction, complete CI inventory, R21-06/10, native Windows verification, or final hosted acceptance. The working changes are uncommitted; [day5-verification.json](day5-verification.json) identifies tested files and retained local receipts by SHA-256. Earlier day receipts remain historical.

## C seam closure checklist

| Obligation | Implementation and evidence |
| --- | --- |
| Single implementation owner | The five selected definitions occur once, in `src/sparse_cg_internal.c`. Shared defaults, generic handle lifetime, workspace reserve, timer, result/history and stagnation helpers remain shared. No additional production change on Day 5. |
| Single focused execution owner | `test_cg_contract` owns 61 moved legacy groups, two Day 4 invariant groups and two Day 5 cleanup groups: 65 total. The retained iterative executable owns 57 legacy groups. All 118 legacy bodies remain token-equivalent and registered once. |
| Build membership and aliases | Make/CMake/source metadata include the selected implementation once. The existing `cg_contract_iterative` alias executes the focused owner; MINRES handles retain their original owner. Declaration-derived discovery remains in effect; the observed total of 70 is not a literal gate. |
| Allocation and retry | Existing prepare/growth, one-shot, terminal-class reuse and nested callback tests plus the new prepared-handle and matrix-free cleanup tests cover the ownership transitions below. |
| Independent numerical invariants | Six frozen rational systems still execute through one-shot, prepared/reused and matrix-free entry points. The separate Python Fraction oracle, C-to-fixture binding and finite-value negative controls are unchanged. |
| Public compatibility | Every maintained public `.h` file is byte-identical to HEAD. Both-width static archives retain every baseline global text symbol exactly once. The only added global relative to the pre-extraction baseline is the already documented private shared helper `s85_iter_handle_trivial_system`; no new installed declaration is introduced. |
| Focused Make/CMake parity | Both-width CMake selection, separate 64-bit Make CG gate, and the required normal 32-bit Make suite exercise the focused owner. Final outcomes are recorded in the verification receipt. |
| Sanitizers | Both-width ASan+UBSan exercise CG, retained iterative, block, threads and MINRES owners with fail-fast settings. Local leak detection is unsupported and disabled. No leak, TSan or cross-platform sanitizer acceptance is claimed. |

### Allocation, cleanup and borrowed state

| Transition | Failure/recovery coverage | Lifetime checked |
| --- | --- | --- |
| Generic handle owner and four-vector buffer creation | `test_cg_handle_workspace_allocation_failure_recovers`; `test_cg_day10_one_shot_allocation_boundaries_retry_cleanly` | Partial initialization remains freeable/retryable; one-shot exits release their private state. |
| Prepared capacity growth | `test_cg_day9_prepare_capacity_growth_and_failure_recovery`; `test_cg_day9_underprepared_growth_and_dimension_alternation` | Failed growth retains the old allocation and capacity; retry grows successfully; smaller requests do not shrink the workspace. |
| Assembled stagnation allocation | Existing one-shot three-site sweep; new `test_s232_cg_prepared_handle_stagnation_failure_preserves_workspace` | Three prepared-handle failure/retry cycles retain the owner, buffer address and capacity. A subsequent allocation probe verifies that a successful retry consumes only the stagnation allocation, rather than silently replacing the workspace. |
| Matrix-free vector and stagnation allocation | New `test_s232_cg_mf_allocation_failures_retry_with_borrowed_contexts` | Both failure sites run three times. Input/output canaries and history remain intact on allocation failure. Callback/preconditioner work is not started; only the initial matvec precedes stagnation allocation. Retry uses the same stack-owned contexts, publishes two steps and produces the independently checked finite solution/residual. A probe verifies both successful allocation sites were reached. |
| Callback error, cancellation, breakdown, numeric failure, exhaustion and successful reuse | Existing matrix-free terminal tests, handle terminal-class reuse and nested callback/context-isolation groups | Borrowed operator, callback and preconditioner contexts remain caller-owned. No new result guarantee is asserted for allocation-error outputs whose public contract is unspecified. |

In the two new tests, failure injection is reset before assertions or unrelated work. Repeated success checks verify recovery, not just the expected allocation error. Sanitizer runs exercise cleanup paths but do not substitute for leak detection.

## Normalizer command boundary implemented today

`scripts/report_index_cli.py` exports:

```python
run(main: Callable[[], int], error_type: type[Exception]) -> int
```

The maintained `normalize_report_index.py` entry point passes its existing `main` and `ReportIndexError` to this adapter under its existing `__main__` guard. The adapter calls once, preserves the returned status, and translates only that domain exception into the established stderr prefix and status 1. Argument-parser exits and unexpected exceptions propagate. Script and Python-module invocation select the appropriate absolute/relative adapter import without a broad import-error fallback. It imports no compatibility facade, executes no Git command and reads/writes no evidence at import time.

The existing `main` body, error class, exported helpers, CLI arguments, row construction, diagnostics and TSV writer remain in their current owner today. This is the Day 5 execution-adapter skeleton, not a claim that the monolithic normalizer is already extracted. Six adapter tests check passive imports of both modules, compatible helper access, single dispatch, domain diagnostics and propagation. The 18 frozen cases and full downstream regression scripts check real behavior.

## Explicit extraction interfaces and dependency direction

[day5-normalizer-module-map.json](day5-normalizer-module-map.json) assigns all 68 current top-level definitions exactly once, with signatures, called helpers, contract globals and an acyclic module graph. These are planned module boundaries; only the dispatch adapter exists now. Modules below preserve existing Python list/dict/Path representations and domain exceptions; new schemas are unnecessary.

| Planned owner | Inputs → outputs/effects |
| --- | --- |
| `report_index_contract` | Existing constants, field order, defaults and domain error class. Leaf module; no evidence I/O. Preserve the repository root when moving `__file__`-relative defaults. |
| `report_index_inputs` | Explicit file paths, patterns, subprocess arguments and strings → parsed TSV/manifest rows, resolved paths, configuration fields and Git text. I/O occurs only when called. No freshness promotion or output writing. |
| `report_index_selection` | Selected-target metadata, target keys and explicit roots → selected contracts/IDs/counts/artifacts and required-file diagnostics. Uses input readers and shared contracts; never imports row orchestration or CLI. |
| `report_index_row_model` | Contracts plus commit/branch/path and override values → native normalized rows; iterable rows → uniqueness validation or existing error. No loader or freshness decision. |
| `report_index_corpus` | Corpus contract/root and source identity → corpus fixture/generator/optional/expected rows. Uses input and row-model owners. |
| `report_index_hosted` | Study path/rows, selected target and hosted requirement → successful return or existing provenance error. Uses input readers and contracts; no output or freshness promotion. |
| `report_index_generated` | Family contract, explicit build/repository roots and source identity → existing generated family rows. Hosted studies go through the hosted validator. No CLI dependency. |
| `report_index_render` | Row list → stable sorted rows; explicit destination plus rows → established TSV bytes. Preserve 22 fields, ordering and write-time semantics. Does not re-decide freshness. |
| `report_index_rows` | Selected family contracts, roots and identity → assembled sorted row list. Orchestrates corpus/generated/row-model/input/render owners; no CLI import. |
| `report_index_freshness` | Normalized rows, selected metadata, current commit and policy options → existing state/severity/diagnostic strings and failure flag. No output writing or row-loader orchestration dependency. |
| `report_index_cli` | Existing arguments → invoke readers, row emission, validation/freshness and rendering, return existing exit status. Today only `run` dispatch has moved. |

The future compatibility facade imports internal owners and re-exports supported helpers. Internal owners must not import the facade. Dependency checks include cross-function calls and references to existing contract globals; the map is an implementation guide, not proof that future extraction imports are correct. Validate actual imports and golden behavior after each move. Preserve public helper signatures, exception handling and default values, including the 11 frozen imported names used by four maintained consumers.

### Day 6/7 handoff

1. Extract the bounded input representation helpers and their leaf contract dependencies first. Preserve malformed-record errors, field/order semantics, native path behavior and supported import invocation.
2. Establish single owners for selected/hosted validation, row construction and freshness using the map; keep validation before promotion/output and avoid cycles.
3. Extract sort/TSV rendering and command orchestration while retaining compatible facade exports. The normalizer emits TSV; the neighboring external-evidence JSON format is not part of this extraction.
4. Remove each replaced body only after exact fixtures, imported-helper checks and downstream tests pass. Do not rewrite goldens to conceal drift. The workflow-wide inventory and exact final-source hosted gates remain later sprint work.

## Reproduction and limits

The required chain uses isolated Make build/TMPDIR paths; no default `make clean` deletes earlier evidence. Focused CMake and sanitizer directories are verified Day 4 configurations rebuilt for the final Day 5 tests. Fresh Day 5 logs and hashes distinguish these runs from historical observations. ASan uses `detect_leaks=0:halt_on_error=1`; UBSan uses `halt_on_error=1:print_stacktrace=1`, with `MallocNanoZone=0` and separate temporary directories by width.

No new native Linux/MSVC or hosted workflow result, binary ABI portability, performance acceptance, speed claim, or completed normalizer ownership is inferred from this local closure. The 10-hour estimate is planned effort, not measured execution time.
