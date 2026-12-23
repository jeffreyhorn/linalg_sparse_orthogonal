# Sprint 232 Day 1: Ownership and Compatibility Inventory

**Date:** 2026-12-19

**Scope:** Day 1 source inspection and local baseline capture. No C, maintained Python implementation, test, build-system, or workflow changes.

**Source:** `4a726b9d`, merge of PR #256, on `sprint-232`. The Sprint 232 plan and inventory documents are uncommitted additions; the baseline is not a clean published Sprint 232 candidate. Full SHA, source-file hashes, execution metadata, and log hashes are recorded in the companion JSON artifacts.

Use the [sprint plan](../PLAN.md) and [Epic 21 scope](../../PROJECT_PLAN.md#sprint-232-c-and-evidence-tool-ownership-with-ci-inventory). This inventory establishes extraction candidates and compatibility checks. Day 2 must freeze exact migration and golden-output contracts before implementation moves.

## 1. Selected C responsibility

The seam is scalar assembled and matrix-free CG, including its one-shot, reusable-handle, and explicit prepare entry points. Block CG, generic handle/workspace lifetime, GMRES, MINRES, and BiCGSTAB remain separate owners. Existing block and cross-solver cases remain integration guards.

`src/sparse_iterative.c` has 1,723 lines; `tests/test_iterative.c` has 3,246. Source-relative ranges below identify the inspected baseline, not permanent line-number contracts.

| Symbol | Current implementation | Planned implementation | Compatibility check |
| --- | --- | --- | --- |
| `sparse_iter_handle_prepare_cg` | `src/sparse_iterative.c:124–135` | `src/sparse_cg_internal.c` | Existing public declaration, error returns, reserve/reuse and allocation-failure tests. |
| `sparse_solve_cg_with_workspace_internal` | `src/sparse_iterative.c:224–429` | Same new internal owner | Existing internal prototype and caller behavior; independent assembled-CG oracle. |
| `sparse_solve_cg` | `src/sparse_iterative.c:431–439` | Same new internal owner | Public symbol/signature and temporary-handle cleanup. |
| `sparse_solve_cg_with_handle` | `src/sparse_iterative.c:441–451` | Same new internal owner | Public symbol/signature, opaque-state reuse, empty/underprepared handles and recovery. |
| `sparse_solve_cg_mf` | `src/sparse_iterative.c:457–667` | Same new internal owner | Public symbol/signature, callback errors, independent matrix-free differential and cleanup. |

These five definitions span 449 source lines. Four are public; the workspace entry point is an existing internal interface. No additional public function or layout change is proposed.

### Shared dependencies that must not move accidentally

| Dependency | Current owner and use | Extraction decision |
| --- | --- | --- |
| `cg_defaults` / `s85_iter_cg_defaults` | Default object/accessor in `sparse_iterative.c`; the object also supplies BiCGSTAB defaults, and the accessor is used by block code. | Keep one shared object and accessor; extracted CG can use the existing accessor rather than copy defaults. |
| `s85_iter_handle_trivial_system` | File-static helper used by CG, GMRES, and BiCGSTAB; computes norm and handles empty/zero-RHS systems. | It cannot simply remain inaccessible after moving CG. Day 2 specifies a private shared declaration or equivalent single-owner boundary; do not duplicate the behavior or expose it publicly. |
| `s49_iter_handle_ensure`, init/free | Generic opaque workspace ownership shared with GMRES and MINRES. | Keep generic lifetime in the existing shared owner and preserve the internal ensure interface. |
| `sparse_iter_workspace_prepare_cg` | `sparse_iterative_workspace_internal.c`; checked allocation of four vectors, then views `r`, `z`, `p`, `Ap`. | Keep reserve/capacity/allocation ownership here. The extracted solver borrows the views. |
| Result, history, numerical and CG option helpers | `sparse_iterative_internal.h`, plus shared result reset and convergence helpers. | Reuse the single existing helpers; preserve history publication count and status-qualified outputs. |
| Stagnation allocation and tracking | Shared functions in `sparse_iterative.c`. | Preserve shared ownership, tolerance, failure behavior, and freeing on every CG exit. |
| `s29_iter_now_s` | Shared timing helper with POSIX feature macro and Windows `timespec_get` branch. | Keep the shared timer and platform setup with its owner; the new CG file should not acquire a second clock implementation. |
| Matrix/vector, allocation and callback operations | `sparse_matvec`, `vec_*`, checked allocation helpers, user preconditioner/matvec/progress/iteration callbacks. | Preserve callback order, borrowed context lifetimes, propagated errors, and independent final residual verification. |

Assembled one-shot CG creates/frees a temporary handle. Reusable-handle CG obtains persistent workspace and delegates to the same assembled solver. Matrix-free CG owns a local workspace and must free it and stagnation storage on callback, cancellation, numeric, and ordinary exits. Initial convergence and zero-budget checks precede unused recurrence products; post-update convergence skips unused recurrence preparation. These are existing Sprint 229 guarantees, not new numerical work for this extraction.

## 2. Public compatibility surface

`include/sparse_iterative.h` remains the public declaration owner. Preserve:

- Four exported public CG functions listed above and their signatures; `sparse_matvec_fn` and `sparse_precond_fn` callback signatures.
- `sparse_iter_handle_t`: one `void *internal_state`; no public workspace exposure.
- `sparse_iter_opts_t`: field order `max_iter`, `tol`, `verbose`, `stagnation_window`, `residual_history`, `residual_history_len`, `callback`, `callback_ctx`, `progress_cb`, `progress_user`.
- `sparse_iter_result_t`: field order `iterations`, `residual_norm`, `converged`, `stagnated`, `residual_history_count`, `breakdown`.
- `sparse_iter_progress_t`: `iteration`, `residual_norm`, `solver`, plus the separately declared progress-callback contract.
- Configured `idx_t`, public `sparse_scalar_t`, enum values, NULL-default versus explicit-zero options, status/result guarantees, and documented borrowed ownership.

The [source inventory](day1-owner-and-ci-inventory.json) includes field declarations in order and public-header hashes. Local `nm -gU` captures confirm all four public CG symbols in both configured static archives. This is a static-symbol/header baseline, not shared-library ABI certification or proof of binary layout across platforms. Day 2 must turn these observations into the explicit compatibility freeze.

## 3. C test ownership and migration hazards

Counts below are static `RUN_TEST` registrations, not claims that every case is CG-only or that every platform executed them.

| Executable owner | Registered calls | CG-named calls | Planned treatment |
| --- | ---: | ---: | --- |
| `test_iterative.c` | 118 | 62 | Primary migration source. Move the selected CG responsibility to the new `test_cg_contract.c` executable; retain unrelated and mixed solver tests. |
| `test_stagnation.c` | 47 | 13 | Retain cross-solver observability, history, callback and breakdown integration. |
| `test_block_solvers.c` | 33 | 24 | Retain independent block-CG and other block-solver ownership. |
| `test_threads.c` | 10 | 1 | Retain concurrency integration. |
| `test_cross_solver_oracle.c` | 1 | 1 | Retain cross-solver oracle ownership. |
| `test_minres.c` | 63 | 2 | Retain MINRES-owned CG comparison/control cases. |
| `test_bicgstab.c` | 55 | 0 | Retain neighboring solver regression owner. |

The JSON inventory lists every registered name and local test-helper include. Name matching is a discovery aid, not the final migration oracle: shared cases such as `test_s217_nonfinite_preconditioned_norms`, `test_s217_matrix_free_entry_validation`, generic handle validation, and `test_iterative_public_scalar_alias` span solver boundaries.

Important helper boundaries:

- `test_cg_contract_helpers.h` supplies assembled CG independent dense fixtures, contract checks and deliberate oracle mutations.
- `test_cg_scale_mf_helpers.h` supplies extreme-scale and matrix-free conformance checks.
- `test_iterative_handle_helpers.h` contains CG **and MINRES** lifecycle cases. Do not copy/include the entire mixed helper into a second owner and silently duplicate execution.
- Matrix builders, exact RHS helpers, residual helpers, diagonal preconditioning, and the sparse matvec callback are dependencies to map by actual use. Shared test support must not become a second numerical implementation oracle.

Day 2 must map definitions and shared helper dependencies to each moved registration. Existing integration owners stay registered; moving helper includes while leaving all execution in `test_iterative.c` does not meet the sprint goal.

## 4. Build and execution registration

- Make uses explicit `LIB_SRCS` and `TEST_SRCS`; the new C source/test need entries. Header/build-definition prerequisites and the special `test_iterative` helper prerequisites also require review. `make source-list-check` currently reports 49 library sources.
- CMake has an explicit library source list and `add_sparse_test(test_iterative)`. Both index-width configurations currently register 69 CTests, including focused aliases. Discovery does not imply that every executable was built or run in this baseline.
- `cg_contract_iterative` launches the **whole** `test_iterative` executable; `cg_contract_block` and `cg_contract_threads` launch their existing whole owners. The `cg_contract` label and 120-second timeout are relied on by Linux/macOS/Windows matrix jobs at widths 32 and 64.
- `minres_contract_handles` also launches `test_iterative`; splitting CG must preserve the remaining MINRES cases and that selector's intended coverage.
- `make cg-contract-gate` invokes `test_cg_contract_gate_registration.py` before running its owners. Dedicated hosted `cg-contract` jobs build owners and run CTest labels directly; they do not currently invoke that Python guard.
- The guard pins the old executable/helper prerequisites and selected `RUN_TEST` strings to their current files. Its assertions must migrate with ownership, without deleting meaningful coverage.
- Windows also pins total CTest discovery to 69. Distinguish executable owners from aliases when replacing brittle totals with the later registry; keep semantic selected-row cardinality checks intact.

## 5. Evidence-tool responsibility map

`scripts/normalize_report_index.py` has 2,237 lines and 68 top-level definitions, including its exception class. It is the selected tool, not a mandate to rewrite all neighboring validators.

| Responsibility | Current functions/examples | Planned boundary |
| --- | --- | --- |
| Contract vocabulary | `ReportIndexError`, field ordering, status/policy maps, selected report constants | Small shared leaf module, provisionally `report_index_contract.py`; no command execution on import. |
| Parsing and discovery | `read_tsv`, `read_manifest`, configuration parsing, `pattern_to_paths`, `display_path` | Bounded input module, provisionally `report_index_inputs.py`; explicit roots and path interpretation. |
| Row construction and source metadata | `base_row`, family-specific `*_rows`, `emit_rows`, Git metadata helpers | Explicit orchestration/row-builder boundary. Preserve family semantics and inspect side effects; do not misclassify generated data as validated evidence. |
| Provenance/acceptance | `validate_selected_hosted_metadata`, required selected identities and artifact membership | Validation module with explicit manifest/study/summary inputs and stable rejection stages. |
| Freshness policy | `freshness_policy`, selected oracle/comparison diagnostics, `freshness_severity`, `freshness_diagnostics` | Named policy owner, possibly separate from hosted validation to keep responsibilities bounded. |
| Rendering | `sort_rows`, `write_tsv`, diagnostic rendering and final status messages | Bounded renderer, provisionally `report_index_render.py`; consumes validated results and preserves ordering/wording. |
| CLI adapter | `main`, `__main__` exception handling | Existing script path remains stable; argument handling, compatibility imports and exit behavior preserved. |

Exact module grouping is a Day 2 decision. The AST inventory records each definition's line range and calls to other definitions; it is not a complete dynamic call graph or a new enforced registry.

### Existing consumers to keep working

| Consumer | Imported compatibility surface |
| --- | --- |
| `scripts/check_bench_canonical_freshness.py` | `ReportIndexError`, `selected_report_targets`, `split_manifest_values` |
| `tests/test_bench_canonical_freshness.py` | `expected_int`, `selected_report_targets`, `split_manifest_values` |
| `tests/test_selected_comparison_workflow.py` | Same three helper imports |
| `tests/test_normalize_report_index.py` | Module import as `normalize_index`; preserve accessed module attributes, not just the three named imports above. |

Make freshness targets and Windows selected-comparison jobs also invoke the script path directly. Preserve source-root-relative Git lookup, custom build/output roots, Windows path normalization, and all supported CLI options recorded in the JSON inventory.

### Output and side-effect baseline

- Native CLI output is TSV only (`--format tsv`), with 22 ordered fields from `row_id` through `skip_or_defer_reason`. JSON evidence belongs to neighboring tools; do not invent a normalizer JSON output promise.
- Ordinary mode creates the output parent and writes TSV with LF rows. `--check` reports validity without writing that TSV. `--check-freshness` prints policy diagnostics and returns without writing the normal output.
- Observed exit classes: 0 for successful source-only generation/check; 1 for a report-contract error; 2 for an invalid argument combination. Day 2 freezes exact diagnostic/output fixtures and additional failure cases.
- `source_commit`/`source_branch` invoke Git in the repository root; failure can produce `unknown`, and detached HEAD becomes `detached`. Do not turn these sentinels into fresh hosted acceptance during extraction.
- Generated artifact discovery and validation read files from configured roots. Imports define constants/functions; command orchestration remains behind the main guard. Preserve this distinction when introducing modules.
- Baseline source-only generation produced 114 rows and 22 columns. This observed count is not a future CI completeness criterion.

## 6. Initial CI and Python suite inventory

Structured inspection with the existing PyYAML reader found **5 workflows, 31 job definitions, 121 run steps, 15 upload-artifact steps, and 168 policy inputs**. Matrix expansion and external/reusable execution are separate from job-definition counts. These numbers describe this source, not replacement literal assertions.

| Workflow | Relevant current job owners/routes |
| --- | --- |
| `ci.yml` | `build-and-test`: reader/policy/differential/mutation/local-only suites, selected-comparison guard, external-validator tests/self-test, indirect `make windows-powershell-guard`; `cg-contract`, `minres-contract`, `selected-index-width-64`; `cmake-build-and-test`, `lint`, report freshness and package jobs. |
| `macos-ci.yml` | `build-and-test`: API-doc suites and local-only guard with Apple-Clang reviewed/supplemental distinctions; `cg-contract`, `minres-contract`, `selected-index-width-64`, selected-comparison/performance and package jobs. |
| `windows-ci.yml` | `build-and-test`, `cg-contract`, `minres-contract`, `selected-index-width-route`, `powershell-validation`, selected Cholesky/QR freshness and installed CMake jobs. No Windows Make/pkg-config execution claim. |
| `sprint225-baseline.yml` | `collect-baseline`; retained workflow identity belongs in complete discovery even though timing collection is outside the extraction. |
| `sprint225-timing.yml` | `collect-pair`, `canonical-refactor-csc-timing`; preserve existing timing policy boundaries and artifact ownership. |

The JSON lists all job identities, structured run commands, upload inputs, and literal suite-reference candidates. A command token in a run field is a source reference, **not proof of effective execution**. Conditions, interpreter paths, matrix values, shell handling, and indirect Make routes need the later checked registry.

### Concrete coverage and inventory findings

1. `test_normalize_report_index.py` has no automated caller in the inspected maintained workflow, Makefile, script, or shell runner surfaces. This is the primary full-suite CI wiring gap.
2. `test_bench_canonical_freshness.py` has the local `bench-canonical-report-freshness-tests` Make target; inspected hosted jobs invoke report generation/freshness, not that regression target. Do not count the producer/checker as the regression suite.
3. `test_validate_external_baseline_evidence.py` and the schema self-test are explicitly called in Linux `build-and-test`; macOS lacks the corresponding direct calls. Day 11–12 wiring must make the affected required platform scope explicit.
4. API-doc reader/policy/differential/mutation suites and `check_api_docs_local_only.sh` run in Linux/macOS with a venv and `requirements-api-docs.txt` (`PyYAML==6.0.3`). Use the same interpreter for the guard via `API_DOCS_PYTHON`.
5. `test_api_docs_workflow_reader.py` asserts a fixed five-name set and 15 uploads; `test_api_docs_workflow_policy_inputs.py` asserts 168 inputs and 15 uploads. Replace accidental aggregate inventory contracts with identities/completeness checks later; preserve meaningful policy assertions.
6. Current CG jobs explicitly discover three aliases. A later registry must compare actual owner/alias identities as well as totals, and must notice a removed test command or missing workflow.
7. The inherited PR #256 evidence controls cover finite residual bounds, NUL/truncated metadata, fresh retention directories, audit/driver diagnostic agreement and first-line upload ownership. Keep their executable owners when changing modules or registration.

## 7. Local baselines and one pre-existing failure

Fresh Release CMake trees used Apple Clang 17.0.0 on macOS 15.7.9 x86_64, CMake 4.4.4. Each width built and passed these seven executable owners:

`test_iterative`, `test_stagnation`, `test_block_solvers`, `test_minres`, `test_bicgstab`, `test_cross_solver_oracle`, `test_threads`.

Both widths also passed all three existing `cg_contract` aliases. Temporary directories were separated by width. `make source-list-check` passed with 49 library sources. Public CG symbols and the effective `SPARSE_IDX_BITS` compile definitions were captured from the actual builds.

The normalizer CLI controls passed for source-only output/check, invalid selected-target usage, and an unknown report family. Detailed Python outcomes, commands and raw-log hashes are recorded in [day1-baseline-results.json](day1-baseline-results.json), including the pre-existing failing guard described next. Do not interpret a captured expected-negative CLI exit as a failing baseline suite.

### Finding S232-D1-01: stale CG registration assertion

`tests/test_cg_contract_gate_registration.py` exits 1 because it requires the exact old public-header sentence `Other solvers retain solver-specific counting semantics.` The current header says `Other solvers retain their` followed by `solver-specific counting semantics.` The MINRES-specific iteration text and the `their` qualification are already present in the merged baseline. No extraction caused this mismatch.

The guard stops at this public-header assertion before reaching its workflow-token assertions. Its earlier source/owner assertions run, but this failing execution cannot be reported as a complete registration pass. Dedicated CTest CG aliases pass independently and do not invoke this Python guard; this explains why owner execution is not registration-guard coverage.

**Disposition:** Retain the failed log and source hashes. Day 2 must specify a robust semantic/header assertion in the compatibility freeze; subsequent extraction/CI work must repair and actually execute the guard. Do not weaken the CG-specific claim boundary or change runtime semantics merely to satisfy an outdated literal. Day 1 records the issue rather than making an unplanned test repair.

### Reproduction commands

Run from the repository root with separate width-specific temporary directories. The following describes the local baseline, not a required new public tool:

```sh
cmake -S . -B build/sprint232-day1-cmake-32 -DCMAKE_BUILD_TYPE=Release \
  -DSPARSE_IDX_BITS=32 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/sprint232-day1-cmake-32 --parallel 2 \
  --target test_iterative test_stagnation test_block_solvers test_minres \
  test_bicgstab test_cross_solver_oracle test_threads
TMPDIR=/private/tmp/s232-day1-32 ctest --test-dir build/sprint232-day1-cmake-32 \
  --output-on-failure \
  -R '^(test_iterative|test_stagnation|test_block_solvers|test_minres|test_bicgstab|test_cross_solver_oracle|test_threads)$'
TMPDIR=/private/tmp/s232-day1-32 ctest --test-dir build/sprint232-day1-cmake-32 \
  --output-on-failure -L '^cg_contract$'
make source-list-check
python3 scripts/normalize_report_index.py --no-generated --check
python3 tests/test_normalize_report_index.py
python3 tests/test_cg_contract_gate_registration.py
```

Repeat configuration, build and execution with `64` in both the index definition and isolated directory names. Local interpreter/dependency identity and the complete Python command list are retained in the baseline JSON. An existing isolated venv was verified to provide Python 3.14.5 and the exact pinned PyYAML 6.0.3; the system Python alone lacks PyYAML. Policy runs used that venv, and the shell guard received its interpreter through `API_DOCS_PYTHON`.

## 8. Evidence limits and Day 2 handoff

The source inventory and baseline result JSON are tracked summaries. Original logs, compile databases, static-symbol listings and source-only TSV are retained locally under ignored `build/sprint232-day1-evidence/`, with hashes in the baseline summary. No new hosted CI, full C format/lint/runtime suite, sanitizer, installed-consumer, binary-layout or performance result is claimed by this Day 1 work. Existing compiler warnings are not treated as a warning-free quality pass.

Day 1 is complete when these inspected responsibilities, compatibility surfaces, candidate test moves, CI routes and baseline outcomes are recorded. It does **not** close R21-06/10 or require all inherited guards to be green. The next step is Day 2's exact migration map, independent invariant/ABI/source contract, reproducible output goldens and treatment of S232-D1-01. Implementation extraction remains Days 3–7; the checked registry and enforced CI wiring remain Days 8–12.
