# Sprint 231: Sprint 232 Handoff and Retrospective Inputs

The [final verification packet](day14-final-verification-and-handoff.md) and
[machine-readable acceptance matrix](day14-final-acceptance.json) are the
authority for the tested source and scoped closure decision. This document
prepares inputs for the later retrospective; it is not the retrospective or
an independent maintainer approval.

## Stable contract to preserve

`s231-route-v1` is width preflight → Matrix Market load → public CSC export →
reconstruction → forced no-reorder CSC Cholesky → solve → independent finite
numerical acceptance. Original loaded/CSC objects are freed before factorization.
Public signatures/layouts and real-double scalar support remain unchanged.
The installed standalone program uses public headers only.

Preserve these owners and dependencies during any Sprint 232 extraction:

| Responsibility | Implementation / executable test ownership |
| --- | --- |
| Index token parsing and bounded load cleanup | `src/sparse_matrix_io.c`; `test_sparse_io` with `test_mm_metadata_helpers.h` |
| Checked counts and failure hook | `src/sparse_alloc_internal.{c,h}`; selected helper/bounds tests; the hook does not intercept all raw allocators |
| Public CSC export/reconstruction | `src/sparse_csr.c`; `test_csr` with `test_csc_bounds_helpers.h` |
| Symbolic CSC factor and solve storage | `src/sparse_chol_csc.c`, `src/sparse_cholesky.c`, `src/sparse_etree.c`; `test_chol_csc` with `test_chol_csc_bounds_helpers.h` |
| Connected data flow and independent oracle | `test_idx_width_functional`; `test_idx_route_helpers.h`, `test_idx_route_oracle_helpers.h`, `test_idx_route_corpus_helpers.h` |
| Width parity and installed Unix consumers | `scripts/compare_idx_route_results.py`, `tests/test_cmake_idx_width_functional.sh`, `tests/test_installed_idx_route.py` and their controls |
| Native Windows installed subset | `tests/test_windows_idx_route.py`, its harness controls and the exact-path artifact ownership checks in `scripts/validate_windows_powershell.py` |
| Hosted registration | `tests/test_idx_route_gate_registration.py`; Linux/macOS `selected-index-width-64` and Windows `selected-index-width-route` |

## Sprint 232 compatibility freeze

Before moving code, retain the final candidate's:

- Public headers, package version/width contract and before-index-use checks.
- Seventeen unique functional cases and their exact canonical CSC signatures;
  13 positive and four qualified failure cases, plus all 38 frozen requirement
  mappings. Preserve positive dimensions 4–100 and their independent fixtures.
- Twelve required named bounds/recovery groups at each width, including the
  closeout nonempty-loader sweep. At the accepted source each fixture fails
  checked budgets 0–8 and succeeds at 9. Preserve complete bounded failure
  coverage, hook-disposition checks and retry after every failure; the observed
  allocation count is not public compatibility or a constraint on extraction.
  Refresh its receipt expectations if that count changes legitimately. Raw
  allocator coverage must not be inferred from the count.
- Full default Make inventory of 62 owners and CTest inventory of 69 names
  (seven additional focused selectors). Helper headers are dependencies of
  their C owners, not separate executables.
- Required Unix installed matrix: Make/pkg-config and CMake/imported target at
  both widths; supplemental CMake/pkg-config controls, 24 package rejections
  and two cache recoveries per hosted Unix job. Preserve native Windows's
  two-width CMake matrix and 10 package rejections separately.
- Native PowerShell ownership for 12 snippets and exact-path artifact
  publication. Workflow policy currently covers 168 job/step records and 15
  uploads; those counts describe the current checkout, not a substitute for
  Sprint 232's declared checked inventory.
- Finite-aware, independent residual/forward acceptance, exact stage statuses,
  backend completion, unchanged RHS, fresh reconstruction after factor error
  and documented same-factor solve-workspace retry.

Candidates for the bounded C ownership selection include the 1,285-line
`sparse_chol_csc.c` / 2,560-line `test_chol_csc.c` pair and the 1,723-line
`sparse_iterative.c` / 3,246-line `test_iterative.c` pair. Counts were inspected
during closeout and are context, not evidence that a seam has been selected or
extracted. Sprint 232 Day 1 must name exactly one responsibility, freeze its
public behavior and establish independent invariants before extraction.

For evidence-tool ownership, `normalize_report_index.py` (2,237 lines) and
`validate_external_baseline_evidence.py` (1,118 lines) are candidates; the
already bounded `api_docs_workflow_policy.py` is 244 lines. Select one tool and
preserve its CLI/JSON/exit codes and mutation verdicts. Do not weaken provenance
or publication policy while replacing brittle workflow-count assumptions.

## Deferred boundaries remain deferred

The older heuristic Cholesky converter still has a 32-bit limit; it is not used
by the selected symbolic route. Other algorithms, reordering, external dense
backends, alternative Matrix Market formats, arbitrary private structures,
shared-library ABI, practical huge allocations and performance claims were not
selected for this sprint. Sprint 232 ownership work does not inherit permission
to promote those capabilities without separate proof.

Local Apple ASan+UBSan cannot run leak detection. Named allocation-hook cleanup
and retries are verified; all raw allocation failures and a general leak-detector
proof remain unclaimed. Linux/macOS/Windows normal results are not sanitizer
observations on those hosted platforms. Windows Make/pkg-config execution
parity and automatic pkg-config prefix relocation remain unclaimed.

If extraction changes production code, headers, fixtures, oracle, consumer,
compiler wiring or registration, refresh affected width/platform/package cells
on the new source. Do not substitute a historical SHA or count-only discovery
for actual final-source execution. Preserve downloaded bundles before hosted
14-day retention expires; compact logs omit executable/archive bytes, so their
recorded hashes are inventory evidence rather than independent binary review.

## Retrospective inputs

- The Day 1 audit found unchecked text conversion and count/byte boundaries;
  the frozen Day 2 contract made status precedence, ownership and moderate
  execution distinct from metadata-only rejection.
- Day 3 repaired demonstrated nonpositive-dimension and oversized-token
  classification. Day 4 repaired CSC/factor storage and solve workspace checks;
  the shared helper alone was not treated as connected-route proof.
- Independent fixture constants/formulas, corruption controls and decimal
  recomputation prevented solver output from becoming its own oracle.
- Early simultaneous sanitizer tests collided through shared temporary names;
  separate trees and per-stream temporary directories resolved the interference.
- The first hosted gate omitted bounds owners at both widths. The first Linux
  analyzer run exposed scanner EOF/classification reasoning, and the first
  native Windows missing-archive control expected the wrong linker code.
  These failures remained superseded receipts; relevant observations were
  refreshed after repairs rather than relabeled as acceptance.
- Day 14's frozen-case reconciliation found two missing direct witnesses:
  every checked nonempty-load failure/retry and BADARG on the reconstructed
  matrix before factorization. Both received maintained regressions and fresh
  final-source evidence. Earlier Day 8/12/13 observations remain historical.
- Scope stayed on one complete route. Final acceptance, commit/push/PR
  publication, independent human review and release approval remain distinct
  actions. The final packet records which are actually complete.

Suggested improvement for subsequent sprints: generate the case-to-owner ledger
and exact hosted test-name registry early, then require those semantic witnesses
before calling component coverage complete. Keep each missing witness visible
until it executes; do not let broad owner success hide a requirement-level gap.
