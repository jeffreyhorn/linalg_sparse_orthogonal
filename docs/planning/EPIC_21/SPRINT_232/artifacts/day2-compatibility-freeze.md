# Sprint 232 Day 2: Compatibility Freeze

Date: 2026-12-19. Status: local compatibility contract and adapter established;
implementation extraction and hosted rollout remain pending.

Baseline runtime/tool source is merged PR #256, `4a726b9d`. Planning files,
fixtures and the adapter are working-tree additions. The only maintained test
repair is S232-D1-01, described below; no C/header, normalizer, policy engine,
external validator, build or workflow implementation changed.

## C implementation boundary and public compatibility

The [migration map](day2-c-and-test-migration-map.json) freezes five definitions
for `src/sparse_cg_internal.c`: public `sparse_iter_handle_prepare_cg`,
`sparse_solve_cg`, `sparse_solve_cg_with_handle`, `sparse_solve_cg_mf`, and internal
`sparse_solve_cg_with_workspace_internal`.

Keep generic handle init/free/ensure, the workspace allocator/reserve/free,
shared results/history/stagnation helpers and timer in their existing owners.
Keep one `cg_defaults` object and `s85_iter_cg_defaults` accessor: BiCGSTAB and
block code also depend on them. Moved CG uses the accessor. Keep one trivial
system implementation in `sparse_iterative.c`; make its existing function
non-static and declare it only in `src/sparse_iterative_internal.h` when moving
CG. This private dependency is not a new public API. Do not copy the helper or
move unrelated algorithms to make the extraction compile.

Public declarations, public types and enum values, function signatures, borrowed
callback/context ownership and static package behavior remain unchanged.
`manifest.json` hashes `include/sparse_iterative.h` and `include/sparse_types.h`;
planned private declarations do not require changing either public header.
The [layout observation](day2-public-layout-observations.json) records actual
sizes, alignment, field offsets and field sizes at both index widths, with the
complete probe source. It compiled with `-std=c11 -Wall -Wextra -Werror` against
each actual Day 1 archive. These are macOS x86_64 observations, not universal
layout values, shared-library ABI certification or native Windows acceptance.

## Status-qualified CG contract

| Terminal class | Frozen observable contract |
| --- | --- |
| Invalid input/options | Preserve NULL/SHAPE/BADARG classifications and validation order. Reject nonfinite nonempty input vectors before zero-RHS success. Negative budget or negative/nonfinite tolerance is BADARG. Do not invent valid output fields for allocation/callback failures where the public API leaves them unspecified. |
| Empty/zero RHS | Preserve the existing successful shortcut; valid zero RHS writes zero solution and reports zero iterations/residual. NULL defaults differ from an explicit all-zero options struct. |
| Initial convergence | Accept a finite tolerance-qualified residual before requiring unused preconditioner/recurrence work. Zero completed updates and zero published history entries. |
| Zero budget | Report the valid initial residual and zero completed updates; unconverged input returns NOT_CONVERGED. No unused recurrence product is required. |
| Successful solve | OK iff final independently recomputed true relative residual qualifies; report completed finite solution updates and convergence. Do not count attempted or final-verification operations as iterations. |
| Budget exhaustion/stagnation/breakdown | Recompute final true residual before ordinary OK/NOT_CONVERGED classification. Preserve stagnation/breakdown flags and existing threshold decisions. A small/negative curvature product is not silently reclassified as a new numeric error by extraction. |
| Preconditioner/recurrence classification | Preserve finite negative preconditioned inner-product BADARG and selected zero-product breakdown behavior; nonfinite computed products/norms/ratios produce NUMERIC. Skip unused recurrence preparation after a tolerance-qualified update or exhausted budget. |
| Computed numeric failure | Preserve NUMERIC, converged=0, NaN reported residual, completed-update/history accounting, and the documented possibility of a partially updated iterate. |
| Cancellation | Preserve CANCELLED and the latest iterate/completed-state accounting at the progress-callback boundary. Do not promise an extra final matvec or a new true-residual guarantee on this exit. |
| Callback failure | Propagate the original user callback status; preserve required cleanup and documented best-effort/unspecified outputs. Borrowed contexts remain caller-owned. |
| History/observability | One post-update sample per completed scalar update, bounded publication by supplied capacity; preserve callback phase/name, pre-update indices and ordering. Elapsed progress timing is nondeterministic and is not compared for exact numeric equality. |
| Reusable handle | One-shot temporary lifetime and matrix-free local lifetime differ from persistent prepared handles. Preserve capacity reuse/growth, failure recovery, context isolation and caller-owned buffers; do not extend CG concurrency claims to other solvers. |

The selected header and Sprint 229 corpus define precedence and status-qualified
exceptions; this table does not broaden error-output promises. Existing
both-width CTest owners remain the actual solver execution proof.

## Exact test migration

The map lists all 118 current `RUN_TEST` registrations, their definition owners,
line ranges, lexical helper calls and planned execution owners. **61 move to
`tests/test_cg_contract.c`; 57 stay in `tests/test_iterative.c`.** The CG-named
GMRES comparison `test_gmres_vs_cg_nos4` stays with mixed integration coverage.
Other mixed scalar-alias, shared input-validation and generic-handle cases stay
as well. All existing block, stagnation, thread, cross-solver, MINRES and
BiCGSTAB owners remain registered separately.

CG-only helper definitions move with the selected responsibility. Shared matrix,
RHS, residual and preconditioner helpers need one common support owner, without
copying a second oracle. The mixed `test_iterative_handle_helpers.h` must be split
by definition: CG lifecycle cases move, GMRES/MINRES and generic-handle cases
stay. The map's support dependency list covers definitions in the inspected
owner/helper set; macros, types and helpers from other included headers still
require explicit includes. It is not a complete C semantic dependency analysis.

The new compatibility unit test checks every legacy registration occurs exactly
once in the original owner before extraction, then in its declared owner once
the focused executable source exists. New independent cases can be added; the
legacy cases cannot disappear or silently execute twice. Build lists, CG aliases,
MINRES handle aliases and registration assertions must migrate with those owners
on Days 3–4. A helper include alone does not establish executable ownership.

## Independent invariant corpus

`tests/fixtures/sprint232_compatibility/cg-invariants.json` pins six bounded
matrix/vector/initial-guess/budget/status cases: zero RHS, already converged,
zero budget, one-step budget, diagonal two-step solution, and a four-row SPD
tridiagonal solution. Matrices, solutions and squared relative residuals are
exact rational values; for the one-step case the squared relative residual is
`1/9`. Expected vectors are not recomputed by running a CG recurrence.

The Python invariant check verifies these equalities with `Fraction`, rejects
NaN/infinite candidate vectors, and detects large finite solution corruption.
It does not execute C. The existing assembled/matrix-free/handle oracle and
both-width CG CTest aliases execute the solver and remain acceptance gates.
The JSON extends the existing zero-budget/zero-RHS controls; it does not erase
other Sprint 229 extreme-scale, cancellation or allocation-failure cases.

## Frozen evidence-tool contract

The fixture directory contains static inputs and `goldens/observations.json`.
The manifest records their hashes, origins and baseline SHA. Neighbor schema and
real-corpus contract-input hashes are included. The normalizer itself is **not**
frozen by an implementation hash, so internal module extraction can proceed.

The 18 cases freeze actual exit status, stdout, stderr, output-file presence and,
for generation, all 22 TSV columns, 114 real source-only rows, order and wording:

- Real source-only generation and check; invalid option combination; unknown
  family; duplicate TSV header; required missing oracle evidence; deferred
  source-controlled runtime-backend contract.
- One coherent synthetic hosted Cholesky fixture, a consistently stale source
  identity, and a contradictory summary identity. All six fixture files remain
  static input data, not observed hosted solver proof.
- Safe API-doc policy, forbidden effective working directory, forbidden broad
  publisher glob and malformed duplicate-key workflow, retaining locations.
- External evidence planned and execution-blocked records, plus selection
  mismatch and missing-status rejections, retaining rule codes and JSON pointers.

Validating a blocked/planned record returns CLI success for structural/policy
validity; its frozen status wording still forbids treating it as solver success.
Normalizer output is TSV, not JSON. Neighbor external-evidence fixtures and the
adapter's report are JSON; their meanings are distinct.

`imports.json` freezes 11 normalizer names/signatures consumed by the four
maintained Python callers. The current command path and import facade remain
stable. Parsing, validation, row construction and rendering modules can change
internally without changing those observed contracts.

## Baseline adapter and allowed normalization

Run with Python 3.14.5 and pinned PyYAML 6.0.3:

```sh
python scripts/check_sprint232_compatibility.py --output build/sprint232-compatibility.json
python tests/test_sprint232_compatibility.py
python tests/test_cg_contract_gate_registration.py
```

The adapter reads checked-in inputs/goldens; it does not call `git show`, fetch
history, download a bundle or execute an external solver. Only current HEAD and
branch identity are queried. Synthetic `@CURRENT_HEAD@` input tokens are staged
against that current checkout. Argument usage width is fixed at 80 columns and
Python color output is disabled for stable diagnostics.

Normalization is limited to invocation-owned paths (including resolved macOS
path aliases), explicitly labelled `current=HEAD` diagnostic values, and TSV
source identity **after asserting it equals the real current identity**.
Recorded stale commits, malformed fields, rule codes/pointers, line/column
locations, fixture timestamps, claims and row order are not erased. There is no
public capture/update option; changing goldens requires a separately explained
review. Hash checks detect changed or unlisted fixture files.

Control tests deliberately change verdict, stdout, stderr and TSV row order and
require comparison failure. A text mutation must actually apply before the case
runs. This prevents a path-spelling change from making a negative fixture inert.

A local `--depth 1` clone on `sprint-232` passed all 18 cases with only one commit
and `--is-shallow-repository=true`. Only the new working-tree adapter/fixture
files were overlaid; no historical object was restored. This verifies the
shallow-checkout requirement, not multi-platform hosted execution.

## S232-D1-01 resolution

The registration test now checks the current sentence `Other solvers retain
their solver-specific counting semantics.` after collapsing whitespace. The
public header is unchanged. A wrapping-only mutation passes; replacing its
meaning with an all-solvers-identical statement fails. This is a test-harness
repair, not a numerical/public-contract change or a deleted restriction. The
Day 1 failed receipt remains historical; the new guard pass is recorded only
in Day 2 evidence.

## Limits and next step

No C ownership move, normalizer modularization, checked CI registry or new hosted
wiring is completed today. Raw local receipts are in ignored
`build/sprint232-day2-evidence/`; tracked maps, fixture hashes and the verification
summary identify the checked inputs. No retained synthetic fixture establishes
rights approval, external execution provenance, timing performance, release
readiness or fresh hosted acceptance.

Day 3 moves the implementation boundary defined here, preserves the public
facade and shared owners, updates Make/CMake source lists and reruns the relevant
both-width contracts. Any intended behavior change must be split from mechanical
extraction and reviewed rather than hidden by rewriting this freeze.
