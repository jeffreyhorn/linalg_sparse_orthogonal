# Day 14 — Source-Bound Ownership and CI Handoff

Date: 2026-12-19. Branch: `sprint-232`.

**Current acceptance after PR #257 review fixes:** use the
[review handoff](day14-review-handoff.md), [review manifest](day14-review-candidate.json)
and [qualification record](day14-review-qualification.json). The Day 14 observations
below describe the original checkpoint, including its then-unpublished state.
They do not supply current hosted results.

**Local implementation and qualification are verified. Sprint acceptance remains
pending exact published-candidate hosted evidence. R21-06/10 remain open.**

The historical Day 14 local candidate is recorded in
[day14-candidate.json](day14-candidate.json). Its `s232-sha256:` identifier hashes
the Git-visible content delta against base commit
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`; it is not a new Git commit. The
manifest currently covers 118 changed/new inputs and no deletions. The base
commit supplies unchanged tracked content. Explicit exclusions cover this
Day 14 packet and the sprint's plan, working notes and retrospective narratives,
so closure bookkeeping does not create a self-referencing identity. Ignored
runtime evidence is verified separately by its recorded hashes.

## Acceptance matrix

| Obligation | Local evidence | Acceptance state |
| --- | --- | --- |
| Scalar CG implementation owner | Five definitions owned by `src/sparse_cg_internal.c`; shared lifetime/default infrastructure retained in its existing owners | Locally qualified. |
| Focused scalar test owner | 61 migrated cases in `test_cg_contract.c`; 57 legacy cases retained; 118 bodies and runtime registrations reconciled, plus independent invariants | Locally qualified. |
| Public compatibility | 18 unchanged public headers; both-width native static symbols/layouts; installed consumers exercise all four moved public CG entry points | Native/static scope qualified; broader ABI claims excluded. |
| C quality/parity | Required format/lint/test and reviewed Make/CMake aggregates pass; 63 Make owners and 70 built CTest identities execute; selected idx64 matrix passes | Day 13 results preserved for unchanged C inputs. |
| Sanitizers/invariants | ASan/UBSan/leaks: five owners at each width; TSan idx32: two owners; positive detector controls and independent six-system corpus pass | Selected native scope qualified. |
| Normalizer ownership/output | Parsing, hosted validation, row construction, freshness and rendering have named owners; 68 definition digests and frozen CLI/import outputs reconcile | Locally qualified. |
| Inventory and publication scope | 87 required routes checked; omission/restoration controls and named upload boundaries preserved | Static definitions qualified; hosted execution unverified. |
| Exact published Linux/macOS/MSVC results | Read-only GitHub queries return no Sprint 232 PR or branch run records; changes remain uncommitted | Pending. No historical/base-commit substitution. |

The [finding closure map](day14-finding-closure.json) maps the bounded selected
capabilities to R21-06 and R21-10. It does not claim that every oversized C/test
file, evidence tool, arbitrary YAML/shell form or platform capability is closed.

## Current ownership

Scalar CG implementation is 462 lines in its bounded internal owner; the original
`sparse_iterative.c` remains the shared/mixed-solver owner at 1,257 lines. The
focused test owner has 1,294 lines and the retained iterative owner 1,683. These
are observed sizes, not gates. The five selected definitions and 61 scalar cases
are absent from their former definition owners; shared defaults/lifetime and
mixed integration cases retain their migration-map assignments.

The normalizer entry point is a 372-line compatible facade/orchestrator. Its
selected responsibilities are owned by:

| Responsibility | Owner |
| --- | --- |
| Contract constants and error type | `scripts/report_index_contract.py` |
| Input parsing and shape checks | `scripts/report_index_inputs.py` |
| Target selection | `scripts/report_index_selection.py` |
| Canonical row model | `scripts/report_index_row_model.py` |
| Source-corpus and generated input families | `scripts/report_index_corpus.py`, `scripts/report_index_generated.py` |
| Hosted provenance validation | `scripts/report_index_hosted.py` |
| Row assembly and dispatch | `scripts/report_index_rows.py` |
| Freshness classification | `scripts/report_index_freshness.py` |
| TSV/summary rendering | `scripts/report_index_render.py` |
| CLI adapter and preserved entry point | `scripts/report_index_cli.py`, `scripts/normalize_report_index.py` |

The Day 14 pinned ownership audit passes. It preserves the explicitly documented
defaults-accessor substitution, unchanged accessor/initializer, all 118 legacy
bodies and single registrations, all public headers and all 68 normalizer
definition digests. Day 13 runtime migration evidence independently observes each
legacy case passing once in its intended owner.

## Receipt reconciliation

All 303 Day 13 indexed source hashes and 419 raw receipt hashes matched at the
start of reconciliation. No tested numerical C/header or normalizer behavior
input changed. Some freeze files, the replay adapter and source-list metadata
were omitted from that particular hash index; this packet closes the bindings
without retroactively rewriting Day 13 receipts. The adapter and manifest match
Day 2, all frozen fixture/contract hashes match, and fresh compatibility,
adversarial and source-list checks pass with the current inputs.

The maintainer-guide handoff paragraph changed on Day 14 and its affected API
freshness, support/claim-document and portable PowerShell guards were rerun with
the intended pinned interpreter. Heavy C gates are reused by matching unchanged
inputs rather than presented as new Day 14 executions. Source identities and
new receipts are in [day14-verification.json](day14-verification.json).

Raw local logs under `build/` are ignored and are not part of the eventual PR.
A reviewer must obtain their bytes and verify the listed hashes, or rerun the
commands independently. Expected negative-control exits, resolved failed setup
attempts and final successful receipts remain distinct. Neither missing raw
bytes nor a listing of an artifact proves its contents.

## Hosted reconciliation and remaining gate

[day14-hosted-matrix.json](day14-hosted-matrix.json) enumerates 40 declared
job/matrix cells and identifies 19 selected acceptance cells. All remain pending.
The matrix preserves the existing policies of other CI/release jobs; it does not
waive branch protection or performance gates.

The selected exact-head surface consists of Linux main checks, reviewed Make
and CMake quality, CG/MINRES width jobs and selected installed route; the macOS
Apple Clang main, focused widths and selected installed route; and Windows
focused MSVC widths and selected installed-CMake route. Existing Windows full
consumer/install jobs using default PR merge checkout are supporting
merge-context results. A workflow run's head metadata alone cannot relabel their
compiled source as exact-head proof.

For the current review candidate, compare its immutable Git snapshot with the
follow-up manifest, preserving the historical manifest above:

```sh
python3 docs/planning/EPIC_21/SPRINT_232/artifacts/day14-verify-candidate.py \
  --manifest docs/planning/EPIC_21/SPRINT_232/artifacts/day14-review-candidate.json \
  --commit FULL_PUBLISHED_GIT_SHA \
  --output build/sprint232-new-published-identity.json
```

Omit `--commit` to inspect the working tree. The verifier requires a fresh output
path and detects content, file-set and mode drift. Its fixture controls cover
rejected source/new-file drift, restoration, report reuse, excluded bookkeeping,
base-commit mismatch and matching/mismatching immutable snapshots. A successful
identity comparison explicitly leaves hosted execution and sprint acceptance
false; it does not run tests or approve evidence.

Then inspect the actual published-SHA jobs, source guards, effective matrix
cells, compiler/index/configuration, test steps and scoped logs/artifacts. Record
run/attempt IDs and actual checkout revisions. Re-run affected gates after input
changes. Only that evidence can resolve the pending rows and final selected
finding acceptance; documentation and local hashes do not resolve them.

## Handoff materials and exclusions

- [Retrospective inputs](day14-retrospective-inputs.md) contain outcomes, lessons,
  validation facts and deferred boundaries.
- [PR handoff](day14-pr-handoff.md) contains a reviewer-facing title/description
  draft and the outstanding hosted checklist.
- The [Day 13 discrepancy ledger](day13-discrepancy-ledger.json) retains the
  repaired LDLT `BUILDDIR` isolation defect and bounded unexercised options.

No merge, release, source publication, external-evidence approval or performance
acceptance is performed by this packet. Full-library/all-platform idx64,
optional backend/OpenMP/mutex branches, broad TSan and shared/dynamic ABI remain
outside the tested claim. Numerical/performance/library-ranking claims are
unchanged. Planning estimates remain 14 days/140 hours, not measured elapsed
execution. Sprint acceptance remains pending the hosted portion of Day 14.
