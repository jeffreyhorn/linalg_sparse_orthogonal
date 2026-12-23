# Sprint 232 — Current Review Candidate and Acceptance Handoff

**Date:** 2026-12-23. **PR:** #257. **Hosted acceptance:** pending.

Use [day14-review-candidate.json](day14-review-candidate.json) for current source
identity and [day14-review-qualification.json](day14-review-qualification.json)
for its bounded local qualification. This follow-up supersedes the original
manifest for current acceptance instructions. It does not grant sprint, finding,
merge, release, performance or external-evidence acceptance.

## Source identity

The current content identifier is
`s232-sha256:138f11ec9d6b22574b713b8a1f773b2a6fdaffa7d32f00dcd3f454eec8681835`.
The manifest covers 119 changed/new Git-visible inputs and no deletions relative
to base `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`. It uses the original verifier's
unchanged exclusions: the sprint plan, notes, retrospective and Day 14 artifact
envelopes are excluded; unchanged tracked inputs come from the base. This is a
source-content delta, not a release archive or a published Git SHA.

Ten listed inputs differ from the original Day 14 candidate: the Make/CMake
allocation-gate registration, CI execution/Linux policy and catalog tests,
registration guard, catalog guide, current maintainer-guide pointers, and the
Windows installed-route diagnostic classifier and harness. The harness was
unchanged from the pinned base before this follow-up, adding one path to the delta.
The qualification record lists their exact hashes and evidence. No production
C/header input changed during the review fixes.

The original [day14-candidate.json](day14-candidate.json),
[day14-verification.json](day14-verification.json),
[finding record](day14-finding-closure.json) and
[hosted matrix](day14-hosted-matrix.json) remain historical machine records.
The old manifest matches original publication
`254115d99f95745ff60935540832b9a00317bb98`; its mismatch against review-modified
heads is expected and must not be waived or rewritten as a pass.

## Current verification

Choose a fresh report destination for every invocation. First obtain the actual
immutable publication SHA, then compare its Git blobs with the follow-up manifest:

```sh
candidate_sha=$(git rev-parse HEAD)
python3 docs/planning/EPIC_21/SPRINT_232/artifacts/day14-verify-candidate.py \
  --manifest docs/planning/EPIC_21/SPRINT_232/artifacts/day14-review-candidate.json \
  --commit "$candidate_sha" \
  --output build/sprint232-review-published-identity.json
```

Omit `--commit` only when intentionally checking the working tree. The verifier
must report `S232_CANDIDATE_MATCH`. A mismatch requires a source/qualification
refresh or correction; do not select the historical manifest to hide drift.
The qualification includes stale-snapshot, valid-fingerprint tampering and
report-reuse controls, with restoration to the matching follow-up manifest.

The tracked qualification cannot embed its own publication SHA without a
circular reference. The immutable-SHA comparison report is therefore a separate
receipt, and its SHA must also be recorded when hosted evidence is inspected.
Matching content explicitly leaves hosted execution and sprint acceptance false.

## Qualification and remaining acceptance

The qualification separates fresh review checks from historical C quality proof.
The preceding review qualification at
`5677a4d60b3ed35872d4542e5ed43334c38cae47` covers the complete CI catalog, CG
registration, Make and both-width CMake allocation gates, documentation and
candidate-verifier controls. Those inputs remain unchanged except for the Windows
diagnostic classifier and harness. Fresh checks for this follow-up cover that
harness, Unix diagnostic parity, Sprint 232 adversarial and frozen compatibility
suites, live catalog validation, documentation and candidate identity. Existing
Day 13 full C quality,
sanitizer, ABI and numerical records retain their original source identities;
they are not relabeled as new executions. The review qualification does not
assert a fresh full-library idx64 or all-platform execution.

Use the historical hosted matrix as a **declaration inventory only**: its
workflow/registry inputs still match, including 19 selected acceptance cells.
Its old no-PR/no-run observations and manifest-selection instruction are not
current results or current instructions. PR #257 now exists. Inspect the actual
publication's Linux/macOS and affected native MSVC jobs, checkout revisions,
compiler/index settings, outcomes and raw receipt contents before promotion.
Keep explicit-head and default PR-merge consumer jobs distinct.

The manifest excludes qualification envelopes to avoid self-reference. The
qualification separately hashes its verifier and retained receipts; reviewers
must inspect the published packet and obtain those raw bytes or independently
rerun the checks. Ignored `build/` logs are not included in the PR. Missing hosted
results, raw bytes or independent approvals remain pending. R21-06/10 remain open.
