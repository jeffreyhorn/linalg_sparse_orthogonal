# Sprint 232 — PR Handoff Draft

Prepared text only; no PR has been created by the Day 14 work.

This is the historical Day 14 draft. PR #257 now exists; its current source
identity and acceptance instructions are in the [review handoff](day14-review-handoff.md).

**Proposed title:** Sprint 232: isolate CG and normalizer owners with checked CI inventory

## Proposed description

Scalar CG implementation and its tests shared oversized mixed-solver owners,
while report normalization and manually counted CI inventory made maintenance
changes difficult to qualify. This change gives scalar CG a bounded internal
module and focused test owner, separates normalization responsibilities, and
checks the affected CI routes by identity and executable ownership.

The migration preserves 118 legacy test bodies and their intended registrations,
public headers and supported CLI/import/output contracts. Independent CG
invariants, both-width native compatibility and installed consumers cover the
selected seam. A declared registry enforces source/dependency/matrix, Make/CTest
ownership and publication boundaries, with omission/restored controls. Shared
Python callers run in Linux and Apple Clang lanes; Windows retains selected
MSVC/CMake scope. The existing LDLT parity helper now honors `BUILDDIR`.

Local validation passes format/lint/test, reviewed Make/CMake aggregates,
63 Make owners, 70 CTest identities, selected idx64 tests, ASan/UBSan/leaks at
both widths, focused idx32 TSan, installed consumers and Python/docs guards.
See the [source-bound packet](day14-closure-handoff.md) for commands, hashes,
limits and the finding closure map.

**Pending:** publish/select the actual candidate SHA and reconcile its exact-head
Linux/macOS and affected native MSVC results. Current local content identity is
not a published Git SHA, and no hosted success is asserted. Retained local raw
evidence is ignored; reviewers need its verified bytes or independent reruns.
R21-06/10 final acceptance remains open. No performance, external comparison,
shared ABI, release or broad platform promotion is included.

## Outstanding review checklist

- [ ] Compare the current published Git snapshot with `day14-review-candidate.json`;
  retain `day14-candidate.json` as the original checkpoint.
- [ ] Verify selected job/matrix/source/test outcomes and scoped artifacts/logs
  using `day14-hosted-matrix.json`.
- [ ] Keep explicit-head jobs and default PR-merge consumer jobs distinct.
- [ ] Review retained raw hashes or reproduce local checks independently.
- [ ] Resolve selected finding acceptance and existing repository merge policies
  separately from this description; no gate is waived here.
