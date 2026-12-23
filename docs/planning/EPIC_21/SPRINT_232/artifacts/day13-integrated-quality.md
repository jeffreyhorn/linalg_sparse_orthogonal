# Day 13 — Integrated Quality and Compatibility Gates

Date: 2026-12-19. Branch `sprint-232`; uncommitted source based on
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

**Status:** Complete locally; required direct and reviewed aggregates pass.

The integrated matrix uses fresh ordinary Make/CMake, sanitizer and installed
package trees. Temporary files have independent writable roots; no default
`make clean` or historical build-tree reset is used. `make format` leaves all
maintained C/header hashes unchanged. Final source identities, commands and raw
receipt hashes are recorded in [day13-verification.json](day13-verification.json).

## Gate matrix

| Gate | Scope | Local result |
| --- | --- | --- |
| `make format && make lint && make test` | Isolated ordinary Make tree; strict syntax, clang-tidy, cppcheck and all declared owners | Passed; 63 unique owner processes match declarations exactly. |
| `make quality-review-compile` | Actual reviewed Make aggregate, including source-list/format/lint/helper checks | Passed. |
| `make quality-review-cmake` | Fresh clean CMake build, discovery/count parity and full execution | All 70 built identities and execution results pass. |
| Fresh idx64 CMake | Eight selected owners and six focused aliases; explicit Release/width flags | All 14 tests pass; CG/MINRES built-owner discovery passes. |
| LLVM ASan/UBSan with leaks | Five focused owners at each index width; independent frozen corpus included | All five pass at each width with leak detection enabled. |
| LLVM TSan | Race-free runtime probe and selected CG/thread owners, idx32 | Both owners pass; intentional-race control confirms detection. |
| Installed route/package matrix | Fresh Make/CMake producers, both widths | Six maintained consumer observations and 26 package-negative checks pass. |
| Installed CG entry points | Installed-only headers/archives, pkg-config and CMake imported targets | Six consumer cells pass; all four moved public entry points are exercised. |
| Python/tool contracts | Pinned environment; full normalizer, boundary, frozen/adversarial, API policy/differential/mutation/local-only, timing and external fixtures | Passed; catalog suite has 26 groups and 27 omission/restoration controls on each of Linux and macOS. |
| Documentation/platform guards | API coverage/freshness, support docs, selected workflow, installed-route and portable PowerShell guards | Passed with the pinned interpreter supplied to the API freshness guard. |

The static catalog verifies all 87 required routes, while explicitly leaving
hosted execution unverified. Test totals above are observations; owner identities,
built executables, per-case outcomes and declaration mappings supply the checks.
The actual reviewed aggregates are run in addition to their required direct
phases, preserving their recursive recipe semantics.

## Independent ownership and compatibility checks

The reproducible [ownership audit](day13-audit-ownership.py) pins the original
Git source revision from the Day 2 migration map. It requires a fresh output
directory and leaves baseline files and frozen expectations untouched:

```sh
python3 docs/planning/EPIC_21/SPRINT_232/artifacts/day13-audit-ownership.py \
  --evidence-root build/sprint232-new-ownership-audit
```

All 118 legacy bodies remain token-equivalent and registered once in the planned
owners: 61 moved to the focused owner, 57 retained. The actual full Make log
also shows every legacy case passing once in its intended owner. The four added
CG groups remain separate from that migration accounting.

The five moved implementation bodies are compatible with the recorded extraction.
Two default-pointer references use the pre-existing `s85_iter_cg_defaults()`
accessor across the file boundary. Its body and the default initializer are
unchanged; the audit checks exactly that substitution and requires all other
tokens to match. It does not silently treat the bodies as byte-identical.

All 18 public headers match the pinned baseline. Native both-width symbol/layout
checks match the frozen Day 2 observations and retained baseline archive symbol
sets. The four public CG symbols each have one definition in the moved owner;
the only added global is the documented private
`s85_iter_handle_trivial_system` helper. This is host-local static ABI evidence,
not shared-library, dynamic or cross-platform ABI acceptance.

All 68 normalizer definitions, including `ReportIndexError`, match the Day 7 AST
digests in their declared owners. Boundary tests retain import identity and
single-owner checks. The frozen 18-case CLI/evidence matrix and 11 imported
signatures pass. Fresh comparisons against the retained pre-extraction script
also preserve the real 114-row source index and five normalized benchmark-family
rows: exit status, stderr and TSV bytes match exactly, with only each command's
output destination normalized in stdout. Seven retained input hashes remain
unchanged; this is compatibility comparison, not renewed freshness acceptance.

The independent six-system CG corpus executes all three solve routes, including
prepared-handle reuse (24 entry runs per owner invocation). Its nonfinite-oracle
negative control passes. Both-width ordinary/sanitized runs preserve those
traces and the expected numerical/result/history contracts.

## Sanitizer controls and resolved setup attempts

An intentional 12345-byte leak produces the required LeakSanitizer diagnostic
and expected exit 23. An intentionally racy counter produces the required TSan
diagnostic and expected exit 66. These expected rejections are controls, not
failing library tests. Clean probes alone are not used as detection proof.
Darwin initially aborts the TSan positive control; an explicit
`abort_on_error=0` makes its expected exit deterministic. The library TSan gate
retains failure-on-error behavior.

The initial API freshness aggregate correctly rejects the unpinned default
Python environment. Supplying `API_DOCS_PYTHON` from the verified PyYAML 6.0.3
venv makes the unchanged guard pass. The additional installed-CG probe initially
used the source-tree include spelling; the successful probe uses the documented
installed `<sparse/sparse_iterative.h>` namespace. Early audit assumptions about
the default accessor and the error class were corrected explicitly. Initial
attempt receipts are retained separately; no product contract or frozen output
was weakened to obtain a pass.

## Repaired inherited build-root isolation

The reviewed Make helper's LDLT behavior runner hardcoded
`build/test_ldlt_csc`, bypassing an explicit `BUILDDIR`. The full isolated Make
suite already exercised the current LDLT owner, but the helper could separately
validate an unrelated default binary. A real-subprocess fixture reproduces the
old false positive: its default binary succeeds while the requested one fails.

The runner now reads the configured build directory, passes it explicitly to
Make, and executes that directory's resolved binary. The default remains
`build`. Its existing guard suite checks default behavior, failing/restored
relative and absolute selections. The actual current isolated owner passes the
unchanged 13-marker, 100-test/3556-assertion summary contract, and the complete
helper guard is rerun after repair. This is a Python harness fix, with no
numerical C/header change or new dependency. The helper retains its existing
Unix reviewed-Make ownership; it does not introduce Windows Make coverage.

## Bounds and handoff

This is local macOS/Apple Clang/LLVM evidence for hashed dirty-tree inputs.
Exact final-candidate hosted Linux/macOS results and native MSVC remain pending
for Day 14 reconciliation. Full default-width owner success does not establish
all optional backend, OpenMP or mutex-enabled branches: existing conditional
skips are recorded. The wider CMake run is selected ownership/compatibility
coverage, not a full-library idx64 matrix. TSan idx64 and broad TSan suites are
not exercised. No leak/thread facility is mislabeled unavailable after its
positive detector control succeeds.

No external numerical comparison, performance baseline, speed claim or release
acceptance is promoted. Generated API output remains ignored and local-only.
The [discrepancy ledger](day13-discrepancy-ledger.json) separates resolved setup
attempts, accepted local results, unexercised options and pending hosted proof.
Day 14 closes the source-bound handoff; R21-06/10 remains open until that step.
