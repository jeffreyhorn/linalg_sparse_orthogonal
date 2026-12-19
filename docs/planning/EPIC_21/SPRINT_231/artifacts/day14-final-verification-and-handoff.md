# Sprint 231 Day 14: Final Verification and Handoff

Date: 2026-12-16, America/Chicago; hosted observations on 2026-12-17 UTC.
Contract: `s231-route-v1`. Implementation/test candidate:
`13020130b0a7fb0a9741c9148ce157f1ecbae070` on `sprint-231`.

**Decision:** Sprint 231 items 231.1–231.6 and R21-05 are technically closed for
the named route and supported installed/platform surfaces on this candidate.
Final local gates and all three refreshed hosted bundles pass receipt inspection.
This decision is not merge/release approval, independent human review, or a
claim about a later publication SHA.

## Six-item acceptance reconciliation

| Epic item | Delivered obligation and evidence | Disposition |
| --- | --- | --- |
| 231.1 Route inventory | [Day 1 inventory](day1-route-and-index-inventory.md), [frozen Day 2 contract](day2-route-and-acceptance-contract.md), public guide and implementation/test owners identify every selected representation and arithmetic boundary. The public CSC reconstruction bridge is a real data dependency. | Complete in selected scope |
| 231.2 Overflow/recovery | Checked decimal token ranges and pointer/count/byte arithmetic; NULL constructor outputs; malformed fully backed CSC arrays; intercepted load/export/reconstruction/factor failures and solve retry. [Final 38-case mapping](day14-case-reconciliation.tsv) preserves helper-only and width applicability qualifications. | Complete in selected scope |
| 231.3 Numerical route | Seventeen deterministic cases per width: 13 positive, four qualified failures; exact canonical CSC signatures; independent finite forward and true-residual bounds; corruption controls; normal/sanitized and cross-platform comparisons. | Complete in selected scope |
| 231.4 Installed consumers | Required Unix Make/pkg-config and CMake/imported-target cells at both widths, native Windows CMake cells and diagnostic-qualified mismatch/missing/recovery checks. Supplemental connected CMake consumers execute after moving both prefixes. | Complete in selected scope |
| 231.5 Hosted scope | Named Linux/GCC, macOS/Apple Clang and native Windows/MSVC selected jobs, each executing both widths with source/flags/fixture/artifact identities. | Complete in selected scope |
| 231.6 Quality/docs | Final format/lint/full Make runtime, reviewed CMake parity, both-width selected ASan/UBSan, normal follow-through, docs generation/coverage, workflow and package guards pass. Leak-detection unavailability is explicit. | Complete in selected scope |

The historical Day 2 TSV remains a frozen specification with `planned` cells.
The new reconciliation maps all 38 original IDs and width sets to actual owners
and witnesses rather than rewriting that history. Helper-only byte checks do
not stand in for positive numerical or installed-route execution.

## Exact supported computation

The public call sequence is width preflight → `sparse_load_mm` → `sparse_to_csc`
→ `sparse_from_csc` → `sparse_cholesky_factor_opts` with forced CSC/no reorder
→ `sparse_cholesky_solve`. Original input and public CSC are freed before
factorization; the reconstructed matrix must match independent expected entries.
Factor success and selected-backend telemetry are both required before solving.
The RHS remains unchanged; finite forward and true-residual checks use separate
mathematical constants/formulas, not production SpMV or self-reported residuals.

The [public route guide](../../../../index_width_route.md) documents both-width
install/staging commands, Windows Release configuration, ownership/retry rules,
expected mismatch diagnostics and exclusions. The maintained downstream C source
uses installed public headers only. Default width remains 32; a 64-bit host is
not an index-width witness.

Frozen fixture bytes are tied to the [17-case manifest](day7-fixture-manifest.json).
The installed 4x4 fixture SHA-256 is
`4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a`.
Positive dimensions remain 4–100. Finite indefinite/zero/nonsymmetric cases
return NOT_SPD; the rectangular case returns SHAPE; none produces an accepted
solution. Invalid metadata, impossible storage and deliberately failed
representable allocation remain distinct error classes.

## Late closeout findings and refresh

The requirement-by-requirement audit found two missing direct witnesses despite
green component owners:

1. Nonempty Matrix Market load recovery had not swept every intercepted
   allocation after the triplet buffer. The new `test_s231_mm_allocation_recovery`
   covers general and symmetric fixtures, budgets 0–8 failing with NULL output
   and consumed hook, first success at 9, and independent entry checks on a
   fresh valid retry after every failure. The loop is bounded at 64, uses small
   fixed fixtures and does not assume the observed count is public compatibility.
2. The connected reconstruction proof did not directly call solve before
   factorization. It now requires BADARG on that exact reconstructed matrix;
   no hard-error solution-buffer contents are interpreted as numerical evidence.

Both are maintained regressions. Unix and native Windows gates now require the
loader recovery group, increasing required named bounds groups from 11 to 12.
I/O has 30 framework groups; the other selected owners retain 11/24/96. CTest
names/counts and workflow job/step/upload inventories are unchanged. No
production implementation, public ABI, numerical tolerance or package policy
changed at closeout.

Checkpoint `13020130` publishes only these six test/gate files after local
checks pass, so hosted jobs can identify the actual final test source. Earlier
`7b8ff8c5` Day 12 and Day 13 results are historical supporting evidence; they do
not prove these added witnesses. Initial Day 14 runs before the unfactored
assertion were also superseded by the `final-*` logs.

Local final gates ran on the pre-commit working tree. Its six checkpoint-input
hashes are retained in `prepublish-inputs.json` and match the published candidate
exactly; the final verifier also checks every selected build/source input against
Git blobs. This binds those executions to the published bytes without falsely
claiming that their earlier `git HEAD` output already named the later commit.
Closeout documentation/audit additions remain uncommitted and are not a new
tested publication SHA.

## Final local verification

| Surface | Result |
| --- | --- |
| Final `make format && make lint && make test`, fresh normal idx32 tree | PASS: strict `-Werror`, clang-tidy, cppcheck across 113 C files, all 62 Make owners |
| Final reviewed CMake path, idx32 | PASS: configure, clean rebuild, discovery/parity and all 69 CTest entries; 166.66 seconds execution |
| Native Make idx64 selected owners | PASS: functional, I/O, CSR/CSC and CSC Cholesky, including both new witnesses |
| Final local ASan+UBSan idx32/idx64 | PASS: four owners / 161 framework groups at each width, no failed/skipped selected group; no detected invalid access/undefined behavior |
| Fresh CMake installed matrix | PASS: four CMake/imported-target/pkg-config observations across both widths and maintained package negatives/recovery |
| Moved-prefix connected CMake consumers | PASS at both widths with original prefix absent; link names moved archive; package inventories restored exactly |
| Documentation and guards | PASS: generated coverage for 18 checked-in public headers; six workflow suites, local-only policy, support/static-package/claim boundaries, registration and harness controls |

The full default suite still contains intentional framework skip/default-opt-in
controls and a guarded ND environment-weight case. The final matrix records
reported framework skips separately; passing an owner does not mean a skipped
body executed. No selected route group is omitted. Exact Make/CTest inventory
remains 62 owners plus seven focused selectors, not 69 distinct binaries.

Builds and temporary directories are isolated by width, instrumentation and
stream. Normal Make keeps `-O2` and no sanitizer flags; sanitizer trees use
Debug plus `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer
-fno-sanitize-recover=all`, halt-on-error settings and the built-in dense backend.
The local compiler/runtime is Apple Clang 17.0.0 on Darwin x86_64, CMake 4.4.4.
Local leak detection remains unavailable: the explicit Apple runtime probe
rejects `detect_leaks=1`, so supported runs use `detect_leaks=0`. No leak-detector,
full sanitized or full idx64 suite claim follows.

Moving the CMake prefix proves the imported target's relative discovery/link
behavior for this connected consumer. Its `sparse.pc` keeps the configured
absolute prefix; no automatic pkg-config relocation is claimed. Source-bound
installed programs print metrics and check their vectors internally; external
decimal recomputation applies to printed functional-corpus solutions.

## Hosted candidate matrix

All three selected jobs check out candidate
`13020130b0a7fb0a9741c9148ce157f1ecbae070` explicitly. Each must complete both
widths, all 17 cases and all 12 required bounds/recovery groups before its
artifact can satisfy closure.

| Surface | Run / attempt | Selected job |
| --- | --- | --- |
| Linux/GCC | [49959344796 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344796) | [153990447707](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344796/job/153990447707) |
| macOS/Apple Clang | [49959344797 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344797) | [153990446967](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344797/job/153990446967) |
| Windows/MSVC | [49959344805 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344805) | [153990446879](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344805/job/153990446879) |
| Native PowerShell ownership/AST | Same Windows run | [153990446697](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49959344805/job/153990446697), 12 snippets |

All four listed jobs pass. The final three ZIP digests match authenticated
GitHub metadata; each has the expected source/run/attempt and clean checkout.

| Platform | Artifact | Verified ZIP SHA-256 | Receipt files |
| --- | --- | --- | ---: |
| Linux | `17074095539` | `b5b946010a1713df9d57ef637bf72fd21aafb08b3d26ee2308004d30ec27b5dd` | 268 |
| macOS | `17071789308` | `8cbf29cbb1e3c1ef23226ff521932b45f5295e30e86de9d4762b24606ba442d9` | 268 |
| Windows | `17072972948` | `634bda472f446c3c7a0a01859b4432b42ae95eef262e0f61ab6c5122a34e0d07` | 245 |

Each Unix host completes six installed observations, 24 package rejections and
two cache recoveries; Windows completes its two CMake widths and ten package
rejections with `long=4`, `size_t=8`. All 12 required bounds groups and both
loader sweep fixtures are present at each hosted width. Independent decimal
checks accept all printed positive functional solutions. Structures/statuses
agree across all three hosts; the largest solution difference is
`1.7053025658242404e-12`, below the frozen bound.

The [Linux](day14-linux-hosted-audit.json),
[macOS](day14-macos-hosted-audit.json) and
[Windows](day14-windows-hosted-audit.json) audits retain individual receipt hashes,
effective compiler configurations, source/fixture fingerprints and independent
decimal metrics. The final matrix fingerprints 246 code/build/gate inputs and
confirms all 38 case mappings. A wrong source, missing witness or incomplete
platform cannot be promoted by a green aggregate status. The verifier's
superseded-source control rejects old Day 12 acceptance after the late change.

## Reproduction, retention and handoff

The final [machine acceptance matrix](day14-final-acceptance.json),
[case reconciliation](day14-case-reconciliation.tsv),
[verifier](day14-verify-final-packet.py) and
[Sprint 232/retrospective inputs](day14-sprint232-handoff-and-retrospective-input.md)
form the handoff packet. Raw local quality/package/relocation receipts are in
ignored `build/sprint231-day14-evidence/`; fresh hosted downloads are in
`build/sprint231-day14-hosted/13020130/{linux,macos,windows}/`.

Reproduce after authenticated downloads are present and helper versions match
the tested checkout:

```sh
python3 docs/planning/EPIC_21/SPRINT_231/artifacts/day14-verify-final-packet.py \
  --source 13020130b0a7fb0a9741c9148ce157f1ecbae070 \
  --raw-root build/sprint231-day14-hosted/13020130 \
  --quality-dir build/sprint231-day14-evidence \
  --output /tmp/day14-final-acceptance.json
```

Local quality reproduction uses `make format`, `make lint` and `make test` with
`BUILDDIR=build/sprint231-day14-final-make`, and
`make quality-review-cmake QUALITY_REVIEW_CMAKE_DIR=build/sprint231-day14-cmake`.
The [Day 13 commands](day13-quality-sanitizer-and-documentation.md) specify the
same supported sanitizer flags, separate temporary directories and selector.
The public guide supplies fresh installed/relocated consumer instructions.

Hosted artifacts have 14-day retention. Preserve the raw ZIPs/metadata/logs
before expiry if needed for later independent review. Compact receipts omit
archive/executable bytes; reported binary hashes cross-check inventories, not
independently inspected binary contents. The verifier executes no ZIP contents.

## Closure boundary and subsequent action

No selected-route implementation or evidence blocker remains on the named
candidate. R21-05 closes for exactly this route and its supported installed/
platform surfaces. It does not close all-algorithm width work, the excluded heuristic
converter, huge practical allocation capacity, raw-allocator coverage, ordering,
external backends, other formats, shared ABI, Windows Make/pkg-config execution,
performance or release work.

Draft PR #256 remains a draft. Committing the remaining documentation, preparing
the retrospective, independent review and merge/release approval are separate
actions. Any later runtime/build/fixture/oracle/consumer change invalidates the
affected candidate observations and requires refreshed evidence rather than
relabeling old runs. No independent human approval is inferred from this audit.
