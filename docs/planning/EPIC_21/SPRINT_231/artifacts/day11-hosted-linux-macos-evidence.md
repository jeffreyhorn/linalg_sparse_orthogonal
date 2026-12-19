# Sprint 231 Day 11: Hosted Linux and macOS Evidence

Date: 2026-12-16, America/Chicago; hosted jobs finished on 2026-12-17 UTC.
Contract: `s231-route-v1`. Tested source:
`dca752f7247ccd54e425be2ff051ef67782a4fde`.

**Result:** Both named hosted Linux/GCC and macOS/Apple Clang selected jobs pass
at 32 and 64 bits, including connected numerical execution, malformed/overflow
rejection owners and installed static-package mismatch/recovery checks. Their
downloaded ZIPs and source-bound receipts were independently inspected. The
Linux reviewed compile-quality gate also passes after the scanner repair.

## Published source and repairs

Day 11 began with Days 1–10 uncommitted and no remote Sprint 231 branch, PR or
workflow run. Hosted evidence could not identify that working tree. Published
checkpoint `b92bb313` on `sprint-231` and opened [draft PR #256](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/256)
to trigger the maintained workflows. The PR remains a checkpoint for the
unfinished sprint; no merge or final acceptance was performed.

Receipt inspection found that the selected gate ran the numerical corpus and
packages, but not the dedicated malformed/overflow owners at both widths.
`2ff43aa6` adds `test_sparse_io`, `test_csr`, and `test_chol_csc` to both fresh
builds, executes each owner, requires all 11 named Sprint 231 bounds/recovery
groups, and retains the two raw bounds logs. The registration guard now requires
that coverage. Existing CTest names/counts and workflow inventories are unchanged.

Both selected jobs passed at that revision, but its broader Linux compile-quality
job failed: clang-tidy's analyzer followed an EOF token through glibc's character
classification tables and could not establish an initialized table subscript.
The failure log is retained at
`build/sprint231-day11-hosted/linux-compile-quality.log` (job `153937840118`).
This is an analyzer portability failure, not evidence of a reproduced numerical
failure or an assertion that valid inputs caused a memory fault.

`dca752f7` makes scanner termination explicit: reject an empty coordinate token
before parsing, stop whitespace scanning at NUL, and use explicit ASCII decimal
digit bounds. Six EOF/truncated-token cases cover empty row/column tokens,
whitespace endings and incomplete plus signs. The range/byte guards and valid
input semantics remain unchanged. No warning suppression or tolerance change
was introduced. Full local quality checks and the affected hosted jobs were
rerun on this final tested source.

Earlier `b92bb313` and `2ff43aa6` receipts remain superseded history; their green
selected jobs do not establish acceptance of `dca752f7`. In particular, the audit
rejects the first green Linux ZIP because it lacks required bounds receipts.

## Exact-source hosted matrix

| Platform and compiler | Actual index widths | Connected corpus, each width | Bounds/recovery owners, each width | Installed surface | Result |
| --- | --- | --- | --- | --- | --- |
| Linux x86_64, GCC 15.2.0, glibc 2.43 | typedef/header/archive 32/32/32 and 64/64/64 | 13 positive and four qualified factor/shape failures | I/O 29 groups, CSR/CSC 24, CSC Cholesky 96; all 11 named bounded groups present | Make/pkg-config and CMake/imported target at both widths; supplemental CMake/pkg-config | PASS |
| macOS 26.7.3 arm64, Apple Clang 21.0.0 (`clang-2100.1.1.101`) | typedef/header/archive 32/32/32 and 64/64/64 | Same complete 17-case matrix | Same three owners and required named groups | Same selected installed matrix | PASS |

Each platform has six positive installed observations, 24 diagnostic-qualified
package rejections, two successful CMake cache-recovery checks and the original
12 input/backend/requested-width controls. Both also execute the existing Make
stamp, unstamped-tree and opposite-width safeguards. Actual 64-bit type execution
is separate from the host's architecture; positive corpus dimensions remain
4–100.

The selected jobs explicitly check out and verify the PR head SHA. The installed
manifests identify that exact SHA and a clean source tree. Their complete source
and consumer hash sets match Git blobs at the tested revision, including the
staged fixture. Compiler versions, actual per-owner compile commands, raw CTest
records, package discovery/link logs and final package inventories are retained.

Make package builds use the maintained `-O2` flags and the explicit selected
compiler. CMake packages use `Release`, `-O3 -DNDEBUG`; imported consumers receive
`SPARSE_PACKAGE_IDX_BITS` from their selected prefix. Functional compile databases
prove `SPARSE_IDX_BITS=32/64` for the library identity source and all four selected
test owners. The [platform matrix](day11-hosted-platform-matrix.json) records the
effective commands and package cache flags. This is semantic verification, not a
performance comparison of those optimization modes.

## Runs and verified downloads

| Surface | Run / attempt | Job | Artifact |
| --- | --- | --- | --- |
| Linux selected | [49947054242 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054242) | [153949282630](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054242/job/153949282630) | `17067623116`, `sprint231-linux-route-49947054242-1` |
| macOS selected | [49947054286 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054286) | [153949284969](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054286/job/153949284969) | `17067862789`, `sprint231-macos-route-49947054286-1` |
| Linux reviewed compile-quality | [49947054242 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054242) | [153949282990](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49947054242/job/153949282990) | Passing job metadata/log retained separately |

Downloaded ZIP SHA-256 values match GitHub's artifact metadata exactly:

```text
Linux c99390dbf7864b3ae495f05bac751b39680fbd05492b64239d12aae9bf3c98f1
macOS 4ebeb1844470df9e8ba7087659c2606a68b6821475b015c34b6eef69130d76f0
```

Each ZIP contains 268 regular receipt files, with no duplicate, traversing or
symlink members accepted by the audit. Selected job success, required step
success, run/head/attempt identity, artifact identity/digest, clean installed
source, source/fixture hashes, complete positive and package-check matrices,
actual width witnesses, required bounds groups and compile definitions all pass
cross-checks. Individual receipt hashes are retained in the two audit JSON files.

Local raw copies, metadata and logs:
`build/sprint231-day11-hosted/dca752f7/{linux,macos}/`. Hosted retention is 14 days;
local ignored bundles are not source-controlled substitutes for permanent
release archives.

## Independent numerical and receipt review

The [audit program](day11-audit-hosted-receipts.py) reads downloaded receipts
without executing archive contents. It verifies source blobs and fixtures against
the exact tested Git revision and requires matching comparator/harness helper
versions. It independently parses the frozen Matrix Market files, applies their
last-record/zero and symmetric-storage semantics, and recomputes true residuals
and forward errors for every printed positive functional solution using 70-digit
decimal accumulation of the actual binary64 inputs. All 26 positive functional
solutions per platform satisfy the frozen bounds; the four factor/shape failures
per width report no accepted solution.

Cross-platform structures, values (canonical signatures), shapes and statuses
agree for all 17 cases at both widths. The largest Linux/macOS solution delta is
`1.6200374375330284e-12`, for `nos4`, at each width, below its frozen
`1e-12 + 1e-10*100` bound. Exact bitwise agreement across compilers is not an
acceptance requirement.

Installed consumers perform their own source-bound independent finite numerical
checks. Their reported metrics and run-log hashes agree with the manifest;
archive/header hashes agree with the installed inventories. Compact receipts
omit archive/executable bytes and do not print installed solution vectors, so
the external decimal recomputation applies to the printed functional corpus,
not a claimed external reconstruction of installed binary contents or vectors.

Audit controls reject wrong source, altered ZIP bytes, a missing package check,
and a NaN installed metric even after its run-log and ZIP hashes are recomputed.
The first green, narrower artifact also fails for missing bounds receipts.
These controls and the accepted source/job/digest/command data are recorded in
the [machine-readable platform matrix](day11-hosted-platform-matrix.json),
[Linux audit](day11-linux-hosted-audit.json) and
[macOS audit](day11-macos-hosted-audit.json).

Reproduce from the repository with matching helper versions and the authenticated
downloads present:

```sh
python3 docs/planning/EPIC_21/SPRINT_231/artifacts/day11-audit-hosted-receipts.py \
  build/sprint231-day11-hosted/dca752f7/linux \
  --source dca752f7247ccd54e425be2ff051ef67782a4fde --platform linux \
  --output /tmp/s231-linux-audit.json
# Repeat with the macos directory and --platform macos.
```

## Quality and remaining acceptance

Full local `make format && make lint && make test` passed after the scanner
change, including strict compilation, clang-tidy, cppcheck across 113 C files and
all 62 runtime owners. Local fresh 32/64 functional/bounds runs also pass. The
final Linux reviewed Makefile compile-quality job passes, confirming resolution
of the glibc analyzer issue. Local full-quality log SHA-256:
`7574d009cd5d0f58ecfd8c398d8d77f3b4f54ac02a513616100c3e15967a123a`.

Day 11 accepts only the named source-bound Linux/macOS surfaces above. It does
not claim every PR job is complete, native Windows closure, final Sprint 231 or
R21-05 acceptance, practical matrices beyond 32-bit dimensions, all-algorithm
64-bit support, shared-library ABI support or performance improvements. Later
code changes require affected hosted evidence to be refreshed; Days 12–14 remain.
