# Sprint 231 Day 10: Package Negatives and Hosted Registration

Date: 2026-12-16. Contract: `s231-route-v1`. Branch: `sprint-231`.
Source: base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted
Sprint 231 work. Day 10 completes local package-negative checks and CI wiring;
it does not promote an unobserved hosted lane to passing evidence.

## Installed package negative matrix

The installed-route harness still requires six positive observations: four
required Make/pkg-config and CMake/imported-target cells, plus two supplemental
CMake/pkg-config cells. It now also requires exactly the selected package-check
matrix before writing a successful manifest.

| Check | Packages/widths | Required evidence | Local result |
| --- | --- | --- | --- |
| Opposite explicit consumer width | Make and CMake, 32/64 | Compile-time `SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS`; no execution | 4 rejections |
| Opposite width through imported CMake target | CMake, 32/64 | Configure succeeds; target compilation fails with the width diagnostic | 2 rejections |
| Missing archive, installed validator | Make and CMake, 32/64 | Exact `missing regular static archive` path | 4 rejections |
| Missing archive, isolated downstream link | Make and CMake, 32/64 | Known-good compiled object; explicit missing archive path in the link diagnostic | 4 rejections |
| Missing pkg-config metadata | Make and CMake, 32/64 | Restricted package search fails to find `sparse` | 4 rejections |
| Missing CMake config | CMake, 32/64 | Restricted fresh configure fails to find Sparse's config | 2 rejections |
| Opposite-width archive behind matching headers | Make and CMake, 32/64 | Compile/link succeed; runtime archive-width guard rejects before index use | 4 rejections |
| Reuse the connected consumer's CMake cache | CMake, 32/64 | Rebind to opposite package, clean rebuild, verify new cache/width and solve; restore/rebuild/solve original | 2 recovery checks |

Total: **24 qualified rejections and two successful cache-recovery checks**.
These supplement the existing 12 requested-width, changed-fixture and backend
controls. Missing files are moved outside the prefix and restored using
`finally`. Every installed-file inventory must match its pre-compilation digest
set after all checks; the restored package must execute the connected solve.

The missing-archive link uses an object compiled while headers are present, so
an unrelated missing header or fixture cannot satisfy that check. Mixed-archive
executables must fail at `sparse_idx_bits() == requested_bits`, before the loader
or any index-bearing API call. An error return from an unrelated solver phase
cannot count as pre-use rejection.

The final cached CMake consumers are executed again after restoration. Their
retained executable and run-log hashes bind to that final executable, rather
than a binary replaced by the cache-rebind exercise.

## Existing safeguards and effective discovery

- `tests/test_make_idx_width.sh`: 28 checks pass, including opposite-width reuse
  before archive modification, unstamped object/header rejection, same-width
  reuse, and forced width-stamp revalidation.
- `tests/test_cmake_idx_width_install.sh`: 20 checks pass, including both exported
  widths, compile mismatch, mixed header/archive identity and stale-cache
  rejection/rebinding through the maintained existing consumer.
- The fresh `test_cmake_idx_width_functional.sh` width pair passes, including all
  17 corpus records and complete width comparison. Its new optional
  `S231_FUNCTIONAL_EVIDENCE_DIR` exit hook retains raw build/CTest logs, caches and
  compile databases before temporary-directory cleanup, including on failure.
- Make's dry-run test loop includes all 62 existing runtime owners, including
  `test_idx_width_functional`. CMake registers 69 tests: those owners plus the
  existing seven focused selectors. No new C executable, alias, or CTest count
  was added on Day 10. Full `ctest -N` is registration evidence; unrelated
  unbuilt executables in that local tree are not claimed as executed.
- Focused discovery finds the four built selected owners
  `test_idx_width_functional`, `test_sparse_io`, `test_csr`, `test_chol_csc`;
  executing all four passes. Fresh functional execution also passes at both
  widths, separately from discovery.

## Hosted registration and precise Windows scope

| Workflow/job | Registered scope | Evidence retention | Observed state |
| --- | --- | --- | --- |
| `ci.yml / selected-index-width-64` | Linux GCC connected functional 32/64 pair; Make safeguards; full installed positive/negative matrix; harness/registration tests | Exact PR-head checkout/check; raw functional logs/cache/compile commands; installed receipts; run/attempt-named artifact | Registered; hosted execution pending |
| `macos-ci.yml / selected-index-width-64` | macOS Apple Clang equivalent selected route/package gate | Same receipt surface and exact-source check | Registered; local macOS components pass; new hosted execution pending |
| `windows-ci.yml / build-and-test` | Explicit idx32 MSVC/CMake build; full CTest run; discovery explicitly requires route, width, I/O, CSC and Cholesky owners | Existing hosted CMake/CTest logs and unchanged 69-test guard | Registered; no native local execution |
| `windows-ci.yml / install-and-downstream` | Existing MSVC/CMake installed static package and downstream consumers | Existing installed `.lib`, headers and CMake metadata checks; `sparse.pc` metadata-only | Existing scope; not the Unix Make/pkg-config matrix |

Linux/macOS selected jobs have a 20-minute limit and explicit `gcc`/`cc`
selection. They retain receipts using `always()` without softening failing test
steps. The harness's optional `--evidence-dir` preserves partial failure logs
without library object files or executables. Registration checks require the
maintained callers, exact-source check, artifacts, owner registrations and route
case invocations; they reject skipped/softened selected jobs.

Windows Make/pkg-config parity is not asserted. Hosted MSVC execution of the
connected route at idx64 and the selected installed-route consumer at both widths
remains Day 12 work. Native execution cannot be inferred from the idx32 discovery
change, generic installed examples, or local Unix passes.

The workflow reader/policy inventory was updated only for the affected surface:
155 -> 163 policy inputs and 12 -> 14 artifact uploads. Workflow filenames and
CTest counts remain unchanged. All six structured workflow reader/policy/
differential/guard/mutation suites pass, and the repository local-only workflow
guard passes with the new artifacts.

## Local verification and retained receipts

```sh
python3 tests/test_installed_idx_route.py \
  --work-root /private/tmp/s231-day10-final \
  --evidence-dir build/sprint231-day10-evidence/final-installed
python3 tests/test_idx_route_gate_registration.py
python3 tests/test_installed_idx_route_harness.py
python3 -O tests/test_installed_idx_route_harness.py
bash tests/test_make_idx_width.sh
bash tests/test_cmake_idx_width_install.sh
S231_FUNCTIONAL_EVIDENCE_DIR=build/sprint231-day10-evidence/functional \
  bash tests/test_cmake_idx_width_functional.sh
```

The proof work root must be new. The [machine-readable result and registration
matrix](day10-package-and-registration-matrix.json) retains six observations,
26 package checks, source identity, registration hashes, and 78 receipt hashes.
Final raw manifest SHA-256:
`92efce04c7d5087bc858c7c2cd322c30349029747538160d82bf67180f5d4ddd`.
Complete local packages/builds remain under the external proof root; compact
receipts remain under ignored `build/sprint231-day10-evidence/`.

All positive cells retain matching widths, version 2.2.0, successful forced CSC
completion and the frozen independent numerical bounds. True residual is
`3.99680288865056355e-15`, forward error `8.88178419700125232e-16`, and scaled
backward error `9.29489043872224080e-17` in all six final observations.

Seven harness regression groups pass normally and under Python `-O`; they guard
complete positive/negative matrices, finite numerical acceptance, linker identity
and partial-failure receipt retention. Python compilation, shell syntax and
whitespace checks pass. The source and standalone C consumer remain unchanged
from the previous full C quality pass; no new production numerical change or
additional full `make format/lint/test` execution is claimed today.

`validate_windows_powershell.py` passed its structural checks but returned its
documented unavailable status (exit 2): this Mac has no `pwsh`. The combined
workflow-check log records that result and its subprocess exception explicitly;
it is not a native PowerShell pass. No hosted Linux/macOS/Windows observation,
huge-matrix capacity, or final R21-05 closure is inferred from Day 10 registration.
