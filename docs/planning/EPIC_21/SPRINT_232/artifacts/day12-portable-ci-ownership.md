# Day 12 — macOS Wiring and Portable Ownership

Date: 2026-12-19. Branch `sprint-232`; uncommitted inputs based on
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

The enforced Apple Clang cell now includes every shared required Python/Make
caller from the Linux check job. Fourteen required macOS routes were added;
the observed inventory is five workflows, 31 jobs, 30 suite owners and 87
required routes. Linux and macOS each have 36 required routes represented by
27 distinct invocations, and Windows retains 15 selected routes. Counts describe
the inventory; acceptance compares identities and executable ownership.
Commands, source hashes and local receipts are in
[day12-verification.json](day12-verification.json).

## Named lane and owner reconciliation

| Lane | Selected ownership and scope |
| --- | --- |
| Linux main checks | Existing pinned venv, required shared Python suites, stdlib canonical Make caller, external fixtures, source/receipt guards; Day 11 wiring preserved. |
| macOS Apple Clang main checks | Same shared suites and local-only guard, pinned venv, canonical Make caller and external fixtures; exact candidate checkout/comparison and fresh compact failure receipts. |
| macOS Homebrew GCC | Existing supplemental C build/test/wall-check cell; no shared Python coverage or enforced Apple Clang quality/sanitizer promotion. |
| Focused GCC/Apple Clang/MSVC CG jobs | Existing explicit 32/64 matrices and three built CG aliases. `cg_contract_iterative` resolves to the moved `test_cg_contract` owner. |
| Full Windows reviewed CMake subset | Existing MSVC Release, explicit idx32 configure and full identity discovery/execution, plus a built `cg_contract` label check with explicit native failure propagation. |
| Selected installed consumers | Existing Unix Make/pkg-config and CMake consumer jobs and selected Windows installed-CMake jobs remain separate contracts. No Windows Make/pkg-config execution parity is introduced. |

`scripts/ci_suite_portable.py` requires the shared Apple Clang declarations even
when a caller and its declaration disappear together. It preserves the matrix's
enforced/supplemental choices, source/receipt setup and the unconditional portable
CMake CG owner. It also checks the full Windows discovery step's Release label
command and immediate native error guard. Existing per-route validation retains
its diagnostic precedence, interpreter/setup/history checks and matrix semantics.

New shared-suite additions must now update Linux and Apple Clang callers and
declarations together. The coordinated-addition regression demonstrates that
update path. Required macOS commands have omission/restored controls, alongside
the existing Linux controls; missing dependencies, disabled calls, accidental
GCC promotion and Windows discovery/platform exclusions reject.

## Dependencies, receipts and exclusions

CI creates an isolated venv and installs the existing `PyYAML==6.0.3` pin.
Dependency-sensitive commands and `API_DOCS_PYTHON` use that interpreter. The
canonical Make caller remains stdlib-only. No dependency was added.

The macOS main job has a 90-minute limit and the Apple Clang Python step a
30-minute limit. The source step compares HEAD, rejects an existing
`build/sprint232-macos-evidence` directory, and records the source revision.
Failure-only upload requires successful source setup and the Apple Clang cell;
only source/catalog/adversarial receipts are retained, with run/attempt naming
and seven-day retention, before build cleanup. Artifact identities/actions/paths
are declared. There is one new compact upload and no new job or generated API
publication surface.

Shared Python coverage is required on Linux and the Apple Clang cell only;
Windows-specific harness routes remain selected Windows jobs. Full C quality
paths retain their normal default width; focused CG/MSVC and selected installed
routes explicitly cover both widths. This does not promote the entire library
test matrix to reviewed 64-bit support on every platform. POSIX thread owners
depend on the maintained Threads discovery; Windows uses its existing Win32
helper. Mutex-specific cases keep their existing disabled-option skip when
`SPARSE_MUTEX` is unset.

## Local verification and documentation

Fresh isolated Make CG gates pass at both widths with Apple Clang. Existing
native CMake trees rebuild the three focused owners, pass built-owner discovery
and execute all three aliases successfully at each width. The library C/header
inputs are unchanged; no full-library quality or sanitizer rerun is claimed.

The macOS Python step is replayed using the existing isolated pinned venv and
fresh Day 12 output paths. The catalog regression runs separately, and the
unchanged paired-timing fixture uses permission-scoped disposable Git worktree
access. This is fixture coverage, not timing evidence. The Windows ownership,
selected-comparison and portable PowerShell guards run locally; no native MSVC
result is inferred. Documentation generation/coverage and support guards pass;
generated API pages remain ignored local output.

Actual catalog CLI omitted/echo-only macOS callers reject with exit 1 and no
passing decision file; the restored control returns zero. Local source-shell
controls reject reuse and an incorrect expected SHA before creating a new
destination. Final full catalog results include all 27 Linux and 27 macOS
omission/restoration controls. Frozen fixture expectations and prior Day 11
receipts are preserved.

The updated maintainer guide names current C/test/normalizer/CI owners, documents
pinned-environment setup, focused reproduction, registry changes and the
difference between historical acceptance and current-source checks. The catalog
guide and completeness map identify the Linux and portable execution leaves.

Day 13 runs integrated quality/compatibility gates. Static route validation and
local dirty-tree results remain distinct from exact final-candidate hosted
acceptance. R21-06/10 remains open; no external numerical, performance or release
evidence is promoted here.
