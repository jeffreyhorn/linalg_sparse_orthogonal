# Sprint 231 Day 13: Quality, Sanitizers and Documentation Audit

Date: 2026-12-16, America/Chicago.
Tested code/build source: `7b8ff8c5c0325ef5db6c7eab0a53afca1032d401`.

**Result:** Full Make quality and reviewed CMake parity pass. Selected
ASan+UBSan runs and subsequent normal execution pass at both widths; no code
repair was required. Leak detection is explicitly unavailable on this runtime.
Day 14 final-source acceptance remains pending.

## Verification scope and isolation

No production C, public header, C regression source, installed consumer C or
build wiring changed on Day 13. Formatting introduced no C/header differences.
The current build inputs are compared byte-for-byte with the tested Git revision;
their hashes, compiler identity, commands and log digests are retained in the
machine-readable verification matrix. Uncommitted Day 12 reports are preserved.

All runs are local Darwin x86_64, Apple Clang 17.0.0
(`clang-1700.6.4.2`), CMake 4.4.4. Quality tools are GNU Make 3.81,
clang-format/clang-tidy 22.1.5 and cppcheck 2.20.0. These local observations add
quality evidence to Day 12's hosted Linux/macOS/Windows selected observations;
they do not create a new hosted run or certify later source revisions.

| Build tree under `build/` | Configuration and scope |
| --- | --- |
| `sprint231-day13-make` | Fresh normal idx32 Make tree, ordinary `-O2`; format/lint/full runtime suite |
| `sprint231-day13-cmake` | Reviewed idx32 CMake path, fresh configuration, clean rebuild, discovery/count parity and full CTest execution; default build type, sanitizers off |
| `sprint231-day13-sanitize-32` / `-64` | Separate Debug trees, `SANITIZE=all`, `-O1 -g -fno-sanitize-recover=all`; four selected owners at each width |
| `sprint231-day13-normal-64` | Fresh Release idx64 tree, sanitizers off; four selected owners after sanitized execution |

Each test stream uses its own existing temporary directory. The full Make and
CMake runs can therefore execute concurrently without the shared temporary-file
names colliding. Sanitized width runs execute serially. No instrumentation target
rebuilt the normal Make tree. Its build stamp retains normal flags, while the
normal CMake compile databases contain no sanitizer flags. After instrumentation,
the normal idx32 CMake owners and fresh normal idx64 owners execute successfully.
Existing ignored hosted downloads and earlier build evidence were not removed
with a repository-wide `make clean`.

## Full quality and registration

| Check | Result and extent |
| --- | --- |
| `make format` → `make lint` → `make test`, isolated normal Make tree | PASS: strict `-Werror` production compilation, clang-tidy, cppcheck across 113 C files, all 62 runtime owners |
| `make quality-review-cmake`, isolated reviewed tree | PASS: configure, clean rebuild, discovery, count parity, 69/69 CTest executions |
| Exact name parity | PASS: 62 distinct Make owners plus seven focused CTest selectors equal the complete 69-name CTest set |
| Selected route registration | PASS: functional, I/O, CSR/CSC and CSC Cholesky owners are present; all retain 120-second CTest timeouts |
| Formatting/source-list checks | PASS: no formatting drift; all 49 library sources remain registered |
| Static-package and Windows claim-boundary guards | PASS after the public documentation correction |
| Installed/native harness and corpus comparator controls | PASS: seven Unix harness groups, seven native harness groups, three parity groups |

The reviewed CMake execution takes 157.82 seconds on this host. Passing CTest
owners/selectors do not imply a full idx64 suite: the full suite here is idx32;
idx64 execution remains the named selected route and rejection owners. Normal
CMake builds retain existing nonfatal compiler/SDK warnings; this is a passing
maintained gate, not a warning-free build claim.

The full Make log reports four framework skips outside the selected route:
three intentional skip/default-opt-in controls in `test_framework_optin`, and
`test_analysis_typed_nd_sep_lift_weight_overrides_env` in `test_reorder_nd`, whose
guard reports that the `bcsstk04` environment balance weight did not differ from
the typed hybrid baseline. Those skips are retained in the matrix; a passing
owner is not presented as execution of those skipped bodies. All four selected
route owners have zero failed or skipped groups at both widths.

The four selected owners execute 11, 29, 24 and 96 framework groups respectively,
without failed or skipped groups. Exact named bounds/recovery requirements are:

- I/O: `mm_malformed_metadata`, `mm_index_text_boundaries`, `mm_size_arithmetic`.
- CSC: `csc_storage_bounds`, `csc_export_count_guards`,
  `csc_invalid_pointer_and_rows`, `csc_partial_allocation_cleanup`.
- Factor/solve: `chol_storage_bounds`, `chol_partial_allocation_cleanup`,
  `chol_growth_failure_atomicity`, `factor_failure_and_solve_retry`.

These groups remain included by the registered owner binaries. Their helper
headers are not mistaken for additional CTest executables. Required hosted
callers are checked by the maintained registration guard.

## ASan/UBSan and numerical reconciliation

| Width | ASan+UBSan selected owners | Framework assertions | Normal selected owners after instrumentation | Result |
| --- | --- | --- | --- | --- |
| 32 | 4/4; all 11 named bounds/recovery groups | 37,872 | 4/4 in the non-instrumented reviewed tree | PASS |
| 64 | 4/4; all 11 named bounds/recovery groups | 37,888 | 4/4 in the fresh non-instrumented Release tree | PASS |

Both sanitizer configurations compile the library and owners with
`-fsanitize=address,undefined -fno-omit-frame-pointer`; recovery from sanitizer
findings is disabled. Actual linked executables name
`libclang_rt.asan_osx_dynamic.dylib`. Execution uses:

```text
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
MallocNanoZone=0
SPARSE_CHOL_DENSE_BACKEND=builtin
```

No invalid access or undefined-behavior diagnostic occurs in these selected
runs. Both widths execute the complete 17-case corpus (13 positive, four
qualified factor/shape failures), parser/index/byte boundaries, invalid CSC
structures, partial-allocation cleanup, growth failure atomicity, and factor/
solve retry. The assertion-count difference is from width-conditional bounds,
not omitted owners or skipped tests.

Actual compile definitions and typedef/header/archive witnesses agree with the
requested widths. Frozen fixture hashes, structures and factor statuses agree.
Independent 70-digit decimal recomputation accepts all printed positive
solutions in normal and sanitized runs. Normal/sanitized maximum solution
delta is zero at each width; no tolerance was changed. Width-pair comparisons
also pass. Installed-consumer execution remains the separately reviewed Day 12
evidence; no newly sanitized installed-consumer matrix is claimed.

**Leak detection is unavailable on this local runtime.** An explicit
`detect_leaks=1` probe aborts before executing the functional owner (return -6)
with `AddressSanitizer: detect_leaks is not supported on this platform.`
That capability rejection is retained separately from the passing sanitizer
runs. The two selected runs intentionally disable leak detection. Failure-hook
and retry tests check their named ownership paths, but are not a general leak
detector. No LSan, Linux sanitizer, native Windows sanitizer, TSan, full sanitized
suite, or all-allocator coverage claim follows from this local matrix.

## Documentation and remaining coverage

The public typedef/width comments, loader error/status documentation, Matrix
Market duplicate/zero semantics, installed example and consumer commands,
README limitations and maintainer ownership wording were audited against the
frozen route and actual observations. Default width remains 32; callers still
must match headers, package metadata and linked archive before index-bearing
use. Public CSC reconstruction remains a required bridge, not a new direct
zero-copy factorization API.

`INSTALL.md` had stale Sprint 219 wording: its selected hosted lane was described
as not green, and Windows was described as default-width-only. The corrected
table names the tested Sprint 231 source and links the Day 12 receipts for
both-width Linux/GCC, macOS/Apple Clang and Windows/MSVC execution. It preserves
the Windows CMake/static scope and metadata-only `sparse.pc` boundary. It also
distinguishes the generic width-checked LU smoke example from the required
connected CSC Cholesky proof. The static-package and Windows claim guards pass
after this correction.

No runtime defect required a source repair today. Day 12's selected source-bound
hosted evidence still applies to unchanged code/build inputs; documentation
changes are not represented as a new hosted candidate pass. Any later code,
fixture, oracle, build or consumer change needs relevant refreshed observations.
Day 14 still owns final-source reconciliation, the six-item acceptance matrix,
R21-05 closure decision and handoff. Draft PR #256 remains a draft.

Positive fixtures remain dimensions 4–100. Bounded early rejection cannot prove
practical matrices beyond 32-bit capacity. There is no all-algorithm width,
alternative input-format, external backend, ordering, shared ABI, Windows Make/
pkg-config execution, performance, release or independent-human-approval claim.

## Reproduction and retained receipts

Raw logs, build/cache/compile/runtime receipts, the registration name matrix and
source fingerprints are in ignored `build/sprint231-day13-evidence/`. The
[quality/sanitizer matrix](day13-quality-sanitizer-matrix.json) retains their
SHA-256 values, exact compile commands, independent numerical metrics and
unavailable-tool classification. Preserve raw receipts separately for longer
retention; compact source-controlled hashes cannot reconstruct deleted logs.
All 238 tracked C/header/build/version inputs in its source inventory match the
named Git revision at final verification.

```text
Full Make quality log 79b6c8cd1d5e93ccb17bc1fe55ea6829a012bb17f1caccdb72834a6b465740f2
CMake parity log      04e83432020b86dec080a786a9b5e7db6cda2653e42f3fba78abc5b07c156888
```

The quality commands, with dedicated temporary directories already created:

```sh
make format
TMPDIR="$PWD/build/sprint231-day13-evidence/tmp-make" \
  make lint BUILDDIR=build/sprint231-day13-make
TMPDIR="$PWD/build/sprint231-day13-evidence/tmp-make" \
  make test BUILDDIR=build/sprint231-day13-make
TMPDIR="$PWD/build/sprint231-day13-evidence/tmp-cmake" \
  make quality-review-cmake QUALITY_REVIEW_CMAKE_DIR=build/sprint231-day13-cmake
```

For each width, use a separate fresh tree and temporary directory:

```sh
width=64  # repeat with 32
tree="build/sprint231-day13-sanitize-$width"
cmake -S . -B "$tree" -DCMAKE_C_COMPILER=/usr/bin/cc \
  -DSPARSE_IDX_BITS="$width" -DSANITIZE=all -DCMAKE_BUILD_TYPE=Debug \
  '-DCMAKE_C_FLAGS=-O1 -g -fno-sanitize-recover=all' \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$tree" --parallel 2 --target \
  test_idx_width_functional test_sparse_io test_csr test_chol_csc
TMPDIR="$PWD/build/sprint231-day13-evidence/tmp-sanitize-$width" \
  ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 MallocNanoZone=0 \
  SPARSE_CHOL_DENSE_BACKEND=builtin \
  cmake -E chdir "$tree" ctest -V -j 1 \
  -R '^(test_idx_width_functional|test_sparse_io|test_csr|test_chol_csc)$'
```

Use the same selected-owner command in a fresh Release tree without `SANITIZE`
or sanitizer compiler flags for the normal idx64 follow-through. No existing
instrumented tree is silently reused as normal evidence.
