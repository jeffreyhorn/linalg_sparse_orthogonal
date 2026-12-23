# Sprint 232 Day 3: Scalar CG Implementation Extraction

Date: 2026-12-19. Scope: the frozen C implementation seam only; test execution
ownership remains the Day 4 task.

Baseline commit is merged PR #256, `4a726b9d`. The implementation and Sprint 232
artifacts are working-tree changes. Their file hashes and local commands are
recorded in the verification JSON; no clean published source or new hosted
acceptance is claimed.

## Ownership change

The new `src/sparse_cg_internal.c` owns exactly the five definitions frozen on
Day 2:

| Definition | Visibility/role | Current owner |
| --- | --- | --- |
| `sparse_iter_handle_prepare_cg` | Existing public prepare entry point | New CG module |
| `sparse_solve_cg_with_workspace_internal` | Existing private workspace entry point | New CG module |
| `sparse_solve_cg` | Existing public one-shot wrapper | New CG module |
| `sparse_solve_cg_with_handle` | Existing public reusable wrapper | New CG module |
| `sparse_solve_cg_mf` | Existing public matrix-free solver | New CG module |

`src/sparse_iterative.c` shrinks from 1,723 to 1,257 lines; the new owner has
462 lines. Removed empty CG section banners do not leave a second implementation
or forwarding solver body in the old owner. Test source/registration ownership
is intentionally unchanged today; the focused test executable is not yet added.

## Shared dependencies and public compatibility

- Generic handle init/free/ensure stays in `sparse_iterative.c`; workspace
  allocation, capacity, views and cleanup stay in the workspace module.
- `cg_defaults` and its existing accessor remain shared. The moved assembled
  and matrix-free solvers obtain the same object through
  `s85_iter_cg_defaults()` instead of accessing the file-static object directly.
  BiCGSTAB and block defaults remain unchanged.
- `s85_iter_handle_trivial_system` remains a single implementation in the old
  shared owner. It loses `static` and gains a declaration only in
  `src/sparse_iterative_internal.h`. No public header gains this helper.
- Result/history helpers, stagnation allocation/tracking, numerical classifiers
  and the shared timer stay with their existing owners. The new file does not
  copy clock code or require its POSIX feature macro.
- Matrix/vector operations and callbacks retain their existing sequencing and
  cleanup paths. No recurrence or terminal classification is intentionally
  changed.

Token-level comparison of all five definitions against the inspected baseline
passes after allowing only the two defaults-accessor substitutions. Comments
and formatting are ignored by that comparison; string literals are preserved.
Removing the five definitions from the baseline and changing only the private
helper's storage class also matches the remaining shared owner at token level.

Public headers still match Day 2's frozen hashes. Both-width static symbol
comparison finds no removed global definitions and no duplicates. The only
added global is the intended private helper. All four public CG functions have
one definition in the new archive member; this does not introduce a supported
public API for the internal helper or establish shared-library ABI compatibility.

## Build-system membership

The new source is inserted once, in matching order after `sparse_iterative.c`,
in all three reviewed source lists:

- `Makefile` `LIB_SRCS`;
- `CMakeLists.txt` static library source list;
- `build-metadata/library_sources.txt`.

`make source-list-check` reports 50 sources, up from 49. Search of maintained
non-planning source lists found the old explicit source membership in those
three places. No C test source, CTest alias or workflow needs a new executable
registration for this implementation-only move.

Make formatting/strict compilation/clang-tidy use `LIB_SRCS`; cppcheck scans
`src/`. Make sanitizer, coverage, OpenMP and TSan compilation derive source/object
membership from the same list. CMake sanitizer and analysis/consumer builds use
the static library list and compile database. Thus those routes inherit the new
owner without a second manually maintained implementation list. Configuring or
inspecting a route is not counted as executing that route: no TSan, coverage,
OpenMP or hosted dead-code result is claimed here.

## Local verification

The final [Day 3 verification receipt](day3-verification.json) is the authority
for the required quality result, source hashes and raw-log hashes.

Completed focused checks include:

- Fresh CMake Release at 32 and 64 bits: seven selected runtime owners plus
  three CG aliases, 10/10 CTests per width. The aliases repeat existing owners;
  these are seven distinct executables, not ten independent owners or all
  registered CTests.
- The 18 frozen CLI cases and seven compatibility tests, including exact legacy
  ownership checks and the independent finite-aware rational invariant corpus.
  The repaired CG registration guard and the MINRES registration guard pass.
- Fresh ASan+UBSan builds at both widths: iterative, block-solver, thread and
  MINRES owners, 4/4 each. Local leak detection is disabled explicitly; there is
  no leak-sanitizer or TSan acceptance claim.
- Fresh CMake install prefixes at both widths. The maintained
  `examples/example_ic_minres.c` and `benchmarks/bench_iterative_reuse.c` compile
  against only installed public headers and their exact installed archive, and
  run. CG one-shot/reuse statuses are OK with finite qualifying residuals.
  Benchmark timing columns are incidental output, not performance evidence.
  Installed headers match the build inputs. CMake runs `ranlib` on the installed
  archive: only the first archive-index timestamp bytes differ; all object
  payload bytes match. Build and installed archive hashes are retained separately.
- Both-width archive symbol checks preserve the prior global definitions,
  adding only the named private helper; all public CG definitions are unique.

The full required `make format && make lint && make test` chain passed, including
all 62 runtime owners; the selected 64-bit Make owner run also passed. Both are
recorded in the final receipt. They
use isolated build/TMPDIR paths, preserving earlier ignored evidence and avoiding
cross-run temporary-fixture collisions. Existing unrelated compiler warnings
are not described as a warning-free CMake build.

## Remaining scope and Day 4 handoff

This closes Day 3's implementation ownership boundary locally with the required
quality receipt. It does not close R21-06/10 or the entire
sprint. The 61-test migration to `tests/test_cg_contract.c` remains Day 4, with
57 mixed/other-solver tests staying in `test_iterative.c`. Generic helper and
MINRES alias dependencies must stay coherent when that execution owner changes.

No normalizer modularization, CI registry enforcement, hosted rollout, release
approval or performance claim is included. Day 4 must preserve the frozen
fixtures and public facade rather than rewriting expected results to hide an
ownership or linkage regression.
