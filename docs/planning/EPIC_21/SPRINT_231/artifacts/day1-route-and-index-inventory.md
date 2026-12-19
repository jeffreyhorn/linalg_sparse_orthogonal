# Sprint 231 Day 1: Route and Index Inventory

Date: 2026-12-16. Status: inventory and local baseline complete; route acceptance remains open.

Source inspected and built: `0c537c86642c69936241ae70c84055b84a1ee591` (merged PR #255). The Sprint 231 plan and these documents are uncommitted additions over that source; no C, header, build-system, or workflow changes were made for this inventory.

## Proposed connected public route

```text
Matrix Market file
  sparse_load_mm(&loaded, path)
    sparse_matrix_build_from_entries -> SparseMatrix with identity permutations
  sparse_to_csc(loaded, &csc)
    SparseCsc: rows, cols, nnz, col_ptr, row_idx, values
  sparse_from_csc(csc, &working)
    validated independent SparseMatrix containing the exported data
  sparse_cholesky_factor_opts(working, &opts)
    opts.backend = SPARSE_CHOL_BACKEND_CSC
    opts.reorder = SPARSE_REORDER_NONE
    opts.used_csc_path = &used_csc
    sparse_analyze -> etree/column counts/symbolic L
    chol_csc_from_sparse_with_analysis -> CholCsc
    chol_csc_eliminate_supernodal -> factor values
    chol_csc_writeback_to_sparse -> factored working matrix
  sparse_cholesky_solve(working, b, x)
    forward and backward substitution on materialized factor
  independent solution and true-residual verification
  sparse_free(working), sparse_csc_free(csc), sparse_free(loaded)
```

This is a proposal to freeze on Day 2, not a claim that an executable already proves the complete sequence. Public `SparseCsc` is not the private `CholCsc` factor representation. The public factor API takes a `SparseMatrix`, so reconstruction is necessary for an installed consumer using only maintained public interfaces. The solve must use `working`, not the original `loaded` matrix. Future tests must assert `used_csc == 1` and check the reconstructed values before factorization to prevent an accidental bypass.

Use moderate real SPD matrices and the built-in dense kernel for the initial bounded route. Ordering algorithms and optional external dense backends are separate scope decisions, not implicit prerequisites for one complete route. Keep the unfactored fixture definition available for an independent residual calculation because factorization replaces matrix contents.

## Implementation and test ownership

Owners below are source/test modules, not assignments to individuals.

| Stage | Implementation owner and entry points | Existing test owner | Ownership / publication |
| --- | --- | --- | --- |
| Width identity | `include/sparse_types.h`, generated `sparse_version.h`, `src/sparse_types.c`; `idx_t`, `sparse_idx_bits()` | `tests/test_idx_width.c`, `tests/test_idx_width_functional.c` | Consumer must establish typedef/header/archive agreement before index-bearing calls. |
| Parse and construction | `src/sparse_matrix_io.c:sparse_load_mm`; `src/sparse_matrix_build_internal.c`; `src/sparse_matrix.c` | `tests/test_sparse_io.c`, `tests/test_sparse_matrix.c` | Loader owns file/triplets and frees them; publishes matrix only on success. Caller owns returned matrix. |
| CSC export | `src/sparse_csr.c:sparse_to_csc` | `tests/test_csr.c`, width-functional conversion case | New structure owns three arrays; caller frees with `sparse_csc_free`. |
| CSC reconstruction | `src/sparse_csr.c:sparse_validate_csc`, `sparse_build_from_csc`, `sparse_from_csc` | `test_csc_diagnostic_constructor_rejects_bad_inputs`, `test_csc_constructor_copies_caller_owned_arrays` | Copies caller arrays into new nodes; does not transfer array ownership. |
| Dispatch and symbolic analysis | `src/sparse_cholesky.c:sparse_cholesky_factor_opts`; `src/sparse_analysis.c`; `src/sparse_etree.c` | `tests/test_chol_csc.c`, `tests/test_etree.c`, `tests/test_cholesky.c` | Analysis owns symbolic storage and temporary arrays; dispatch frees analysis after factor construction/use. |
| Factor storage and elimination | `src/sparse_chol_csc.c`; `src/sparse_chol_csc_supernodal.c`; built-in kernels in `src/sparse_dense.c` | `tests/test_chol_csc.c`, `tests/test_chol_csc_supernodal.c`, `tests/test_dense.c` | Internal factor/workspace/panel buffers are temporary; writeback materializes a factor into the public matrix. |
| Factor publication and solve | `src/sparse_factor_state_internal.c`; `chol_csc_writeback_to_sparse`; `src/sparse_cholesky.c:sparse_cholesky_solve` | CSC dispatch/writeback/solve tests and factor-state tests | Matrix owns published factor state; solve owns temporary vector(s); caller owns RHS and output solution. |
| Package boundary | `Makefile`, `CMakeLists.txt`, `cmake/`, `sparse.pc.in`, `examples/cmake_example/installed_width_check.h` | Installed-width and static-contract scripts listed below | Installed archive, generated configuration, and imported/pc definitions must describe one width. |

## Index, conversion, and allocation audit

This table records inspected boundaries and review candidates. It is not a proof that every transitive arithmetic expression is safe. Days 3–5 must turn candidates into bounded reproductions or documented existing guards before marking them resolved.

| Boundary | Current representation / expression | Existing protection or concern | Required follow-up |
| --- | --- | --- | --- |
| Configured index | `idx_t` is `int32_t` or `int64_t`; `IDX_MAX`, `SPARSE_SCNIDX`, `SPARSE_PRIDX` follow selection | Header rejects explicit width conflicts and asserts typedef size. | Preserve runtime/archive checks in route and installed program. |
| Dimensions and declared entries | `sscanf` directly into `idx_t m,n,nnz_file` in loader | Checks scan count and negative metadata, but not explicit checked text-to-integer range conversion. | Investigate oversized numeric tokens without relying on out-of-range scanf results. |
| Coordinate parsing | `fscanf` into `idx_t i,j`, positive check before `i--,j--`, then bounds checks | Valid positive indices subtract safely; text overflow remains a separate concern. | Truncated, malformed, over-range, and boundary coordinates in both widths. |
| Header buffer | 1024-byte local line; `(int)sizeof(line)` passed to `fgets` | The constant 1024 fits `int`; this cast is not matrix-index narrowing. | Include malformed/truncated header behavior in the contract. |
| Symmetry/triplet capacity | `idx_t -> size_t` checked; multiplication by 1 or 2 checked; bytes through `sparse_malloc_array` | Entry `order` and final expanded entry count checked back into `idx_t`. | Expansion count versus index maximum, byte overflow, and bounded allocation failure. |
| Sorted construction | `idx_t` rows/cols/entries/order; checked `size_t` qsort count; comparison avoids subtracting indices | Tail arrays and matrix shell arrays use checked allocation helpers; node/slab allocation also has raw paths. | Verify partial cleanup, duplicate last-write semantics, zero removal, and injection reachability. |
| Matrix shell | Row/column headers and four permutation arrays sized by `idx_t` through checked helpers | Positive dimensions required; pointer/scalar element sizes checked independently. | Impossible byte counts must reject before loops or data access. |
| Public CSC export | `idx_t nc,nz,pos`; `malloc((size_t)(nc + 1) * sizeof(idx_t))` and raw index/value byte products | `nc + 1` is evaluated in signed index type before cast; multiplication lacks explicit shared checks. | Bounded signed-addition and byte-product regressions; repair before claiming metadata safety. |
| Public CSC validation | `idx_t` column/row loops; `j <= nc`; `col_ptr[j] + 1` inner start | Checks nonnegative metadata, pointer origin/end/monotonicity, row bounds, and sorted unique rows. Does not establish impossible array byte sizes before traversal. | Check count representability before reading test buffers; audit terminal-loop and pointer-count additions. |
| CSC reconstruction | `sparse_create`, per-entry `sparse_insert`, `idx_t` offsets | Copies all validated entries; destroys partial matrix on insert failure. | Prove copies feed the factor and enforce bounded failure recovery. |
| No-reorder symbolic analysis | `idx_t` etree, postorder, column counts, pattern indices | Many arrays use checked index allocations. Symbolic pointer length uses checked `size_t + 1`; prefix sum checks conversion back to `idx_t`. | Audit count increments and casts into `size_t` and preserve checked prefix accumulation. |
| Symbolic factor allocation | `chol_csc_alloc(n,predicted,...)`; `(size_t)(n + 1)` in guard/allocation | Index/value byte capacity guarded, but signed addition precedes guard. Pattern copy repeats `(n + 1)`. | Prove safe pointer-length calculation at maximum index without allocating a giant matrix. |
| Older heuristic factor converter | `from_sparse_impl`: `size_t` lower count to `idx_t`, capacity via `double` | Hard-coded `INT32_MAX` rejection and clamp remain even in 64-bit builds. | Explicit exclusion from proposed symbolic route; do not claim all CSC factor paths support wide counts. |
| Internal factor workspace | `idx_t n`; marker/pattern/dense arrays use `size_t` lengths | Byte guards for `idx_t`/double arrays; always at least one element for zero size. | Check failure cleanup; raw `calloc` is outside the shared failure hook. |
| Supernode panels | `idx_t` starts/sizes/heights/leading dimensions, `size_t dense_cells` | Main panel allocation checks height, cell multiplication, and double bytes; row map has own size guard. | Inspect remaining panel offsets and subordinate workspace allocations under the selected route. |
| Dense kernel boundary | Built-in loops accept `idx_t`; optional external Fortran BLAS/LAPACK signatures use `int` | `s64_idx_to_blas_int_checked` rejects negative or greater-than-`INT_MAX` values before `(int)` conversion. | Freeze built-in backend first; external backends do not confer unrestricted wide-dimension support. |
| Writeback | New matrix and nodes, optional copied permutation, factor publication | Temporary materialization precedes transplant; optional permutation uses raw byte allocation. | Validate cleanup/publication; no-reorder route avoids optional reorder algorithms. |
| Direct solve | `idx_t` substitution loops and node coordinates; raw `malloc((size_t)n * sizeof(double))` | Rejects missing factor state and handles allocation/singular errors; byte calculation lacks local explicit overflow guard. | Establish upstream invariant or add checked allocation; independent finite solution/residual checks required. |
| Allocation injection | `sparse_alloc_test_fail_after/reset` in shared allocation helpers | Does not intercept every raw `malloc/calloc` or noninjectable slab path. | Label actual covered allocation sites; never claim complete lifecycle coverage from hook counts alone. |

The proposed no-reorder symbolic route avoids the heuristic floating capacity conversion and its fixed 32-bit limit. It still traverses the public CSC bridge, symbolic arithmetic, factor storage, supernode workspaces, writeback, and direct solve; those boundaries remain in scope.

## Existing test and package inventory

| Surface | Current proof | Missing Sprint 231 connection |
| --- | --- | --- |
| `test_idx_width` | Typedef/header/runtime archive agreement | No numerical route. |
| `test_idx_width_functional` | Five cases: width identity, inserted-matrix LU, MM roundtrip, CSR/CSC roundtrip, index text boundary | Cases use separate matrices; no single load -> CSC -> forced-CSC Cholesky solve. Text test uses representable values, not overflow. |
| `test_sparse_io` | 26 tests for roundtrips, formats, bad metadata/coordinates, I/O errors | No selected connected direct backend or comprehensive huge-token/byte-overflow rejection matrix. |
| `test_csr` | 19 tests including malformed compressed structures and copied-array ownership | CSC-to-Cholesky case starts with hand-written 2x2 CSC and uses default factor dispatch, without MM loading or forced CSC backend. |
| `test_chol_csc` | 92 tests: internal allocation/growth, conversions, symbolic path, solve/writeback, public dispatch, corpus references | Broad component coverage is not an installed public route. Existing corpus residual helpers need independence/finite-value review before reuse as Sprint 231 authority. |
| `test_sparse_matrix`, `test_etree`, `test_chol_csc_supernodal`, `test_dense` | Checked helper, symbolic, panel, and backend controls | Inspected for ownership; not executed in this Day 1 selected baseline. |
| `tests/test_make_idx_width.sh` | Opposite-width/stale/unstamped Make trees and stamp revalidation | Reuse for package negatives; not run today. |
| `tests/test_cmake_idx_width_functional.sh` | Fresh 64-bit CMake build, compile definitions, header, selected case execution | Runs only width-functional component cases; Linux and macOS workflows already call it. |
| `tests/test_cmake_idx_width_install.sh` | Both widths, relocated installed target, runtime consumer, opposite-width/version/archive mismatch cases | Consumer builds the maintained inserted-matrix LU example; no MM/CSC route. |
| `tests/test_pkgconfig_idx_width_install.sh` | Make/CMake installs at both widths; package flags, archive identity, consumer and mismatch checks | Same example; no selected end-to-end route. |
| `tests/test_installed_width_check.sh`, `tests/test_install.sh`, `tests/test_cmake_install.sh`, `tests/test_static_install_contract.py` | Pre-use identity checks and static artifact/metadata/downstream contract | Supporting proof to extend, not fresh Day 1 package-run evidence. |

Registration: CMake `add_sparse_test` registers the five selected executables and sets their working directory to the source root. Make includes width tests and the component owners in `TEST_SRCS`; its `test` target runs C binaries. Package shell scripts require separate callers.

Hosted inventory (workflow inspection only):

- Linux and macOS each have a selected 64-bit functional job calling `test_cmake_idx_width_functional.sh`; their package jobs call both-width install/consumer scripts.
- Windows maintains CMake execution and install/downstream validation. Its general install job currently checks a 32-bit package explicitly. The 32/64 matrices for CG and MINRES do not establish both-width package or Sprint 231 route coverage.
- No hosted jobs were dispatched, downloaded, or promoted for Day 1. No Windows, Linux, or installed consumer execution was performed locally today.

## Fresh local baseline

Host: Darwin x86_64. Compiler: `/usr/bin/cc`, Apple Clang 17.0.0 (`clang-1700.6.4.2`), target `x86_64-apple-darwin24.6.0`. CMake: 4.4.4; generator: Unix Makefiles. Both build directories were created fresh for this run.

Configuration: Release, empty `CMAKE_C_FLAGS`, effective `-O3 -DNDEBUG -std=c11 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wdouble-promotion -Wformat=2 -Wno-unused-parameter`, with `-DSPARSE_IDX_BITS=32` or `64` present for library and test targets. Generated headers agree with cache width.

Both builds succeeded with existing warnings, including `NAN`/`INFINITY` float-to-double promotions. These were ordinary CMake baseline builds, not warning-free or `-Werror` quality runs; full lint remains a later acceptance check. For the proposed route, Day 2 should lock `SPARSE_CHOL_DENSE_BACKEND=builtin` explicitly rather than relying on the default environment.

Reproduction from repository root (use new build directories for a fresh repeat):

```sh
for width in 32 64; do
    cmake -S . -B "build/sprint231-day1-cmake-$width" \
        -DSPARSE_IDX_BITS="$width" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DCMAKE_BUILD_TYPE=Release
    cmake --build "build/sprint231-day1-cmake-$width" \
        --target test_idx_width test_idx_width_functional test_sparse_io test_csr test_chol_csc \
        --parallel 2
    (cd "build/sprint231-day1-cmake-$width" && \
        ctest -V -R '^(test_idx_width|test_idx_width_functional|test_sparse_io|test_csr|test_chol_csc)$')
done
```

| Executable | 32-bit result | 64-bit result |
| --- | --- | --- |
| `test_idx_width` | Pass; typedef/header/archive = 32/32/32 | Pass; typedef/header/archive = 64/64/64 |
| `test_idx_width_functional` | 5 cases, 111 assertions, zero failures/skips | 5 cases, 115 assertions, zero failures/skips |
| `test_sparse_io` | 26 cases, 171 assertions, zero failures/skips | Same |
| `test_csr` | 19 cases, 585 assertions, zero failures/skips | Same |
| `test_chol_csc` | 92 cases, 20,844 assertions, zero failures/skips | Same |
| Selected CTest result | 5/5 passed; 5.71 seconds | 5/5 passed; 5.82 seconds |

Local generated evidence is retained under each ignored build directory as `configure-build.log`, `baseline-ctest.log`, `compile_commands.json`, `CMakeCache.txt`, and target `flags.make`. These files are local diagnostic evidence, not committed portable bundles. The observed summaries above are retained in this document.

SHA-256 of retained CTest logs:

```text
32-bit 6a0a4e0548335a6d2976b01e922dd78948ebfc06a4e7e248c916af58b5450bcb
64-bit dc772bbe53d1eaea65c6125f26ae67315fd753eab2ba59fcd2649e635c79320c
```

Maintained fixture identities used by the CSC component corpus include:

```text
tests/data/suitesparse/nos4.mtx
6450e9e3d921764802075128a053b0c13debf4462152bf4fdaa059c29e7e3a80
tests/data/suitesparse/bcsstk04.mtx
7b5b633b9c4a15b13c270cba08601f9c18a0d76efe7c3a61ab22416d58d3fba9
```

## Day 2 decisions and outstanding proof

1. Freeze the connected public route above, exact SPD input formats, no-reorder settings, built-in dense backend selection, and backend-use assertions.
2. Define parser text-range, signed pointer-length, byte-size, expansion-count, and pre-traversal rejection expectations. Convert audit candidates into bounded executable cases on Days 3–5.
3. Define independent fixture solutions and residuals, including finite-value checks and tolerances; a passing production residual helper is not sufficient authority by itself.
4. Specify failure injection by reachable allocation site and avoid using impossible allocations or OOM as a test strategy.
5. Extend installed programs and named hosted lanes to the same connected route, rather than inferring completeness from existing package or solver-family jobs.

Day 1 establishes the inventory and a passing local component baseline at both widths. It does not close R21-05 or establish large-matrix capacity, installed-route acceptance, or platform-wide 64-bit readiness.
