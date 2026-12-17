# Selected 32/64-bit Matrix Market to CSC Cholesky Route

Sprint 231's `s231-route-v1` contract covers one computation with genuine
32- or 64-bit indices:

```text
width preflight → Matrix Market load → public CSC export → reconstruction
→ forced no-reorder CSC Cholesky → solve → independent numerical checks
```

The default build remains 32-bit. This route does not certify every algorithm
at 64 bits or demonstrate a practical matrix larger than 32-bit capacity.
The [installation width contract](../INSTALL.md#index-width-contract) describes
header/package/archive agreement. The [Sprint 231 final handoff](planning/EPIC_21/SPRINT_231/artifacts/day14-final-verification-and-handoff.md)
records tested source identities, platform jobs, limits and quality evidence.

## Public call sequence and ownership

The maintained standalone program is
[`tests/installed_idx_route_consumer/main.c`](../tests/installed_idx_route_consumer/main.c).
It uses installed public headers only and executes these steps:

1. Before index-bearing calls, require the requested width to equal
   `sizeof(idx_t) * CHAR_BIT`, `SPARSE_BUILT_IDX_BITS`, and `sparse_idx_bits()`.
   A 64-bit host alone does not prove a 64-bit index build.
2. Set `SPARSE_CHOL_DENSE_BACKEND=builtin` for this selected proof. Initialize
   all owned output pointers to NULL.
3. Call `sparse_load_mm(&loaded, fixture)` and check success.
4. Call `sparse_to_csc(loaded, &csc)`; check dimensions, count, exact column
   pointers, sorted row indices and finite values against the fixture.
5. Call `sparse_from_csc(csc, &working)` and independently check reconstructed
   entries. Free `loaded` and `csc` before factorization. The public CSC object
   is not a zero-copy input to the factor API.
6. Zero-initialize `sparse_cholesky_opts_t`, set
   `reorder=SPARSE_REORDER_NONE`, `backend=SPARSE_CHOL_BACKEND_CSC` and
   `used_csc_path=&selected`. Require both successful
   `sparse_cholesky_factor_opts(working, &opts)` and `selected==1`.
   Selection telemetry alone does not establish factorization success.
7. Call `sparse_cholesky_solve(working, b, x)` and require success, unchanged
   RHS and finite independent forward-error/true-residual acceptance. Retain
   the original mathematical matrix separately: factorization overwrites
   `working`.
8. Free `working` on every exit. After a failed factorization, reconstruct a
   fresh matrix; this route does not promise rollback of a partially attempted
   factor. A checked solve-workspace failure on a completed factor is tested
   with same-factor retry.

The installed fixture is
[`s231_spd_sparse_4.mtx`](../tests/data/s231_spd_sparse_4.mtx), SHA-256
`4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a`.
Its independent solution is `[1,-2,3,-1]` with RHS `[2,-12,13,-2]`.
The in-tree corpus additionally covers symmetric lower/upper storage, integer
and pattern controls, duplicates, final-zero removal, diagonal/dense/banded
fixtures, a permutation, zero RHS and `nos4`. Positive dimensions are 4–100.

## Fresh Unix installations at both widths

Run from the checkout root. Use new build trees and empty, separate absolute
prefixes; do not install the opposite width over an existing package. Choose
one producer below, then use its matching prefix for the consumer.

```sh
# Make static packages
for width in 32 64; do
  make -j2 BUILDDIR="build/route-make-$width" SPARSE_IDX_BITS="$width" \
    PREFIX="$PWD/_install/route-make-$width" install
done

# Or CMake static packages
for width in 32 64; do
  tree="build/route-cmake-$width"
  cmake -S . -B "$tree" -DSPARSE_IDX_BITS="$width" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/_install/route-cmake-$width" \
    -DCMAKE_INSTALL_LIBDIR=lib
  cmake --build "$tree" --target sparse_lu_ortho --parallel 2
  cmake -P "$tree/cmake_install.cmake"
done
```

For a CMake-produced package, stage the maintained consumer and frozen fixture
outside the checkout, then compile and execute at both widths:

```sh
stage=$(mktemp -d)
cp tests/installed_idx_route_consumer/main.c \
   tests/installed_idx_route_consumer/CMakeLists.txt "$stage/"
cp tests/data/s231_spd_sparse_4.mtx "$stage/input.mtx"
version=$(tr -d '[:space:]' < VERSION)
for width in 32 64; do
  prefix="$PWD/_install/route-cmake-$width"
  consumer="$stage/consumer-$width"
  cmake -S "$stage" -B "$consumer" \
    -DS231_PREFIX="$prefix" -DS231_VERSION="$version"
  cmake --build "$consumer"
  SPARSE_CHOL_DENSE_BACKEND=builtin \
    "$consumer/installed_route" "$stage/input.mtx" "$width"
done
```

The test project finds exactly the selected installed `Sparse` configuration
and links `Sparse::sparse_lu_ortho`, which supplies the package width. It does
not fall back to another prefix or source-tree includes. To test relocation,
move a CMake prefix before fresh consumer configuration and pass the new
absolute `S231_PREFIX`; this is imported-target relocation, not a promise
that the pkg-config file's configured absolute prefix relocates automatically.

For Make/pkg-config consumers and all diagnostic-qualified negative/recovery
checks, use the maintained external-staging harness:

```sh
python3 tests/test_installed_idx_route.py
# Optionally retain fresh packages and raw commands; this path must not exist:
python3 tests/test_installed_idx_route.py --work-root /tmp/s231-route-proof
```

It requires Make/pkg-config and CMake/imported-target executions at both widths,
checks the actual linked archive and runs the same connected computation.
Additional CMake/pkg-config controls are separate from Make installation proof.

## Windows MSVC/CMake subset

Use native Visual Studio 2022 x64 and Release; x64 does not select `idx_t` width.
For each width, install with the matching configuration:

```powershell
foreach ($width in 32, 64) {
  $tree = "build/route-windows-$width"
  $prefix = Join-Path $PWD "_install/route-windows-$width"
  cmake -S . -B $tree -G "Visual Studio 17 2022" -A x64 `
    "-DSPARSE_IDX_BITS=$width" "-DCMAKE_INSTALL_PREFIX=$prefix" `
    -DCMAKE_INSTALL_LIBDIR=lib
  if ($LASTEXITCODE -ne 0) { throw "Configure failed" }
  cmake --build $tree --config Release --target sparse_lu_ortho
  if ($LASTEXITCODE -ne 0) { throw "Build failed" }
  cmake -DCMAKE_INSTALL_CONFIG_NAME=Release -P "$tree/cmake_install.cmake"
  if ($LASTEXITCODE -ne 0) { throw "Install failed" }
}
```

The maintained native harness stages the connected consumer and fixture,
builds/runs Release consumers at both widths and requires LLP64 ABI probes,
paths containing spaces, portable rejection owners and package recovery:

```powershell
$work = Join-Path ([IO.Path]::GetTempPath()) ("s231 route " + [guid]::NewGuid())
python tests/test_windows_idx_route.py --work-root $work `
  --evidence-dir build/sprint231-windows-evidence
if ($LASTEXITCODE -ne 0) { throw "Native route proof failed" }
```

The work root must be new and outside the checkout. The Windows contract is
static CMake/imported-target execution. `sparse.pc` is metadata-only inspection;
Windows Make and pkg-config execution parity are not claimed.

## Failure diagnostics and boundaries

| Trigger | Expected result |
| --- | --- |
| Opposite explicit consumer width | Compile rejection containing `SPARSE_IDX_BITS must match SPARSE_BUILT_IDX_BITS` |
| Matching headers but opposite-width archive | Runtime pre-use rejection containing `sparse_idx_bits() == requested_bits`; no index-bearing use |
| Missing archive | Static validator reports `missing regular static archive`; isolated link must identify the expected library (native MSVC may report LNK1104 or LNK1181) |
| Missing installed CMake configuration | `find_package` rejects missing `SparseConfig.cmake`; another package must not satisfy the request |
| Malformed/nonpositive/out-of-range metadata or index text | `SPARSE_ERR_PARSE`, NULL loader output after valid argument checking |
| Representable counts with impossible storage, or injected allocation failure | `SPARSE_ERR_ALLOC`; do not label an in-range token a parse failure merely because storage is impossible |
| Invalid small CSC structure | `SPARSE_ERR_BADARG`; caller arrays remain owned by the caller |
| Finite indefinite, zero or nonsymmetric factor control | `SPARSE_ERR_NOT_SPD`; no accepted solve output |
| Rectangular factor control | `SPARSE_ERR_SHAPE`; no solve |

Every accepted numerical result requires finite values, forward error within
`1e-12 + 1e-10*max(abs(expected_x))`, and residual infinity norm within
`1e-12*max(1, A_inf*x_inf+b_inf)`. These are fixture-qualified bounds, not an
arbitrary-condition-number accuracy guarantee. Residual zero is not required.

Checked metadata rejection does not allocate enormous matrices. Some 32-bit
index/64-bit-host byte limits are representable: their proof uses checked
helpers or a bounded failure hook rather than accessing undersized buffers.
The chosen route excludes the older heuristic Cholesky converter's hard-coded
32-bit limit, other solvers/formats, reordering, external dense backends,
arbitrary private structures, shared-library ABI and performance claims.
Local ASan+UBSan coverage has leak detection disabled because the Apple runtime
rejects it; it is not a general leak-detector or all-allocation proof.
