# Installed input-to-solve consumer

This standalone C11 program proves the frozen `s231-route-v1` computation using
installed public headers only. It loads the maintained
`tests/data/s231_spd_sparse_4.mtx` fixture, checks exact CSC arrays, reconstructs
the matrix, releases the original objects, forces CSC Cholesky without
reordering, and independently checks the solution and true residual. Requested,
typedef, generated-header, and runtime archive widths must agree before any
index-bearing API call. The process must receive
`SPARSE_CHOL_DENSE_BACKEND=builtin`.

Run the full installed positive and package-negative matrix from the checkout:

```sh
python3 tests/test_installed_idx_route.py
# Retain staged sources, fixture, packages, commands, logs, and evidence.json:
python3 tests/test_installed_idx_route.py --work-root /tmp/s231-installed-proof
# Keep compact logs even if a check fails:
python3 tests/test_installed_idx_route.py --evidence-dir build/sprint231-installed-evidence
# Select one producer for a focused rerun:
python3 tests/test_installed_idx_route.py --producer cmake
python3 tests/test_installed_idx_route.py --producer make
python3 tests/test_installed_idx_route_harness.py
```

The work root must be new and outside the checkout. The harness creates fresh
Make- and CMake-produced static packages at both widths and validates each installed
package before consumer compilation. The four required cells are Make/pkg-config
and CMake/imported-target at 32 and 64 bits. Two additional CMake/pkg-config runs
preserve the Day 8 discovery control. It checks actual compile/link commands and exercises width, altered
input, and backend rejection controls. It uses Unix Makefiles and an executable
`CC` without embedded flags; this is a local Unix harness, not native Windows
coverage. Linux/GCC and macOS/Apple Clang callers are registered in each workflow's
`selected-index-width-64` job. They also execute the fresh functional width pair,
Make stamp/stale-tree checks, and harness/registration guards. Their artifacts
retain raw logs and source-bound observations. Windows additionally uses
`tests/test_windows_idx_route.py` in `selected-index-width-route`: native MSVC,
Visual Studio 2022/x64, Release, both widths, portable rejection owners and
installed CMake consumers. The Unix harness does not imply native Windows
Make/pkg-config support.

The Windows harness uses argument arrays and paths with spaces, serial per-width
temporary directories, canonical Git line endings, and no reused MSBuild nodes.
Opt-in CMake ABI probes (`S231_INSPECT_ABI=ON`) check `long` and `size_t` sizes;
MSVC x64 must report 4 and 8 bytes while the actual index width is checked
separately. `S231_ARCHIVE_OVERRIDE` is a negative-test hook for the same installed
headers linked with an opposite-width archive. These are test-project options,
not library packaging selectors.

For a selected prefix, the standalone CMake discovery command is:

```sh
cmake -S "$staged_source" -B "$consumer_build" \
  -DS231_PREFIX="$prefix" -DS231_VERSION=2.2.0
cmake --build "$consumer_build"
SPARSE_CHOL_DENSE_BACKEND=builtin \
  "$consumer_build/installed_route" "$staged_source/input.mtx" "$width"
```

`S231_PREFIX` must be absolute. Package search is restricted to its
`lib/cmake/Sparse` directory with the exact version and no default search paths.
The generated consumer links `Sparse::sparse_lu_ortho`.

Each Make-produced package uses a separate build directory and fresh prefix:

```sh
make -C "$checkout" -j2 BUILDDIR="$library_build" \
  SPARSE_IDX_BITS="$width" PREFIX="$prefix" install
python3 "$checkout/scripts/check_static_install_contract.py" "$prefix" \
  --mode make --platform unix --version 2.2.0
```

For pkg-config discovery, clear `PKG_CONFIG_PATH`, restrict `PKG_CONFIG_LIBDIR`
to `$prefix/lib/pkgconfig`, and verify the exact version, prefix, include path,
package width, and link flags before compiling. The Python harness uses argument
arrays for paths and flags. Day 9 compiles with the unmodified, verified
`pkg-config --libs` flags plus `-Wl,-t` and requires the linker trace to name the
exact installed archive; this works with GNU ld and Apple ld. A missing archive
is rejected by the static package validator before compilation; a different
archive selected by the linker cannot satisfy the trace check. The CMake target
links its explicit installed archive. Caller include/library flag variables and
inherited Make options are cleared.

`evidence.json` requires a complete, unique selected matrix and finite, bounded
numerical observations. It retains source, consumer, archive, header, executable,
and run-log hashes. Per-cell `discovery.log`, `pkg-link.log`, CMake compile/link
files, and `commands.log` retain the actual discovery/build operations.
`installed-files.json` hashes every installed file; the harness compares that
inventory before consumer compilation and after execution. All selected rejection
controls must pass before a final evidence manifest is written. Broader package
checks are now mandatory: opposite compile-width definitions for every package,
opposite-width CMake target compilation, missing archives (validator and isolated
link), missing pkg-config/CMake configuration, mixed-archive rejection before
index use, and clean CMake cache rebinding to the opposite width and back.
Every temporarily removed file is restored with `finally`, all installed-file
inventories must recover exactly, and the restored packages must solve again.
A complete run requires 24 rejections plus two CMake cache recovery checks.

Native hosted observations remain a separate acceptance step. The optional
`--evidence-dir` copies compact receipts on success or failure without copying
library builds or binaries. It must be outside the work root. Installed package
checks are recorded in `evidence.json` only when the complete selected matrix
passes. Linux/macOS source-head checkout, compiler identity, raw functional
logs, and installed receipts support subsequent platform evidence review.
