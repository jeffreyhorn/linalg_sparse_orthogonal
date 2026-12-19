# Sprint 231 Day 8: Numerical Closure and Installed Consumer

Date: 2026-12-16. Contract: `s231-route-v1`. Source: base
`0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted Sprint 231 work.
These are local macOS Apple Clang observations, not hosted-platform acceptance.

## Numerical closure review

The following checklist reconciles the Day 1 audit and Day 2 contract with the
selected in-tree owners. Historical Day 2 case-matrix rows remain specifications;
their original `planned` cells are not execution evidence. Day 3–7 artifacts and
their named logs provide execution evidence.

| Obligation | Maintained witness | Review result |
| --- | --- | --- |
| MM bounded index tokens, missing/truncated/malformed input, dimension and coordinate boundaries | `test_sparse_io`, `test_mm_metadata_helpers.h`; Day 3/5 | Covered at both widths with bounded inputs and retry controls. |
| CSC counts, pointer/index validity, byte arithmetic, export/reconstruction cleanup | `test_csr`, `test_csc_bounds_helpers.h`; Day 4/5 | Covered at both widths; impossible metadata is rejected before tiny buffers are traversed. |
| Forced symbolic CSC factor arithmetic, allocation failure/retry, solve workspace retry, invalid factor state | `test_chol_csc`, `test_chol_csc_bounds_helpers.h`; Day 4/5 | Checked-hook sweep and recovery covered. This is not an all-allocator or leak-detector claim. |
| Connected input/export/reconstruction/factor/solve dependency | `test_idx_width_functional`, `test_idx_route_helpers.h`; Day 6 | Exact CSC and reconstructed values, originals released before factorization, successful forced backend and unchanged RHS required. |
| Finite independent forward and true-residual acceptance | `test_idx_route_oracle_helpers.h`, `test_idx_route_corpus_helpers.h`; Day 5–7 | Constants/formulas and a separate bounded `nos4` reference reader; NaN/Inf and corrupted values cannot satisfy acceptance. |
| Numerical breadth and complete width parity | 17-case Day 7 manifest and parity comparator | 13 positive cases and four qualified factor/shape failures; no solve or accepted numerical output for failures. |
| Metadata-only width versus genuine connected execution | Day 6/7 width witnesses and actual positive solves | Both widths execute the connected computation; tested dimensions remain 4–100, not practical huge-matrix capacity. |
| Installed public-only route | New standalone consumer and Day 8 clean-prefix harness | Completed locally for CMake-produced packages at both widths; Make-produced matrix remains Day 9. |

No additional production numerical repair was indicated by this selected-scope
review. CSR algorithm-wide limits, the excluded heuristic Cholesky converter,
other solver families, all-allocation instrumentation, and practical matrices
beyond 32-bit dimensions remain outside this closure claim. R21-05 still requires
the remaining installed/platform/quality sprint acceptance.

## Maintained downstream program

`tests/installed_idx_route_consumer/main.c` includes only installed public
`<sparse/...>` headers and the C standard library. It takes a fixture path and
requested width. Before any index-bearing API call it requires requested,
typedef, generated-header, and runtime archive widths to agree. It requires the
process environment `SPARSE_CHOL_DENSE_BACKEND=builtin`.

The consumer performs the same connected computation as Day 6: load, exact CSC
checks, reconstruct and check every matrix entry, free the loaded matrix and
CSC, force no-reorder CSC Cholesky, solve, check RHS preservation, and independently
evaluate finite forward error and true residual. Constants define the mathematical
matrix, RHS, and exact solution independently of the loaded representation.
The forward bound is `1e-12 + 1e-10 * 3`; the residual-infinity bound is
`1e-12 * max(1, A_inf*x_inf + b_inf)`. No production SpMV computes the oracle.

The maintained fixture remains `tests/data/s231_spd_sparse_4.mtx`, SHA-256
`4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a`.
The harness copies both the standalone project and those exact fixture bytes to
an external staging directory. It does not create a second maintained fixture.

## Clean-prefix harness and discovery contract

`tests/test_installed_idx_route.py` builds fresh Release CMake static packages at
32 and 64 bits in an external work root. It runs the existing static install
contract validator before consumer compilation, checks requested header/target
widths, and rejects source/build paths in installed CMake metadata.

The standalone CMake project requires an absolute selected prefix and exact
version. `find_package` uses only that prefix's config directory with
`NO_DEFAULT_PATH`; the imported `Sparse::sparse_lu_ortho` target supplies the
width and installed include path. Compile commands must name the staged source,
installed include path and correct package-width definition, and may not name
the checkout/library build. The link command must name the exact installed
archive. A separate missing-prefix configure control failed with the expected
Sparse package-discovery diagnostic, rather than finding another package.

For pkg-config, the harness clears `PKG_CONFIG_PATH`, restricts
`PKG_CONFIG_LIBDIR`, and checks version, prefix, exact Cflags and link metadata.
It compiles the staged source using the verified include/width flags and explicit
installed archive path plus `-lm`, preventing `-l` fallback to another library.
Caller include/library flag variables are cleared. The README defines the fresh
Make install invocation and the same restricted pkg-config discovery contract
for Day 9; it does not count a CMake-produced pkg-config consumer as a Make install.

The harness uses an executable `CC`, Unix Makefiles, and the supported
pre-CMake-3.20 installation form `cmake -P <build>/cmake_install.cmake` after
building the library target. This host used CMake 4.4.4; actual execution under
the oldest supported CMake is not claimed. No workflow or CTest counts change.

## Local execution results

Final reproduction:

```sh
python3 tests/test_installed_idx_route.py --work-root /private/tmp/s231-day8-proof
```

The retained directory must not exist before running. Commands, complete
producer/consumer build logs, compile database, link commands, staged inputs,
static packages, rejection controls, and source-bound `evidence.json` remain
there. Its manifest hashes all library C/internal headers, public headers,
Make/CMake owners, harness and staged consumer files. Temporary local bundles
are not a substitute for future independently retained hosted evidence.

| Producer | Consumer | Requested/typedef/header/archive | Backend | True residual inf | Forward error inf |
| --- | --- | --- | --- | --- | --- |
| CMake | Imported target | 32/32/32/32 | CSC | 3.99680288865056355e-15 | 8.88178419700125232e-16 |
| CMake | pkg-config | 32/32/32/32 | CSC | 3.99680288865056355e-15 | 8.88178419700125232e-16 |
| CMake | Imported target | 64/64/64/64 | CSC | 3.99680288865056355e-15 | 8.88178419700125232e-16 |
| CMake | pkg-config | 64/64/64/64 | CSC | 3.99680288865056355e-15 | 8.88178419700125232e-16 |

All four observations satisfy the frozen bounds; scaled backward error is
`9.29489043872224080e-17`. Both width packages reject an opposite requested width
before index use, an altered CSC fixture value, and a non-builtin environment
with the intended diagnostic. An initial development staging run retained an
older `%d` format for the `size_t` archive-width report; strict consumer compilation
rejected it. The maintained source uses `%zu`, and the final fresh proof passes.

SHA-256 identities from the final proof:

```text
main.c         b45503deae83b9600d6597fcc63c821433b050a6eacdb475c83af74aa9ca09d4
CMakeLists.txt 5abebc29741df9f3507012aaa4aab18457dc90d077ea016c285ef75e6f246b07
harness        be9412b5fb271f91808abeb4db0b38d558f96ee90807bc8c7ac1d35ec967cc98
evidence.json  3e5c29c92bf194c6e05d7f5ff63a161fc5bbf2206da5c58e2ccf88d9bc2eb99a
idx32 archive  19c0e155453aea5acfe4de1cc7234c852ab26cec84da17aceb8a6954eafa39f6
idx64 archive  54c84b3ccb1325dfa2343ef21c814eb6694e5a22e3672fe73990e49d0c60d030
```

Broader package negative cases and hosted registration remain Day 10 work.
This artifact makes no native Windows, Linux, timing, large-capacity, or final
R21-05 closure claim.

## Required quality checks

`make format && make lint && make test` passed. Lint includes strict production
compilation, clang-tidy and cppcheck across 113 C files, including the standalone
consumer. All 62 default-width runtime owners pass. The separate standalone
clang-format check, Python compilation, existing three-group parity comparator
tests, and whitespace validation also pass. No production or oracle tolerance
changed in Day 8.

Compact manifest/build/compile/link/run/control logs are retained in ignored
`build/sprint231-day8-evidence/`; `test.log` has SHA-256
`8d1d390c08c61d618726713b299506c6c1a2ee587359dbe0fc568a76de219819`.
The complete external staging directory remains the source of the installed
packages and consumer executables. These local retained files are not newly
accepted hosted release evidence.
