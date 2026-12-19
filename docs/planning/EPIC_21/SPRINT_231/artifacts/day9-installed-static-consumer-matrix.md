# Sprint 231 Day 9: Installed Static Consumer Matrix

Date: 2026-12-16. Contract: `s231-route-v1`. Branch: `sprint-231`.
Source: base `0c537c86642c69936241ae70c84055b84a1ee591` plus uncommitted
Sprint 231 changes. These are local macOS/Apple Clang results, not hosted or
native Windows observations and not final R21-05 acceptance.

## Completed package matrix

The maintained Day 8 consumer is unchanged. Every observation loads the frozen
Matrix Market fixture, checks exact public CSC data, reconstructs and checks the
matrix, frees the original objects, factors with explicit no-reorder CSC
Cholesky and the builtin dense backend, solves, preserves the RHS, and evaluates
finite independent forward/true-residual bounds. Compilation or width metadata
alone cannot satisfy a cell.

| Producer | Discovery/consumer | Requested/typedef/header/archive bits | Result |
| --- | --- | --- | --- |
| Make | pkg-config | 32/32/32/32 | PASS, required |
| Make | pkg-config | 64/64/64/64 | PASS, required |
| CMake | Imported target | 32/32/32/32 | PASS, required |
| CMake | Imported target | 64/64/64/64 | PASS, required |
| CMake | pkg-config | 32/32/32/32 | PASS, supplemental Day 8 control |
| CMake | pkg-config | 64/64/64/64 | PASS, supplemental Day 8 control |

Every cell reports version `2.2.0`, successful explicit CSC selection, true
residual infinity norm `3.99680288865056355e-15`, forward-error infinity norm
`8.88178419700125232e-16`, and scaled backward error
`9.29489043872224080e-17`. The unchanged consumer checks the frozen forward bound
`1e-12 + 1e-10*3` and true-residual bound
`1e-12*max(1, A_inf*x_inf+b_inf)`. The harness additionally rejects missing,
duplicate, wrong-width/version/backend, nonfinite, negative or over-bound
observations before writing its final manifest. Its residual ceiling permits
the small scale increase allowed by the forward-error bound.

Fixture SHA-256:
`4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a`.
No solver, public API, C source/header, or numerical tolerance changed on Day 9.

## Fresh installations and isolation

`tests/test_installed_idx_route.py` now defaults to both producers and both
widths. Each producer/width gets a new build directory and prefix outside the
checkout. Make uses its maintained default optimization and an explicit compiler,
width and build directory; CMake uses Release and Unix Makefiles. These are
semantic package checks, not a performance comparison between optimization modes.

Before consumer compilation, each prefix passes
`scripts/check_static_install_contract.py` in the corresponding producer mode.
The harness also checks the requested generated-header width, exported CMake
width when applicable, and absence of checkout/library-build paths in installed
CMake metadata. Every prefix contains 19 public headers, one static archive and
one pkg-config file. Make prefixes contain 21 files; CMake prefixes contain 25
including four CMake package/export files. The validator accepts no shared
artifacts or unsupported static-package metadata.

The staged consumer and exact fixture live in an external `source/` directory,
outside all library builds and prefixes. CMake discovery is exact-version and
restricted to the selected prefix. Its inspected compile database names the
staged source, installed include directory and package width; its link file
names the explicit installed archive. No source/build-tree include path supplies
the public interfaces.

Pkg-config discovery clears `PKG_CONFIG_PATH`, restricts `PKG_CONFIG_LIBDIR`, and
records the exact version, prefix, Cflags, Libs and static Libs queries. The
consumer now compiles with those unmodified verified Libs flags and `-Wl,-t`.
The linker trace must identify the selected prefix's archive, rather than merely
showing an intended `-L` flag. GNU ld's bare archive line and Apple ld's
`archive(member)` form are recognized. The initial development run correctly
stopped because its trace parser recognized only GNU's form; the parser and
its cross-linker regression controls were corrected, and the final fresh matrix
passed. No archive identity or numerical requirement was relaxed.

Caller include/library flags and inherited Make options are cleared. Every
installed file is hashed before consumer compilation and again after execution;
all four inventories remain identical. Each package also passes the existing
opposite-requested-width, altered-fixture and wrong-backend controls: 12 qualified
rejections across four packages. Broader package negatives remain Day 10 work.

## Retained evidence and reproduction

```sh
python3 tests/test_installed_idx_route.py --work-root /private/tmp/s231-day9-verified
python3 tests/test_installed_idx_route_harness.py
python3 -O tests/test_installed_idx_route_harness.py
```

The proof work root must be new before execution. Focused reruns may use
`--producer make` or `--producer cmake`; complete manifests must contain exactly
the selected producer/consumer/width combinations. A full run has four required
and two supplemental observations.

The [machine-readable matrix](day9-installed-width-matrix.json) retains all six
observations, source/consumer/executable/header/archive hashes, all installed file
inventories, and hashes of discovery, install/build, actual link and execution
logs. The final raw `evidence.json` SHA-256 is
`ae68e5a4c5160dd26a34eff3253c6449f63a5fed28431775a281ea966491aa14`.
Complete staged inputs, builds, packages and executables remain in the external
proof root. Compact logs/manifests and compiler/tool identity are also retained
under ignored `build/sprint231-day9-evidence/`. These local retained files do not
establish independent hosted-platform acceptance.

Archive SHA-256 identities:

```text
Make  idx32 869f7431548204b8dc59d56ac7f5520968503d26fd2342f63cc8ceca0984bf29
Make  idx64 610d3614a4d3af595a57794cdef134f0535ae6d58384baa5d9faf9eb6df8e393
CMake idx32 e33d56cb0cdf89a90be6d3ee6ca7ecfc71357cdc111a535bf3aa4eb86f93f689
CMake idx64 c3c614af1bc4b355976f7ac715969564d81f1a2ccf25a048661e69b06b1986e2
```

## Verification and remaining scope

- Complete fresh install/compile/link/execute matrix: PASS.
- Five harness regression groups: PASS normally and with Python `-O`. They
  reject incomplete/duplicated matrices, NaN/Inf/negative or excessive metrics,
  missing/duplicate observations, incorrect package/backend/width fields, and
  wrong/absent linker traces. Exact zero and scale-qualified boundary controls
  remain accepted.
- Existing static package validator tests: 26 PASS. Existing width-parity
  comparator tests: three groups PASS. Python compilation and whitespace checks
  pass.
- Day 8's full `make format && make lint && make test` remains the current C
  quality result. Hash comparison confirms all 87 library C/header files in
  that manifest and the standalone C consumer are unchanged. Day 9 changes only
  Python tooling/tests and documentation/evidence, so no additional C quality
  rerun is claimed.

The four required Day 9 package cells are complete. Hosted registration, opposite
compile-width/missing-archive/missing-config package negative closure, named
Linux/macOS/Windows observations, and final R21-05 closure remain later sprint
work. Small actual 64-bit execution proves this selected route; it does not
demonstrate practical storage of matrices beyond 32-bit dimensions.
