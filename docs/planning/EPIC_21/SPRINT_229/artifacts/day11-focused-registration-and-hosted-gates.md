# Day 11 Focused Registration and Hosted Gates

## Decision

The Sprint 229 CG contract corpus is frozen as three existing owner executables rather than copied into a new test binary:

- `test_iterative` owns assembled one-shot, reusable-handle, and matrix-free CG semantics.
- `test_block_solvers` owns block CG semantics and aggregation.
- `test_threads` owns independent-context concurrency and reentrancy.

The local lifecycle and failure corpus closed on Day 10. Day 11 found no remaining handle, allocation, callback, history, reentrancy, or cleanup discrepancy. The focused gate therefore registers and executes those owners without changing their fixture-level diagnostics.

## Registered surfaces

The Make entry point is `make cg-contract-gate`. It first runs `tests/test_cg_contract_gate_registration.py`, then executes all three owner binaries with visible owner banners.

CMake registers three aliases after their owner targets exist:

| Alias | Owner executable | Labels | Timeout |
| --- | --- | --- | ---: |
| `cg_contract_iterative` | `test_iterative` | `cg_contract;iterative` | 120 s |
| `cg_contract_block` | `test_block_solvers` | `cg_contract;iterative` | 120 s |
| `cg_contract_threads` | `test_threads` | `cg_contract;threads` | 120 s |

The aliases intentionally reuse maintained executables. This keeps assertion messages tied to the concrete entry point and fixture while providing an exact named selector: `ctest -L '^cg_contract$'`.

The registration test verifies the Make dependency surface, CMake aliases, labels, timeouts, representative Sprint 229 fixture registration, and the required workflow provenance/discovery/execution controls. It does not rely on a repository-wide aggregate count.

## Hosted compiler matrix

Each workflow has a dedicated 32/64-bit index-width matrix and a 15-minute job timeout.

| Platform | Compiler/build | Configurations | Focused proof |
| --- | --- | --- | --- |
| Linux | GCC through CMake | `SPARSE_IDX_BITS=32,64` | Build the three owners; discover exactly the three aliases; execute the `cg_contract` label verbosely with a 120-second per-test timeout. |
| macOS | Apple Clang through CMake | `SPARSE_IDX_BITS=32,64` | Same named discovery and execution proof. |
| Windows | MSVC x64 through CMake | `Release`, `SPARSE_IDX_BITS=32,64` | Same named discovery and execution proof with configuration-aware CTest invocation. |

Every job:

1. sets `EXPECTED_SOURCE_SHA` to the pull-request head SHA or `github.sha`;
2. checks out that exact ref;
3. compares `git rev-parse HEAD` with the expected SHA before configuring;
4. prints compiler identity;
5. asserts discovery of all three aliases and `Total Tests: 3`; and
6. executes the label with verbose output so a failure retains the owner executable's entry-point, fixture, expected-value, and observed-value diagnostics.

Day 11 defines these hosted gates; it does not claim they have passed. Exact-head hosted results are Day 12 evidence.

## Local registration evidence

| Command | Result |
| --- | --- |
| `make cg-contract-gate` | Passed registration plus 114 iterative tests/1,513 assertions, 31 block tests/580 assertions, and 9 thread tests/165 assertions. |
| 32-bit CMake discovery with `ctest -N -L '^cg_contract$'` | Discovered exactly `cg_contract_iterative`, `cg_contract_block`, and `cg_contract_threads`. |
| 32-bit CMake focused execution | All three aliases passed. |
| 64-bit CMake discovery with `ctest -N -L '^cg_contract$'` | Discovered the same exact three aliases. |
| 64-bit CMake focused execution | All three aliases passed. |
| Structured workflow reader and policy suites | Passed with 137 workflow job/step records. |
| API-docs local-only workflow guard | Passed after the workflow inventory update. |
| `make format`, `make lint`, `make test`, and `make docs-check` | Passed on the final Day 11 tree. |
| `make quality-review-cmake-compile` | Passed a clean rebuild, 66-test discovery, and 62 Make plus four focused CTest-only selector parity. |

## Narrow exclusions and ownership

| Exclusion | Owner | Follow-up condition |
| --- | --- | --- |
| Homebrew GCC on macOS is supplemental, not an accepted CG contract lane. | CI/toolchain maintainer | Add only if it becomes an enforced compiler in the project matrix. |
| Concurrent mutation or solve use of one shared reusable handle is unsupported. | Iterative API owner | Revisit only with an explicit synchronization and ownership contract. |
| Windows evidence is MSVC x64; it does not imply Windows ARM support. | Windows CI owner | Add after a reviewed runner/toolchain and public support decision exist. |
| The Make focused entry point is a POSIX path; Windows uses the reviewed CMake path. | Build-system owner | Add Make parity only if a supported Windows Make environment is adopted. |
| The gate proves CG-family behavior only, not MINRES, GMRES, BiCGSTAB, or broad Krylov equivalence. | Numerical owner | Expand in a separately specified solver-contract sprint. |

## Completion assessment

- The lifecycle/failure corpus has no unresolved in-scope discrepancy.
- Named Make and CTest entry points execute the frozen owner corpus under both local index widths.
- GCC, Apple Clang, and MSVC jobs now require exact-candidate provenance, named discovery, exact focused count, and verbose execution.
- Hosted success remains explicitly pending Day 12.
