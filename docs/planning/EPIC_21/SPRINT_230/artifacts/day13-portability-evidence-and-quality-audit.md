# Day 13 Portability Evidence and Quality Audit

## Decision

Day 13 is complete with one explicitly bounded Day 14 follow-up. The frozen
MINRES implementation remains supported by the accepted six-cell Day 12
matrix, and local repository-wide validation passed at both index widths.
Day 13 also corrected public guidance and one allocation-test lifetime bug
found by AddressSanitizer.

The accepted hosted implementation candidate remains
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a`. Day 13 changes documentation and
the test harness, not the MINRES implementation. Because the test harness is
now different, Day 14 must run the focused exact-head hosted matrix again
before final acceptance.

## Hosted evidence audit

Every accepted Day 12 job checked out the same candidate, configured one
supported index width, discovered exactly the three frozen selectors, and ran
all three with a 120-second per-test timeout.

| Platform | Width | Compiler | Job | Retained log SHA-256 | Audit |
| --- | ---: | --- | --- | --- | --- |
| Linux | 32 | GNU 15.2.0 | [151446854686](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580246/job/151446854686) | `441ed542082ee4f617326602fd85227173fadb25df10bae1cdc68ea9f5360b4b` | Exact candidate; 3 discovered; 3/3 passed |
| Linux | 64 | GNU 15.2.0 | [151446854870](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580246/job/151446854870) | `bef57182d4d11c419b54316f91a7cc5cdb835964b524b6543c87de7c2e2c208d` | Exact candidate; 3 discovered; 3/3 passed |
| macOS | 32 | Apple Clang 21.0.0.21000101 | [151446854893](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580407/job/151446854893) | `7642e7c0a6d27ac5a4c6803b1e72b51b882196ec3260c1795426a4eab2f018f2` | Exact candidate; 3 discovered; 3/3 passed |
| macOS | 64 | Apple Clang 21.0.0.21000101 | [151446854970](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580407/job/151446854970) | `f141fed0f6a878166cf2830a5bc61362c04796e543e7ac0e38178437579d7e05` | Exact candidate; 3 discovered; 3/3 passed |
| Windows x64 Release | 32 | MSVC 19.44.35230.0 | [151446854717](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580225/job/151446854717) | `da341564e96488ea6e7f4f6169aa9dd4fda646c2f6ba9fe2b554469ff1dbe4c9` | Exact candidate; 3 discovered; 3/3 passed |
| Windows x64 Release | 64 | MSVC 19.44.35230.0 | [151446854730](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580225/job/151446854730) | `ebdbf87eb1f499a3507e05370ba8c0bb2e1bf8a21c4626c01924074e0df7846a` | Exact candidate; 3 discovered; 3/3 passed |

The selectors are `minres_contract_core`, `minres_contract_handles`, and
`minres_contract_observability`. The authoritative commands and superseded
candidate history remain in `day12-hosted-compiler-matrix.md`.

## Documentation audit and corrections

The audit found and corrected four guidance defects:

1. MINRES-specific terminal and observability prose had been placed in the CG
   API section. It now belongs only to the MINRES entry point.
2. README and maintainer guidance described every
   `SPARSE_ERR_NOT_CONVERGED` result as budget exhaustion. They now distinguish
   unresolved MINRES breakdown through `result.breakdown`.
3. `sparse_iter_result_t.breakdown` documented only Lanczos closure. It now
   includes QR breakdown and states that final true-residual verification
   distinguishes lucky success from unresolved breakdown.
4. Block MINRES now documents per-column callback cadence, fail-fast hard
   errors, cancellation publication, and the absence of a fresh aggregate
   true-residual claim on cancellation.

The resulting guidance remains MINRES-specific. It does not extend these
rules to CG, GMRES, or BiCGSTAB and does not claim concurrent use of one
reusable MINRES handle.

## Quality and configuration results

| Command | Result |
| --- | --- |
| `make format && make lint && make test` | PASS after the ASan-driven test-harness correction |
| `make clean && make SPARSE_IDX_BITS=64 test` | PASS |
| `make clean && make quality-review-cmake` | PASS; 69/69 tests, 62 full-suite owners plus 7 focused selectors |
| 64-bit CMake configure, clean build, `ctest -N`, and full `ctest` in `build/sprint230-day13-cmake64` | PASS; 69 discovered and 69/69 passed |
| `make docs-check` | PASS; all 18 checked-in public headers have generated reference and source pages |
| `make iterative-allocation-failure-gate` | PASS |
| `make minres-contract-gate` | PASS |

Local CMake identified Apple Clang 17.0.0. The direct and CMake paths both
covered 32- and 64-bit index configurations independently.

## Instrumentation results

| Check | Result | Scope note |
| --- | --- | --- |
| `make sanitize` | PASS | Full maintained UBSan suite |
| `make asan` initial run | FAIL, diagnosed | `test_minres` allocation probe retained a pointer to a loop-local history buffer after scope exit |
| Corrected `make asan` | PASS | Full maintained ASan suite after giving the probe its own live history buffer |
| `make tsan` | Sprint-owned scope PASS; broad tail interrupted | `test_threads`, iterative owners, scalar MINRES, block MINRES, allocation/reuse, and integration passed without a race report. The unrelated `test_reorder_nd` tail was manually stopped after its long instrumented corpus exceeded the Day 13 window. |

The ASan finding was confined to `tests/test_minres_lifecycle_helpers.h`; no
solver implementation write was implicated. The correction also passed the
mandatory post-change format, lint, and full direct suite.

## Day 14 correction and rerun plan

1. Run the focused TSan thread/MINRES owners from a clean instrumented build,
   retaining their complete output without waiting on unrelated graph stress.
2. Run the complete required quality sequence and focused MINRES contract gate
   at the proposed final SHA.
3. Dispatch and retain the six exact-head hosted compiler/width cells because
   Day 13 changed a frozen owner test.
4. Keep the interrupted project-wide TSan graph tail separate from MINRES
   acceptance; rerun it only as supplemental repository-wide evidence if the
   Day 14 time budget permits.

## Claim boundary

Day 13 establishes local full-suite, dual-width, CMake, documentation, UBSan,
ASan, allocation, and scoped thread evidence for MINRES. Final exact-head
hosted acceptance remains a Day 14 requirement. No result here changes the
frozen contract, promotes unrelated workflows, or expands guarantees to other
Krylov families.
