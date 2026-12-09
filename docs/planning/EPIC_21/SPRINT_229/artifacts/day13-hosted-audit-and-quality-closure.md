# Day 13 Hosted Audit and Quality Closure

## Scope and evidence boundary

Day 13 independently audits the focused hosted evidence accepted on Day 12,
exercises the repository-wide local quality surface, and publishes the frozen CG
contract in the public header. The hosted evidence remains source-bound to
candidate `0c665415c6abc4b9ce8396007c4817dc3932c27a`. The Day 13 public-header and
planning changes occur after that candidate, so Day 14 must rerun the six focused
hosted cells at the proposed final source head before merge. No Day 13 result is
presented as a substitute for that final-head rerun.

## Hosted evidence audit

For each accepted cell, the GitHub job metadata and completed-job log were read
after success. The audit checked exact checkout SHA, compiler identity, configured
index width, the three discovered alias names, `Total Tests: 3`, and the final
3/3 pass result. The retained log digest binds the bytes inspected by the audit.

| Platform/compiler | Width | Run/job | Compiler | Log SHA-256 | Audit |
| --- | ---: | --- | --- | --- | --- |
| Linux GCC | 32 | [48420624678/148720581643](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624678/job/148720581643) | GCC 15.2.0 | `e555eb1866779d7f5f5db00c20fd581f494ed4f1e00f1e50ec35cfcd5c4e8a49` | Exact candidate; exactly 3 aliases; 3/3 pass |
| Linux GCC | 64 | [48420624678/148720581569](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624678/job/148720581569) | GCC 15.2.0 | `1f3e146c9d932f72bc2cb8262d96b5b7239e873e42d7437e292706dacd409c07` | Exact candidate; exactly 3 aliases; 3/3 pass |
| macOS Apple Clang | 32 | [48420624646/148720580903](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624646/job/148720580903) | Apple Clang 21.0.0 | `fe0b618ef00227e051618225f51f3202942d3f886a35536812cff92a542acace` | Exact candidate; exactly 3 aliases; 3/3 pass |
| macOS Apple Clang | 64 | [48420624646/148720581008](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624646/job/148720581008) | Apple Clang 21.0.0 | `eddef22ec8636df819e1d9d8a43a22465f73780d3d62fcf5c045ba595e2650c3` | Exact candidate; exactly 3 aliases; 3/3 pass |
| Windows MSVC x64 Release | 32 | [48420624612/148720581158](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624612/job/148720581158) | MSVC 19.44.35230.0 | `8e689641ec8bb8756413aab98b39c4548616ea7953dbc76b3918811ddbac572c` | Exact candidate; exactly 3 aliases; 3/3 pass |
| Windows MSVC x64 Release | 64 | [48420624612/148720581159](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624612/job/148720581159) | MSVC 19.44.35230.0 | `0a2fa2949657162bc2716afa47018ef72186dbe0dafbed5dbee88ab6b5de8d25` | Exact candidate; exactly 3 aliases; 3/3 pass |

The authoritative command pattern is:

```text
gh api repos/jeffreyhorn/linalg_sparse_orthogonal/actions/jobs/<job-id>
gh api --allow-escape-sequences repos/jeffreyhorn/linalg_sparse_orthogonal/actions/jobs/<job-id>/logs
shasum -a 256 <completed-job-log>
```

The log audit searched the retained text for the checkout SHA, compiler version,
`SPARSE_IDX_BITS`, `cg_contract_iterative`, `cg_contract_block`,
`cg_contract_threads`, `Total Tests: 3`, and `100% tests passed, 0 tests failed
out of 3`. The complete per-cell provenance and platform discrepancy record is
retained in [the Day 12 packet](day12-hosted-compiler-matrix.md).

## Public contract publication

`include/sparse_iterative.h` now states the verified CG guarantees rather than
requiring callers to infer them from tests:

- result iterations count completed scalar updates or productive shared block
  updates;
- progress and verbose callbacks occur before an attempted update and use the
  number of already completed updates;
- history contains at most one post-update sample per completed update and no
  initial or pre-update-breakdown sample;
- initial convergence and zero budget are decided before preconditioner or
  recurrence work, and post-update convergence/budget are decided before an
  unused recurrence;
- normal terminals receive final true-residual verification;
- finite negative, finite zero/tolerance-zero, and non-finite preconditioned
  products retain their distinct invalid-preconditioner, breakdown, and numeric
  classifications;
- block CG documents productive-step aggregation, mixed-column terminal state,
  final shared verification, and aggregate result fields;
- reusable handles preserve failed-growth recovery and are sequential-use
  objects; concurrent work requires independent handles and caller storage.

The matrix-free declaration explicitly inherits the scalar CG contract while
retaining its hard operator/preconditioner error boundary. No guarantee is
extended to GMRES, MINRES, BiCGSTAB, or another Krylov family.

## Local full-quality results

Host: Darwin 24.6.0 x86_64, Apple Clang 17.0.0, CMake 4.4.4.

| Command | Outcome |
| --- | --- |
| `make sanitize` | PASS; every maintained test passed under UndefinedBehaviorSanitizer. |
| `make asan` | PASS; every maintained test passed under AddressSanitizer. |
| `make tsan` | PASS; every maintained test passed under ThreadSanitizer with no race diagnostic. |
| `make clean && make format && make lint` | PASS; formatting, tooling tests, strict `-Werror` compile, clang-tidy, and cppcheck passed. |
| `make docs-check` | PASS; Doxygen generation and all 18 checked-in public-header coverage checks passed. |
| `make cg-contract-gate` | PASS; registration check and all iterative, block, and thread owners passed. |
| `make iterative-allocation-failure-gate` | PASS; allocation-failure owner suite passed. |
| `make test` | PASS; every maintained direct Make test passed. |
| `make quality-review-cmake` | PASS; clean 32-bit configure/build/discovery/parity and 66/66 CTests passed. |
| `cmake -S . -B build/sprint229-day13-cmake64 -DSPARSE_IDX_BITS=64` | PASS; independent 64-bit configuration generated. |
| `cmake --build build/sprint229-day13-cmake64 --parallel 2` | PASS; library, tests, benchmarks, and examples built. |
| `cmake -E chdir build/sprint229-day13-cmake64 ctest --output-on-failure --timeout 180` | PASS; 66/66 tests passed, including all three focused aliases. |

Both CMake configurations report four focused CTest-only selectors relative to
the 62 direct Make executables: the pre-existing linked-list allocation selector
plus the three Sprint 229 CG aliases. The parity check accepts that explicit
inventory rather than hiding it in aggregate counts.

## Warnings and unrelated observations

The CMake builds retain existing nonfatal Apple Clang warnings, principally
`-Wdouble-promotion` around SDK `NAN`/`INFINITY` macros and one existing 64-bit
benchmark narrowing warning. The maintained strict Make lint path passes with
`-Werror`; none is introduced by the Day 13 header documentation. No sanitizer,
CG contract, allocation-failure, direct-test, CMake-parity, or index-width failure
was observed.

## Day 14 handoff

The implementation/test/workflow candidate has complete six-cell hosted evidence,
and the Day 13 local closure is green. Because public source documentation changed
after candidate `0c665415`, Day 14 must create the proposed final commit and rerun
the exact six hosted compiler/width cells at that SHA. Acceptance requires the
same three aliases and 3/3 result in every cell, followed by a final clean quality
sequence. A failure is investigated; no fixture, tolerance, or contract is relaxed.
