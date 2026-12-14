# Day 12 Hosted Compiler Matrix

## Evidence boundary

Day 12 separates local compiler preflight from hosted exact-head acceptance. A local pass establishes that the frozen selector builds and executes with the named compiler on this macOS host; it does not substitute for Linux or Windows hosted evidence.

The exact-head hosted candidate was created only after all local preflight lanes passed. Candidate `0c665415c6abc4b9ce8396007c4817dc3932c27a` was pushed to `sprint-229`, and draft [PR #254](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/254) triggered the three platform workflows. All accepted jobs checked out that exact SHA.

## Frozen focused corpus

Each lane configures CMake for one index width, builds only `test_iterative`, `test_block_solvers`, and `test_threads`, asserts discovery of exactly these aliases, and executes the `cg_contract` label with a 120-second per-test timeout:

- `cg_contract_iterative`
- `cg_contract_block`
- `cg_contract_threads`

The owner executables retain fixture-level expected/observed diagnostics. No platform-specific expectation was weakened during Day 12 preflight.

## Local compiler preflight

| Host | Compiler | Index width | Discovery | Execution | Result |
| --- | --- | ---: | --- | --- | --- |
| macOS x86_64 | Apple Clang 17.0.0 | 32 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | Apple Clang 17.0.0 | 64 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | GCC 15.2.0 | 32 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | GCC 15.2.0 | 64 | Exactly 3 aliases | 3/3 passed | PASS |

Build trees are ignored local evidence under `build/sprint229-day12/{apple32,apple64,gcc32,gcc64}`. GCC-on-macOS remains supplemental: it does not establish the required Linux GCC hosted verdict.

## Hosted exact-head matrix

| Required lane | Width | Candidate SHA | Run/job | Compiler identity | Discovery/execution | Verdict |
| --- | ---: | --- | --- | --- | --- | --- |
| Linux GCC | 32 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624678, job 148720581643](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624678/job/148720581643) | Ubuntu GCC 15.2.0 | Exactly 3 aliases; 3/3 passed | PASS |
| Linux GCC | 64 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624678, job 148720581569](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624678/job/148720581569) | Ubuntu GCC 15.2.0 | Exactly 3 aliases; 3/3 passed | PASS |
| macOS Apple Clang | 32 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624646, job 148720580903](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624646/job/148720580903) | Apple Clang 21.0.0 | Exactly 3 aliases; 3/3 passed | PASS |
| macOS Apple Clang | 64 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624646, job 148720581008](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624646/job/148720581008) | Apple Clang 21.0.0 | Exactly 3 aliases; 3/3 passed | PASS |
| Windows MSVC x64 Release | 32 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624612, job 148720581158](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624612/job/148720581158) | MSVC 19.44.35230.0 | Exactly 3 aliases; 3/3 passed | PASS |
| Windows MSVC x64 Release | 64 | `0c665415c6abc4b9ce8396007c4817dc3932c27a` | [run 48420624612, job 148720581159](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48420624612/job/148720581159) | MSVC 19.44.35230.0 | Exactly 3 aliases; 3/3 passed | PASS |

The workflows trigger only for `master`/`main` pushes and pull requests. The candidate therefore required a committed branch, push, and draft pull request. A later source or test change invalidates these verdicts and requires a rerun.

## Retained log identities

The completed-job log endpoint was read after each success. SHA-256 binds the exact bytes inspected here; the authoritative retained copy remains the linked GitHub job log.

| Cell | Job-log SHA-256 |
| --- | --- |
| Linux GCC 32 | `e555eb1866779d7f5f5db00c20fd581f494ed4f1e00f1e50ec35cfcd5c4e8a49` |
| Linux GCC 64 | `1f3e146c9d932f72bc2cb8262d96b5b7239e873e42d7437e292706dacd409c07` |
| macOS Apple Clang 32 | `fe0b618ef00227e051618225f51f3202942d3f886a35536812cff92a542acace` |
| macOS Apple Clang 64 | `eddef22ec8636df819e1d9d8a43a22465f73780d3d62fcf5c045ba595e2650c3` |
| Windows MSVC 32 | `8e689641ec8bb8756413aab98b39c4548616ea7953dbc76b3918811ddbac572c` |
| Windows MSVC 64 | `0a2fa2949657162bc2716afa47018ef72186dbe0dafbed5dbee88ab6b5de8d25` |

## Platform discrepancy log

| Observation | Assessment | Resolution |
| --- | --- | --- |
| Apple Clang reports existing `-Wdouble-promotion` warnings around `NAN`/`INFINITY`. | Existing nonfatal CMake warning profile; strict maintained lint passes. No CG result difference. | Retain; do not alter numerical fixtures solely to suppress a non-enforced warning. |
| GCC reports the corresponding existing promotion warnings in fewer conditional expressions. | Same source-level constants and no observed result difference. | Retain; strict Make lint and all focused tests pass. |
| Native MSVC is unavailable on the local macOS host. | Expected platform limitation. | Require the hosted Windows matrix; make no local MSVC claim. |

No hosted floating-point, callback, thread, iteration, or status discrepancy was observed. Every lane retained the same three test names and passed without a fixture or tolerance change. No superseded focused run exists for this candidate.

## Acceptance rule

All six hosted width/compiler cells executed at exact candidate commit `0c665415c6abc4b9ce8396007c4817dc3932c27a`, discovered exactly the three frozen aliases, and passed without a contract relaxation. Day 12 is complete. These results establish only the bounded CG contract matrix stated here; they do not promote unrelated jobs or broader portability claims.
