# Day 12 Hosted Compiler Matrix

## Evidence boundary

Day 12 separates local compiler preflight from hosted exact-head acceptance. A local pass establishes that the frozen selector builds and executes with the named compiler on this macOS host; it does not substitute for Linux or Windows hosted evidence.

The exact-head hosted candidate is created only after all local preflight lanes pass. Hosted run, job, compiler, and source identities are appended to this artifact after GitHub Actions completes. Until then, every hosted verdict remains **pending**.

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
| Linux GCC | 32 | Pending trigger | Pending | Pending | Pending | PENDING |
| Linux GCC | 64 | Pending trigger | Pending | Pending | Pending | PENDING |
| macOS Apple Clang | 32 | Pending trigger | Pending | Pending | Pending | PENDING |
| macOS Apple Clang | 64 | Pending trigger | Pending | Pending | Pending | PENDING |
| Windows MSVC x64 Release | 32 | Pending trigger | Pending | Pending | Pending | PENDING |
| Windows MSVC x64 Release | 64 | Pending trigger | Pending | Pending | Pending | PENDING |

The workflows trigger only for `master`/`main` pushes and pull requests. The candidate therefore requires a committed branch, push, and draft pull request. A later source or test change invalidates these verdicts and requires a rerun.

## Platform discrepancy log

| Observation | Assessment | Resolution |
| --- | --- | --- |
| Apple Clang reports existing `-Wdouble-promotion` warnings around `NAN`/`INFINITY`. | Existing nonfatal CMake warning profile; strict maintained lint passes. No CG result difference. | Retain; do not alter numerical fixtures solely to suppress a non-enforced warning. |
| GCC reports the corresponding existing promotion warnings in fewer conditional expressions. | Same source-level constants and no observed result difference. | Retain; strict Make lint and all focused tests pass. |
| Native MSVC is unavailable on the local macOS host. | Expected platform limitation. | Require the hosted Windows matrix; make no local MSVC claim. |

## Acceptance rule

Day 12 is complete only when all six hosted width/compiler cells execute at one exact candidate commit, discover exactly the three frozen aliases, and pass without a contract relaxation. Failed or superseded runs remain in the discrepancy log and cannot be cited as accepted evidence.
