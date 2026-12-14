# Day 12 Hosted Compiler Matrix

## Evidence boundary

Day 12 separates local compiler preflight from hosted exact-head acceptance.
Local execution proves that the frozen selectors build on this macOS host; it
does not substitute for hosted Linux GCC or Windows MSVC evidence.

The accepted source and test candidate is
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a`. Draft
[PR #255](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/pull/255)
triggered all three platform workflows, and every accepted job checked out
that exact SHA.

## Frozen focused corpus

Each hosted cell configures one index width, builds the three owner binaries,
asserts discovery of exactly three aliases, and executes the
`minres_contract` label with a 120-second per-test timeout:

- `minres_contract_core` (`test_minres`);
- `minres_contract_handles` (`test_iterative`); and
- `minres_contract_observability` (`test_stagnation`).

The verbose owner output retains 227 tests and 3,892 assertions per width.

## Local compiler preflight

| Host | Compiler | Width | Discovery | Execution | Verdict |
| --- | --- | ---: | --- | --- | --- |
| macOS x86_64 | Apple Clang 17.0.0 | 32 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | Apple Clang 17.0.0 | 64 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | GCC 15.2.0 | 32 | Exactly 3 aliases | 3/3 passed | PASS |
| macOS x86_64 | GCC 15.2.0 | 64 | Exactly 3 aliases | 3/3 passed | PASS |

GCC on macOS is supplemental and does not establish the Linux verdict.
Native MSVC is unavailable on this host.

## Hosted exact-head matrix

| Required lane | Width | Run/job | Compiler identity | Discovery/execution | Verdict |
| --- | ---: | --- | --- | --- | --- |
| Linux GCC | 32 | [run 49228580246, job 151446854686](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580246/job/151446854686) | GNU 15.2.0 | Exactly 3 aliases; 3/3 passed | PASS |
| Linux GCC | 64 | [run 49228580246, job 151446854870](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580246/job/151446854870) | GNU 15.2.0 | Exactly 3 aliases; 3/3 passed | PASS |
| macOS Apple Clang | 32 | [run 49228580407, job 151446854893](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580407/job/151446854893) | AppleClang 21.0.0.21000101 | Exactly 3 aliases; 3/3 passed | PASS |
| macOS Apple Clang | 64 | [run 49228580407, job 151446854970](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580407/job/151446854970) | AppleClang 21.0.0.21000101 | Exactly 3 aliases; 3/3 passed | PASS |
| Windows MSVC x64 Release | 32 | [run 49228580225, job 151446854717](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580225/job/151446854717) | MSVC 19.44.35230.0 | Exactly 3 aliases; 3/3 passed | PASS |
| Windows MSVC x64 Release | 64 | [run 49228580225, job 151446854730](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49228580225/job/151446854730) | MSVC 19.44.35230.0 | Exactly 3 aliases; 3/3 passed | PASS |

All six logs record expected source SHA
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a`, `Total Tests: 3`, and a 100%
pass summary.

## Retained log identities

The completed-job log endpoint was read after each success. SHA-256 binds the
exact bytes inspected here; the authoritative retained copies remain the
linked GitHub job logs.

| Cell | Job-log SHA-256 |
| --- | --- |
| Linux GCC 32 | `441ed542082ee4f617326602fd85227173fadb25df10bae1cdc68ea9f5360b4b` |
| Linux GCC 64 | `bef57182d4d11c419b54316f91a7cc5cdb835964b524b6543c87de7c2e2c208d` |
| macOS Apple Clang 32 | `7642e7c0a6d27ac5a4c6803b1e72b51b882196ec3260c1795426a4eab2f018f2` |
| macOS Apple Clang 64 | `f141fed0f6a878166cf2830a5bc61362c04796e543e7ac0e38178437579d7e05` |
| Windows MSVC 32 | `da341564e96488ea6e7f4f6169aa9dd4fda646c2f6ba9fe2b554469ff1dbe4c9` |
| Windows MSVC 64 | `ebdbf87eb1f499a3507e05370ba8c0bb2e1bf8a21c4626c01924074e0df7846a` |

## Superseded attempts and discrepancy resolution

| Candidate | Observation | Evidence-backed resolution |
| --- | --- | --- |
| `8d72057ba8ead991478ef5f26d1d05b6f022d1fc` | Both Windows jobs stopped in provenance setup before CMake configured MSVC. | Removed the bare `cl` probe from the pre-environment PowerShell step. CMake configure remains the retained compiler-identity authority. |
| `822686e393903ae7b302538caef37e0539e9e866` | Both MSVC widths and Apple Clang 64 rejected Day 4 extreme-scale assertions. The helper used one `long double` expression, but MSVC aliases `long double` to `double` and compilers differ in contraction behavior. | Forced each diagonal product to round to binary64 before subtraction and replaced direct squaring with scaled sum-of-squares accumulation. Solver statuses, tolerances, fixture values, and breakdown expectations were unchanged. |

The first two candidates are diagnostic evidence only and are not part of the
accepted matrix. Existing nonfatal `NAN`/`INFINITY` promotion warnings remain
outside this bounded contract result; maintained strict lint passes.

## Acceptance rule

All six required compiler/width cells executed at exact candidate
`1c18f6d2086a9a277263b38f848dc6cbafaa1b0a`, discovered exactly the frozen
three aliases, and passed without relaxing the numerical contract. Day 12 is
complete. These results establish only the bounded MINRES contract matrix;
they do not promote unrelated workflow jobs or claim concurrent use of one
MINRES handle.
