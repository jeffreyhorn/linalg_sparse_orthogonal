# Day 11: Focused MINRES Portability Gate

**Date:** 2026-12-14

**Base source head:** `615403dc66f94c50914380e5bafa2eb3de72dc6d`

## Outcome

MINRES conformance is now a named, bounded gate in both maintained build
systems and has explicit exact-head execution paths for GCC, Apple Clang, and
MSVC. The gate follows test ownership instead of duplicating fixtures:

| Selector | Executable | Owned evidence |
| --- | --- | --- |
| `minres_contract_core` | `test_minres` | independent oracle, numerical terminals, block aggregation, allocation, cancellation, and nested callbacks |
| `minres_contract_handles` | `test_iterative` | public preparation, reuse, growth, failure atomicity, and cleanup |
| `minres_contract_observability` | `test_stagnation` | callback, history, stagnation, breakdown, and cross-solver legacy coverage |

The thread executable is intentionally absent. The public API grants CG, not
MINRES, an independent concurrent-handle guarantee. MINRES nested work on
distinct handles remains covered by the core owner without broadening that
contract.

## Make registration and dependency ownership

`make minres-contract-gate` runs a structural registration guard followed by
the three owner executables with owner-specific banners. The `test_minres`
rule names all six Sprint 230 helper headers, and `test_iterative` names its
handle helper together with the existing CG helpers.

Forced dependency probes confirmed that changing
`tests/test_minres_lifecycle_helpers.h` rebuilds `test_minres` and changing
`tests/test_iterative_handle_helpers.h` rebuilds `test_iterative`. Equivalent
CMake compiler-dependency probes rebuilt both targets in the isolated Day 11
tree.

## CTest registration and diagnostics

CMake registers three aliases carrying the `minres_contract` label and an
individual 120-second timeout. CI first runs `ctest -N` for that exact label,
requires all three names, and requires exactly three discoveries. It then uses
`ctest -V`, preserving the executable, fixture, assertion, and summary output
needed to diagnose a numerical-contract failure.

The additional aliases raise the full reviewed CTest inventory from 66 to 69;
the Make/CMake parity accounting and Windows count guard were updated together.

## Hosted matrix design

Each platform has a separate 15-minute job with `fail-fast: false` and 32/64
index-width entries:

| Platform | Compiler/configuration | Build targets |
| --- | --- | --- |
| Linux | GCC, single-config CMake | `test_minres`, `test_iterative`, `test_stagnation` |
| macOS | Apple Clang via `cc`, single-config CMake | same three owners |
| Windows | MSVC, VS 2022 x64, Release | same three owners |

Every job checks out the pull-request head SHA (or push SHA), compares the
checkout to `EXPECTED_SOURCE_SHA`, prints or queries compiler identity, runs
the registration guard, proves named discovery, and executes the verbose
selector with a 120-second per-test cap.

## Local evidence

The Make gate passed with these owner totals:

```text
test_minres      63 tests, 1,908 assertions
test_iterative  117 tests, 1,662 assertions
test_stagnation  47 tests,   322 assertions
total           227 tests, 3,892 assertions
```

Isolated `SPARSE_IDX_BITS=32` and `SPARSE_IDX_BITS=64` CMake trees each
discovered exactly the three named aliases and passed all three. The workflow
reader, workflow-policy inventory, Windows structural validator, and MINRES
registration guard also passed after registration.

## Claim boundary

Day 11 proves local registration, discovery, execution, dependency ownership,
and reviewed hosted-path structure. It does not claim that the newly added
hosted jobs have passed at the current source head. Day 12 owns dispatch,
platform discrepancy review, retained logs/job URLs, and accepted exact-head
GCC, Apple Clang, and MSVC evidence.
