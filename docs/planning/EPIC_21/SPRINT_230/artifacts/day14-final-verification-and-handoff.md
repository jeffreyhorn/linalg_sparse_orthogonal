# Day 14 Final Verification and Handoff

## Decision

Sprint 230 is locally complete. The frozen MINRES contract is implemented and
covered through one-shot, reusable-handle, and independent-column block entry
points. No in-scope numerical, lifecycle, observability, allocation, build, or
documentation discrepancy remains in the proposed working tree.

Merge acceptance is still conditional on one provenance action: after the
sprint tree is committed, the six focused Linux/GCC, macOS/Apple Clang, and
Windows/MSVC 32/64-bit cells must pass at that exact commit. The Day 12 jobs
prove the implementation candidate, but Day 13 changed a frozen owner test;
those older jobs are supporting evidence rather than final exact-head proof.

## Closed contract

The verified MINRES contract is:

1. Validation and initial terminals precede unused Lanczos products.
2. `iterations` counts completed finite solution updates, not loop attempts.
3. Finite negative preconditioned products are invalid-preconditioner
   `SPARSE_ERR_BADARG`; non-finite products are `SPARSE_ERR_NUMERIC`; zero or
   positive underflow is normal breakdown.
4. Fresh true-residual verification separates lucky breakdown success from
   unresolved `SPARSE_ERR_NOT_CONVERGED` and catches late numeric failure.
5. Progress precedes an attempted update; verbose/history publication follows
   a completed update; cancellation retains only the documented partial state.
6. Prepared-handle capacity is monotonic, failed growth is atomic, cleanup is
   idempotent, and every documented terminal permits later reuse.
7. Block MINRES prevalidates all caller vectors, processes columns in order,
   continues through normal outcomes, fails fast on hard errors, bounds global
   history, and aggregates only documented per-column results.

These statements are MINRES-specific. They do not alter or imply equivalent
GMRES, BiCGSTAB, CG, or other Krylov-family behavior.

## Status-qualified assertion audit

| Outcome | Assertions retained | Assertions deliberately excluded |
| --- | --- | --- |
| Invalid caller input or negative preconditioner product | Status, validation precedence, no forbidden recurrence/callback work, and caller canaries where documented | Unspecified result fields after a generic hard error |
| Computed non-finite value | `NUMERIC`, completed-update clamp, documented flags/history, and no NaN-blind comparisons | A finite final residual when verification itself failed |
| Normal zero/underflow or QR/Lanczos breakdown | Status, `breakdown=1`, completed updates, and fresh true-residual classification | Treating breakdown alone as either success or failure |
| Budget exhaustion | `NOT_CONVERGED`, exact completed count, finite final true residual | Conflation with unresolved breakdown |
| Progress cancellation | `CANCELLED`, completed state and stored history through the cancellation point | A fresh aggregate true-residual claim |
| Other callback error | Propagated status and safe cleanup/reuse | Solver outputs the public contract leaves unspecified |
| Completed solve | `OK`, finite independently recomputed residual, exact count/cadence, reusable state | Recurrence estimate as a substitute for final verification |
| Block normal aggregate | Maximum iterations/residual and OR-reduced flags over visited normal columns | Residual aggregation after fail-fast hard error or cancellation |

The audit found no test that accepts NaN through an ordered comparison and no
hard-error assertion that exceeds the public guarantee.

## Final local evidence

All commands ran from the repository root on macOS with Apple Clang 17.0.0.
Isolated build trees were used for width and CMake parity checks.

| Command | Result |
| --- | --- |
| `make format && make lint` | PASS; strict compile, clang-tidy, and cppcheck |
| `make BUILDDIR=build/sprint230-day14-minres32 SPARSE_IDX_BITS=32 minres-contract-gate` | PASS; all three focused owners |
| `make BUILDDIR=build/sprint230-day14-minres64 SPARSE_IDX_BITS=64 minres-contract-gate` | PASS; all three focused owners |
| `make BUILDDIR=build/sprint230-day14-full32 SPARSE_IDX_BITS=32 test` | PASS; full direct suite |
| `make BUILDDIR=build/sprint230-day14-full64 SPARSE_IDX_BITS=64 test` | PASS; full direct suite |
| `make QUALITY_REVIEW_CMAKE_DIR=build/sprint230-day14-cmake32 quality-review-cmake` | PASS; 69 discovered, 69/69 passed |
| 64-bit configure, clean build, `ctest -N`, and full `ctest` in `build/sprint230-day14-cmake64` | PASS; 69 discovered, 69/69 passed |
| `make asan` | PASS; full maintained suite |
| `make sanitize` | PASS; full maintained UBSan suite |
| `make iterative-allocation-failure-gate` | PASS |
| `make docs-check` | PASS |
| focused thread/MINRES sanitizer scope | PASS; Sprint-owned owners, with no race report |

The PR-review head reran the focused gate after strengthening overflow,
callback-origin, preflight, terminal-flag, oracle, and registration coverage.
Both widths pass 228 tests. The 32-bit run publishes 3,929 assertions; the
64-bit run publishes 3,930 because it also executes the index-width-specific
block byte-size overflow regression.

CTest's focused inventory is
`minres_contract_core`, `minres_contract_handles`, and
`minres_contract_observability`. The full CTest inventory contains 69 tests:
62 full-suite owners and seven focused selectors, including the three MINRES
selectors.

## Final hosted evidence requirement

After the sprint commit exists, every accepted job must:

- check out the eventual exact commit and print that SHA;
- identify compiler, configuration, platform, and `SPARSE_IDX_BITS`;
- discover exactly the three named MINRES selectors;
- run all three with the maintained timeout and verbose failure output; and
- retain the job URL and immutable log digest in the retrospective/PR packet.

The required cells are Linux/GCC 32 and 64, macOS/Apple Clang 32 and 64, and
Windows/MSVC Release 32 and 64. A result from another SHA, a skipped selector,
or an aggregate-count-only check is not acceptable final evidence.

## Known limits and deferred findings

- Concurrent use of the same reusable MINRES handle is not promised. Nested
  work on distinct handles is covered.
- History is a bounded recurrence-estimate stream, not a monotonic sequence or
  a replacement for the final true residual.
- Block MINRES remains independent-column execution rather than a coupled
  block Krylov method.
- The long nested-dissection tail is unrelated to MINRES. It passed in the
  final ASan/UBSan and dual-width full suites; broad TSan graph performance is
  supplemental and does not expand the solver claim.
- No Sprint 230 conclusion applies to CG, GMRES, BiCGSTAB, eigensolvers, or
  direct factorization contracts.

## Rollback

If an exact-head hosted cell exposes a MINRES-specific discrepancy, do not
weaken the frozen oracle globally. Reproduce the failing fixture under its
compiler/width, classify it against the Day 2 contract, make the narrowest
implementation or test-portability correction supported by independent
numerical evidence, and rerun all six cells. If that cannot be completed, keep
the sprint unmerged and revert the MINRES implementation, registration,
documentation, and owner-test changes together; partial rollback would leave
the public contract and executable gate inconsistent.

## Retrospective handoff

The retrospective should distinguish local implementation closure from final
hosted acceptance, cite this packet plus Days 2, 5, 9, 10, 12, and 13, and add
the six new exact-head job URLs/log hashes after commit. It should preserve the
MINRES-only claim boundary and record the ASan test-lifetime correction as a
test-harness finding rather than a solver memory defect.
