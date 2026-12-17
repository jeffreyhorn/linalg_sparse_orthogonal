# Sprint 231 Day 5: Failure Closure and Numerical Oracle Seed

Date: 2026-12-16. Base revision: `0c537c86642c69936241ae70c84055b84a1ee591` with uncommitted Days 3–5 source/test changes. Scope: close the selected negative/failure preparation and seed an independent numerical authority; no installed-route or hosted acceptance claim.

## Failure coverage and limits

Day 3 contributes 49 bounded negative loads with valid retries, status and NULL-output assertions, explicit range-versus-byte-overflow distinctions, and specific allocation-hook witnesses. Day 4 contributes impossible CSC/factor storage rejection, fully backed malformed CSC structures, scatter-count checks, four export allocation failures, six reconstruction shell-array failures, four factor storage allocation failures, and two transactional growth failures followed by recovery.

Day 5 adds `test_s231_factor_failure_and_solve_retry` in `test_chol_csc_bounds_helpers.h`. It constructs the finite SPD matrix `[[4,1],[1,3]]`, explicitly selects CSC/no reorder, and advances the shared hook budget until factorization first succeeds. There is a hard cap of 128 small attempts. Observed at both widths: budgets 0–34 return ALLOC; budget 35 succeeds. Every failed factor is freed and followed by a fresh successful factor and solve with `b=[6,7]`, expected `x=[1,2]`. No failure is treated as proof that a partially attempted factor can be reused.

On the successful factor, failure at solve's checked workspace allocation returns ALLOC before changing sentinel `x`. Resetting the hook and retrying with the same factor solves correctly. This verifies the new Day 4 workspace allocation seam.

The hook sweeps cover intercepted nonzero allocations on this fixed scalar-column fixture. They are not a global malloc counter or a promise that every raw node/slab/panel allocation can be injected. The current matrix does not force a size-four supernode. Remaining raw allocations and other backend/ordering lifecycles are explicitly excluded from that allocation-sweep count. Bounds on counts and bytes still apply as audited on Day 4. Sanitizer evidence must be read with its leak-detection limitation below.

## Independent numerical seed

`tests/data/s231_spd_sparse_4.mtx` freezes the general-coordinate encoding of the Day 2 mathematical matrix:

```text
A = [[6,1,0,2], [1,5,-1,0], [0,-1,4,1], [2,0,1,7]]
x* = [1,-2,3,-1]
b = [2,-12,13,-2]
dimensions = 4x4; nnz = 12
fixture SHA-256 = 4cd5f831d6973cd4914a0cde8ec87ad2a6d9b847b2894021c3f470859e05569a
```

`test_idx_route_oracle_helpers.h` holds the independent matrix, RHS, and solution constants plus `s231_solution_accepted`. It never calls production SpMV, conversion, or factorization to compute expectations. It accumulates matrix norms, true residual, and forward error in `long double`, checks finiteness, and implements the Day 2 absolute-plus-relative forward and backward bounds. It does not assume `long double` has more precision than double on Windows.

`test_s231_independent_oracle_seed` in the maintained `test_csr` owner checks:

- The exact solution is accepted; a tiny rounding perturbation is also accepted.
- Adding 0.25 to one solution component fails; NaN and infinity fail.
- The serialized file loads with the expected dimensions/count and every entry agrees with the independent constants.
- Independently multiplying the constants by `x*` gives the fixed RHS; symmetry and positive strict diagonal dominance establish SPD (the fixed matrix is visibly symmetric, and the Day 2 rational check separately verifies it).

An additional exact Python/Fraction check of the committed fixture bytes independently verified all entries, RHS, and diagonal dominance. The helper's exact-zero assertion applies only to its exact integer oracle self-control; later computed solver residuals use the tolerant finite bounds.

This seeds the numerical oracle and file, not the connected CSC-to-factor-to-solve test. Day 6 must connect the full public call sequence, check exact CSC arrays, free the original objects before factorization, require successful forced backend completion, and feed the resulting solution into this evaluator. Dense/symmetric-storage/tridiagonal breadth remains Day 7 work.

## Bounded corpus review

- No selected large-index negative tries an impossible allocation. Tests derive applicable byte boundaries from index/host sizes or stop at a checked small-shell allocation. Metadata-only passes do not establish practical huge-matrix support.
- Tiny CSC arrays are used only for sizes proved impossible before traversal. Representable small malformed structures supply sufficient backing arrays.
- Hooks reset before cleanup/retry; temporary files close/remove on normal test paths. Diagnostic observations identify which checked hook was consumed, not all allocation activity.
- Isolated build trees and temporary directories are required for simultaneous width runs: the existing `tf_tmp` helper otherwise reuses filenames. The initial sanitizer I/O interference was resolved by run isolation, not by changing library statuses or weakening assertions.
- No new public ABI, solver-family guarantee, timing claim, or installed package claim is introduced.

## Verification and evidence

Final focused regular checks: all three owners pass at both widths with 120-second CTest timeouts. I/O has 29 groups/1,077 assertions; CSR/CSC has 24 groups with 692 assertions at idx32 and 700 at idx64; CSC Cholesky has 96 groups with 21,169 assertions at idx32 and 21,173 at idx64. Every group passes with zero skips/failures.

Final ASan+UBSan runs passed all three owners at both widths, with zero owner failures/skips and the same assertion counts. Configuration: CMake Debug, `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`. Each run used a distinct existing temporary directory. `ASAN_OPTIONS=detect_leaks=0` disables unsupported leak detection on this host; no leak-detector proof follows.

The full C verification passed: `make format`, `make lint` (strict `-Werror`, clang-tidy, cppcheck), and `make test` (default 32-bit full runtime suite). The final Day 5 files were formatted before test-source static analysis/runtime compilation, and a subsequent `make format-check` passed. The combined run began during Day 4 and finished after the Day 5 additions; its log explicitly includes the oracle seed and 35-position failure sweep. `git diff --check` passed. Freshly relinked `test_idx_width` executables report 32/32/32 and 64/64/64 typedef/header/archive widths.

Normal builds reused isolated `build/sprint231-day1-cmake-32` and `-64` trees, with the Release settings/compiler recorded on Day 1. Sanitized builds are separate `build/sprint231-day4-sanitize-32` and `-64` trees. Focused reproduction after configuring/building each tree:

```sh
# Run from the relevant build tree; tmp must exist and be unique to this run.
mkdir -p tmp
TMPDIR="$PWD/tmp" ctest -V -R '^(test_sparse_io|test_csr|test_chol_csc)$'
# In the ASan/UBSan-configured tree:
TMPDIR="$PWD/tmp" ASAN_OPTIONS=detect_leaks=0 \
    ctest -V -R '^(test_sparse_io|test_csr|test_chol_csc)$'
```

Local logs are retained in ignored `build/sprint231-day5-evidence/`, including the initial collision logs. Relevant SHA-256:

```text
ctest-32.log   4e1ebd7f3a01f7f9d1af5412011b80af6cab6789e08f3b4f559596a9d63a0d7b
ctest-64.log   79bc8d282593bb0bf12c7c9a15c4e87da4e22e2b8dd1ff0cd3bf1634ce8532d3
sanitize-32.log 22ebe897364321dee65c53dd510a7a35bc88b8deee33c87ea6338eada97201cf
sanitize-64.log 37f4c62af4522cb07e179c3aefbf07fb61e19260c79de8f997bb2e02c7b08c2a
quality.log    1eda75616cda4290c73e259457cd7b8d86ee16cd51445e0eab270826d71f020a
```

Dirty source SHA-256 identities (base revision alone is not the tested tree):

```text
src/sparse_csr.c                      00f5aa357656019842da161029bbca3f96896f6e91ee187b6366dc84d8844b29
src/sparse_chol_csc.c                 1b91c1080aeb744cde8ffab022acc920e99e9d5a432e61de15c5d958c932b22d
src/sparse_cholesky.c                 522461bb047a783d3c511307b740435a29560b5be9e81de153971eb0d4635f75
tests/test_csc_bounds_helpers.h       b0466af5c30bc094938d5ae3154221f1715c3c033a9cd2f7f473a89ed76d6370
tests/test_chol_csc_bounds_helpers.h  74792c0f5f251865dba73d8b2a2fe3e0ea117b6bccbcb396c940fd66ffaef1a8
tests/test_idx_route_oracle_helpers.h de11262a3b69f02f77f358e7af618cae04fe4ae7fca7b2d5f07d18a748616fb7
```

All results are local Apple Clang observations. Full connected-route, installed-consumer, hosted, full 64-bit runtime-suite, and all-allocation leak-detector acceptance remain unclaimed.
