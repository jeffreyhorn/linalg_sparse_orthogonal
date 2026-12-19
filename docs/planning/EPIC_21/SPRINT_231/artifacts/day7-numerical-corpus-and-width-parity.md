# Sprint 231 Day 7: Numerical Corpus and Index-Width Parity

Date: 2026-12-16. Base revision: `0c537c86642c69936241ae70c84055b84a1ee591` plus the uncommitted Sprint 231 work. Day 7 changes test fixtures, test helpers, registration dependencies, and parity tooling; no new production numerical repair was needed.

## Frozen execution corpus

The maintained `test_idx_width_functional` owner now executes 13 positive and four negative cases through the same public route established on Day 6. Each case checks requested/typedef/header/archive width agreement before index-bearing calls, exact CSC contents, every reconstructed entry, original-object release before factoring, forced CSC/no reordering, and the built-in dense backend with environment restoration.

Reconstruction must also return the expected row/column dimensions and stored count. A shape/count or entry mismatch stops the case before factorization rather than feeding invalid data into a numerical call.

| Case IDs | Mathematical scope and input semantics |
| --- | --- |
| `sparse-general` | Day 5 4x4 SPD seed, complete general storage |
| `symmetric-lower`, `symmetric-upper` | Eight records expand to the same 12-entry matrix from either triangle |
| `integer-general` | Exactly representable integer values on the seed matrix |
| `pattern-diagonal` | 4x4 identity, implicit ones, symmetric diagonal records inserted once |
| `diagonal-8` | Positive diagonal 2–9; known solution 1–8 |
| `dense-4` | Positive diagonal 5–8, off-diagonals one; full size-four supernode pattern at the maintained cutoff |
| `banded-64` | 64x64 tridiagonal, diagonal four and adjacent values minus one; 190 entries |
| `permuted` | Seed matrix and solution physically permuted by `[2,0,3,1]`; solver ordering stays NONE |
| `duplicate`, `final-zero` | Last-write value replacement and final exact-zero removal preserve the seed matrix |
| `zero-rhs` | Seed SPD matrix with zero RHS/expected solution; finite absolute-plus-relative bounds |
| `nos4` | Maintained 100x100 structural SPD fixture, 347 symmetric records, 594 expanded nonzeros, known solution 1–100 |
| `indefinite`, `zero`, `nonsymmetric` | Finite 2x2 controls requiring NOT_SPD at factorization; solve must not run |
| `rectangular` | General 2x3 input requiring SHAPE at factorization; solve must not run |

Synthetic input files are under `tests/data/s231_route/`, with the original seed and maintained `nos4` reused. The [fixture manifest](day7-fixture-manifest.json) records all 17 file paths, byte SHA-256 values, physical record counts, expanded counts, canonical CSC comparison signatures, and expected factor statuses.

## Independent expectations and numerical bounds

`test_idx_route_corpus_helpers.h` constructs expected synthetic matrices from mathematical constants/formulas, independently of production loading or conversion. It derives RHS values from that data and known solutions. For `nos4`, a separate bounded reference reader accepts only the frozen 100x100/347-record, finite real symmetric lower-triangle input; it neither calls nor shares the production parser. Its expected expanded count is fixed at 594. This reader is a fixture authority, not a second general-purpose Matrix Market implementation.

An additional independent Python check read the fixture bytes, verified every synthetic matrix against its formula, checked all positive matrices with dense Cholesky, and recomputed every canonical CSC signature. All 13 SPD checks and all 17 comparisons against both widths passed. This checks the source fixture/expected structure independently of library output.

All positive computed solutions must be finite. Independent long-double accumulation computes infinity-norm true residual, scaled backward error, and forward error. Acceptance is the frozen Day 2 rule:

```text
forward_error <= 1e-12 + 1e-10 * ||x_expected||_inf
backward_error = ||A*x-b||_inf / max(1, ||A||_inf*||x||_inf + ||b||_inf) <= 1e-12
```

Inputs, accumulations, norms, errors, and bounds must be finite. No extra long-double precision is assumed on Windows. Negative factorization cases retain only status-qualified evidence: their solve stage is not attempted and numerical fields are explicitly `NA`.

## Corruption controls and parity protocol

The Day 6 live value-perturbation and backend-bypass controls remain registered. Day 7 additionally proves that the generalized oracle rejects a NaN residual, infinite backward error, wrong/non-finite solutions, a wrong CSC terminal pointer, a wrong row index, and a NaN stored value.

The first full lint run flagged the restore-in-place pointer/row controls as redundant assignments because cppcheck did not follow the array aliases through the CSC struct. Each malformed case now owns separate backing arrays and a separate CSC object. The focused cppcheck rerun passes; no warning suppression or numerical-acceptance relaxation was added. The complete quality sequence is rerun on that final representation.

Each case prints a `S231_CASE` record containing width, shape, final count, canonical CSC signature, every stage status, selected backend, and qualified numerical observations. Canonical signatures encode logical indices as 64-bit words and double values by their bits, so they do not depend on the storage width of `idx_t`. They are comparison signatures, not cryptographic provenance. Fixture/log identity uses SHA-256 separately.

`scripts/compare_idx_route_results.py` requires the complete exact 17-ID set at both widths, rejects duplicates/unknown IDs, validates expected shapes/counts/stages/backend, and requires passing C owner/group markers. It compares structure/value signatures exactly and solutions within the declared tolerance. It independently checks recorded solutions against the known solution definitions and requires finite bounded metrics. Near-zero residuals need not be exactly equal across accumulation orders.

`tests/test_idx_route_parity.py` exercises a valid pair, 19 rejection mutations, and a near-zero residual-difference acceptance control. Rejections include missing one/all cases, duplicated/renamed IDs, wrong width/count/signature, wrong status/backend, non-finite or negative metrics, wrong solutions, and numerical output/solve execution claimed after a negative factorization. The near-zero mutation verifies that its replacement actually changes the fixture text before checking acceptance.

The [retained comparison](day7-width-comparison.json) records all cases and raw-log SHA-256 identities. It is local numerical evidence, not acceptance of an externally supplied execution/provenance bundle.

## Observed both-width results

Regular CMake and ASan+UBSan functional owners passed at idx32 and idx64: 11 framework groups each, with 14,809 assertions at idx32 and 14,813 at idx64, zero failures/skips. The four extra idx64 assertions are the pre-existing wide index-text controls.

Every positive case had identical observed solutions across widths on this host (`max_solution_delta=0`); acceptance itself allows the frozen tolerance. All 17 CSC signatures and stage outcomes agree. Representative independent numerical observations:

| Case | Nonzeros | Residual infinity norm, both widths | Scaled backward error, both widths | Forward error, both widths |
| --- | ---: | ---: | ---: | ---: |
| `dense-4` | 16 | 1.77636e-15 | 3.41607e-17 | 2.22045e-16 |
| `banded-64` | 190 | 4.26326e-14 | 7.38866e-17 | 1.42109e-14 |
| `nos4` | 594 | 1.28959e-14 | 1.33206e-16 | 5.25802e-13 |

The three non-SPD cases returned `SPARSE_ERR_NOT_SPD` (12); the rectangular case returned `SPARSE_ERR_SHAPE` (9). All completed loading/export/reconstruction, and none attempted a solve. No solution/residual guarantee is inferred from their negative outcomes.

## Registration and reproduction

- Make explicitly depends on the new corpus helper and continues to run its existing functional owner.
- The fresh CMake functional script now builds an isolated 32-bit control as well as the selected 64-bit tree, checks both configurations, runs the Python parity controls, and compares the complete result sets. Existing Linux/macOS workflow callers therefore acquire the parity check without adding workflow steps or changing CTest counts.
- `cmake -E chdir ... ctest` keeps the script's commands compatible with the maintained pre-3.20 CMake command surface. Runtime temporary files are isolated under the script's own temporary root.
- Both-width sanitizer trees use the existing ASan+UBSan flags and isolated temporary directories; leak detection is disabled on this host. No leak-detector claim follows.

```sh
# Fresh pair and automated parity check:
bash tests/test_cmake_idx_width_functional.sh

# Compare retained verbose functional-owner logs:
python3 scripts/compare_idx_route_results.py <idx32-log> <idx64-log>
python3 tests/test_idx_route_parity.py
```

## Final quality and retained identity

The required formatting, lint, and full default 32-bit Make runtime suite passed. Lint includes strict `-Werror` production compilation, clang-tidy, and cppcheck. Final reconstruction validation also passed a focused cppcheck rerun, both-width regular/sanitized runs, and the full runtime suite. `make format-check`, shell syntax validation, Python parity tests, and `git diff --check` passed.

Local diagnostic logs are retained in ignored `build/sprint231-day7-evidence/`. The initial lint failure remains as `quality-first.log`; the final passing run is `quality.log`. Fresh-build temporary trees are removed by the existing harness trap; its captured output remains available. SHA-256:

```text
cmake-32.log    c24ffb5d0a5d4a7604cf0ff90fb9df0f34a44cca3b88157872a8a730ad2b8bc4
cmake-64.log    4fa717c9caefbe4568711f849b617475f1fd2bf86d303aa2b674fb55e75a2b07
sanitize-32.log 644e2492626b2ab57fafb589ea21e8a196622e9deaa0b4349c560dafa2e82e39
sanitize-64.log ac336805f7067ed61a5c3d436e50b7e8b421a49866a0ca7ed0ac58d78dea5884
fresh-pair.log  f1168f54346fb29e61fdb401c142071e05720e8ff43c6d584487384674709c06
make-64.log     9ce0e9d65e1a9826a3c2aa437499073f18f912e1b8d07d414b01103804113b18
quality.log     e3bee521629fc09a8ce5e42930881df85e280e276c4c63be8a49ba119f9908ab
```

Final Day 7 source SHA-256 identities supplement the base revision and earlier-day implementation records:

```text
tests/test_idx_route_corpus_helpers.h     1deaf56a69f2916919af8fc66ddba5ea5028cc16c8587ebf916aa6bfbe87e83d
scripts/compare_idx_route_results.py      ff71ec9ef6716b2a2fa0ba27ec175bfe96f055f4d3fa3c21b0fde1a8cd888777
tests/test_idx_route_parity.py            7fcf429e5cb96d3fe3144f65df691b7cc74954152f558c36fffda0ce98965036
tests/test_idx_width_functional.c         e73d6365d318ce2a8f19f2bb8d2dee8b9330a286ae195f0486c44b2637d8883c
tests/test_cmake_idx_width_functional.sh  a8f2faaae550da350a9758503fbbb6d28b4cd2e3d536623429470a2ae90c76fb
```

These are local Darwin x86_64/Apple Clang 17.0.0 observations, using the regular Release, Make O2, and sanitizer settings recorded on Days 5–6. Only the focused functional owner ran at idx64; the full 64-bit runtime suite has not been run. Positive dimensions are 4–100 and negative controls are 2x2/2x3. These checks establish no practical solve beyond 32-bit dimensions, no all-algorithm support, no new hosted platform observation, and no installed-consumer acceptance. Numerical closure review and installed-consumer work remain Day 8 tasks.
