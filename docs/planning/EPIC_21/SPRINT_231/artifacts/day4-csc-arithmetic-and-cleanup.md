# Sprint 231 Day 4: CSC Arithmetic, Validation, and Cleanup

Date: 2026-12-16. Base source: `0c537c86642c69936241ae70c84055b84a1ee591` plus the uncommitted Sprint 231 changes. Day 3 parser repairs are retained. This artifact closes the Day 4 work; subsequent Day 5 tests additionally exercise the same implementation.

## Repairs and executable ownership

| Audited boundary | Change / existing proof | Regression owner |
| --- | --- | --- |
| Public CSC pointer length | Convert nonnegative `cols` to `size_t`, check addition of one, then check index-array bytes before allocating. No signed `cols+1` allocation expression remains on this route. | `test_s231_csc_storage_bounds` |
| Public CSC index/value storage | Preflight both nonzero byte counts; allocate zeroed shell and each array through checked helpers; preserve at-least-one index/value element for an empty matrix. | Storage bounds; `test_s231_csc_partial_allocation_cleanup` |
| Export scatter/write count | Require `pos < nnz` and row within bounds before writing; require final `pos == nnz`. Inconsistent internal counts cannot silently underfill/overrun the result. | `test_s231_csc_export_count_guards` |
| Public reconstruction prevalidation | Reject negative/basic invalid structure as BADARG; reject impossible pointer/index/value and required matrix-shell array bytes as ALLOC before traversing arrays. | Storage bounds; `test_s231_csc_invalid_pointer_and_rows` |
| CSC pointer validation | Check adjacent pointers using `j < cols` and `j+1`; origin zero plus monotonicity proves nonnegative entries. Avoid incrementing a signed `j` past `IDX_MAX` in a `j <= cols` loop. | Existing diagnostic constructor tests plus new pointer cases |
| Empty-column row-order loop | Iterate from the column start and compare with the previous row only after the first element. Do not compute `col_ptr[j]+1` for an empty terminal column. | Existing empty-column roundtrips and new structure cases |
| Factor CSC allocation | Checked conversion/addition/byte products for `n+1`, index capacity, and value capacity before allocation; zeroed shell and three arrays use checked helpers. | `test_s231_chol_storage_bounds`, `test_s231_chol_partial_allocation_cleanup` |
| Factor growth | Check capacity byte sizes and allocate both replacements before committing. Free first replacement if the second fails; old arrays/capacity remain usable. | `test_s231_chol_growth_failure_atomicity` |
| Symbolic factor pointer copy | Compute checked pointer-byte count before allocation/copy and reuse it for `memcpy`; no signed `n+1` copy expression. Factor allocation validates predicted row/value bytes before their copy. | Large symbolic boundary rejection plus existing symbolic conversion/factor tests |
| Public solve workspace | Replace raw `n*sizeof(double)` allocations with checked index-array helpers. Any later copy uses the same already-validated length. | Existing solve/dispatch tests; Day 5 adds allocation rejection and same-factor retry |

`src/sparse_csr.c`, `src/sparse_chol_csc.c`, and `src/sparse_cholesky.c` own the repairs. Public CSC documentation now distinguishes impossible storage from malformed contents and states the caller's obligation to supply the declared representable array lengths. No public layout or signature changes.

## Bounded negatives and ownership checks

- At idx64 on the maintained 64-bit hosts, synthetic `cols=IDX_MAX` CSC metadata cannot represent its pointer-array byte size. Tiny backing arrays therefore safely test early ALLOC rejection. Independently test impossible row-shell and nonzero-array storage, plus impossible factor dimension/capacity and symbolic pointer copy. No impossible array is read.
- At idx32 on these hosts, `IDX_MAX+1` pointer elements are representable in `size_t`; the tests stop at the small checked object allocation with a failure hook. They do not request the huge pointer array or assert that index width alone makes its bytes impossible.
- Small, fully backed malformed CSC arrays cover bad pointer origin, decreasing pointers, terminal-count disagreement, negative/oversized pointers, negative/out-of-range rows, unsorted rows, and duplicates. Input contents stay caller-owned and unchanged.
- Failure budgets 0–3 cover the CSC export shell and each of three arrays. Failure budgets 0–5 cover the six checked reconstructed-matrix shell arrays. A valid export/reconstruction after the failures checks recovery.
- Factor allocation budgets 0–3 cover shell/pointers/indices/values. Growth budgets 0–1 cover the first and second replacement allocations; failure preserves original buffer identities, capacity, and values, then a retry succeeds. Buffer identity is checked only on failure, before successful growth frees the originals.

Make records both new helper headers as explicit prerequisites of their C owner; CMake retains the existing executable names and applies 120-second timeouts. There is no CTest count or workflow inventory change.

## Remaining route arithmetic: audit reasoning

- Matrix shell/tail allocations and parser triplets use checked helpers. Parsed expanded entries convert back to `idx_t` before matrix construction. Reconstruction inserts validated unique rows in each column, so its stored entry count cannot exceed validated `nnz`.
- In `src/sparse_etree.c`, symbolic pointer length is checked in `size_t`; prefix sums use checked addition and checked conversion back to `idx_t`; row-index allocation validates bytes. Marker uniqueness bounds temporary row sets by `n`, and off-diagonal counts by `n-1`, so adding the diagonal does not exceed `n` on the selected valid-matrix route.
- In the selected symbolic converter, checked `(n+1)*sizeof(idx_t)` also proves any preceding inverse-permutation `n*sizeof(idx_t)` request fits. No reorder is requested by the frozen route. Scatter offsets search within validated symbolic column endpoints; actual factor capacity is checked before copying its row pattern.
- Factor workspace guards index/double bytes before allocating its row-sized arrays. Supernode panel code already checks positive dimensions, row-map bytes, cell multiplication, and double bytes before allocation. The selected built-in dense kernels use index-sized dimensions; no external `int` narrowing is introduced.
- Full symbolic pattern slots bound the selected scalar gather writes; they do not require heuristic column shifts. Factor materialization uses checked matrix-shell allocations and at most the validated stored pattern's entries. The solve's vector allocation is now explicitly checked.

These arguments assume valid matrices and internally generated symbolic patterns. They do not validate arbitrary forged private analysis/factor structures. CSR export/reconstruction, heuristic CSC conversion/column-shift limits, optional dense backends, reordering, and huge practical solves are excluded from this Day 4 closure.

## Verification

Initial Day 4 focused CTest execution passed all three owner executables at both widths:

| Owner | idx32 | idx64 |
| --- | --- | --- |
| `test_sparse_io` | 29 groups, 1,077 assertions | Same |
| `test_csr` | 23 groups, 657 assertions | 23 groups, 665 assertions |
| `test_chol_csc` | 95 groups, 20,880 assertions | 95 groups, 20,884 assertions |

ASan+UBSan builds used `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all`. The first simultaneous runs shared the existing test framework's temporary-file names and failed I/O assertions through file interference; they reported no sanitizer memory/UB finding. Repeating with distinct `TMPDIR` directories passed all three owners at both widths. Subsequent cross-width verification uses separate temporary directories. `ASAN_OPTIONS=detect_leaks=0` was set on this macOS host; these runs establish no detected invalid access/UB, not a leak-detector proof.

The final combined Day 4/5 source, logs, and required quality results are recorded in the [Day 5 artifact](day5-failure-closure-and-oracle-seed.md). The connected numerical route and installed consumers remain later-day work.
