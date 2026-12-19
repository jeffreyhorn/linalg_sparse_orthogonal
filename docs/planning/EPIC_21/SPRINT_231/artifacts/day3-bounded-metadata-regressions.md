# Sprint 231 Day 3: Bounded Parser and Metadata Regressions

Date: 2026-12-16. Base source: `0c537c86642c69936241ae70c84055b84a1ee591`. The working tree includes the Day 3 source/test changes; results are not attributed to the unchanged base executable.

## Implementation and registration

`tests/test_mm_metadata_helpers.h`, included and registered by `tests/test_sparse_io.c`, adds three test groups to the maintained I/O executable:

1. `test_s231_mm_malformed_metadata`: malformed and missing dimension/count tokens; negative dimensions/counts and zero dimensions; truncated data; zero/negative/out-of-shape coordinates; lexical suffixes; rectangular symmetric metadata; header/comment-only input; overlong coordinate token.
2. `test_s231_mm_index_text_boundaries`: `2147483647`, `2147483648`, `9223372036854775807`, `9223372036854775808`, and a 100-digit token in each dimension, entry count, and each coordinate position.
3. `test_s231_mm_size_arithmetic`: checked addition, multiplication, index/value array byte products, size-to-index representability, and symmetric triplet-capacity/storage rejection.

All files are generated in the existing test temporary directory and limited to 4 KiB. There are 49 negative load attempts across these groups, each followed by a valid 1x1 retry. Retry input uses leading zeros and explicit plus signs to preserve those accepted decimal token forms. Matrix output is initialized to a real sentinel object; tests require NULL publication on error, free both owned objects appropriately, close files, remove files, reset hooks, and independently verify the retry's dimensions/count/value.

Make explicitly depends on the helper header and compiles the I/O source as the translation unit. CMake retains the existing test name and applies a 120-second timeout. No new CTest executable/count or workflow-inventory change is necessary: existing Make `test` and CTest execution already call this owner.

## Bounded allocation strategy

| Case | Bound / witness |
| --- | --- |
| Malformed small metadata/coordinate | Backing files/arrays are tiny; metadata is at most 1x1 except the 2x3 symmetry control. No hook needed. |
| Oversized dimensions with zero entries | Arm the shared checked-allocation hook before loading. Only the fixed-size raw matrix shell can precede a checked array allocation. No enormous row/column array is allocated. |
| Oversized entry count | Arm the first checked allocation; triplet byte overflow must reject before allocation, otherwise the triplet hook stops the request. |
| Coordinate boundary | Declare a 1x1 matrix and one entry; coordinates reject before building a matrix. Only one triplet is allocated. |
| `IDX_MAX+1` or 100-digit metadata | Parse rejection must leave the armed hook untouched, demonstrating no checked allocation was attempted. |
| Symmetric declared `INT64_MAX` entries | In 64-bit mode, expansion capacity/bytes reject before the hook; in 32-bit mode, the token is already outside index range. Neither attempts a giant allocation. |
| Helper boundaries | Pure checked arithmetic at `SIZE_MAX`, `SIZE_MAX/2+1`, and byte-count limits. `IDX_MAX+1` is built in checked unsigned size arithmetic only where representable. |

A one-byte checked allocation after the loader observes whether the failure hook was consumed: the hook resets after firing, so probe success means an earlier checked allocation consumed it; probe failure means it remained armed. The probe is freed and the hook reset before assertions/cleanup/retry. This observes one specific hook, not total allocation attempts or raw allocator coverage. Shape/count byte-limit expectations account for actual element sizes; column-only huge dimensions can reach the small row-header allocation first.

No tiny synthetic CSC buffer is traversed, no host memory exhaustion is used, and no test attempts to construct a matrix near the index maximum. Public CSC boundary cases remain Day 4 work. Arithmetic-helper coverage does not establish that all route allocation expressions already use those helpers.

## Baseline discrepancies before repair

The first corpus revision ran against unchanged production code at both widths. The original I/O tests passed. New test outcomes:

| Observation | 32-bit | 64-bit | Classification |
| --- | --- | --- | --- |
| `0 1 0` and `1 0 0` dimensions | `SPARSE_ERR_ALLOC` | `SPARSE_ERR_ALLOC` | Contract requires `SPARSE_ERR_PARSE` for invalid dimensions. |
| Metadata `9223372036854775808` and 100-digit tokens | Observed parse rejection on this compiler/runtime | Reached allocation/byte rejection (`SPARSE_ERR_ALLOC`) | Direct scanf conversion did not implement a portable checked index-range contract. The observed 32-bit result does not prove safety. |
| Representable `INT64_MAX` row dimension | N/A as a representable 32-bit index | Byte guard rejected without firing hook | Existing guard, not a production defect. Initial harness expected hook consumption; corrected expectation derives the first array's byte representability. |
| Representable huge column dimension | Hook stops the small row-header allocation first | Same | Expected bounded allocation handling; no claim of allocating or accepting the huge matrix. |

The first diagnostic runs reported one failed new group at 32 bits and two at 64 bits. Those logs include the initial harness hook-expectation error described above. They are a discovery record, not the final acceptance result. Header/comment-only and overlong-token cases were added after that initial observation and have no claimed before-repair result.

## Small parser repair brought forward from Day 4

To retain passing executable regressions, the demonstrated parser corrections were implemented during Day 3:

- Metadata and coordinate indices now use checked decimal accumulation bounded by `IDX_MAX` before every multiply/add, followed by a safe cast. Integer overflow is not delegated to `scanf`.
- Coordinate tokens are read into a bounded buffer while consuming their full token. Oversized tokens reject instead of being partially interpreted as subsequent fields. Value parsing remains the existing scalar parser.
- Nonpositive dimensions reject as parse errors, and missing dimensions after a header/comments reject explicitly rather than reusing an earlier line.
- Actual input stream errors preserve `SPARSE_ERR_IO`/errno handling. Public documentation distinguishes index-token parse failure from representable storage-size/allocation failure.

The public ABI is unchanged. This is the parser portion of the planned Day 4 repair; CSC export/reconstruction/factor arithmetic has not been repaired or declared safe by this work.

## Verification record

The updated I/O executable has 29 test groups and 1,077 assertions at each width, with zero failures/skips. All five selected CTest executables (`test_idx_width`, `test_idx_width_functional`, `test_sparse_io`, `test_csr`, `test_chol_csc`) pass at both widths. CTest confirms the I/O timeout is 120 seconds. Width identity remains 32/32/32 and 64/64/64 for typedef/header/archive respectively.

The Day 1 build trees were incrementally rebuilt against the dirty Day 3 source. Reproduce after configuration with:

```sh
for width in 32 64; do
    cmake --build "build/sprint231-day1-cmake-$width" \
        --target test_idx_width test_idx_width_functional test_sparse_io test_csr test_chol_csc \
        --parallel 2
    (cd "build/sprint231-day1-cmake-$width" && \
        ctest -V -R '^(test_idx_width|test_idx_width_functional|test_sparse_io|test_csr|test_chol_csc)$')
done
```

Dirty source SHA-256 identities:

```text
src/sparse_matrix_io.c
69fba6de8bde34f66ba17efeef0731b7c14367738bbacdf13dc3d270286b1b24
tests/test_mm_metadata_helpers.h
f2131aeabfe1a61f281dad2bdc439f80990c0d915ef64c18542b1ce7dfa8739e
```

Local diagnostic logs are retained in ignored `build/sprint231-day3-evidence/`. They are not committed hosted evidence. SHA-256:

```text
before-32.log 558b8c6e410a69034f003d93d7cdec0822726b7373154c9e3e372e042086c74b
before-64.log 9c720491933a886909d494f45cb69698e733223839bb4b899d1bf0e151002999
ctest-32.log  b117f1eae35c9093b4971422edc703ec4f9ef2820cdfbee31dea0536f06e2640
ctest-64.log  7540684c9ca28d37c019dff05f1890bdd0167eaa0faed04d4a6c79c0a9078959
```

The required `make format && make lint && make test` sequence completed with exit status 0. Lint included the strict `-Werror` compilation, clang-tidy, and cppcheck; the full default 32-bit Make runtime suite ended with `All tests passed.` The retained `quality.log` SHA-256 is `c572408562185fe784204952239392d1dda83312bffbce63f7702cbd1e14bccb`. `git diff --check` also passed.

No installed-consumer, new hosted, sanitizer, or full connected numerical-route acceptance is claimed by Day 3. The full 64-bit runtime suite was not run; its selected CTest baseline passed as recorded above.
