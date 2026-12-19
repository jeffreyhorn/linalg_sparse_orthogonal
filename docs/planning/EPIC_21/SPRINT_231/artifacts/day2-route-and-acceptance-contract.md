# Sprint 231 Day 2: Route and Acceptance Contract

Date: 2026-12-16. Contract ID: `s231-route-v1`. Status: specification complete; implementation and execution acceptance pending.

Source reviewed: `0c537c86642c69936241ae70c84055b84a1ee591`. Scope authority: [Sprint 231](../../PROJECT_PLAN.md#sprint-231-one-complete-64-bit-input-to-solve-route), R21-05 in the [closure tasks](../../reviews/todo-codex-2026-11-23.md), and the [Day 1 inventory](day1-route-and-index-inventory.md). This document defines the requirements for subsequent sprint work. Requirements identified as repairs below are not assertions about current implementation behavior or a claim of independent maintainer approval.

## 1. Frozen public call sequence

The selected route is `MM -> public CSC -> reconstructed matrix -> forced symbolic CSC Cholesky -> public solve`. Both in-tree tests and installed consumers must execute this same sequence:

1. Before any index-bearing call, require `sizeof(idx_t) * CHAR_BIT == SPARSE_BUILT_IDX_BITS == sparse_idx_bits()` and require that value to equal the build's requested width. A 64-bit host with 32-bit `idx_t` is not a 64-bit route pass.
2. Set `SPARSE_CHOL_DENSE_BACKEND=builtin` in the test process environment before factorization. Use the maintained platform environment mechanism; restore it if a test mutates a shared process. No external BLAS/LAPACK or Accelerate dependency is required.
3. Initialize all output pointers to NULL. Call `sparse_load_mm(&loaded, fixture_path)` and check its status before accessing the result.
4. Call `sparse_to_csc(loaded, &csc)`; compare dimensions, nonzero count, column pointers, sorted row indices, and values with independent fixture expectations. Original-state loaded matrices have identity row/column permutations.
5. Call `sparse_from_csc(csc, &working)`. Check all reconstructed values against those expectations. Free `loaded` and `csc` before factorization and clear those local pointers, so factorization cannot consume either original object accidentally. Keep the independent mathematical fixture separately.
6. Zero-initialize `sparse_cholesky_opts_t`; set `reorder=SPARSE_REORDER_NONE`, `backend=SPARSE_CHOL_BACKEND_CSC`, `used_csc_path=&used_csc`, and leave both callback fields NULL. Initialize `used_csc=-1` before the call. Call `sparse_cholesky_factor_opts(working, &opts)`.
7. A successful factor case requires both `SPARSE_OK` and `used_csc==1`. Dispatch telemetry alone does not prove completion: the public header says it can be published before a later failure.
8. Initialize `x` to finite sentinel values, retain a separate finite RHS, then call `sparse_cholesky_solve(working, b, x)`. Require `SPARSE_OK`, independent forward-error and residual acceptance, and an unchanged RHS. In-place RHS aliasing is outside this selected route.
9. Free `working` on all exits; close/remove fixture files through test-owned cleanup. No internal factor header may be required by the installed consumer.

The public factor API regenerates its private `CholCsc` using symbolic analysis; public `SparseCsc` cannot be passed directly to it. The reconstruction bridge is a required, tested data dependency, not a direct zero-copy CSC factorization claim. The internal path is `sparse_analyze -> chol_csc_from_sparse_with_analysis -> chol_csc_eliminate_supernodal -> chol_csc_writeback_to_sparse`. Subsequent triangular substitution consumes the materialized factor.

No ordering, heuristic `chol_csc_from_sparse` capacity route, optional dense backend, reusable factor lifecycle, or other solver is needed for closure. The existing heuristic converter's `INT32_MAX` limit is an explicit exclusion. The forced CSC path may use scalar columns or supernodes according to the maintained cutoff; both are exercised by the fixtures below.

## 2. Input and representation contract

### Selected accepted inputs

- Matrix Market `matrix coordinate real general` containing the complete finite real SPD matrix, and `matrix coordinate real symmetric` containing one triangle plus the diagonal. Both lower- and upper-triangle symmetric storage have selected cases.
- `matrix coordinate integer general` with exactly representable integer fixture values and `matrix coordinate pattern symmetric` for a diagonal identity fixture. These are narrow regression controls for the public loader's documented integer/pattern support, not a claim of arbitrary integer-to-double exactness.
- Positive square dimensions within `idx_t`, nonnegative declared entry count, and positive one-based coordinates bounded by the declared dimensions. File count is the number of physical records before symmetry expansion or duplicate reduction.
- Each off-diagonal symmetric record creates its mirror; a diagonal record is inserted once. Unsorted entries are allowed. Duplicate coordinates use the last value in file order; a final exact zero removes that coordinate. Opposite-triangle duplicate interactions are tested only through that deterministic expansion/order rule; ordinary symmetric fixtures supply one triangle.
- Ordinary header/comment lines and data lines are complete and bounded in the selected corpus. Parser repairs must prevent malformed/truncated data from being accepted; there is no promise to accept arbitrary-length valid records.
- Parsed values, independently built RHS values, and expected solutions are finite. Moderate fixtures use exact binary/integer data to separate index/structure defects from decimal-rounding effects.

An empty nonzero pattern with positive square dimensions may load and convert successfully but is not an SPD success case. An all-zero matrix is a factorization failure control. Complex, Hermitian, skew-symmetric, array/dense Matrix Market, non-finite numerical data, rectangular solves, arbitrary huge allocations, and nonidentity permutations are outside the accepted positive-route scope. This sprint does not silently redefine every out-of-scope parser behavior.

### Rejection classes and output guarantees

| Trigger / stage | Required status | Guaranteed checks and cleanup |
| --- | --- | --- |
| Missing fixture / actual file operation failure | `SPARSE_ERR_IO` | For a valid output parameter and filename, loader publishes NULL; no later route call. Do not conflate I/O errors with malformed text. |
| Malformed or missing metadata/coordinate token, text outside configured index range, negative metadata/count, nonpositive dimension, zero/negative/out-of-bounds coordinate, truncated record, nonsquare symmetric header | `SPARSE_ERR_PARSE` | Loader publishes NULL, closes file, frees partial triplets/matrix; retry valid input afterward. Explicit checked token-range rejection and nonpositive-dimension classification are repair targets. |
| Representable metadata but required expansion count, pointer length, element count, or byte size cannot be represented safely | `SPARSE_ERR_ALLOC` | Reject before impossible allocation or dependent buffer access; NULL output at constructor/converter boundaries. Do not convert to `SPARSE_ERR_PARSE` solely because memory arithmetic fails. |
| Finite, representable allocation request rejected by supported failure injection | `SPARSE_ERR_ALLOC` | No partially constructed object is published; cleanup and valid retry succeed. This is not an overflow classification. |
| Invalid CSC metadata/structure: negative shape/count, missing required array, invalid pointer origin/end/order, invalid/duplicate/unsorted row index | `SPARSE_ERR_BADARG` | `sparse_from_csc` publishes NULL and does not adopt or modify input arrays. Arithmetic-size validation must precede traversal where counts make storage impossible. |
| Positive CSC counts whose required storage byte size overflows | `SPARSE_ERR_ALLOC` | Reject before reading pointer/index/value arrays. Keep shape/content invalidity distinct from positive count arithmetic failure. This is a guard-repair target. |
| Rectangular general matrix reaches factorization | `SPARSE_ERR_SHAPE` | Do not call solve; clean up the working matrix. Loading/conversion may have succeeded. |
| Finite square nonsymmetric, singular-zero, or indefinite control reaches selected factorization | `SPARSE_ERR_NOT_SPD` | Do not call solve or inspect `x` as a solution. `used_csc_path` is selection telemetry only; only fresh reconstruction is used for retries. |
| Invalid factor options or an unfactored matrix passed to solve | `SPARSE_ERR_BADARG` | No accepted numerical result; test only documented output guarantees. |
| Successful factor followed by solve workspace allocation failure | `SPARSE_ERR_ALLOC` | No accepted `x`; free workspace internally, retain factor for a supported retry, require a subsequent correct solve. |
| Valid SPD route completes | `SPARSE_OK` at every stage | Widths agree; CSC structure matches; selected factor completes; finite solution passes both independent bounds; all owned resources are released. |

For NULL arguments, retain each existing public function's `SPARSE_ERR_NULL` contract; do not impose a new output-clearing guarantee when the output parameter or filename itself is invalid. Hard-error solution buffers are not numerical evidence. Factor failure is not a promise of bitwise rollback; reconstruct a fresh matrix for retry unless the specific API documents reuse. Do not invent a new direct-solver `SPARSE_ERR_NUMERIC` contract in this sprint.

Validation precedence in the new bounded negatives is: reject basic negative/invalid scalar metadata; validate positive count/byte arithmetic before allocation or traversal; validate available CSC contents; then construct/factor/solve. Arithmetic checks cannot prove arbitrary caller pointers actually designate arrays of the promised length. Tiny-buffer tests are valid only when their metadata is required to reject before traversal.

## 3. Independent positive fixtures

Fixture IDs below are normative definitions, not evidence that the route currently ran. Exact serialized file bytes and SHA-256 are bound when fixtures are implemented. No production parser, SpMV, CSC converter, or solver may generate the expected matrix/CSC/solution.

### `spd-sparse-4`

```text
A = [[6, 1, 0, 2],
     [1, 5,-1, 0],
     [0,-1, 4, 1],
     [2, 0, 1, 7]]
x* = [1,-2,3,-1]
b  = [2,-12,13,-2]
col_ptr = [0,3,6,9,12]
row_idx = [0,1,3, 0,1,2, 1,2,3, 0,2,3]
values  = [6,1,2, 1,5,-1, -1,4,1, 2,1,7]
```

All rows are strictly diagonally dominant with positive diagonal, so the symmetric matrix is SPD. Expected `nnz=12`. The general encoding has 12 records; either one-triangle symmetric encoding has 8 records. Their expanded public CSC arrays must agree exactly.

Duplicate/zero encoding of this fixture: in the general file, give `(1,2)` value 9 before its final value 1; add `(1,3)` value 2 followed by 0. The final matrix and CSC remain exactly those above. Record these as two separate semantic controls as well as their combined variant if useful.

### `spd-dense-4`

The 4x4 matrix has diagonal `[5,6,7,8]` and every off-diagonal entry 1. Use `x*=[1,-2,3,-1]`, `b=[5,-9,19,-6]`, `nnz=16`, `col_ptr=[0,4,8,12,16]`, and `row_idx=[0,1,2,3]` repeated for each column. Values for column `j` are 1 except its row-`j` diagonal. This is strictly diagonally dominant SPD. Its full lower factor pattern supports a size-four supernode at the maintained cutoff of four, complementing sparse-column coverage. Do not change that cutoff to manufacture a pass.

### `spd-tridiagonal-64`

Dimension 64; diagonal 4, adjacent off-diagonals -1, all other entries zero. `x*[i]=i+1` for zero-based `i`. Expected RHS: `b[0]=2`, `b[i]=2*(i+1)` for `1<=i<=62`, `b[63]=193`. Expected `nnz=190`; CSC column lengths are 2 at the endpoints and 3 elsewhere. Within each column rows increase and values follow the formula. This is a moderate actual 64-bit execution fixture, not a large-index capacity demonstration.

### Auxiliary cases

- `identity-pattern-4`: diagonal-only symmetric pattern file, four records, values default to 1, `x*=b=[1,-2,3,-1]`; `col_ptr=[0,1,2,3,4]`, `row_idx=[0,1,2,3]`.
- `zero-rhs`: `spd-sparse-4` with `b=x*=0`; the solution is accepted by the absolute forward bound and scaled backward bound below, without dividing by zero.
- Non-SPD controls: `diag(1,-1)`, the 2x2 zero matrix, and finite nonsymmetric `[[2,1],[0,2]]`. Rectangular control: a 2x3 general matrix with a single `(1,1)=1` entry. These have explicit factorization statuses, not solution expectations.

## 4. Numerical oracle and corruption checks

Structural counts, pointer arrays, and row indices compare exactly. Fixture integer/dyadic values compare exactly before factorization; unexpected NaN or infinity always fails. Reconstructed matrix entries compare against the frozen matrix, including absent zeros.

Compute `b=A*x*` independently from fixture constants/formulas. The small fixture RHS values above are fixed expected data and must also agree with that calculation. Accumulate verification in `long double` using the mathematical fixture; Windows may give `long double` the same precision as double, so no acceptance rule assumes extra mantissa bits.

For each finite output `x`, independently compute:

```text
r_inf = max_i |sum_j A[i,j]*x[j] - b[i]|
A_inf = max_i sum_j |A[i,j]|
x_inf = max_i |x[i]|
b_inf = max_i |b[i]|
forward_error = max_i |x[i] - x*[i]|
forward_limit = 1e-12 + 1e-10 * max_i |x*[i]|
backward_limit = 1e-12 * max(1, A_inf*x_inf + b_inf)
```

Require finite matrix/RHS/expected/output components and finite intermediate norms, sums, limits, `forward_error`, and `r_inf`. Require `forward_error <= forward_limit` and `r_inf <= backward_limit`. These absolute-plus-relative bounds accommodate cancellation and compiler accumulation-order differences near zero; no exact-zero residual assertion is permitted. The moderate, well-conditioned fixed fixtures do not require overflow-sensitive denominator arithmetic.

The oracle must reject a deliberately incorrect solution (e.g. add 0.25 to component 0), a NaN/Inf component, an altered CSC index/value, a changed terminal pointer, an unexecuted/wrong-width run, or a reported `SPARSE_OK` without completed factor/solve evidence. A wrong status is a failure even if numerical values happen to look correct. Do not compare production-generated residuals against themselves.

## 5. Bounded metadata and failure protocol

- Use small files (at most 4 KiB for text-boundary fixtures) and small actual backing arrays for all selected negatives. The later test implementation must cap input size and give focused CTest cases a 120-second timeout.
- Test `INT32_MAX`, `INT32_MAX+1`, configured `IDX_MAX`, `IDX_MAX+1`, and a 100-digit token using literal or checked host-independent text. Never compute `IDX_MAX+1` in signed `idx_t` in the test itself.
- A token above the selected `IDX_MAX` must return `SPARSE_ERR_PARSE` before allocation. For a token that fits the selected width but would request impractical storage, use the existing supported allocation failure hook at the first reachable checked allocation to stop intentionally. Its resulting `SPARSE_ERR_ALLOC` demonstrates range acceptance and allocation handling, not successful huge-matrix construction. Pair it with a valid small retry.
- Construct arithmetic-only boundary tests from checked sizes: count `SIZE_MAX/element_size + 1`, symmetry multiplication overflow where reachable, and dimension-plus-one overflow/byte overflow. Derive target-width expectations from `IDX_MAX` and `SIZE_MAX`; when a boundary cannot be represented by the API's `idx_t`, exercise the shared helper separately and mark that API case not applicable with its arithmetic reason.
- For `cols=IDX_MAX` in CSC metadata, require safe pointer-length/byte arithmetic. In 64-bit indices on a 64-bit `size_t` host, `(cols+1)*sizeof(idx_t)` is unrepresentable and must reject before inspecting the tiny pointer buffer. At 32-bit indices the same byte count can be representable; do not traverse a tiny buffer or attempt that allocation to simulate a rejection. Test the arithmetic helper or a supported pre-traversal failure instead.
- Each malformed structure test other than a proved early-size rejection supplies arrays large enough for the promised small dimensions. Public C APIs cannot detect all dishonest pointer lengths.
- Map failure injection to each actual checked allocation site. Raw `malloc/calloc` paths listed on Day 1 are not intercepted automatically; repair relevant seams or explicitly bound the coverage claim. Reset the hook before cleanup/retry. No test may depend on OS OOM, overcommit, address-space exhaustion, or allocating a matrix near the index maximum.

The [case matrix](day2-route-case-matrix.tsv) is the frozen minimum list. Each row is planned until executable evidence exists. Shared-helper-only passes do not satisfy connected numerical or installed-route cases.

## 6. Installed and hosted acceptance matrix

| Surface | Required width cells | Required proof |
| --- | --- | --- |
| Local in-tree CMake and Make | 32, 64 each | Same route corpus; separate build directories, generated/header/runtime identity, focused test discovery and execution. |
| Linux GCC and macOS Apple Clang hosted route | 32, 64 on each compiler | Named route tests, structural/numerical and bounded negatives, source SHA and effective compiler flags. Extend existing selected-index-width surface; a separate solver-family job is insufficient. |
| Linux/macOS Make static install + pkg-config | 32, 64 on each host | Fresh prefix, isolated downstream source/fixture/run directory, full route, expected flags/archive, no source-tree includes. |
| Linux/macOS CMake static install + `find_package(Sparse CONFIG)` | 32, 64 on each host | Relocated fresh prefix, imported `Sparse::sparse_lu_ortho`, full route, no build-tree discovery fallback. |
| Windows MSVC x64 CMake route | 32, 64 | Named execution under the maintained Windows CMake subset; index width is independent of x64 architecture. |
| Windows MSVC CMake static install/downstream | 32, 64 | Extend the current 32-bit general install job to actual both-width route consumers and width negatives; no Windows Make/pkg-config execution claim. |

Linux/macOS workflow owners are `.github/workflows/ci.yml` selected-index-width/package-contract surfaces and `.github/workflows/macos-ci.yml` selected-index-width/install surfaces. Windows owner is `.github/workflows/windows-ci.yml` CMake execution and `install-and-downstream` surfaces. Implementation may add clearly named jobs instead of overloading those jobs, provided discovery and evidence identify the same requirements. Job names and command selectors must be recorded when registered on Day 10.

Every installed width requires: matching consumer succeeds; explicitly opposite-width compilation fails with the intended width diagnostic; mixed header/archive widths are rejected by the maintained pre-use check before index-bearing calls; missing archive fails at link/package validation with the expected diagnostic. Maintain existing stale-tree/stamp and wrong-version regressions. A source-tree example source path is acceptable as input only if the staged build uses installed headers/target metadata exclusively and the staged fixture/run cannot fall back to repository files.

Every required matrix cell needs a named run. If a Windows cell is unavailable, report it as unverified and leave that completion requirement open; do not infer its pass from Darwin or solver-family jobs. Full C quality, reviewed CMake parity, and selected ASan/UBSan checks remain Days 13–14 requirements. Timing gates, release scope, and performance claims are unaffected by this route contract.

## 7. Evidence schema and closure rules

Each case observation must retain:

| Field group | Required fields |
| --- | --- |
| Identity | `contract_id`, `case_id`, observed source SHA, dirty-tree indicator, relevant patch hash if dirty, command, exit status, timestamp, local/hosted classification |
| Build | OS/architecture, compiler path/version, effective flags/configuration, Make/CMake, requested bits, typedef bits, generated-header bits, archive bits, static archive identity/hash |
| Fixture | Source path or staged path, byte SHA-256, format/record count, mathematical fixture ID, dimensions, final nnz, expected CSC arrays or formula |
| Result | Stage attempted, expected and actual status, execution disposition (pass/fail/not-run/not-applicable), selected backend telemetry, completed factor/solve statuses, finite checks, forward error/limit, residual/limit |
| Failure | Metadata/token, intended rejection point, helper-only versus public case, actual allocation site/hook budget where used, output ownership state, cleanup and valid retry result |
| Package | Install producer and prefix, consumer discovery command/flags, relocated location, header/archive width identities, intended negative diagnostic; N/A for in-tree cases |
| Retention | Log/artifact paths and hashes, hosted run/job/attempt URL where applicable, reason for any missing or not-applicable observation |

On failures before solve, numerical fields are not applicable, never fabricated zeros. Failure-hook counters are not a complete allocation ledger. A local or earlier-source record cannot stand in for a named hosted final-source observation. Source hashes alone do not establish that a dirty executable was built from that source.

R21-05 closes only when the selected connected 64-bit route and 32-bit controls, bounded public negatives, applicable helper boundaries, supported installed matrices, named platform observations, and required quality checks all pass with traceable evidence. Documentation must distinguish moderate 64-bit type execution from untested dimensions beyond 32-bit range and the excluded algorithms/backends. This Day 2 specification alone closes none of those execution gates.

## 8. Specification verification performed on Day 2

- Checked all 38 TSV case IDs are unique, fields are populated, widths are valid, categories cover the stated acceptance classes, and every row is marked `planned`.
- Independently verified the specified sparse CSC arrays by enumerating the mathematical matrix by column.
- Verified all three SPD matrices and their RHS definitions with Python integer/rational arithmetic, without calling library routines. Exact LDL diagonal pivots are `[6,29/6,110/29,669/110]` for `spd-sparse-4` and `[5,29/5,194/29,739/97]` for `spd-dense-4`, all positive. The tridiagonal fixture has 190 nonzeros and positive exact LDL pivots; its final RHS entry is 193.
- Checked the relative references to Epic scope, R21-05 tasks, Day 1 inventory, and the case matrix resolve.
- Reviewed the contract against public loader/CSC/factor/solve declarations and implementations. In particular, backend telemetry is qualified by completion status, reconstruction ownership is explicit, and direct-solver hard errors do not inherit iterative-solver numerical-result guarantees.

Only planning artifacts and notes changed. No C quality rerun or new hosted/package run is claimed. The Day 1 component results remain the baseline until later executable cases establish this contract.
