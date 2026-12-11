# Day 14 Final Verification and Handoff

## Accepted source identity

Sprint 229 closes on source commit
`df7c1e77794afd1ab38b6416c2c14a97369213d5` with Git tree
`5533847f84c507a970b20c5300e0eabeee603efc`. The commit contains the complete
CG implementation, independent contract corpus, focused registration, hosted
workflow gates, public API documentation, and Day 13 quality evidence. It was
pushed to `sprint-229` and is the exact head evaluated by the six focused jobs
below.

This packet and the Day 14 working-note update are evidence-only follow-up
documents. They do not change source, tests, build registration, workflow
behavior, fixtures, tolerances, or public API declarations.

## Final hosted compiler and index-width matrix

Each accepted log independently shows:

1. checkout and explicit source verification at `df7c1e77`;
2. the intended compiler identity and `SPARSE_IDX_BITS` value;
3. discovery of exactly `cg_contract_iterative`, `cg_contract_block`, and
   `cg_contract_threads` with `Total Tests: 3`; and
4. execution result `3/3` with no failed test.

| Platform/compiler | Width | Run/job | Compiler identity | Log SHA-256 | Verdict |
| --- | ---: | --- | --- | --- | --- |
| Linux GCC | 32 | [48429399611/148751629107](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399611/job/148751629107) | Ubuntu GCC 15.2.0 | `5acdb1119fa17cc7714c08a5eaf9c69b7bee945ca8a101bd10b2ea79a26db544` | Exact head; exactly 3 aliases; 3/3 pass |
| Linux GCC | 64 | [48429399611/148751629437](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399611/job/148751629437) | Ubuntu GCC 15.2.0 | `4f74dbf18c1edead18a37fa6cacfcc8de1058072af1637e9345cce86f1fb25d5` | Exact head; exactly 3 aliases; 3/3 pass |
| macOS Apple Clang | 32 | [48429399623/148751629762](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399623/job/148751629762) | Apple Clang 21.0.0 | `4a7b01ba4714fda46ac2871b8a0c7efc95148ddb00186a6e21449e6aa23e84a9` | Exact head; exactly 3 aliases; 3/3 pass |
| macOS Apple Clang | 64 | [48429399623/148751629623](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399623/job/148751629623) | Apple Clang 21.0.0 | `8857733408bbb7363382c2866cce2075427020f7b3265e0590185418b36c79c8` | Exact head; exactly 3 aliases; 3/3 pass |
| Windows MSVC x64 Release | 32 | [48429399652/148751629805](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399652/job/148751629805) | MSVC 19.44.35230.0 | `055413b604473e67edfd78cb45a8616103884b713687f3a5315dd77e0c47d939` | Exact head; exactly 3 aliases; 3/3 pass |
| Windows MSVC x64 Release | 64 | [48429399652/148751629767](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/48429399652/job/148751629767) | MSVC 19.44.35230.0 | `878daefdca49c07069161f990fe0ba0f8012503f54250636e1f549a550424fd0` | Exact head; exactly 3 aliases; 3/3 pass |

The logs were obtained from the completed-job log endpoint and hashed with
SHA-256. No superseded run, mixed source revision, aggregate-only test count, or
platform-specific expectation is used for acceptance.

## Final local quality closure

The final source tree was clean before the Day 14 evidence documents were
written. Day 14 reran the complete clean non-instrumented sequence:

```text
make clean
make format
make lint
make test
make docs-check
make cg-contract-gate
make iterative-allocation-failure-gate
make quality-review-cmake
```

Every command passed. The reviewed CMake path performed a clean configure and
build, discovered the explicit Make/CTest parity inventory, and passed 66/66
tests, including all three focused aliases. The direct Make suite, strict
`-Werror` compile, clang-tidy, cppcheck, Doxygen coverage, focused owner suites,
and iterative allocation-failure gate all passed.

The same source tree had already passed the Day 13 maintained sanitizer and
index-width closure before it was committed without further file changes:

- `make sanitize`: all maintained tests passed under UndefinedBehaviorSanitizer;
- `make asan`: all maintained tests passed under AddressSanitizer;
- `make tsan`: all maintained tests passed under ThreadSanitizer;
- full 32-bit reviewed CMake path: 66/66 passed; and
- independent full 64-bit CMake build and CTest: 66/66 passed.

The Day 14 hosted rerun independently reconfirmed the focused 32- and 64-bit
contract surface on Linux, macOS, and Windows at the committed head.

## Status-qualified contract review

The final review rechecked assertions against the published boundary:

- `SPARSE_OK` and `SPARSE_ERR_NOT_CONVERGED` receive final true-residual
  verification and complete normal-terminal result publication;
- selected computed numeric failures promise `converged = 0`, a NaN residual,
  and retained completed-work counts only where documented;
- finite negative preconditioned products are invalid preconditioners, while
  finite zero/tolerance-zero recurrence products are algorithmic breakdowns;
- validation, allocation, cancellation, and propagated callback errors retain
  only their explicit caller-ownership and handle-recovery guarantees;
- scalar iteration counts are completed x/r updates, and block counts are
  productive shared updates;
- callback and progress events are pre-update, while history samples are
  post-update and bounded by caller capacity; and
- reusable handles are sequential-use objects; independent handles and
  caller-owned contexts are the supported concurrent model.

No test relies on zeroed or meaningful residual/result fields after a generic
hard error. No claim is extended to GMRES, MINRES, BiCGSTAB, or another Krylov
family.

## Changed-contract summary

Sprint 229 now provides one coherent CG contract across assembled one-shot,
reusable-handle, matrix-free, and block entry points:

- convergence is checked before unused recurrence work at initial and
  post-update boundaries;
- iteration, callback, progress, and history accounting use one explicit
  completed-update model;
- normal terminals perform final true-residual verification;
- preconditioner and recurrence failures retain distinct invalid-input,
  breakdown, numeric, and propagated-error classifications;
- block CG preserves useful per-column solutions while publishing documented
  aggregate state; and
- prepared, underprepared, grown, interrupted, and reused handles have tested
  allocation and recovery behavior.

The public ABI, caller ownership, matrix ownership, and default option layout
remain unchanged.

## Known limits

- The hosted matrix covers Ubuntu GCC, hosted Apple Clang, and Windows x64 MSVC
  Release at the two supported index widths. It does not claim Windows ARM,
  Windows Makefile parity, other Unix compilers, or shared-handle concurrency.
- Existing nonfatal CMake `-Wdouble-promotion` diagnostics remain separate from
  the passing maintained strict Make lint policy.
- The contract and focused aliases are CG-specific. Other iterative families
  retain their own documented and tested behavior.
- Repository-wide unrelated workflow checks are not promoted by this focused
  packet; only the named six cells and recorded local commands are accepted.

## Rollback and maintenance notes

If the CG repairs must be reverted, revert the Sprint 229 implementation and
oracle changes together. Do not retain the focused aliases or public contract
text against an older implementation. After any CG source, public declaration,
focused test, CMake registration, or hosted-gate change, rerun
`make cg-contract-gate`, both index-width CTest surfaces, and all six hosted
focused cells at one exact source head.

## Closeout decision

All frozen Sprint 229 acceptance conditions are satisfied at exact source head
`df7c1e77794afd1ab38b6416c2c14a97369213d5`. The independent corpus, lifecycle
and failure checks, sanitizers, full local quality paths, both index widths, and
six hosted compiler cells pass without weakening a fixture, tolerance, or
status-qualified guarantee. Sprint 229 is ready for retrospective preparation.

## Post-closeout PR-head guard correction

The first complete PR-head run found two registration-adjacent ownership guards
that the focused compiler matrix did not execute. The Windows PowerShell
validator still pinned the reviewed CTest inventory to 63 instead of 66 after
the three CG aliases were registered. In addition, the selected-Cholesky
wrong-source mutation replaced the first matching checkout in the whole Windows
workflow; the newly earlier CG job consumed that mutation, so the intended
selected job remained valid.

The closeout updates the validator and its regression to 66 and scopes the
selected-Cholesky mutation to the selected job block. The selected-comparison
workflow suite, Windows PowerShell validator suite, and local structural
validator all pass. These changes affect CI ownership checks only; they do not
change CG source, public declarations, numerical expectations, fixtures,
tolerances, focused registration, or the accepted six-job evidence above.
