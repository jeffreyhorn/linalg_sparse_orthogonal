# Sprint 231 Day 12: Native Windows Subset and Platform Reconciliation

Date: 2026-12-16, America/Chicago; hosted jobs completed on 2026-12-17 UTC.
Accepted selected-route source: `7b8ff8c5c0325ef5db6c7eab0a53afca1032d401`.

**Result:** Native Windows/MSVC executes the connected input-to-solve route and
installed static CMake consumer at both index widths. Refreshed Linux/GCC and
macOS/Apple Clang selected jobs pass at the same source. Downloaded receipts,
source identities, ZIP digests, actual compiler configurations, numerical output
and package rejection/recovery checks agree. This completes Day 12's maintained
subset, not final Sprint 231 or R21-05 acceptance.

## Native implementation and platform repairs

`c7959ef9` publishes the completed Day 11 records and adds a dedicated
`windows-2022` selected-route job. `tests/test_windows_idx_route.py` builds two
isolated Visual Studio 17 2022 x64 Release trees, explicitly selecting idx32 and
idx64. Each builds and executes `test_idx_width_functional`, `test_sparse_io`,
`test_csr`, and `test_chol_csc`. Actual typedef/header/archive witnesses and the
Release project definitions must match the requested width; discovery alone
does not qualify as execution. Existing CTest names and the 69-test inventory
remain unchanged.

The driver uses argument arrays, per-width TEMP/TMP/TMPDIR directories and
`s231 windows route` / `input fixture.mtx` paths containing spaces. Processes
finish before archives/configurations are moved, restored or inventoried.
Successful recovery and the final repeated solve establish that the tested
Windows file lifetimes permit those operations. Portable malformed metadata,
text/index boundaries, size arithmetic, CSC storage/count checks, factor growth
and allocation-failure recovery execute in the three maintained bounds owners.
No change to production C, public headers or numerical tolerances was needed.

The standalone installed test project adds opt-in ABI probes and an opt-in
foreign-archive hook for negative testing. Native results require `sizeof(long)`
= 4 and `sizeof(size_t)` = 8, explicitly exercising LLP64 rather than inferring
index width from host architecture. Package headers supply the selected width;
the consumer checks the linked archive's runtime width before index-bearing use.

The first native job, `153964509962` in run `49951574303`, passed the idx32 route,
ABI probe, initial installed solve and opposite-width compile rejection, then
stopped: MSVC emitted LNK1181 for the deliberately missing archive, while the
harness recognized only LNK1104 or a CMake missing-file diagnostic. This was a
harness classification failure. Its partial ZIP `17068778927` is retained with
digest `7017ee1b6a46a958159e6b3e198f416bf71d7cc00553b2059b245011891540eb`;
it does not establish a completed width matrix.

`7b8ff8c5` qualifies LNK1181 against the expected library filename and adds
controls rejecting unrelated compiler/library errors. It also registers the
route receipts with the existing PowerShell artifact-ownership guard. The
allowance requires this exact job, runner, source checkout, invocation,
20-minute timeout, artifact name, single receipt directory and fail-closed
upload. Broad/extra paths, softened conditions, unowned uploads and report
freshness commands still reject. Native PowerShell parsing now covers 12 owned
snippets. Canonical Git line endings are preserved before checkout so source
hashes compare to Git blobs; generated native logs/cache files retain CRLF.

## Exact-source execution matrix

| Surface | Functional corpus at each width | Bounds at each width | Installed surface | Result |
| --- | --- | --- | --- | --- |
| Windows Server 2022 x64, MSVC 19.44.35230.0, CMake 3.31.6 | 13 positive + four qualified factor/shape failures | All 11 named groups in I/O, CSR/CSC and CSC Cholesky owners | CMake static package and imported target at idx32/idx64; 10 package rejections | PASS |
| Linux x86_64, GCC 15.2.0 | Same 17-case matrix | Same 11 named groups | Make/pkg-config and CMake/imported target at both widths; supplemental CMake/pkg-config; 24 rejections + two cache recoveries | PASS |
| macOS arm64, Apple Clang 21.0.0 | Same 17-case matrix | Same 11 named groups | Same Unix installed matrix | PASS |

Each Windows width completes an initial and restored installed solve, then
requires opposite-width compilation, missing archive validation, missing archive
linking, missing package configuration and foreign-archive pre-use rejection.
Both package inventories recover exactly. The final installed metrics are
residual `3.552713678800501e-15`, forward error `8.881784197001252e-16`, and scaled
backward error `8.26212483441977e-17` at both widths. Both archived MSBuild Release
configurations show `stdc11`, `MaxSpeed`, `NDEBUG`, and the selected width.

Windows `sparse.pc` is inspected as package metadata only. No Make or pkg-config
executable runs in the native driver. The selected static archive, public headers
and imported target constitute the maintained Windows packaging surface here.

## Hosted jobs and downloaded artifacts

| Surface | Run / attempt | Job | Artifact |
| --- | --- | --- | --- |
| Windows route | [49953098882 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098882) | [153969583071](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098882/job/153969583071) | `17069594236` |
| Native PowerShell ownership/AST | Same run | [153969582964](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098882/job/153969582964) | Job metadata/log; 12 snippets pass |
| Linux selected route | [49953098926 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098926) | [153969583242](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098926/job/153969583242) | `17070775731` |
| macOS selected route | [49953098936 / 1](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098936) | [153969583365](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/49953098936/job/153969583365) | `17069084899` |

Downloaded ZIP SHA-256 values match authenticated GitHub metadata:

```text
Windows 6d5ac065ef93a6b0871d3c99f27132b20b78c82278dd7a4d4adc1865317f1e89
Linux   11f4a2b00c4aaef5092157a41f067594050a35877819126bc92e4f0e00332d20
macOS   4179e6d81d5caf76ef5b2df0b900998d65b2ea5fed44dc114673e45015166cf1
```

The Windows ZIP has 245 regular receipts; each Unix ZIP has 268. All three name
the same clean tested source. Complete source/consumer/fixture hash inventories
match its Git blobs. The audit checks required step success, run/attempt/source,
artifact identity/digest, safe members, actual width definitions, native ABI
caches, installed observations/inventories, all 17 cases and all 11 named bounds.
Individual receipt hashes are retained in the audit JSON files.

Raw downloads and authenticated metadata/logs are in ignored
`build/sprint231-day12-hosted/7b8ff8c5/{windows,linux,macos}/`. Hosted artifacts have
14-day retention; these compact records are not permanent release archives.

## Numerical reconciliation and audit controls

The [Windows audit](day12-audit-windows-receipts.py) and existing
[Unix audit](day11-audit-hosted-receipts.py) inspect receipts without executing
archive contents. Independent 70-digit decimal accumulation of the frozen input
matrices accepts all 26 printed positive functional solutions on each host.
Both widths have identical canonical structures/statuses across all hosts.
For each width, maximum solution differences occur in `nos4`:

| Comparison | Maximum absolute solution difference |
| --- | --- |
| Linux / macOS | `1.6200374375330284e-12` |
| Linux / Windows | `1.8474111129762605e-13` |
| macOS / Windows | `1.7053025658242404e-12` |

All are below the unchanged `1e-12 + 1e-10*100` bound. No bitwise floating-point
equivalence requirement or tolerance relaxation was introduced.

Five Windows audit mutations reject: a missing width/check pair, an LP64 ABI
claim, a nonfinite installed metric, a missing required bounds group, and a wrong
expected source. Each mutated ZIP and artifact digest was recomputed, so digest
agreement cannot bypass these semantic checks. Results are in the
[platform reconciliation](day12-platform-reconciliation.json), alongside every
pairwise case comparison. The platform-specific
[Windows](day12-windows-hosted-audit.json),
[Linux](day12-linux-hosted-audit.json), and
[macOS](day12-macos-hosted-audit.json) audits retain commands/configuration and
receipt hashes.

Reproduce the Windows audit from the matching checkout and downloaded metadata:

```sh
python3 docs/planning/EPIC_21/SPRINT_231/artifacts/day12-audit-windows-receipts.py \
  build/sprint231-day12-hosted/7b8ff8c5/windows \
  --source 7b8ff8c5c0325ef5db6c7eab0a53afca1032d401 \
  --output /tmp/s231-windows-audit.json
```

Use the Day 11 auditor with the same source and the Linux/macOS directories to
reproduce their refreshed audits. External decimal recomputation covers printed
functional vectors. Installed consumers check their vectors in the source-bound
job but print only metrics. Compact receipts omit actual library/executable
bytes; recorded binary hashes are inventory evidence, not independent binary
content verification or human approval.

## Quality, scope and next steps

Seven native-harness regression groups pass normally and under `-O`.
Registration and PowerShell ownership/transport controls pass. All six structured
workflow suites and the local-only guard pass; the affected inventories now
contain 168 policy inputs and 15 uploads. Existing Windows Cholesky/QR mutation
controls remain scoped to their original owned jobs. Local CMake installed tests
at both widths and test-project ABI/foreign-archive hooks also pass; local LP64
results were not substituted for native LLP64 proof.

Production C, headers, C regression sources and the installed consumer C remain
byte-identical to Day 11's quality-checked `dca752f7`. Full C quality was not
rerun for these Python/YAML/test-project/documentation changes. Nevertheless,
all three affected selected hosted jobs were refreshed on `7b8ff8c5`. Subsequent
changes to sources, build wiring, fixture/oracle logic or consumer code require
the affected evidence to be refreshed. This report's documentation/audit additions
are outside that hosted checkpoint and do not manufacture a later tested SHA.

Days 13–14 still own quality/sanitizer verification and final-source reconciliation
and closure. Draft PR #256 stays a draft. This report claims no Windows Make or
pkg-config execution parity, shared-library ABI, alternative input formats,
all-algorithm 64-bit certification, practical dimensions above 32-bit capacity,
speed improvement, merge approval or release readiness. Positive fixtures remain
moderate (4–100); bounded representability negatives do not prove huge allocation
capacity.
