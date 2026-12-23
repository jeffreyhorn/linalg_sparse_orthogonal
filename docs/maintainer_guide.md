# Maintainer Guide

This guide is the maintainer-facing policy home for repository-wide quality
contract interpretation, documentation ownership, and a few stable norms that
should not keep getting re-explained inside `README.md`, tutorial prose, or
public headers.

It is intentionally narrower than a full developer handbook. It explains how
to read the maintained command surfaces and where policy lives. It does not
replace the executable truth in `Makefile`, scripts, CI workflows, or API-local
header contracts.

## Audience

This document is for:

- maintainers
- high-context contributors doing repo-wide cleanup
- reviewers evaluating quality-contract or documentation-ownership claims

This document is not the primary entry point for:

- first-time library users
- API consumers learning one solver
- benchmark/example users looking for command syntax

Those audiences should start with:

- [README](../README.md)
- [tutorial](tutorial.md)
- [benchmarks/README](../benchmarks/README.md)
- [examples/README](../examples/README.md)
- [INSTALL support/readiness matrix](../INSTALL.md#support-readiness-matrix)
  for current user-facing support status

## Authoritative Surfaces

Repository policy and executable truth are not the same thing.

Executable truth stays with:

- `Makefile`
- `scripts/deadcode_workflow.sh`
- `scripts/deadcode_report.py`
- CI workflows under `.github/workflows/`
- public headers for API-local call-site caveats
- `tests/test_framework.h` for live opt-in test wrapper semantics

This guide owns:

- how to interpret those surfaces
- which surface is authoritative for which kind of claim
- where maintainer-only policy should live instead of spreading through README

Command-detail boundary:

- keep wrapper expansion, rerun guidance, build-tree paths, and other
  executable command detail in `Makefile`
- keep dead-code workflow execution detail in `Makefile`,
  `scripts/deadcode_workflow.sh`, and `scripts/deadcode_report.py`
- use this guide for repository-wide interpretation of those surfaces, not as a
  shadow command reference

## Support Surface Ownership

Current support surfaces should keep a clear owner split:

- `README.md` owns the project front door, first local build path, compact
  workflow chooser, and links to deeper support surfaces.
- `INSTALL.md` owns operational setup, staged installs, the
  [installed-consumer tutorial](../INSTALL.md#installed-consumer-tutorial),
  local install-surface validation, and the current user-facing
  support/readiness matrix.
- `benchmarks/README.md` owns benchmark command groups, CSV schema,
  report-artifact meaning, and measurement caveats.
- `examples/README.md` owns executable example selection and example-local
  usage notes.
- `docs/tutorial.md` owns the longer learning path after the README.
- public headers own API-local call-site contracts.
- tests own regression, oracle, and property guarantees.
- `docs/planning/**` owns historical sprint provenance.
- this guide owns the maintainer interpretation of those boundaries.

Support cross-link rules:

- link to `INSTALL.md` when the reader needs install, package, downstream
  consumer, or install-validation detail
- link to `benchmarks/README.md` when the reader needs benchmark command
  syntax, CSV fields, or measurement interpretation
- link to this guide when the reader needs reviewed-platform interpretation,
  proof ownership, warning authority, or documentation-placement policy
- link to planning artifacts only when historical context explains a current
  limitation, compatibility decision, or validation boundary

## C and Evidence-Tool Ownership with CI Inventory

Sprint 232's affected ownership contract is declared in
[`build-metadata/ci_suites.json`](../build-metadata/ci_suites.json), with an
independent discovery scope and schema. The
[catalog maintenance guide](../build-metadata/CI_SUITE_CATALOG.md) owns the
supported execution language and addition/rename/removal procedure. Review
workflow, job, suite, matrix and artifact identities together; matching a total
or printing a test name does not establish execution.

| Surface | Current owner | Platform interpretation |
| --- | --- | --- |
| Scalar CG implementation | `src/sparse_cg_internal.c`, shared internal contracts in `src/sparse_iterative_internal.h` | Make and CMake include the same implementation; focused jobs select 32/64-bit GCC, Apple Clang or MSVC configurations. |
| Focused scalar CG tests | `tests/test_cg_contract.c` and its declared helpers; `cg_contract_iterative` resolves to that executable | Block/thread owners retain their own aliases. Full Windows CMake discovery also checks the built CG aliases in Release. |
| Report normalization | `scripts/normalize_report_index.py` entry point and `scripts/report_index_*.py` owners | Maintained CLI, import compatibility, fields and rejection rules remain frozen contracts. |
| CI declarations and execution checks | `check_ci_suite_catalog.py`, `ci_suite_execution.py`, `ci_suite_linux.py`, `ci_suite_portable.py` | Static ownership, dependency and invocation checks; hosted execution is a separate evidence obligation. |

Required shared Python suites and the local-only guard run in Linux and the
enforced macOS Apple Clang matrix cell, using the isolated environment pinned
by `requirements-api-docs.txt`. The Homebrew GCC cell remains supplemental C
coverage; it does not substitute for the Apple Clang suite step. The stdlib-only
canonical Make caller retains its own maintained interpreter path. Windows
retains selected native CMake/MSVC and installed-CMake consumers; Unix Make and
pkg-config execution parity are not claimed for Windows. Windows-specific
installed-route harness callers stay in their declared Windows jobs. The full
shared Python suite is required on Linux and Apple Clang only; this is not a
promotion of every Python suite to a Windows execution contract.

For a local dependency/registration reproduction from the repository root:

```sh
SPARSE_CI_VENV=$(mktemp -d "${TMPDIR:-/tmp}/sparse-ci.XXXXXX")
python3 -m venv "$SPARSE_CI_VENV"
"$SPARSE_CI_VENV/bin/python" -m pip install -r requirements-api-docs.txt
"$SPARSE_CI_VENV/bin/python" scripts/check_ci_suite_catalog.py
"$SPARSE_CI_VENV/bin/python" tests/test_ci_suite_catalog.py
"$SPARSE_CI_VENV/bin/python" tests/test_sprint232_compatibility.py
API_DOCS_PYTHON="$SPARSE_CI_VENV/bin/python" bash scripts/check_api_docs_local_only.sh
```

The workflow step remains the full Python caller list. For focused C owner
reproduction, use the maintained `make cg-contract-gate` with a fresh
`BUILDDIR` and explicit `SPARSE_IDX_BITS`, or configure a separate CMake tree,
build `test_cg_contract test_block_solvers test_threads`, then run
`check_ctest_discovery.py --label cg_contract --require-built` and CTest's
`cg_contract` label. Repeat at 32 and 64 bits in distinct trees. Use CTest from
its build directory, or `cmake -E chdir`, for releases before `--test-dir`.
Do not clean retained historical evidence to reproduce a current check.

The Linux/macOS Python steps verify the candidate revision and require fresh
source-bound receipt directories. Their compact failure artifacts retain only
source identity and inventory/adversarial decisions, before Make cleanup.
These are not generated API publication or external numerical evidence.
Historical sprint passes and local dirty-tree receipts do not establish an
exact final-candidate hosted pass. In particular, a static catalog result with
`hosted_execution_verified=false` cannot close a hosted acceptance gate.

For final Sprint 232 reconciliation, use the
[current review handoff](planning/EPIC_21/SPRINT_232/artifacts/day14-review-handoff.md),
[review candidate manifest](planning/EPIC_21/SPRINT_232/artifacts/day14-review-candidate.json)
and [review qualification record](planning/EPIC_21/SPRINT_232/artifacts/day14-review-qualification.json).
The original Day 14 manifest remains historical and is expected to reject
review-modified heads. Use the review manifest for current acceptance checks.
Its content manifest identifies the local working-tree inputs separately from
the base commit. Before claiming a published candidate, record its actual Git
SHA, verify that its code/configuration inputs match the manifest, and reconcile
the named job/matrix results and retained artifact contents at that SHA. A branch
name, artifact listing, older successful base commit or local receipt is not an
exact-head hosted result. Changes to tested inputs require the affected gates
to run again; changes only to closure notes do not invalidate unchanged C proof.
Retained local logs under `build/` are ignored files: reviewers need those bytes
with matching hashes or independent reruns. Missing results stay pending, and
the selected findings remain open until their final acceptance evidence exists.

## Epic 17 and Epic 18 Evidence Ownership

Epic 17 and Epic 18 closed selected evidence gaps and deliberately retained
broader non-claims. Use the owner split below when reviewing claim wording or
deciding which focused gate applies to a change.

| Evidence family | Current owner surfaces | Primary gates or proof commands | Residual interpretation |
| --- | --- | --- | --- |
| Package/Homebrew proof | `INSTALL.md`, `packaging/homebrew/README.md`, `scripts/homebrew_local_formula_proof.sh`, package guard scripts, Sprint 188 artifacts, Sprint 198 artifacts, Sprint 207 artifacts | `HOMEBREW_DEVELOPER=1 SPARSE_HOMEBREW_LICENSE=MIT bash scripts/homebrew_local_formula_proof.sh`, `bash scripts/package_manager_deferral_check.sh`, `bash scripts/static_package_deferral_check.sh`, `bash tests/test_install.sh`, `bash tests/test_cmake_install.sh` | Sprint 198 completed the selected developer-mode local Homebrew static source formula proof on macOS Intel x86_64 Tier 3 Homebrew. Sprint 207 keeps package-provider promotion deferred with stronger guards. Treat the Homebrew result as local proof only; broad package-manager support, Homebrew/core readiness, bottles, Linuxbrew, public tap maintenance, binary package distribution, release packages, and package-manager release readiness remain unclaimed. |
| Windows/PowerShell ownership | `.github/workflows/windows-ci.yml`, `scripts/validate_windows_powershell.py`, selected target manifest, README/INSTALL claim markers, Sprint 189-190, 199, 208-209, 223 and 224 artifacts | `make windows-powershell-guard`, `make windows-powershell-validate`, hosted Windows `--require-pwsh` job | Local missing `pwsh` is environment residual evidence; it is not a pass. Sprint 223's selected Cholesky target has exact-head evidence in PR #247. Sprint 224's selected QR incompatible target has its final-head six-file artifact audit recorded in PR #248; a later commit requires a new audit. |
| Selected comparison freshness | `tests/corpus/manifests/selected_report_targets.tsv`, `tests/corpus/README.md`, `scripts/run_external_comparison.py`, `scripts/normalize_report_index.py`, comparison tests, Sprint 191, 203, 209 and 224 artifacts | `make report-index-comparison-freshness`, `python3 tests/test_selected_report_targets_manifest.py`, `python3 tests/test_run_external_comparison.py`, `python3 tests/test_normalize_report_index.py` | Claims stay selected-target and fixture scoped; optional package baselines remain deferred. Sprint 224's QR incompatible Windows target uses strict hosted QR normalizer guards and the final-head audit recorded in PR #248; a later commit requires new evidence. |
| Selected performance evidence | `benchmarks/README.md`, selected target manifest, `scripts/check_bench_canonical_freshness.py`, benchmark workflows, Sprint 192 artifacts, Sprint 202 artifacts | `make bench-canonical-report-freshness`, `python3 tests/test_selected_performance_docs.py`, `python3 tests/test_bench_canonical_freshness.py` | The Linux/macOS hosted selected lanes are threshold-free methodology evidence for one row, not portable speed, timing-threshold, platform-parity, release, or state-of-the-art evidence. |
| Review-surface reduction | `tests/test_qr.c`, `tests/test_qr_external_ref_helpers.h`, `scripts/check_qr_external_ref_helper_guard.sh`, Sprint 193 artifacts; `tests/test_svd.c`, `tests/test_svd_helpers.h`, `tests/test_svd_selected_helpers.h`, `scripts/check_svd_helper_guard.sh`, `tests/test_svd_helper_guard.py`, Sprint 201 artifacts | `make qr-external-ref-helper-guard`, `python3 tests/test_qr_external_ref_helper_guard.py`, `make svd-helper-guard`, `python3 tests/test_svd_helper_guard.py`, focused proof-owner binaries, full C gate after header/test changes | One selected QR external-reference cluster and one selected SVD rank/pseudoinverse/dense-low-rank cluster were moved. The SVD selected bodies live in a proof-owner-only selected helper, while shared fixtures stay in the shared SVD helper. Other large surfaces and broad review-surface cleanup remain future work. |
| Adoption/API coherence | README, INSTALL, tutorial/cookbook/solver-selection docs, examples README, public headers, Sprint 194, 204, 205, and 213 artifacts | `make docs-check`, `make api-docs-freshness`, `make support-docs-guard`, `make qr-header-docs-guard`, install checks, full C gate for header edits | `INSTALL.md#support-readiness-matrix` is the public support truth. Sprint 213 owns the latest stronger local-only generated API decision and workflow/routing guards; Sprint 204 is earlier policy history, and Sprint 205 owns compact problem-shape quick-reference/support-truth routing. Public headers keep declaration-adjacent contracts, not broad workflow claims. |
| Reliability/failure-path proof | `src/sparse_etree.c`, `tests/test_etree.c`, `src/sparse_ldlt.c`, `tests/test_ldlt.c`, focused allocation-failure guards, README/INSTALL/maintainer wording, Sprint 195 artifacts, Sprint 200 artifacts, Sprint 210 artifacts | `make symbolic-allocation-failure-gate`, `make symbolic-lu-allocation-failure-gate`, `make ldlt-linked-list-allocation-failure-gate`, `python3 tests/test_symbolic_allocation_failure_gate_registration.py`, `python3 tests/test_symbolic_lu_allocation_failure_gate_registration.py`, `python3 tests/test_ldlt_allocation_failure_gate_registration.py`, full C gate after code/header changes | The proof is selected to `sparse_symbolic_cholesky()` output allocation behavior, the selected `sparse_symbolic_lu()` owner, and the selected no-reorder linked-list LDLT numeric factorization owner; broader OOM, concurrency, CSC LDLT, reordered LDLT, broad direct solver, matrix construction, analysis, and hosted gate claims remain unowned. |

## Reviewed Baseline and Warning Authority

### Strongest local reviewed baseline

The strongest maintained local reviewed baseline is:

```bash
make quality-review-full
```

Interpretation:

- this is the strongest local reviewed baseline command
- it composes the reviewed Makefile path and the reviewed CMake parity path
- it is the right default proof point for local “current branch is in the
  reviewed baseline” claims unless a narrower claim is being made
- exact wrapper expansion and rerun guidance should stay with the
  `Makefile` target help

### Reviewed CMake parity

The maintained shared parity surface is the reviewed CMake path:

```bash
make quality-review-cmake
ctest -N --test-dir build/quality-review-cmake
```

Interpretation:

- use `ctest -N` to confirm the maintained suite count when truthfulness about
  the active parity surface matters
- use the full reviewed CMake path when claiming CMake parity still passes
- keep configure/build/ctest command detail in the `Makefile` target help

### Repository-wide warning-clean claims

Repository-wide warning claims should use the Sprint 30 authoritative warning
docs and workflow:

- [Compile Hygiene Playbook](planning/EPIC_3/SPRINT_30/COMPILE_HYGIENE_PLAYBOOK.md)
- [Rebuild Workflow](planning/EPIC_3/SPRINT_30/REBUILD_WORKFLOW.md)

Interpretation:

- the Apple Clang CMake full-tree inventory remains the authoritative warning
  proof for repository-wide warning claims
- `Makefile all` remains a narrower library-build cross-check, not the
  repository-wide warning authority
- supported build surfaces define the warning-quality bar, not only the
  easiest local command

## Dead-Code Workflow Meaning

The dead-code workflow is separate from the normal lint and test surfaces:

```bash
make deadcode
make deadcode-report
make deadcode-check
```

Interpretation:

- `make deadcode` refreshes raw dead-code evidence
- `make deadcode-report` regenerates the classified report outputs
- `make deadcode-check` is a report-completeness gate, not a zero-findings
  claim
- keep exact emitted report wording and execution sequencing local to the
  `Makefile` and dead-code scripts

How to read the results:

- treat the workflow as conservative evidence rather than full reachability
  proof
- exported installed-header symbols remain manual-review items, not automatic
  deletion candidates
- dead-code noise and secondary static-analysis buckets are supporting context,
  not automatic cleanup authority by themselves

Operational constraint:

- run the `deadcode*` targets serially because they share
  `build/deadcode-cmake` and `build/deadcode/`

Normalized report-index interpretation:

- `python3 scripts/normalize_report_index.py --family deadcode --check`
  indexes `build/deadcode/report.tsv` when it exists and otherwise emits
  deterministic `not_generated` rows
- `python3 scripts/normalize_report_index.py --family deadcode
  --check-freshness` keeps dead-code rows advisory unless a caller explicitly
  requires generated dead-code evidence
- do not read a fresh dead-code row as a zero-dead-code guarantee; the rows are
  local static-analysis classifications with bucket/disposition context

### Current residual dispositions

The remaining quality/platform residuals are intentionally narrower than a
generic “platform cleanup” bucket:

- serialized dead-code execution remains the current operational limit because
  the workflow still shares one build/artifact topology
- macOS dead-code remains staged pending fresh measurement rather than
  speculative enablement
- Windows keeps the reviewed CMake subset enforced while the Makefile reviewed
  wrappers and dead-code flow remain staged
- coverage remains a live supplemental signal and should not be treated as an
  unresolved reviewed-baseline residual unless a new contradiction appears

Interpretation:

- keep these residual dispositions explicit across maintained surfaces
- do not imply that staged limits are already solved
- do not widen the repo into platform-expansion work without fresh
  measurement-backed justification

## Packaging and ABI Contract

The maintained packaging surface is intentionally narrower than a full
shared-library product story.

Current authoritative packaging contract:

- the shipped install/export surface is real and maintained
- the maintained release shape is static-first
- the canonical Sprint 170 package and ABI product decision is
  `docs/planning/EPIC_15/SPRINT_170/artifacts/day9-shared-library-abi-product-decision.md`
- downstream `pkg-config` and `find_package(Sparse)` both describe that same
  installed static archive surface
- version metadata is single-sourced from the repo `VERSION` file and
  propagated through the generated install artifacts
- the exported CMake package version file is exact-version only
- `BUILD_SHARED_LIBS=ON` is a configure-time rejection under the static-first
  contract, not a supported shared-library mode
- current package-version metadata should not be described as a broad
  dynamic-ABI guarantee that the repo does not review

Interpretation:

- improve packaging clarity and install ergonomics without overstating binary
  compatibility promises
- treat any future shared-library or wider ABI claim as a separate product
  contract with its own validation and platform ownership
- keep platform truth explicit: Linux is still the strongest reviewed source of
  truth and now includes a reviewed static-first package-contract lane; macOS
  now carries reviewed static-first Make install/`pkg-config` and CMake
  install/export proof for the maintained static archive package contract plus
  reviewed hosted selected comparison freshness for selected generated
  comparison artifacts; and Windows remains CMake-first with reviewed CTest
  coverage plus reviewed CMake install/downstream validation for the
  maintained static-first package surface

Focused install/package regression ownership:

- `tests/test_install.sh` is the local Unix-side proof for Make
  install/uninstall plus `pkg-config`; it checks exact installed header count,
  static archive/no-shared-artifact install shape, `.pc` prefix/libdir/include
  variables by filesystem identity, installed include and link flags by
  filesystem identity plus expected library flags, exact package version
  resolution, no `Libs.private` stanza for the current self-contained link
  surface, static archive `.pc` description, absence of unsupported
  package/ABI claims in `sparse.pc`, semantic output checks for two
  compile/link/run consumers, and uninstall cleanup
- `tests/test_cmake_install.sh` is the local Unix-side proof for CMake
  install/export plus `find_package(Sparse)`; it checks exact installed
  header count, static imported-target metadata, installed-prefix include and
  archive locations, absence of shared imported metadata, absence of
  unsupported loader/static-shared selector metadata, absence of
  source/build-tree path leaks, static archive `.pc` description, absence of
  unsupported package/ABI wording, exact-version package configure/build/run
  behavior, mismatched-version rejection, and installed consumer
  configure/build/run
- `scripts/static_package_deferral_check.sh` is the local package-contract
  guard that checks the canonical Sprint 170 decision record,
  `BUILD_SHARED_LIBS=ON` rejection, the explicit static CMake target,
  Makefile static archive install/uninstall source expectations, exact static
  `sparse.pc` metadata, exact shared deferral blocker wording, absence of
  unsupported shared ABI metadata/selectors, and deferred support wording
- `scripts/package_manager_deferral_check.sh` is the local package-manager
  provider claim guard that checks the Sprint 171 deferral record, checks the
  Sprint 198 package proof records, checks the Sprint 207 continued-deferral
  decision/design records, rejects unselected provider artifacts, allows only
  the selected Sprint 180 Homebrew local proof artifacts, checks
  provider-neutral package metadata templates, runs the selected local proof
  script, rejects unsupported provider overclaims, and checks public
  package-manager non-claim wording
- `scripts/homebrew_local_formula_proof.sh` is the selected Sprint 180
  Homebrew local formula proof command. It detects the root MIT `LICENSE`,
  accepts `HOMEBREW_DEVELOPER=1 SPARSE_HOMEBREW_LICENSE=MIT`, creates the
  local source archive, renders the formula through a temporary local tap,
  installs from source, validates the installed static package surface, runs
  the downstream `brew test`, uninstalls, cleans up, and reached proof exit `0`
  in the Sprint 198 developer-mode macOS Intel x86_64 Tier 3 Homebrew run. Do
  not cite that as Homebrew/core readiness, bottle support, Linuxbrew support,
  public tap maintenance, binary package distribution, or broad
  package-manager support. Placeholder values such as `NOASSERTION`,
  `UNKNOWN`, `TBD`, `TODO`, or template placeholder text remain blocker
  evidence rather than package proof. Interpret exit `0` as local static source
  formula proof only, exit `2` as unavailable/blocker evidence, and any other
  nonzero exit as a proof failure.
- Sprint 198 records the current Homebrew proof runbook status in
  `docs/planning/EPIC_18/SPRINT_198/WORKING_NOTES.md`. Maintainers may cite
  the completed developer-mode local static source formula proof only with its
  Tier 3 Intel Homebrew scope and must not promote public install instructions
  for the Homebrew template.
- Sprint 207 records the current package-provider decision in
  `docs/planning/EPIC_19/SPRINT_207/artifacts/day5-provider-decision.md` and
  `docs/planning/EPIC_19/SPRINT_207/artifacts/day6-proof-deferral-design.md`.
  It supersedes any informal promotion preference by selecting continued
  package-provider deferral with stronger guards. Maintainers may update
  wording to improve clarity, but they must not change package-provider claim
  status unless the new evidence closes the exact provider path being named.
- Before changing a package-provider claim, require all evidence for the
  selected provider path in the same change: stable source archive and
  SHA-256 provenance, provider formula or recipe ownership, non-local
  render/audit/install/test/uninstall proof, cleanup proof, public docs,
  maintainer docs, residual updates, and guard coverage that preserves
  still-unearned providers and binary/package-release paths as non-claims.
- Before claiming Homebrew/core readiness, require all public tap/source
  formula evidence plus Homebrew/core-style formula audit evidence, release
  archive discipline, submission/maintenance ownership, and wording that does
  not imply acceptance, bottles, Linuxbrew, or binary distribution.
- Before claiming bottles, Linuxbrew, binary packages, release packages, vcpkg,
  Conan, pkgsrc, distro/system packages, shared-library packages, or dynamic
  ABI behavior, add a separate product decision, provider-specific proof,
  hosted or reproducible validation, cleanup/artifact policy, user docs,
  maintainer docs, and guard coverage for that exact tier.
- Run `bash scripts/package_manager_deferral_check.sh` when changing
  package-manager wording, adding provider recipe files, editing package
  metadata templates, or modifying provider support claims
- Run `bash scripts/static_package_deferral_check.sh` with package wording,
  install metadata, CMake package, Makefile install, shared-library, or dynamic
  ABI wording changes
- Run `bash tests/test_install.sh` and `bash tests/test_cmake_install.sh` when
  install behavior, installed consumer documentation, CMake package files,
  `sparse.pc`, or downstream compile/link/run examples change
- Run `python3 scripts/normalize_report_index.py --family package --check`
  and `python3 scripts/normalize_report_index.py --family package
  --check-freshness` only when package report metadata or package report
  artifacts change
- Linux CI carries a reviewed static-first package-contract lane that runs the
  Make install/`pkg-config` proof, CMake install/export proof, and static
  deferral guard
- macOS CI carries reviewed static-first Make install/`pkg-config` and CMake
  install/export proof lanes for the maintained static archive package
  contract; these lanes preserve no shared-library, dynamic ABI,
  runtime-loader, package-manager, static/shared selector, or broad macOS
  platform parity claims
- Windows CI carries reviewed CMake install/downstream validation for the
  maintained static-first package surface; this lane checks installed static
  `.lib`, headers, CMake package metadata, metadata-only `sparse.pc`
  inspection, generated and maintained installed CMake consumers,
  exact-version behavior,
  mismatched-version rejection, absence of DLL/shared imported metadata, and
  absence of unsupported loader/static-shared selector metadata
- Windows `sparse.pc` inspection remains metadata-only and must not be cited as
  Windows `pkg-config` command execution
- Windows still does not claim Makefile parity, `pkg-config` execution parity,
  package-manager support, shared-library support, dynamic ABI support,
  runtime-loader behavior, or broad Windows parity

Sprint 214 keeps the selected path static-first and records a
[release-readiness checklist](planning/EPIC_19/SPRINT_214/RELEASE_READINESS_CHECKLIST.md)
for future candidate source, tag, provenance, platform CI, approval, and
rollback review. The checklist is a set of gates, not a release artifact or
evidence that any tag, reproducible archive, binary package, shared ABI, or
provider path has been approved. Preserve the Sprint 170/207 non-claims when
reviewing release notes or source-install wording.

Sprint 214's installed-consumer results are local static Make/CMake evidence.
When claiming a current checkout passed that contract, rerun
`bash tests/test_install.sh`, `bash tests/test_cmake_install.sh`, and
`bash scripts/static_package_deferral_check.sh`. Reviewed Linux/macOS/Windows
workflow lanes define platform-specific owners; their registration is not a
fresh hosted candidate result, and Windows `sparse.pc` remains metadata-only.

Normalized report-index interpretation:

- `python3 scripts/normalize_report_index.py --family package --check`
  expands the package contract into source-controlled proof-owner rows for
  `tests/test_install.sh`, `tests/test_cmake_install.sh`, `sparse.pc.in`,
  `cmake/SparseConfig.cmake.in`, and
  `scripts/static_package_deferral_check.sh`, and
  `scripts/package_manager_deferral_check.sh`
- package proof-owner rows use `freshness_status=source_controlled`; they
  prove ownership and scope of maintained checks/templates, not that an
  install validation command was just run
- if an install-run result must be cited, run the relevant install validation
  script and keep its generated output separate from the source-controlled
  proof-owner row

Sprint 112 package/platform proof snapshot:

- the selected package tier remains static-first; shared-library packaging and
  dynamic ABI compatibility remain explicit non-claims
- local Make install proof passed through static archive install, no shared
  artifacts, 19 installed headers, `sparse.pc` field validation, exact
  pkg-config version resolution, no `Libs.private` stanza for the current
  self-contained link surface, pkg-config compile/link/run consumers, and
  uninstall cleanup
- local CMake install/export proof passed through static archive install,
  19 installed headers, `SparseConfig.cmake`, `SparseConfigVersion.cmake`,
  `SparseTargets.cmake`, static imported target metadata, installed-prefix
  include/archive paths, no source/build-tree package path leaks,
  exact-version package behavior, mismatched-version rejection, pkg-config
  version reporting, and installed CMake consumer configure/build/run
- Sprint 133 changed `BUILD_SHARED_LIBS=ON` from warning-only behavior to
  configure-time rejection so shared-library requests remain explicit
  deferrals
- Linux remains the strongest reviewed source of truth; Sprint 134 promoted the
  static-first package-contract proof stack to a reviewed Linux CI lane
- macOS keeps the reviewed Apple Clang lane plus supplemental Homebrew GCC, and
  Sprint 144 promotes static-first Make install/`pkg-config` and CMake
  install/export proof to reviewed macOS package lanes for the maintained
  static archive package contract; Sprint 175 adds reviewed hosted selected
  comparison freshness for selected generated comparison artifacts only
- Windows keeps the reviewed MSVC CMake-first subset with 60 registered CTest
  tests; Sprint 148 promotes `test_threads`, `test_sprint4_integration`, and
  `test_fuzz` into that CMake subset through portable test-only thread and
  temp-file helpers, and Sprint 210 adds the focused linked-list LDLT
  allocation-failure CTest-only selector
- Sprint 149 promotes reviewed Windows CMake install/downstream validation for
  the maintained static-first package surface, including installed static
  `.lib`, headers, CMake package metadata, metadata-only `sparse.pc`
  inspection, generated and maintained installed CMake consumers,
  exact-version behavior,
  mismatched-version rejection, no DLL/shared imported metadata, and no
  unsupported loader/static-shared selector metadata
- Sprint 162 hardens the retained package non-claim boundary: Windows
  `sparse.pc` inspection remains metadata-only, while Windows Makefile
  install/uninstall parity and Windows `pkg-config` command execution parity
  remain unsupported unless a future product decision adds provider-specific
  proof.
- do not infer shared-library support, ABI stability, package-manager support,
  runtime-loader behavior, Windows Makefile parity, Windows `pkg-config`
  execution parity, or broader macOS platform parity from package evidence

## Capability Surface Ownership

Sprint 74 moved the highest-value bounded capability seams without widening the
shipped product claim beyond what the live code and proof now support.

Current maintained interpretation:

- reviewed builds still default to the 32-bit `idx_t` lane
- wider indices are now a bounded compile-time contract through
  `SPARSE_IDX_BITS`, not a hand-edited typedef story
- the strongest touched public dense-scalar seam now routes through
  `sparse_scalar_t`, and the shared matrix-shell storage/build owner now
  matches that public seam
- current shipped scalar support still remains real-only `double`
- later scalar breadth and later algorithm-family widening remain explicitly
  deferred

Interpretation:

- caller-facing docs should present the width lane as compile-time-selectable,
  but should not imply that the whole repo is already broadly 64-bit-modernized
- caller-facing docs and touched public headers may use `sparse_scalar_t` as
  the dense-scalar owner on the shared matrix-shell helper seam and
  storage/build path plus the iterative/eigs/QR public seams
- maintainers should keep the scalar wording explicit: this is bounded public
  preparation for later widening, not proof of complex support or broad
  numeric genericity
- install/export, reviewed-platform, and ABI wording should stay unchanged
  unless a later sprint actually moves those contracts

Current maintained proof ownership after the Sprint 94 Day 10 baseline:

- `tests/test_sparse_matrix.c` owns the width-contract proof surface:
  - `SPARSE_IDX_BITS`
  - `IDX_MAX`
  - `sparse_idx_bits()`
  - `sparse_scalar_t` on the shared matrix-shell helper seam plus the
    touched storage/build owner
  - `sparse_scalar_bits()` on the shared matrix-shell public contract
- `tests/test_iterative.c` owns the iterative public scalar seam:
  - `sparse_scalar_t` matrix-free callback vectors
  - `sparse_scalar_bits()` on the iterative public contract
- `tests/test_eigs.c` owns the eigensolver public scalar seam:
  - `sparse_scalar_t` caller-owned result buffers and option fields
  - `sparse_scalar_bits()` on the eigensolver public contract
- `tests/test_qr.c` owns the QR public scalar seam:
  - `sparse_scalar_t` caller-owned solve buffers
  - `sparse_scalar_t` QR helper output buffers on the widened public header
- `tests/test_sparse_io.c` owns the touched matrix-shell load-path width and
  parse-rejection proof:
  - malformed Matrix Market dimension and coordinate rejection on the touched
    width-aware consumer seam
- `tests/test_chol_csc.c` owns the bounded direct-family maintained external
  differential lane:
  - Cholesky CSC SPD solves checked against an external-process dense reference
    solve
  - fixture-backed SuiteSparse SPD coverage on `nos4` and `bcsstk04`
  - maintained proof stays family-local to the direct-family SPD Cholesky path
- `tests/test_ldlt_csc.c` and `tests/ldlt_external_dense_reference.py` own the
  bounded LDLT CSC maintained external differential lane:
  - deterministic indefinite KKT solves on `kkt5`, `kkt10`, and
    `ldlt_kkt_scaled_10`
  - external-process dense reference solutions emitted by fixture key
  - maintained proof stays family-local to LDLT CSC solve correctness for these
    deterministic fixtures
- `tests/test_sparse_lu.c` and `tests/lu_external_dense_reference.py` own the
  bounded linked-list LU maintained external differential lane:
  - deterministic nonsymmetric solve comparison on `lu_nonsym_square_5`
  - deterministic singular expected-failure coverage on `lu_singular_square_4`
  - maintained proof stays family-local to linked-list LU solve correctness and
    singular detection for these deterministic fixtures
- `tests/test_iterative.c` owns the Sprint 176 bounded allocation-failure lane
  for iterative repeated-run workspace handles:
  - `test_iter_handle_owner_allocation_failure_leaves_handle_empty`
  - `test_cg_handle_workspace_allocation_failure_recovers`
  - `test_iter_handle_invalid_prepare_calls_do_not_publish_state`
  - `test_gmres_handle_growth_allocation_failure_preserves_existing_workspace`
  - `test_minres_handle_growth_allocation_failure_preserves_existing_workspace`
  - maintained focused Make command: `make iterative-allocation-failure-gate`
  - maintained focused CTest selector: `ctest -L allocation_failure`
  - maintained proof stays family-local to CG, GMRES, and MINRES repeated-run
    handle prepare/growth cleanup; it is not broad allocation-failure coverage
    for every solver family or public allocation path
  - Sprint 176 Day 9/Day 10 claim recalibration records this as an earned
    local focused proof, not hosted CI, package, report-index, performance,
    release, or state-of-the-art evidence
- `tests/test_matmul.c` owns the Sprint 178 bounded allocation-failure lane
  for selected `sparse_matmul()` workspace allocation:
  - `test_matmul_acc_allocation_failure_clears_stale_output`
  - `test_matmul_remaining_workspace_allocation_failures_clear_stale_output`
  - `test_matmul_workspace_allocation_failure_recovers`
  - `test_matmul_error_precedence_clears_stale_output`
  - maintained focused Make command: `make matmul-allocation-failure-gate`
  - maintained focused CTest selector:
    `ctest --test-dir <build-dir> -L matmul`
  - maintained registration guard:
    `python3 tests/test_matmul_allocation_failure_gate_registration.py`
  - maintained proof stays local to `sparse_matmul()` accumulator,
    nonzero-flag, and touched-column workspace cleanup, stale-output
    suppression, and retry-after-reset behavior; it is not broad
    allocation-failure coverage for matrix shell construction,
    insertion/product flush, conversion paths, solver families, package/install
    flows, generated-report tooling, or unrelated allocation paths
- `tests/test_etree.c` owns the Sprint 195 bounded allocation-failure lane
  for selected `sparse_symbolic_cholesky()` output construction and the Sprint
  200 bounded allocation-failure lane for the selected `sparse_symbolic_lu()`
  owner:
  - `test_symbolic_cholesky_allocation_hook_reaches_empty_col_ptr`
  - `test_symbolic_cholesky_allocation_hook_reaches_nonempty_col_ptr`
  - `test_symbolic_cholesky_allocation_failures_clear_partial_state`
  - `test_symbolic_cholesky_allocation_failures_recover_on_retry`
  - `test_symbolic_lu_allocation_failures_clear_outputs`
  - `test_symbolic_lu_allocation_failures_cleanup_sweep`
  - `test_symbolic_lu_allocation_failures_recover_on_retry`
  - maintained focused Make command: `make symbolic-allocation-failure-gate`
  - maintained selected symbolic LU Make command:
    `make symbolic-lu-allocation-failure-gate`
  - maintained focused CTest selector:
    `ctest --test-dir <build-dir> -L symbolic`
  - maintained registration guard:
    `python3 tests/test_symbolic_allocation_failure_gate_registration.py`
  - maintained selected symbolic LU registration guard:
    `python3 tests/test_symbolic_lu_allocation_failure_gate_registration.py`
  - invariant and gate evidence:
    `docs/planning/EPIC_17/SPRINT_195/artifacts/day3-selected-owner-invariant-record.md`
    and
    `docs/planning/EPIC_17/SPRINT_195/artifacts/day10-focused-gate-definition.md`
  - Sprint 200 invariant and gate evidence:
    `docs/planning/EPIC_18/SPRINT_200/artifacts/day4-invariant-record.md`
    and
    `docs/planning/EPIC_18/SPRINT_200/artifacts/day10-focused-gate.md`
  - maintained symbolic Cholesky proof stays local to selected output
    allocation, partial-state cleanup, stale-output suppression, repeated
    cleanup after failure, and retry-after-reset behavior on bounded fixtures
  - maintained symbolic LU proof stays local to selected
    `sparse_symbolic_lu()` allocation-failure status, requested-output cleanup,
    stale-output suppression, caller-owned matrix/permutation preservation,
    repeated cleanup after failure, and retry-after-reset behavior on bounded
    fixtures; it is not broad allocation-failure coverage for
    `sparse_analyze()`, standalone etree, postorder, colcount helpers, direct
    solvers, sparse matrix construction, package/install flows,
    generated-report tooling, OS OOM behavior, platform parity, or concurrent
    allocation-hook use
- `tests/test_ldlt.c` owns the Sprint 210 bounded allocation-failure lane for
  the selected no-reorder linked-list LDLT numeric factorization owner:
  - `test_ldlt_linked_list_allocation_failures_clear_outputs`
  - `test_ldlt_linked_list_allocation_failures_recover_on_retry`
  - `test_ldlt_linked_list_retry_matches_success_baseline`
  - `test_ldlt_linked_list_allocation_failure_cleanup_repeatable`
  - `test_ldlt_linked_list_allocation_failures_clear_stale_outputs`
  - `test_ldlt_linked_list_success_cleanup_free_safe`
  - maintained focused Make command:
    `make ldlt-linked-list-allocation-failure-gate`
  - maintained focused CTest entry:
    `test_ldlt_linked_list_allocation_failure_gate` with
    `SPARSE_TEST_LDLT_ALLOCATION_ONLY=1` and labels
    `ldlt;linked_list;allocation_failure`
  - maintained registration guard:
    `python3 tests/test_ldlt_allocation_failure_gate_registration.py`
  - Sprint 210 invariant and gate evidence:
    `docs/planning/EPIC_19/SPRINT_210/artifacts/day3-lifecycle-baseline.md`
    and
    `docs/planning/EPIC_19/SPRINT_210/artifacts/day10-focused-gate.md`
  - maintained linked-list LDLT proof stays local to the selected no-reorder
    numeric factorization owner, 25 deterministic injected allocation-failure
    sites, cleanup, stale-output suppression, caller matrix/options
    preservation, free-safe output state, repeated cleanup after failure, and
    retry-after-reset behavior on bounded fixtures; it is not broad
    allocation-failure coverage for CSC LDLT, reordered LDLT, Cholesky, broad
    direct solvers, QR/SVD/eigensolver workspaces, sparse matrix construction,
    package/install flows, generated-report tooling, OS OOM behavior,
    platform parity, performance, release readiness, or concurrent
    allocation-hook use

Interpretation:

- examples and docs remain support surfaces on this lane
- do not imply that touched capability wording replaces the focused proof
  owners above
- do not reinterpret `bench_chol_csc`, `bench_ldlt_csc`, or examples as oracle
  owners for this lane
- do not imply that every solver family now has maintained external
  differential proof
- do not present the LDLT CSC lane as broad indefinite ecosystem parity,
  external factorization parity, or proof of pivot/CSC-layout internals
- do not present the linked-list LU lane as LU CSR external coverage, direct
  compressed-format LU API coverage, or broad nonsymmetric ecosystem parity
- do not present the iterative repeated-run handle allocation-failure lane as
  proof of broad allocation-failure cleanup across direct solvers, eigensolvers,
  matrix construction, package/install flows, or generated-report tooling
- do not present the `sparse_matmul()` allocation-failure lane as broad sparse
  matrix allocation coverage; it covers only the selected workspace allocation
  sites named above
- do not present the symbolic allocation-failure lanes as broad etree,
  analysis, direct-solver, sparse-matrix, package/install, generated-tooling,
  OS OOM, platform, concurrent, or state-of-the-art reliability proof
- do not present the linked-list LDLT allocation-failure lane as broad LDLT,
  CSC LDLT, reordered LDLT, Cholesky, direct-solver, matrix-construction,
  package/install, generated-tooling, platform, performance, release, or
  state-of-the-art reliability proof
- keep `include/sparse_svd.h` and broader capability widening explicitly
  deferred until a later sprint actually changes those contracts

## Sprint 102 Direct Solver Trust Boundary Snapshot

Sprint 102 widened direct-solver oracle evidence in two bounded lanes and
refreshed the direct-solver public guidance boundary.

| Family / lane | Public guidance level | Maintained evidence owner | Trust boundary | Non-claims |
|---|---|---|---|---|
| Cholesky CSC SPD | Use for SPD systems; non-SPD reports `SPARSE_ERR_NOT_SPD` | `tests/test_chol_csc.c`, `tests/chol_external_dense_reference.py`, and `make report-index-comparison-freshness` | named SPD Matrix Market fixtures checked against an external-process dense reference, plus selected generated comparison for `cholesky_spd_tridiag_5` against the selected source-controlled dense Cholesky reference helper | no broad Cholesky correctness; no broad SPD coverage; no broad non-SPD recovery claim; no reordering parity claim; no CSC-vs-linked-list parity claim; no fill superiority claim; no full backend parity claim from examples, comparisons, or benchmarks |
| LDLT CSC indefinite | Use for symmetric indefinite systems where LDL^T is the natural model | `tests/test_ldlt_csc.c` plus `tests/ldlt_external_dense_reference.py` | deterministic KKT fixtures `kkt5`, `kkt10`, and `ldlt_kkt_scaled_10` checked against an external-process dense reference | no broad indefinite ecosystem parity; no external factorization-layout or pivot-internals proof |
| Linked-list LU | Use for general square systems; singular systems report `SPARSE_ERR_SINGULAR` | `tests/test_sparse_lu.c`, `tests/lu_external_dense_reference.py`, and `make report-index-comparison-freshness` | deterministic nonsymmetric `lu_nonsym_square_5` solve, singular `lu_singular_square_4` expected failure, and selected generated comparison for `lu_nonsym_square_5` against the selected source-controlled dense LU reference helper | no broad LU correctness; no LU CSR external oracle coverage; no direct CSR/CSC public LU solve API claim; no broad nonsymmetric ecosystem parity |
| QR | Use for rectangular or rank-deficient least-squares workflows | `tests/test_qr.c`, `tests/test_qr_solve.c`, `tests/test_qr_corpus.c`, `tests/test_colamd.c`, `tests/qr_external_dense_reference.py`, `make report-index-oracle-freshness`, and `make report-index-comparison-freshness` | internal invariants, rank, residual, public scalar boundary coverage, bounded external least-squares fixtures `qr_overdetermined_incompatible_4x2` and `qr_overdetermined_compatible_5x3`, bounded rank-only fixture `qr_rankdef_duplicate_5x4_rank_only`, bounded threshold-rank fixtures `qr_rank_threshold_diag4_family`, `qr_rank_threshold_diag4_scaled_family`, `qr_rank_threshold_duplicate_5x4_perturbed_family`, and `qr_rank_threshold_dependent_row_4x3_perturbed_family`, bounded residual-only fixtures `qr_rankdef_duplicate_5x4_residual_only` and `qr_rankdef_dependent_row_4x3_residual_only`, bounded nullspace projector fixtures `qr_rankdef_duplicate_5x4_nullspace_projector`, `qr_rank1_4x3_nullspace_projector`, `qr_rankdef_dependent_row_4x3_nullspace_projector`, and `qr_rankdef_wide_3x5_nullspace_subspace`, Sprint 139 corpus fixture `qr_rank_deficient_6x4_nullspace_v1` proving rank `3`, nullity `1`, and solver-produced nullspace residual `<= 1e-10`, bounded exact minimum-norm fixtures `qr_underdetermined_minnorm_2x4`, `qr_minnorm_3x6_exact_values`, and `qr_minnorm_5x10_exact_values`, bounded owner-local minimum-norm lanes for COLAMD, fallback, rank-deficient, refinement, zero-row, QR-vs-SVD-pseudoinverse cross-check, and `west0067` submatrix behavior, bounded economy projector fixture `qr_economy_projector_5x3`, and selected generated comparisons for `qr_underdetermined_minnorm_2x4`, `qr_overdetermined_compatible_5x3`, and `qr_overdetermined_incompatible_4x2` against the selected source-controlled dense reference helper | no broad QR, broad least-squares, LAPACK, NumPy, or SciPy parity; no global rank-threshold policy; no raw Q-basis, Q-sign/orientation, broad rank-deficient solve, nullspace, minimum-norm, economy-mode, sparse-mode, reorder, SVD-pseudoinverse-as-global-oracle, broad SuiteSparse corpus, broad hosted CI, platform, performance, package/ABI, or state-of-the-art claim |
| SVD | Use for singular-value, pseudoinverse, and low-rank workflows | `tests/test_svd.c`, `tests/test_svd_partial_helpers.h`, `tests/test_svd_partial_corpus.c`, `tests/test_svd_partial_shared_helpers.h`, `tests/svd_external_dense_reference.py`, `make report-index-oracle-freshness`, and `make report-index-comparison-freshness` | internal reconstruction, rank, condition, pseudoinverse, low-rank, bounded external singular-value fixtures `svd_rect_fullrank_6x4`, `svd_rankdef_duplicate_5x4`, `svd_wide_fullrank_4x6`, `partial_svd_diag6_k2`, `partial_svd_tall_diag_8x5_k3`, and `partial_svd_nonsym_rect10x8_k3`, bounded partial-SVD vector-residual fixtures `partial_svd_vector_residual_diag6_k2`, `partial_svd_vector_residual_tall8x5_k3`, and `partial_svd_vector_residual_nonsym_rect10x8_k3`, bounded partial-SVD rank-deficient range-projector fixture `partial_svd_rankdef_diag6x4_k2_range_projector`, bounded partial-SVD dense low-rank Frobenius fixture `partial_svd_lowrank_diag6x4_k2_frobenius_optimality`, bounded partial-SVD max-iteration fail-closed fixture `partial_svd_max_iter_fail_closed_diag6_k2`, Sprint 140/Sprint 151 corpus fixtures `partial_svd_clustered_repeated_diag8x6_k3_v1`, `partial_svd_rankdef_diag6x4_k2_range_projector_v1`, `partial_svd_lowrank_rect5x7_k3_sparse_output_v1`, and `partial_svd_fail_closed_diag6_k2_v1` proving generated top-k values, rank, selected subspace projectors, triplet residuals, orthogonality, sparse low-rank shape/nnz/selected-value/Frobenius behavior, tight-budget fail-closed behavior, no partial arrays on tight-budget failure, and recovery, plus the selected generated comparison for `partial_svd_diag6_k2` proving fixture-local diagonal top-k singular-value agreement, residual, orthogonality, and diagonal projector diagnostics against the source-controlled dense SVD reference helper | no LAPACK, NumPy, SciPy, or broad SVD parity; no broad partial-SVD correctness; no raw singular-vector identity; no vector sign/orientation identity; no broad vector/subspace, rectangular, nonsymmetric, repeated-spectrum, rank-deficient null-space, pseudoinverse/minimum-norm, sparse-output/drop-tolerance optimality, convergence-rate, partial-result, broad hosted CI, performance, platform, package, ABI, or state-of-the-art claim |

Interpretation:

- README and tutorial wording may mention direct-solver selection and failure
  behavior, but must keep external-oracle confidence tied to named test owners.
- Later comparison work should reuse this table as a wording input before
  making public comparative claims.
- Sprints 121-125 add bounded QR, SVD, and partial-SVD evidence lanes. Sprint
  140 adds the clustered/repeated generated partial-SVD corpus lane, and Sprint
  151 adds rank-deficient rectangular projector, sparse low-rank output, and
  fail-closed recovery generated partial-SVD corpus lanes. These lanes prove
  only the named fixtures and owner-local behaviors listed above.
- Any future external oracle lane needs a family-local boundary artifact before
  implementation, then a validation artifact before public wording changes.

### Selected Oracle Freshness Gate

Use the selected oracle freshness gate when you need the maintained
QR + partial-SVD generated report family to be current. The selected target
authority is `tests/corpus/manifests/selected_report_targets.tsv`, specifically
`SRT-ORACLE-QR-PSVD-LOCAL`; update that row when the selected fixture set,
expected rows, required artifacts, workflow artifact, support tier, freshness
policy, claim scope, non-claims, or owner changes.

```sh
make report-index-oracle-freshness
```

The target builds the static library if needed, runs
`python3 scripts/run_corpus_oracle.py --include-solver-qr --include-partial-svd`,
and then runs
`python3 scripts/normalize_report_index.py --family oracle --require-generated oracle --check-freshness`.

Expected selected oracle output paths are derived from the manifest-owned
artifact contract and current generator:

- `build/corpus/oracle/corpus.oracle.tsv`
- `build/corpus-reports/index.tsv`
- `build/corpus-reports/skips.tsv`
- `build/corpus-reports/manifest.txt`

The required gate reads its total expected row count and selected fixture-key
set from the selected-target manifest. It fails missing, stale, failing,
partial, missing-solver-family, or missing-fixture-key selected oracle output
with diagnostics that name the artifact or manifest path and the regeneration
command. Per-solver-family bucket checks remain normalizer-owned compatibility
guards because the selected-target manifest owns the total count and fixture
keys rather than bucketed solver-family counts.

Generated oracle/report artifacts stay under ignored `build/` paths. Do not
commit them as Sprint 152 proof. Sprint 159 mirrors this selected gate in the
reviewed Linux hosted report-freshness lane and uploads split oracle artifacts
for reviewer inspection. The generated row metadata remains local-only and
fixture-local; the hosted lane proves only that the selected gate ran and
passed on the reviewed Linux CI surface. It is not release evidence, package
proof, ABI proof, broad platform proof, performance proof, external-library
parity, broad QR correctness, broad partial-SVD correctness, or
state-of-the-art evidence.

### Selected Comparison Freshness Gate

Use the selected comparison freshness gate when you need the selected QR,
partial-SVD, LU, and Cholesky comparison report families to be current. The
selected target authority is `tests/corpus/manifests/selected_report_targets.tsv`;
update the `SRT-COMP-*` rows when selected targets, expected rows, expected row
IDs, commands, artifacts, required files, workflow artifacts, support tiers,
freshness policies, claim scopes, non-claims, or owners change.

```sh
make report-index-comparison-freshness
```

The target builds the static library if needed, runs the manifest-selected
comparison generators, and then runs
`python3 scripts/normalize_report_index.py --family comparison --require-generated comparison --check-freshness`.

Expected selected comparison output paths, selected row IDs, and expected row
counts are the `artifact_pattern`, `required_files`, `expected_row_ids`, and
`expected_rows` fields in the selected-target manifest. Do not add a second
authoritative target list to this guide.

The selected comparison gate is mirrored by reviewed Linux and macOS hosted
report-freshness lanes. Sprint 190 adds one bounded Windows hosted workflow
path for `cholesky-spd-tridiag-5` with the target-specific freshness command
`python scripts/normalize_report_index.py --family comparison --require-generated comparison --check-freshness --selected-target cholesky-spd-tridiag-5` and
artifact `sprint190-windows-selected-comparison-cholesky`. Sprint 208 reviewed
current hosted evidence for that exact path and strengthened selected Cholesky
manifest, workflow/PowerShell, and normalizer guards. Sprint 223 aligns the
selected manifest and generator. The accepted claim is:
“Selected Cholesky SPD tridiagonal solve comparison rows are fresh for the
named fixture on reviewed Linux, macOS, and Windows hosted lanes against the
selected source-controlled dense Cholesky reference helper.” PR #247 records
the exact-head selected Windows job and audited six-file artifact; a later
commit requires a new audit. Sprint 224 accepts the named QR incompatible
Windows selected target `qr-incompatible-ls`. Its bounded claim is:
“Selected QR incompatible least-squares comparison rows are fresh for the
named fixture on reviewed Linux, macOS, and Windows hosted lanes against the
selected source-controlled dense reference helper.” PR #248 records the final
changed-head MSVC job and six-file artifact audit; a later commit requires
a new audit.
These hosted lanes do not promote selected oracle freshness on macOS, selected
oracle freshness on Windows, selected benchmark freshness on Windows, broad
Windows report freshness, broad report-index freshness, unselected comparison
families, package/ABI support, performance, release readiness,
external-library parity, or state-of-the-art status.

The Sprint 182 deferral remains active for every Windows report freshness
surface outside the named Cholesky and QR selected workflow paths. Keep
`windows` out of other selected rows until their own evidence, metadata and
guards are reviewed together.
If a local PowerShell
check is unavailable, record that as an environment residual rather than
promoting or weakening the Windows report freshness interpretation.

### Windows PowerShell Validation Ownership

Use the owned Windows PowerShell validation command when changing
`.github/workflows/windows-ci.yml`, selected report target metadata, selected
report artifact names, Windows report freshness wording, or the maintained
Windows support interpretation:

```sh
make windows-powershell-validate
```

The Make target runs `python3 scripts/validate_windows_powershell.py`. The
script validates the selected Windows workflow PowerShell snippets, selected
report manifest references, bounded selected Cholesky workflow markers, hosted
validation wiring, and Windows/PowerShell claim-boundary anchors. It does not
run CMake, CTest, report generators, uploads, package-manager proofs, or
generated report freshness commands.

Local interpretation:

- exit `0` means `pwsh` was available locally and the selected Windows
  PowerShell snippets parsed successfully after structural checks passed
- exit `2` means structural checks passed but local `pwsh` was unavailable;
  this is environment blocker evidence, not pass evidence
- exit `1` means the validator found structural, claim-boundary, hosted
  wiring, missing-`pwsh` fail-closed, or PowerShell parse failure

Hosted interpretation:

- `.github/workflows/windows-ci.yml` runs the dedicated
  `powershell-validation` job on `windows-2022`
- the hosted job runs
  `python scripts/validate_windows_powershell.py --require-pwsh`
- `--require-pwsh` makes missing PowerShell fail closed on the hosted runner
- a passing hosted job proves validation ownership and parseability for the
  selected PowerShell snippets only

Keep the hosted validation lane separate from report freshness. The lane must
not upload selected report artifacts, run selected report generation commands,
alter selected target `workflow_platforms`, or claim Windows report
freshness. The separate `selected-comparison-freshness` workflow job is the
only Sprint 190 Windows report path, and it is limited to
`cholesky-spd-tridiag-5`. Any broader Windows report freshness promotion must
add a Windows-safe generation path, exact selected upload scope,
selected-target manifest metadata, and guard updates in the same reviewed
change.

The selected QR, LU, and Cholesky solve families use these six row names:

- `project_status`
- `baseline_status`
- `residual_norm`
- `solution_norm`
- `solution_values`
- `project_vs_baseline_max_abs_delta`

The selected `partial_svd_diag6_k2` family contributes ten rows:

- `project_status`
- `baseline_status`
- `singular_value_0`
- `singular_value_1`
- `singular_values_max_abs_delta`
- `residual_norm`
- `u_orthogonality`
- `v_orthogonality`
- `u_projector_diag`
- `v_projector_diag`

Interpret the generated rows as fixture-local QR minimum-norm, QR compatible
least-squares, QR incompatible least-squares, partial-SVD diagonal top-k,
linked-list LU square-solve, and Cholesky SPD tridiagonal solve comparison
evidence only. The generated rows remain `local_only`. `skip` and `defer` rows
are visible non-proof states, and optional NumPy or SciPy absence cannot create
pass evidence. The comparison families do not claim broad QR, broad
least-squares parity, broad LU or nonsymmetric solve correctness, LU CSR
parity, broad Cholesky correctness, broad SPD coverage, Cholesky reordering
parity, CSC-vs-linked-list parity, fill superiority, broad SVD or partial-SVD
correctness, raw QR basis identity, raw singular-vector identity, vector
sign/orientation identity, LAPACK, NumPy, SciPy, SuiteSparse, Eigen, release,
broad platform support, package-manager behavior, shared-library ABI,
performance, or state-of-the-art proof.

### QR Corpus Maintenance

The Sprint 139/Sprint 150 QR corpus lane is maintained as a fixture-local
confidence path, not as a broad QR parity claim. It covers the
`qr_rank_deficient_6x4_nullspace_v1` seed plus the Sprint 150
rank-deficient rectangular and underdetermined minimum-norm fixture families.
The selected Sprint 150 fixture keys are:

- `qr_rankdef_duplicate_5x4_v1`
- `qr_rankdef_dependent_row_4x3_v1`
- `qr_underdetermined_minnorm_2x4`
- `qr_minnorm_3x6_exact_values`
- `qr_minnorm_5x10_exact_values`

Together with the seed fixture, the QR corpus lane proves only named
rank/nullity, nullspace residual/subspace, and underdetermined minimum-norm
status/residual/norm/value rows.

Use these commands to regenerate and interpret the lane from a clean local
checkout:

```sh
python3 scripts/validate_corpus_schema.py
make build/test_qr_corpus && ./build/test_qr_corpus
python3 scripts/run_corpus_oracle.py --include-solver-qr
```

The focused C proof should report `14` passing `test_qr_corpus` tests. The
opt-in oracle command should write
`build/corpus/oracle/qr_rank_deficient_6x4_nullspace_v1.oracle.tsv` with three
generated-reference rows plus `23` `solver_family=qr` rows for the seed and
Sprint 150 QR fixtures. The report index under
`build/corpus-reports/index.tsv` should show those QR rows as `pass`; optional
external-data rows belong in `build/corpus-reports/skips.tsv` and remain
skip/defer policy evidence only. The manifest under
`build/corpus-reports/manifest.txt` should record the command, row count,
solver families, the selected six QR fixture keys, `solver_qr_row_count=23`,
and `partial_svd_row_count=0` for a QR-only run.

Use the QR-only oracle command for focused QR debugging. Use
`make report-index-oracle-freshness` for the selected combined freshness gate;
the QR-only run does not satisfy the Sprint 152 selected row-count policy by
itself.

Treat a QR corpus report as stale or non-interpretable when any of these are
true:

- `tests/test_qr_corpus.c`, `tests/test_qr_helpers.h`, corpus fixture rows,
  expected-result rows, generator metadata, schema files, or
  `scripts/run_corpus_oracle.py` changed after the report was generated.
- The command, commit, branch, compiler, configuration, support tier, or
  generated path recorded in the manifest does not match the report being
  reviewed.
- The QR oracle file is missing the `23` `solver_family=qr` rows, reports a
  solver QR row count other than `23`, omits `qr` from the solver families,
  omits any selected QR fixture key, or emits any non-pass comparison status
  for the maintained QR rows.
- Optional SuiteSparse or external-data skip/defer rows are being treated as
  QR pass evidence.

Support tier remains `local_only` for this QR lane until a later sprint
promotes reviewed hosted-platform evidence. Generated oracle/report files stay
ignored build artifacts; `scripts/run_corpus_oracle.py` clears stale generated
oracle/report outputs before writing the current run so normalization reads the
current local lane only. Source-controlled confidence lives in the fixture
metadata, expected rows, `test_qr_corpus`, and the reproducible command.

Remaining QR residuals after Sprint 139:

- Global rank-threshold policy remains open because it needs tolerance-family
  design across scales and perturbations, not a single nullspace fixture.
- Broad rank-deficient least-squares, residual-only solve, and minimum-norm
  behavior remain open because they need solve-side fixtures and separate
  oracle semantics.
- COLAMD/reordered QR behavior remains open because ordering semantics and
  fill behavior are distinct from the nullspace residual lane.
- SuiteSparse and external-library parity remain open until optional-data
  provenance, reviewed platform runs, and external-reference boundaries are
  promoted.
- Raw Q-basis/sign/orientation parity is intentionally not closed; Sprint 139
  compares residual/subspace-safe behavior instead.
- Partial-SVD clustered/repeated, rank-deficient rectangular, sparse low-rank
  output, and fail-closed recovery follow-through are now covered by
  `tests/test_svd_partial_corpus.c` and the selected local oracle freshness
  gate;
  broader repeated-spectrum, raw vector identity, broad sparse-output
  optimality, external-library parity, performance, platform/package/ABI, and
  state-of-the-art claims remain out of scope.

### Partial-SVD Corpus Maintenance

The Sprint 140/Sprint 151 partial-SVD corpus lane is maintained as a
fixture-local confidence path, not as broad partial-SVD parity or product
quality proof. The selected fixture keys are:

- `partial_svd_clustered_repeated_diag8x6_k3_v1`
- `partial_svd_rankdef_diag6x4_k2_range_projector_v1`
- `partial_svd_lowrank_rect5x7_k3_sparse_output_v1`
- `partial_svd_fail_closed_diag6_k2_v1`

Together, these fixtures prove only named top-k value, rank, selected
subspace-projector, triplet-residual, orthogonality, sparse-output
shape/nnz/selected-value/Frobenius, fail-closed, no-partial-array, and recovery
rows.

Use these commands to regenerate and interpret the lane from a clean local
checkout:

```sh
python3 scripts/validate_corpus_schema.py
make build/test_svd_partial_corpus && ./build/test_svd_partial_corpus
python3 scripts/run_corpus_oracle.py --include-partial-svd
python3 scripts/normalize_report_index.py --family corpus --family oracle --check
python3 scripts/normalize_report_index.py --family oracle --check-freshness
```

The focused C proof should report `10` passing `test_svd_partial_corpus` tests.
The opt-in oracle command writes `build/corpus/oracle/corpus.oracle.tsv` with
three QR generated-reference rows plus `26` `solver_family=partial_svd` rows
for the maintained partial-SVD fixtures. The manifest should record
`partial_svd_row_count=26`, `solver_families=partial_svd,unknown`, the command,
the current commit/branch, and all four selected partial-SVD fixture keys. The
normalized corpus/oracle index should currently contain `105` rows when the
generated local oracle output is present.

Use the partial-SVD-only oracle command for focused partial-SVD debugging. Use
`make report-index-oracle-freshness` for the selected combined freshness gate;
the partial-SVD-only run does not satisfy the Sprint 152 selected row-count
policy by itself.

Treat a partial-SVD corpus report as stale or non-interpretable when any of
these are true:

- `tests/test_svd_partial_corpus.c`,
  `tests/test_svd_partial_shared_helpers.h`, corpus fixture rows,
  expected-result rows, generator metadata, schema files,
  `scripts/validate_corpus_schema.py`, `scripts/run_corpus_oracle.py`, or
  `scripts/normalize_report_index.py` changed after the report was generated.
- The command, commit, branch, platform, compiler, configuration, support tier,
  or generated path recorded in the oracle rows or manifest does not match the
  report being reviewed.
- The oracle output lacks the expected `8`, `7`, `6`, and `5` generated rows
  for the four selected fixtures, reports a partial-SVD row count other than
  `26`, omits `partial_svd` from solver families, omits any selected
  partial-SVD fixture key, or emits any non-pass comparison status for the
  maintained partial-SVD rows.
- Normalized oracle freshness reports stale rows. Default freshness may warn,
  but `--strict-generated --check-freshness` or
  `--require-generated oracle --check-freshness` should fail stale strict
  oracle evidence when a current partial-SVD report is required.

Support tier remains `local_only` for this partial-SVD lane until a later
sprint promotes reviewed hosted-platform evidence. Generated oracle/report
files stay ignored build artifacts. Source-controlled confidence lives in the
fixture metadata, generator metadata, expected rows, focused C proof-owner
tests, normalized report-index tests, and reproducible commands.

## Sprint 103 Iterative, Spectral, and SVD Evidence Boundary Snapshot

Sprint 103 added bounded comparison evidence for iterative, eigensolver, and
SVD workflows. These lanes improve residual, orthogonality, rank, and
convergence-profile confidence for named fixtures. They do not establish broad
external package parity.

| Family / lane | Public guidance level | Maintained evidence owner | Evidence boundary | Residual / quality interpretation | Non-claims |
|---|---|---|---|---|---|
| BiCGSTAB nonsymmetric convergence | Use as a Krylov option for nonsymmetric systems where residual convergence is checked by the caller | `tests/test_bicgstab.c` | deterministic known-solution solve checked against LU, internal GMRES(30)+ILU comparison on `steam1`, and one declared non-convergence budget boundary | relative residuals are fixture-local solve-quality checks; the GMRES comparison is an internal consistency cross-check, not an external oracle | no PETSc, SciPy, Trilinos, or broad nonsymmetric parity claim; no portable iteration-count or performance claim |
| LOBPCG closed-form and preconditioned fixtures | Use for symmetric eigenvalue workflows that can tolerate fixture-local Ritz residual interpretation | `tests/test_eigs_lobpcg.c` | closed-form Laplacian eigenvalues with vector orthogonality plus `bcsstk04` LDLT-versus-IC(0) residual/orthogonality comparison | Ritz residuals and `result.residual_norm` are local quality criteria for the requested eigenpairs; preconditioner deltas are descriptive except where the fixture asserts a threshold | no ARPACK, SciPy, PETSc, Trilinos, or broad eigensolver parity claim; no portable preconditioner superiority claim |
| Thick-restart exact diagonal fixture | Use as bounded regression evidence for restarted symmetric eigenvalue extraction | `tests/test_eigs_thick_restart.c` | exact diagonal eigenvalue fixture with Ritz residual, orthogonality, and bounded peak-basis checks | residuals are checked against exact diagonal eigenpairs; grow-`m` agreement elsewhere remains internal comparison evidence | no ARPACK parity claim; no broad memory, restart, or performance claim beyond the named bounded-basis fixture |
| SVD deterministic rank and full-UV fixture | Use for singular-value, reconstruction, orthogonality, and rank-threshold confidence on deterministic fixtures | `tests/test_svd.c` | exact diagonal singular values `{9, 5, 2, 1e-9, 0, 0}`, full-mode reconstruction residual, U/Vt orthogonality, and explicit rank thresholds | reconstruction residual and orthogonality are separately computed test metrics; rank evidence is tied to the declared tolerances `1e-10` and `1e-8` | no LAPACK, NumPy, SciPy, or broad SVD parity claim; external helper evidence remains limited to named Sprint 121-123 fixtures |

Evidence-type interpretation:

- external dense-reference evidence remains limited to named direct-solver
  lanes plus bounded SVD, QR, and partial-SVD fixture lanes in Sprints 121-123
- deterministic fixture evidence means expected values are constructed inside
  the project and checked directly by the owning test
- internal consistency evidence means one project solver or configuration is
  compared with another project solver or configuration
- residual and orthogonality evidence is a named-fixture quality criterion, not
  a substitute for external package parity
- absent in this snapshot means Sprint 103 did not add an external
  helper-backed comparison lane for that family; later Sprint 121-123 lanes are
  tracked in the Sprint 102 table and Sprint 123 artifacts

Documentation wording rules:

- prefer "bounded", "named fixture", "deterministic fixture", and "internal
  consistency cross-check" when describing Sprint 103 evidence
- avoid "external parity", "ecosystem parity", "state of the art proof", or
  broad package-comparison wording unless a future sprint adds and validates a
  maintained helper-backed lane
- treat iterative solver iteration counts, final relative residuals,
  convergence flags, stagnation flags, residual-history counts, and breakdown
  flags as `sparse_iter_result_t` diagnostics unless a test artifact defines
  an explicit threshold
- treat `SPARSE_ERR_NOT_CONVERGED` as a normal algorithmic terminal for APIs
  that document populated approximate-solution/result fields, not as a generic
  hard failure or singularity diagnostic; it usually means budget exhaustion,
  while MINRES also uses it for unresolved preconditioner/Lanczos/QR breakdown
  and identifies that case with `result.breakdown`
- use `result.residual_norm` carefully: iterative solvers report solve
  residuals, eigensolvers report Ritz residual summaries, and SVD reconstruction
  residuals are test-computed metrics rather than a public SVD result field
- treat QR rank/nullity/nullspace diagnostics as QR-local and tolerance-local
  unless a named fixture owns a narrower evidence row
- treat SVD rank, condition, triplet residual, orthogonality, and low-rank
  diagnostics as SVD-local; do not rewrite them as raw singular-vector
  identity, repeated-spectrum ordering, or broad sparse-output optimality
- treat eigensolver AUTO backend selection as routing telemetry through
  `sparse_eigs_t.backend_used`; do not cite it as backend superiority

## Sprint 98 Assurance Topology Snapshot

Sprint 98 widened assurance evidence in two bounded lanes and audited coverage
and workflow topology without widening those surfaces.

| Evidence class | Owner | Validation command | Interpretation |
|---|---|---|---|
| LDLT CSC external correctness | `tests/test_ldlt_csc.c` plus `tests/ldlt_external_dense_reference.py` | `make build/test_ldlt_csc && ./build/test_ldlt_csc` | bounded deterministic KKT solve comparison on `kkt5` and `kkt10` |
| Reorder/fill calibration | `make bench-reorder-sprint86` / `bench_reorder --sprint86-slice --skip-factor` | `make bench-reorder-sprint86` | bounded two-fixture artifact; `nnz_L` is the fill field and `reorder_ms` is local timing context |
| Coverage topology | `make coverage`, `make coverage-lcov`, `make coverage-gcovr`, and Linux supplemental coverage workflow | no Sprint 98 validation command added | audited but not widened; coverage remains tree-mutating and supplemental |
| Workflow topology | `.github/workflows/ci.yml`, `.github/workflows/macos-ci.yml`, `.github/workflows/windows-ci.yml` | no Sprint 98 workflow lane added | audited but not widened; reviewed, supplemental, and staged platform claims stay unchanged |

Interpretation:

- this snapshot is a maintainer map, not a new public claim surface
- do not move proof ownership out of the family-local test owners without a
  separate extraction boundary
- do not treat the Sprint 98 runtime/fill artifact as canonical reporting or a
  portable timing gate
- do not imply that audited coverage or workflows gained new reviewed scope

## Configuration Surface Ownership

Epic 6 Phase 1 moved the highest-value analysis/reorder env-var controls onto
the public typed `sparse_analysis_opts_t.reorder_opts` surface.

Current precedence:

1. explicit typed option value
2. legacy compatibility override when the typed field stays unspecified
3. internal default policy

Interpretation:

- caller-facing docs and headers should present the typed path as the preferred
  control surface
- env vars should be described as compatibility overrides, not as the primary
  front door for new callers
- maintainer-facing docs should keep the precedence rule explicit so future
  cleanup does not drift back into contradictory wording

Current public typed analysis/reorder controls include:

- supernodal etree postorder
- ND root bisection mode
- ND root spectral cutoff
- ND coarsening strategy
- ND coarsest bisection strategy
- ND separator-lift strategy
- ND separator-lift weight scheme
- ND coarsening floor-ratio divisor

Current residual deferred configuration queue:

- compatibility-only legacy alias:
  - `SPARSE_ND_SUPERNODAL_POSTORDER`
- internal/default-policy-only analysis-time control:
  - `SPARSE_ND_COARSENING_CV_FALLTHROUGH`
- compatibility-first FM policy overrides lowered through one internal owner:
  - `SPARSE_FM_FINEST_STRATEGY`
  - `SPARSE_FM_ENSEMBLE_STRATEGIES`
  - `SPARSE_FM_FINEST_PASSES`
  - `SPARSE_FM_INTERMEDIATE_PASSES`
  - `SPARSE_FM_ANNEALING_SCHEDULE`
  - `SPARSE_FM_THICK_RESTART_PERTURB`
  - `SPARSE_FM_GAIN_NOISE_SCHEDULE`
- explicitly deferred developer-only debug/profile surfaces:
  - `SPARSE_ND_PROFILE`
  - `SPARSE_QG_PROFILE`
  - `SPARSE_HCC_DEBUG`
  - `SPARSE_FM_ENSEMBLE_DEBUG`
  - `SPARSE_FM_THICK_RESTART_DEBUG`
  - `SPARSE_FM_ANNEALING_DEBUG`
  - `SPARSE_FM_GAIN_NOISE_DEBUG`

Interpretation:

- do not silently promote deferred env vars into the public API
- recognized FM compatibility env vars now parse once at the graph
  orchestration boundary and lower into one internal typed FM
  policy/runtime contract
- the refinement subsystem is no longer a second independent FM parser
- that narrowed internal ownership does not by itself create a public typed FM
  option family
- do not imply that the remaining env-var queue is gone; it is now smaller and
  intentionally bounded
- when future sprints move another control, update the typed path, the
  precedence wording, and this residual queue together

Current maintained proof ownership after Sprint 73 Day 12:

- `tests/test_graph.c` owns the graph/FM compatibility and internal-precedence
  proof surface for:
  - FM-family compatibility env behavior
  - `SPARSE_HCC_DEBUG` internal override precedence
- `tests/test_reorder_nd.c` owns the ND typed/default/env and internal-
  precedence proof surface for:
  - typed analysis ND controls overriding compatibility env vars
  - internal/default-policy ND fallback behavior
  - `SPARSE_ND_PROFILE` internal override precedence
- `src/sparse_reorder_amd_qg.c` and `SPARSE_QG_PROFILE` remain explicitly
  deferred support-only context:
  - no new proof owner should be implied for that lane until a later sprint
    actually changes its maintained contract
- examples and benchmarks stay non-owner support surfaces on this lane:
  - `examples/example_analysis.c` remains adoption/teaching context
  - `bench_reorder` and `bench_amd_qg` remain benchmark/reporting context
  - they do not replace the focused proof owners above

## OpenMP and Runtime-Control Model

OpenMP support is intentionally narrower than the broader `SPARSE_*`
compatibility environment-variable story.

Current interpretation:

- serial builds remain the default product path
- `SPARSE_OPENMP` is a compile-time build option, not a runtime policy object
- the library does not expose a public thread-pool, per-call thread limit, or
  `sparse_set_num_threads` API
- OpenMP team size, affinity, and nested-parallelism behavior remain owned by
  the OpenMP runtime (`OMP_NUM_THREADS`, vendor runtime settings, and caller
  process configuration)
- `SPARSE_MUTEX` is a separate matrix-mutation safety build option and should
  not be described as OpenMP runtime control
- graph/reorder `_Thread_local` overrides are internal scope mechanisms; they
  protect concurrent calls but do not form a public thread-control surface

Current OpenMP implementation owners:

- `src/sparse_matrix.c` owns row-parallel linked-list SpMV and block SpMV
- `src/sparse_eigs.c` owns inner-axis MGS reorthogonalization for Lanczos
  paths, gated by `SPARSE_EIGS_OMP_REORTH_MIN_N`
- solver, SVD, and graph paths may reach OpenMP indirectly through SpMV or
  eigensolver calls; do not add outer OpenMP regions without a fresh
  nested-parallelism and oversubscription validation plan

Validation interpretation:

- docs-only runtime wording changes need docs hygiene
- any `.c` or `.h` OpenMP/runtime cleanup, including comments beside pragma
  owners, should run `make format && make lint && make test`
- behavior changes to OpenMP scheduling or thresholds also need focused OpenMP
  validation and eigensolver/SVD owner tests where relevant
- do not silently translate `SPARSE_*` compatibility env vars into OpenMP
  thread counts
- do not promote thread-local internal override scopes into public runtime
  controls in user-facing docs

## Documentation Ownership Rules

Sprint 48 exists because too much maintainer policy drifted into user-facing
docs. Use these ownership rules going forward.

### `README.md`

`README.md` should stay the user/operator entry point.

It should keep:

- quick-start material
- build/test essentials
- high-level feature map
- concise operator-quality command map
- compact cross-platform quality table
- direct links to deeper docs

It should not become the full maintainer-policy home again.

### `docs/maintainer_guide.md`

This guide should own repository-wide maintainer policy such as:

- reviewed baseline interpretation
- warning authority
- dead-code meaning
- documentation ownership rules
- lifecycle/cancellation maintainer expectations
- stable style/norm reminders that affect multiple docs

### `docs/tutorial.md`

The tutorial should keep user-facing teaching flow and behavioral guidance
needed to use the library.

It should not carry long maintainer-policy blocks when a concise reference to
this guide is enough.

### Public headers

Public headers should keep concise API-local caveats needed at call sites.

They should not expand into long maintainer-policy explanations if the same
policy is already owned here.

When cleaning public headers, treat the change as API-surface work even if the
intended edit is comment-only:

- keep function purpose, shape assumptions, ownership/lifetime rules, output
  buffer sizes, NULL/error returns, mutation guarantees, option defaults,
  result-field semantics, backend behavior, and required non-claims at the
  call site;
- shorten sprint history, benchmark narratives, report/CI ownership detail,
  and tutorial-scale examples when a link to README, examples, cookbook,
  solver-selection, benchmarks, install docs, or this guide is clearer;
- do not change declarations, signatures, typedefs, enum values, struct field
  order, macros, include guards, installed header names, or exported names as
  part of documentation cleanup;
- after public header edits, compare declaration-like diff hunks before and
  after the change, scan claim wording, run `git diff --check`, and run
  `make format && make lint && make test`;
- after public-header or API-comment cleanup, check whether
  `docs/api_reference.md` needs a header table or ownership update and whether
  `docs/api/html/` should be refreshed or explicitly treated as stale/partial.

### API reference and generated Doxygen HTML

`docs/api_reference.md` is the user-facing API reference entry point. It should
stay compact and should route exact declarations back to the public headers
under `include/`.

`docs/api/html/` is generated Doxygen output from the configured input set in
`Doxyfile`. The maintained Sprint 179 product decision keeps this tree
local-only and ignored rather than committed, hosted, or artifact-published.
Sprint 186 retained that decision during closeout, Sprint 204 strengthened its
local checks, and Sprint 213 is the latest local-only publication decision and
workflow/routing guard owner.

Use this command to refresh and validate the local generated API view and its
source-controlled routing:

```bash
make api-docs-freshness
```

Interpretation:

- `make docs-check` runs Doxygen and then checks generated page coverage and
  freshness for checked-in public headers under `include/`;
- `make api-docs-freshness` runs `docs-check` plus the local-only generated
  output guard and `api-docs-routing`;
- `api-docs-local-only` proves `docs/api/` remains ignored, untracked, and
  unstaged and that workflows do not combine generated API output paths with
  artifact, Pages, or publication semantics;
- `api-docs-routing` proves user-facing docs route API readers to
  `docs/api_reference.md`, checked-in public headers, `Doxyfile`,
  workflow guides, and the INSTALL support/readiness matrix rather than to
  generated HTML or hosted API publication links;
- the generated API support tier is `local_only`; the supported
  source-controlled reference path is `docs/api_reference.md` plus checked-in
  public headers under `include/`;
- the generated HTML is current only for the branch and checkout where the
  selected freshness command just passed;
- generated `sparse_version.h` remains an installed-header policy row derived
  from `VERSION` and `include/sparse_version.h.in`, not an expected Doxygen
  page under the current input set;
- local generated output under `docs/api/html/` is not source-controlled,
  hosted, artifact-published, or release evidence.

Treat generated API HTML as stale or partial when public header comments changed
after the last successful `make api-docs-freshness`, new checked-in public
headers do not have generated pages, Doxygen warnings appear without triage, or
generated installed headers are expected to appear even though they are outside
the configured Doxygen input set.

Generated API local-only repair workflow:

1. Reproduce with `make api-docs-freshness`.
2. If Doxygen output is missing or stale, rerun `make docs-check` and inspect
   `Doxyfile`, checked-in public headers under `include/`, and generated
   `docs/api/html/` output.
3. If the local-only guard fails, inspect `git status --short --ignored
   docs/api include/sparse_version.h`, `.gitignore`, and workflow path changes
   for generated API output, broad `docs/` uploads, archive staging, Pages
   deployment, or release artifact publication.
4. If routing fails, inspect README, INSTALL, `docs/api_reference.md`, tutorial,
   cookbook, solver-selection, and maintainer-guide links for generated
   `docs/api/` targets, hosted generated API URLs, repository release/artifact
   URLs, or missing source-controlled route markers.
5. Repair source documentation, Doxygen comments, workflow paths, or guard
   fixtures first; do not hand-edit ignored generated HTML as evidence.

Expected repair artifacts are regenerated local `docs/api/html/` output plus
passing `api-docs-coverage`, `api-docs-local-only`, and `api-docs-routing`
checks. They are not retained generated-doc artifacts.

#### Structured workflow guard

The workflow publication check reads every `.yml` and `.yaml` file under
`.github/workflows/` with the pinned `PyYAML==6.0.3` dependency in
`requirements-api-docs.txt`. Linux and macOS CI install that requirement in
an isolated virtual environment. For a local reproduction from the repository
root, use a virtual-environment Python path appropriate for your host:

```bash
python3 -m venv /tmp/api-docs-reader-venv
/tmp/api-docs-reader-venv/bin/python -m pip install -r requirements-api-docs.txt
make api-docs-local-only API_DOCS_PYTHON=/tmp/api-docs-reader-venv/bin/python
/tmp/api-docs-reader-venv/bin/python tests/test_api_docs_workflow_reader.py
/tmp/api-docs-reader-venv/bin/python tests/test_api_docs_workflow_policy.py
/tmp/api-docs-reader-venv/bin/python tests/test_api_docs_workflow_mutations.py
```

`make api-docs-local-only` runs `docs-check` first, so it also requires
Doxygen. The focused Python tests exercise the reader and policy but do not
replace the integrated gate. A missing PyYAML installation is a setup failure,
not permission to skip the publication check.

The reader preserves workflow, job, and step boundaries and source locations.
It handles block and flow collections, static anchors and aliases, quoted and
block `run` scalars, and YAML comments. The effective shell comes from the
step's `shell`, then job `defaults.run.shell`, then workflow
`defaults.run.shell`, then a recognized runner default. The policy checks
generated API references in action identities, inputs, environment values,
and active commands; broad docs or repository publication paths; and
same-job, ordered staging into a later upload or publisher. An unrelated
upload or a different job does not inherit a staged path.

Action path inputs are split into entries, with backslashes treated as path
separators, dot segments normalized, and case folded for matching. Shell
commands are interpreted separately using the effective shell. Staging and
publisher recognition covers the explicit POSIX and PowerShell command forms
in `scripts/api_docs_workflow_staging.py`; this is not general shell analysis.
The current maintained `cmd` steps have been inspected, but arbitrary `cmd`
or unknown-shell staging is not a coverage claim. Add a focused fixture and
review before relying on a new command family or shell form.

Malformed YAML, duplicate keys, unknown aliases, cycles, merge keys, custom
tags, missing `run`/`uses`, and unsupported job or step shapes fail at the
reader. Dynamic or unresolved action identities and publication paths fail
at policy validation. For a rejection, run the reader or policy directly to
separate parsing from publication analysis:

```bash
/tmp/api-docs-reader-venv/bin/python scripts/api_docs_workflow_reader.py .
/tmp/api-docs-reader-venv/bin/python scripts/api_docs_workflow_policy.py .
git status --short --ignored docs/api
```

Reader errors identify the workflow file, line, column, and parse or
unsupported-feature reason. Policy errors identify the file, line, column,
`jobs.<job>` and, where applicable, `steps[<zero-based index>]`. A staging
error can point to its producing `run` step, so inspect later upload steps in
the same job as well. The shell guard delegates workflow checks to this
structured policy; rerun the direct policy command to isolate workflow
diagnostics from Git-state, Doxyfile, or wording failures.

For unsupported YAML, use a supported static form and add a reader fixture
before expanding the grammar. For an unresolved action identity or dynamic
publication path, make the identity and source path explicit and add a policy
fixture; do not suppress the check. A syntactically valid but unclassified
third-party action is not proof that the action cannot publish: review its
inputs and add a targeted fixture before depending on it for a new workflow
route. Repair path ownership in the indicated job and inspect any upstream
staging command before changing the policy. If generated HTML publication is
actually required, reopen the product decision with hosting or retention,
freshness, routing, rollback, and security evidence. A guard pass or bypass
does not authorize hosted HTML, a retained CI artifact, a release asset, or
committed generated output.

API reference guidance may say that public headers own exact declarations and
call-site contracts and that `make api-docs-freshness` generates and validates
local Doxygen HTML while enforcing local-only generated-output staging and API
routing. It must not imply dynamic ABI compatibility, shared-library support,
package-manager distribution, broad Windows Makefile or Windows `pkg-config`
parity, external-library parity, portable runtime guarantees, hosted
documentation publication, retained generated-doc artifacts,
source-controlled generated HTML, artifact-published generated HTML, release
evidence, or completeness beyond the configured Doxygen input set.

When reviewing generated API docs changes, reject any patch that:

- adds workflow artifact upload, Pages deployment, hosted API URL, or
  committed `docs/api/` content without reopening the product decision;
- treats `docs/api/html/` as release evidence, hosted documentation,
  package-manager evidence, ABI evidence, broad platform evidence, portable
  performance evidence, or state-of-the-art evidence;
- points user-facing docs directly at generated HTML instead of
  `docs/api_reference.md` and checked-in public headers;
- removes `api-docs-routing` from `make api-docs-freshness` without replacing
  it with an equivalent claim-boundary guard.

Sprint 204 final closeout treats generated API evidence as a guard-backed
local freshness proof, not as a publication milestone. The earlier Sprint 186
hosted-API residual remains historical context. Sprint 213 retained local-only
output and hardened publication/staging guards; any future hosted HTML,
retained CI artifact, or committed generated output path must deliberately
reopen the product decision and validate the selected publication policy before
docs may claim it.

Remaining unclaimed generated API publication options are hosted HTML,
retained generated-doc artifacts, and committed generated HTML. They remain
future options only if a later sprint selects exact hosting, retention,
freshness, routing, rollback, and claim-boundary evidence.

Header-coherence claims should stay declaration-preserving: Doxygen comments
and docs may become clearer, but the claim does not cover declaration-set
changes, ABI support, package support, broad platform parity, external-library
parity, or new solver behavior.

### Local benchmark/example READMEs

`benchmarks/README.md` and `examples/README.md` should keep local usage details
and surface-specific notes.

They should not absorb repo-wide quality policy or warning-policy prose.

### Support truth and quick-reference routing

Sprint 205 keeps `INSTALL.md#support-readiness-matrix` as the public
support/readiness source of truth. Public workflow docs may link to that matrix
instead of repeating package, platform, ABI, generated API, benchmark, Windows,
release, or state-of-the-art caveats in full.

The compact problem-shape route lives in
`docs/cookbook.md#problem-shape-quick-reference`. Treat it as a user routing
surface, not an evidence ledger. It should link to owner docs:

- `docs/solver_selection.md` for detailed solver-family guidance and selected
  evidence boundaries;
- `examples/README.md` for runnable local examples;
- `docs/api_reference.md` for source-controlled API declarations and local-only
  generated API policy;
- `benchmarks/README.md` for benchmark/report interpretation;
- `INSTALL.md#support-readiness-matrix` for current support status.

Do not copy selected target lists, generated report row IDs, residual queue
items, or raw `support_tier` / `claim_boundary` / `freshness_policy` vocabulary
into the quick reference. Keep inline non-claims near high-risk public wording:
static-first install, no package-manager support, no shared-library or dynamic
ABI support, no promoted Windows selected freshness, no hosted generated API
publication, and no portable performance or state-of-the-art claim.

### Diagnostics vocabulary routing

Sprint 205 separates public diagnostics wording from maintainer/report schema
wording. First-use docs should prefer "problem-local residual", "run-local
convergence fields", "QR-local", "SVD-local", "Ritz residual for the requested
eigenpairs", "local measurement artifact", and "selected target" over raw
manifest or schema vocabulary.

Keep `status`, `support_tier`, `claim_boundary`, `freshness_policy`,
`local_only`, `hosted_selected`, `skip`, `defer`, `fresh`, `stale`, `missing`,
and `error` in maintainer/report sections where the surrounding text defines
their meaning. Do not rewrite `skip` or `defer` as pass/fail evidence: `skip`
means optional data or prerequisites are unavailable by policy, and `defer`
means the row or claim is intentionally handed off or residualized.

When public-facing docs need report freshness meaning without exposing raw
report-index state vocabulary, use "current generated output for the selected
gate" and route the detailed interpretation here or to `benchmarks/README.md`.
Preserve exact API names, enum names, field names, and command output when
quoting implementation surfaces.

## Lifecycle and Cancellation Expectations

Maintainers should treat lifecycle and cancellation policy in two layers.

API-local truth:

- stays in the relevant public headers
- stays in focused tutorial prose when it teaches usage

Maintainer interpretation:

- belongs here when the point is policy ownership, documentation placement, or
  cross-surface consistency

Current stable interpretation:

- in-place direct factorization paths can legitimately carry cancellation caveat
  wording in local headers because users need that at the call site
- iterative solvers and eigensolvers generally do not need the same kind of
  input-mutation caveat because they do not factor into `A`
- long repeated lifecycle explanations across README, tutorial, and headers are
  a documentation smell; keep the concise local truth and move the broader
  policy explanation here

Current direct-family interpretation after Sprint 63:

- one-shot LU / Cholesky / LDL^T remain first-class/default peer entry points
- invalid LU pivot/reorder enums and invalid Cholesky reorder/backend enums
  should reject before reorder or factor mutation begins
- stable-pattern repeated direct reuse belongs on the explicit
  `sparse_analyze()` / `sparse_factor_numeric()` / `sparse_factor_solve()` /
  `sparse_refactor_numeric()` lifecycle
- that public repeated-run lifecycle preserves symbolic/permutation setup
  across successful refactors and preserves the previous usable numeric factor
  state on refactor failure
- the large-`n` CSC-backed Cholesky lane now follows that same old-factor-
  preservation rule on both same-pattern non-SPD failure and obvious nnz drift
- the public repeated-run LDL^T lifecycle now also has explicit same-pattern
  parity coverage on the large indefinite KKT lane, including a bounded
  large-`n` CSC-backed property follow-through
- reordered LU and reordered Cholesky one-shot attempts can preserve the
  caller-owned matrix because they factor a temporary reordered working copy
  and publish back only on success
- no-reorder linked-list Cholesky cancellation remains intentionally
  non-bit-identical because the upper triangle is stripped before the first
  emission
- LDL^T keeps the cleanest cancellation story because factor state is owned
  separately from the input matrix

Current maintained proof ownership after Sprint 79 Day 6:

- `tests/test_reorder_nd.c` owns the shared ND compatibility/default-policy
  convergence proof surface
- `tests/test_chol_csc.c` owns the family-local large-`n` analysis-backed
  Cholesky CSC handoff proof surface
- `tests/test_chol_csc.c` also owns the family-local Cholesky CSC publish-back
  ownership proof surface:
  - a writeback-produced shell is factored, solve-ready, and carries the
    published reorder permutation payload
- `tests/test_direct_csc_dispatch.c` owns the cross-threshold Cholesky CSC
  dispatch and forced backend parity proof surface
- `tests/test_direct_csc_regression.c` owns the retained direct-family CSC
  regression bundle:
  - threshold lock
  - Kuu scalar CSC regression
  - row-adjacency structural checks
  - supernodal LDL^T scalar/batched parity
- `src/sparse_ldlt_csc_rowadj.c` owns the private LDL^T CSC row-adjacency
  helper seam:
  - append growth and argument checks remain covered directly in
    `tests/test_ldlt_csc.c`
  - row-adjacency slot swapping is covered directly in `tests/test_ldlt_csc.c`
    and indirectly through symmetric-swap/native-elimination proof paths
  - SuiteSparse row-adjacency structural correctness remains covered in
    `tests/test_direct_csc_regression.c`
- `tests/test_ldlt_backend_dispatch.c` owns the public LDL^T backend selector
  and AUTO/forced dispatch proof surface
- `tests/test_integration.c` owns the public one-shot vs explicit repeated-run
  Cholesky parity and failure-preservation contract
- `tests/test_integration.c` also owns the public repeated-run LDL^T lifecycle
  oracle surface:
  - same-pattern indefinite KKT reuse remains aligned with the one-shot LDL^T
    lane
  - the large-`n` same-pattern LDL^T path above the CSC threshold remains
    aligned with the one-shot CSC-backed LDL^T lane
- `tests/test_integration.c` also owns the matrix-shell reset boundary:
  - `sparse_reset_perms()` invalidates stale reordered one-shot solve
    compatibility and recovers a plain matrix shell
- `tests/test_fuzz.c` owns the bounded seeded generative follow-through for the
  large-`n` CSC-backed lifecycle parity lanes:
  - Cholesky repeated-run lifecycle parity
  - LDL^T repeated-run lifecycle parity
- example surfaces stay example-side:
  - `examples/example_analysis.c` teaches the repeated-run lifecycle
  - it does not replace the regression owners above
- benchmark surfaces stay benchmark-side:
  - `bench_refactor` / `bench_refactor_csc` prove retained repeated-run direct
    workflow/performance behavior
  - `bench_refactor_csc --indefinite-kkt` is the bounded benchmark-side LDL^T
    repeated-run throughput/proof surface
  - `bench_chol_csc` proves the maintained backend/path measurement surface
  - they do not replace the family-local, public oracle, or property ownership
    above

Sprint 106 maintainability ownership additions:

- `src/sparse_qr_householder.c` owns the private QR Householder kernel seam:
  - Householder vector construction and application live here rather than in
    the broad QR factorization owner
  - sparse-mode column extraction and column-sliced Householder application
    also live here because they are part of the same QR-local transformation
    responsibility
  - declarations remain private in `src/sparse_qr_internal.h`; do not promote
    these helpers to public headers without a separate API-design review
- `src/sparse_lu_csr_struct.c` owns LU CSR structural storage mechanics:
  - row storage growth and insertion helpers should grow here instead of
    adding more structural code to `src/sparse_lu_csr.c`
  - numeric elimination, solve, and factor orchestration stay in
    `src/sparse_lu_csr.c`
  - declarations remain private in `src/sparse_lu_csr_internal.h`
- the LDLT CSC row-adjacency seam remains in `src/sparse_ldlt_csc_rowadj.c`;
  future row-adjacency allocation, append, growth, or swap mechanics should
  stay with that owner unless the change is a numeric elimination concern
- test fixture/helper ownership is now deliberately split:
  - `tests/test_graph_fixtures.h` owns reusable graph/reorder synthetic graph
    builders, partition counters, cut helpers, and partition invariant checks
  - `tests/test_direct_solver_helpers.h` owns direct-solver assertion and
    residual helpers that are not family-specific public API checks
  - `tests/test_integration_fixtures.h` owns integration progress-callback
    counters and matrix fixtures used across direct, QR, iterative, and
    eigensolver workflow tests
  - `tests/test_ldlt_csc_fixtures.h` owns LDLT CSC family-local KKT,
    scaled-KKT, and analysis-backed two-pass fixture/setup helpers
  - `tests/test_ldlt_csc_oracle_helpers.h` owns LDLT CSC family-local dense
    oracles, symmetric-swap helpers, and native-wrapper comparison helpers
  - `tests/test_ldlt_csc_native_parity_helpers.h` owns only the selected
    Sprint 211 native parity test bodies moved out of
    `tests/test_ldlt_csc.c`; it reuses the oracle helper API instead of
    duplicating dense/native comparison logic
  - `tests/test_ldlt_csc_supernode_helpers.h` owns LDLT CSC family-local
    supernode fixtures, snapshots, dense-SPD setup, and factor-state
    comparison helpers
- `tests/test_ldlt_csc.c` remains the registered LDLT CSC proof-owner binary
  for the LDLT CSC helper headers:
  - keep `main`, `RUN_TEST(...)` ordering, non-extracted public test bodies,
    test names, fixture values, numerical tolerances, `_POSIX_C_SOURCE`, and
    `TF_ENABLE_EXTERNAL_REFERENCE_HELPER` ownership in `tests/test_ldlt_csc.c`
  - keep the selected Sprint 211 native parity `RUN_TEST(...)` registrations
    in `tests/test_ldlt_csc.c`; only the selected test bodies live in
    `tests/test_ldlt_csc_native_parity_helpers.h`
  - keep external-process dense-reference state and platform skip behavior in
    `tests/test_ldlt_csc.c` unless a later boundary review approves a narrower
    extraction
  - keep the LDLT CSC helper headers family-local and included by
    `tests/test_ldlt_csc.c`; do not promote them to public, shared, or
    production helper APIs
  - run `make ldlt-csc-helper-guard` after helper-layout changes to check
    helper presence, include ownership, selected registration order, moved
    native-parity definition ownership, and Make/CMake/source-list boundaries
  - run `python3 tests/test_ldlt_csc_helper_guard.py` after changing the guard
    itself, and run
    `python3 tests/test_ldlt_csc_native_parity_behavior.py` after changing the
    selected native-parity helper or proof-owner registrations
  - this boundary is a no-behavior-change review-surface reduction; it does
    not claim new LDLT CSC solver behavior, public API or ABI changes,
    numerical tolerance changes, performance improvement, platform expansion,
    package support, release support, or state-of-the-art evidence
  - use
    `docs/planning/EPIC_16/SPRINT_185/artifacts/day10-maintenance-invariants.md`
    and
    `docs/planning/EPIC_19/SPRINT_211/artifacts/day11-documentation-calibration.md`
    as provenance records for the helper-placement rules
- Sprint 193 QR external-reference helper boundary:
  - `tests/test_qr_external_ref_helpers.h` owns the selected QR
    rank/nullspace/threshold external-reference readers, moved selected
    rank/nullspace/threshold test bodies, and reader failure-path behavior
    tests
  - `tests/test_qr.c` remains the registered QR proof-owner binary; keep
    `main`, selected `RUN_TEST(...)` registrations, `_POSIX_C_SOURCE`,
    `TF_ENABLE_EXTERNAL_REFERENCE_HELPER`, and the economy external-reference
    test body there
  - keep `TF_ENABLE_EXTERNAL_REFERENCE_HELPER` defined before
    `test_qr_external_ref_helpers.h`; the helper header includes
    `test_qr_helpers.h` and `test_solver_helpers.h` itself so
    formatter-driven include sorting cannot hide either the QR-specific helper
    declarations or the external-reference reader API
  - keep the helper header family-local and header-only; do not add it to
    Makefile test lists, CMake `add_sparse_test(...)`, or
    `build-metadata/library_sources.txt`
  - run `make qr-external-ref-helper-guard` after QR helper-layout changes to
    check helper presence, proof-owner registration, selected `RUN_TEST(...)`
    ownership, source-list absence, and maintainer-guide markers
  - focused QR behavior validation after helper-header edits should force a
    rebuild of `build/test_qr` before running `./build/test_qr`
  - this boundary is a no-behavior-change review-surface reduction; it does
    not claim new QR algorithm capability, numerical tolerance changes,
    performance improvement, platform expansion, or broader external parity
  - use
    `docs/planning/EPIC_17/SPRINT_193/artifacts/day10-boundary-documentation.md`
    as the provenance record for the helper-placement rules
- Sprint 201 SVD helper boundary:
  - `tests/test_svd_selected_helpers.h` owns the selected SVD rank,
    pseudoinverse, and dense low-rank helper implementations moved during
    Sprint 201
  - `tests/test_svd_helpers.h` remains the shared SVD fixture/helper surface
    used by both `tests/test_svd.c` and partial-SVD corpus tests
  - `tests/test_svd.c` remains the registered SVD proof-owner binary; keep
    `main` and the selected `RUN_TEST(...)` registrations there
  - keep both helper headers family-local and header-only; do not add either
    helper to CMake `add_sparse_test(...)` or
    `build-metadata/library_sources.txt`
  - keep both helper headers as explicit prerequisites for the Makefile
    `$(BUILDDIR)/test_svd` rule so helper-only edits rebuild the proof-owner
    binary
  - run `make svd-helper-guard` after SVD helper-layout changes to check
    helper presence, proof-owner registration, selected `RUN_TEST(...)`
    ownership and order, dependency includes, Makefile prerequisites, and
    header-only registration boundaries
  - run `python3 tests/test_svd_helper_guard.py` when changing the guard
    itself so drift-sensitive fixture failures stay covered
  - focused SVD behavior validation after helper-header edits should rebuild
    `build/test_svd` before running `./build/test_svd`
  - this boundary is a no-behavior-change review-surface reduction; it does
    not claim new SVD algorithm capability, public API or ABI changes,
    numerical tolerance changes, performance improvement, partial-SVD
    ownership changes, platform expansion, package support, or broader
    external parity
  - use
    `docs/planning/EPIC_18/SPRINT_201/artifacts/day10-focused-regression.md`
    as the provenance record for focused behavior-preservation evidence
- keep test helpers header-only unless there is a measured compile-time,
  ownership, or reuse reason to create a compiled test support target; a
  compiled helper would require explicit Make/CMake registration and reviewed
  CTest-surface reconciliation
- do not grow giant proof owners with reusable setup code when a Sprint 106
  helper already owns the fixture family; keep call sites readable by using
  helper names that include the family or workflow intent
- large source extraction should keep the same three-surface follow-through:
  `Makefile` `LIB_SRCS`, `CMakeLists.txt` `add_library(...)`, and
  `build-metadata/library_sources.txt`; run
  `python3 scripts/check_library_sources.py` after any new library source
  owner is added

Current platform-confidence interpretation:

- Linux and macOS still exercise the full `test_fuzz` binary in their direct
  `make test` / reviewed local paths, so the bounded seeded generative
  lifecycle property lanes are part of those proof surfaces
- Windows reviewed CMake now includes `test_fuzz`, so its deterministic
  parser/property coverage is part of the reviewed Windows CMake evidence once
  hosted MSVC configure/build/execute proof is green
- Windows reviewed CMake also includes `test_threads` and
  `test_sprint4_integration` through `tests/test_thread_helpers.h`, which keeps
  POSIX pthread behavior on POSIX builds and uses a Windows backend on MSVC
- this is a narrow CTest confidence-boundary note only; it does not claim
  Windows Makefile parity, Windows `pkg-config` execution parity,
  package-manager support, shared-library support, dynamic ABI support,
  runtime-loader behavior, or broad Windows parity

Current deferred direct-usability queue:

- no-reorder linked-list Cholesky bit-identical cancellation restoration
- broader CSC progress-callback parity beyond the landed bounded Cholesky
  orchestration checkpoints, plus any later LDL^T callback follow-through
- any broader LDL^T / QR wording follow-through only if a new contradiction
  appears
- broader direct-family docs/examples simplification outside the bounded Sprint
  62 surfaces

## Backend-Aware Performance Surface Ownership

Sprint 64's first backend-aware landing is intentionally narrower than a
general backend framework.

Current stable interpretation after Sprint 64 Day 12:

- the first backend-aware lane is local to CSC supernodal Cholesky
- the default shipped dense-kernel descriptor for that lane remains
  `builtin`
- the bounded direct-family backend-aware surface now extends one layer wider
  after Sprint 82 Day 9:
  - Cholesky CSC owns the first optional dense-kernel runtime seam
  - LDL^T CSC now also owns a bounded optional dense-factor runtime seam
  - both still preserve the builtin self-contained path as the default product
    route
- `bench_chol_csc` is the maintained benchmark-side proof surface for:
  - linked-list baseline timing
  - CSC scalar timing
  - CSC supernodal timing
  - active dense-kernel descriptor identity
  - active supernodal panel-solve capability identity
- `tests/test_ldlt.c` is the maintained family-local proof surface for the
  bounded LDL^T backend/runtime follow-through:
  - builtin env-selection proof
  - optional Accelerate env-selection proof
  - solver-visible forced-CSC correctness through the widened selector seam
- the benchmark path fields should stay read as bounded proof signals:
  - `csc_scalar_path = scalar`
  - `csc_supernodal_path = supernodal`
  - `csc_supernodal_dense_kernel = builtin` on the default build
  - `csc_supernodal_panel_solver = batched_panel` on the default build
- the Sprint 75 Day 10 callback / cancel semantics remain test-owned in
  `tests/test_integration.c`; do not reinterpret `bench_chol_csc` as the
  owner of public progress/cancel truth
- `SPARSE_ERR_BACKEND_CONTRACT` is a real public error code, but its meaning is
  intentionally narrow:
  - the caller contract was valid
  - the selected internal backend-owned helper/callback contract failed
  - do not collapse this back into `SPARSE_ERR_BADARG`
  - do not over-document it as a generic user-tuning failure mode

Current deferred backend/performance queue:

- any later QR / SVD backend layering only if a later sprint justifies it
- optional build-option or pluggable-kernel widening only if the self-contained
  default build and fallback truthfulness stay explicit
- broader benchmark-governance consolidation outside the bounded Sprint 64
  proof refresh
- any later LDL^T widening beyond the bounded Day 9 dense-factor seam only if a
  later sprint justifies more than the current family-local runtime parity

Interpretation:

- keep backend-aware path claims local to the surfaces that actually prove
  them
- prefer benchmark-side measurability and header-local truth over broad README
  architecture marketing
- treat the default self-contained path as authoritative until a later sprint
  lands and validates a wider backend story

## Benchmark Governance Ownership

Current stable interpretation after Sprint 65 Day 9:

- canonical maintained performance surface:
  - `bench_refactor_csc`
  - `bench_chol_csc`
  - `bench_iterative_reuse`
  - `bench_eigs_reuse`
- regression-sensitive runtime lane:
  - `bench_scaling`
  - `bench_fillin`
  - `bench_colamd`
  - `bench_reorder --skip-factor`
  - bounded adjacent lane:
    - `bench_amd_qg`
- exploratory or broader comparison lane:
  - `bench_main`
  - `bench_convergence`
  - `bench_svd`
  - `bench_bicgstab`
  - `bench_eigs`
  - broader `bench_reorder`

Canonical output ownership:

- all four canonical maintained surfaces should expose stable row identity with:
  - `benchmark`
  - `category`
  - `matrix`
  - `scenario`
- direct canonical surfaces keep their path/backend-specific proof fields:
  - `speedup_refactor`
  - `ldlt_dense_backend_request`
  - `ldlt_dense_backend_selected`
  - `ldlt_dense_backend_fallback`
  - `csc_scalar_path`
  - `csc_supernodal_path`
  - `csc_supernodal_dense_kernel`
  - `csc_supernodal_panel_solver`
- iterative/eigensolver canonical surfaces keep their repeated-run proof fields:
  - one-shot timing
  - reuse timing
  - speedup
  - last-run convergence/residual agreement fields
- bounded branch-local runtime lanes should keep the smallest context needed to
  make emitted rows interpretable across reruns:
  - `bench_reorder` now stamps each row with:
    - `reorder_path`
    - `fixture_slice`
    - `nd_base_threshold`
  - the Sprint 98 reorder/fill artifact uses `make bench-reorder-sprint86`
    as a bounded two-fixture calibration slice, with `nnz_L` as the primary
    fill field and `reorder_ms` as local timing context only
  - read those as bounded local runtime-evidence context, not as broad
    benchmark-governance widening

Current threshold-free reporting surface:

Sprint 225 adds a separate `canonical-refactor-csc-timing` workflow. The
current proposed [s225-v5 hosted method](planning/EPIC_20/SPRINT_225/artifacts/2026-11-22-v5-hosted-methodology.md)
compares the fixed master source against the exact candidate using
`nos4.mtx --repeat 10000` under the unchanged numerical limits. Hosted
v3 runs `44839416899` and `45073302636` failed their locked dispersion
limit. The [v4 dedicated method](planning/EPIC_20/SPRINT_225/artifacts/2026-11-20-v4-dedicated-methodology.md)
has owner-accepted local one-cell evidence for commit
`d637d4e0e832e49f7409f87fdf7bc9bc4b86582c`; it is separate from
hosted v5 evidence and does not cover a later PR head.
Its sample counts, dispersion and regression limits, runner identity, artifact
route, and claim boundary are in the
[benchmark guide](../benchmarks/README.md#sprint-225-one-cell-timing-decision).
The earlier `s225-v1` macOS image class was not stable: hosted run
[`44403764960`](https://github.com/jeffreyhorn/linalg_sparse_orthogonal/actions/runs/44403764960)
on source `38323f0e584e1a4d2aa8d2c92db5c18830366afc` returned
`S225_BASELINE_MISSING` on all three attempts, and one attempt used a
different image version and CPU. The
[Day 12 evidence ledger](planning/EPIC_20/SPRINT_225/artifacts/day12-hosted-repetition-blocked.md)
records the verified artifact ZIP hashes. There was no accepted baseline
version, candidate sample bundle, or timing pass under the older methods.
The later pinned Intel `s225-v1` group matched one fingerprint but failed
dispersion; its [decision](planning/EPIC_20/SPRINT_225/artifacts/2026-11-19-pinned-intel-baseline-decision.md)
records the raw ZIPs and the owner-approved `s225-v2` methodology change.
The first `s225-v2` group likewise failed its approved dispersion limits;
its [raw-bundle decision](planning/EPIC_20/SPRINT_225/artifacts/2026-11-19-v2-baseline-decision.md)
is rejected. The [proposed `s225-v3` method](planning/EPIC_20/SPRINT_225/artifacts/2026-11-19-v3-paired-methodology.md)
requires independent method and evidence review before a result is accepted.

For `s225-v5`, download all three `sprint225-pair-<run>-<attempt>-<replica>`
artifacts and recompute the decision with
`python3 scripts/check_refactor_csc_pair.py --policy s225-v5 --bundle-root <download-root>
--candidate-commit <full-head-sha> --run-id <run-id>
--run-attempt <attempt> --output <decision.json>`. Compare the recomputed
receipt with the hosted decision and independently review every raw bundle.
The pull-request workflow passes `--unstable-exit-zero` so valid but noisy
hosted evidence does not block unrelated review; its uploaded receipt still
says `status=unstable` and is not accepted timing evidence. Do not use that
flag for master-push or release-evidence recomputation. Invalid or missing
evidence and measured regressions remain blocking in pull requests too.
The three independent jobs must match the reviewed `macos-15-intel` class,
CPU model, architecture, compiler, build receipts, executable hashes, and
hosted run identity. Exact OS patch and runner-image-version strings remain
required provenance in every bundle but may differ during a hosted image
rollout; they are not themselves the stable cross-job class key.
The Linux/macOS selected report freshness lanes below remain threshold-free
and do not establish this timing result. Neither surface supports portable
speed, cross-platform timing parity, external-library rankings, or broad
state-of-the-art claims.

- `make bench-canonical-report`
  - writes one CSV per canonical maintained benchmark under:
    - `build/bench-reports/canonical/`
  - accepts `BENCH_CANONICAL_REPORT_LABEL=<label>` as the bounded comparison
    label override
  - writes `manifest.txt` with:
    - exact fixture/command mapping
    - explicit artifact inventory
    - generated timestamp
    - bounded report label from `BENCH_CANONICAL_REPORT_LABEL`
    - git commit / branch when locally available
    - platform, compiler, runner context, build flags, CPU model, build mode,
      and `OMP_NUM_THREADS` for local or hosted comparison context
  - writes `index.tsv` with one structured row per emitted canonical artifact
    and the same platform/compiler/runner/build/thread context
  - appends methodology fields for `report_family`, `status`,
    `support_tier`, `claim_boundary`, `fixture_or_workload`, `matrix_size`,
    `repeat_semantics`, `warmup`, `variance`, `baseline`, `threshold`,
    `backend_context`, and `methodology_notes`
  - is acceptable for local before/after comparison or CI artifact capture
  - is intentionally not a timing threshold gate
  - uses `status=measurement`, `support_tier=local_only`,
    `claim_boundary=local_threshold_free`, `baseline=n/a`, and
    `threshold=n/a` for unselected canonical rows; do not reinterpret those
    rows as pass/fail evidence
  - records canonical report `warmup=none_configured` and
    `variance=not_computed_single_sample`; do not reinterpret those values as
    a warmup-controlled or statistically summarized timing distribution
  - should stay limited to the canonical maintained surface unless a later
    sprint proves a wider report remains cheap and stable
- `make bench-canonical-report-freshness`
  - regenerates the canonical report bundle and checks only the selected
    `bench_refactor_csc` row for `nos4.mtx --repeat 1`
  - validates selected artifact presence, `index.tsv` schema, selected row
    identity, required methodology metadata, threshold-free baseline/threshold
    values, `methodology_notes`, and `manifest.txt` agreement
  - requires `methodology_notes` to include
    `not_portable_performance_claim`
  - rejects methodology-note tokens that promote portable performance,
    performance superiority, state-of-the-art status, hosted timing gates,
    timing threshold gates, portable speed, cross-platform performance,
    selected timing thresholds, or regression thresholds
  - is mirrored by reviewed Linux and macOS hosted selected-performance
    freshness jobs, which run the checker in hosted mode with
    `hosted_selected` and `hosted_selected_threshold_free` metadata on the
    selected row only
  - publishes only selected hosted workflow artifacts:
    `sprint168-selected-performance-freshness` on Linux and
    `sprint202-macos-selected-performance-freshness` on macOS, each with
    `retention-days: 7` and these exact paths:
    - `build/bench-reports/canonical/bench_refactor_csc.csv`
    - `build/bench-reports/canonical/index.tsv`
    - `build/bench-reports/canonical/manifest.txt`
  - does not upload unselected canonical benchmark CSV files such as
    `bench_chol_csc.csv`, `bench_iterative_reuse.csv`, or
    `bench_eigs_reuse.csv`
  - does not compare timing values, define a regression threshold, promote the
    other canonical rows, or claim portable performance, external-library
    parity, package/ABI support, broad platform support, release proof, or
    state-of-the-art performance
  - should remain `baseline=n/a`, `threshold=n/a`, and `status=measurement`
    until a future sprint records stable runner-class evidence, compiler
    evidence, repeat policy, warmup policy, variance rule, baseline
    provenance, threshold value, retained-artifact policy, and updated
    non-claim evidence; do not promote this lane to `status=pass` as a
    shortcut for performance regression governance

Selected performance platform/build caveats:

- the reviewed hosted selected-performance lanes are Linux and macOS GitHub
  Actions oriented; their workflows set
  `SPARSE_CANONICAL_RUNNER_CONTEXT=github-actions-ubuntu-latest` on Linux,
  `SPARSE_CANONICAL_RUNNER_CONTEXT=github-actions-macos-latest` on macOS,
  `SPARSE_CANONICAL_BUILD_FLAGS=default_make_flags`, and
  `SPARSE_CANONICAL_BUILD_MODE=serial`
- the hosted workflows capture `SPARSE_CANONICAL_CPU_MODEL` from
  `/proc/cpuinfo` on Linux and `sysctl -n machdep.cpu.brand_string` on macOS
  when available, but GitHub-hosted CPU assignment can vary; the CPU model is
  context, not a stable baseline class
- local runs may infer a different `build_mode` from OpenMP runtime linkage
  unless `SPARSE_CANONICAL_BUILD_MODE` is set; compare local generated rows
  only after checking `platform`, `compiler`, `runner_context`, `build_flags`,
  `cpu_model`, `build_mode`, and `OMP_NUM_THREADS`
- the selected canonical row uses the default SPD/Cholesky
  `bench_refactor_csc` path with `backend_context=n/a`; do not cite it as
  LDLT dense-helper, optional-backend, backend-superiority, or runtime-loader
  evidence
- the S6 local smoke ceiling uses the same selected fixture/command and
  preserves backend fields as `n/a`; it is separate local regression
  governance, not hosted selected-performance publication
- `matrix_size=n=100` is the benchmark-emitted dimension for the selected
  `nos4.mtx` row; do not use it as nonzero-count evidence or as coverage for
  a broader matrix family
- Windows CI/install evidence and non-selected macOS CI/install evidence remain
  separate platform/package evidence and do not inherit selected-performance
  meaning; only the reviewed Sprint 202 `selected-performance-freshness` lane
  carries macOS hosted selected benchmark freshness evidence

Sprint 215's [external-baseline claim matrix](planning/EPIC_19/SPRINT_215/artifacts/day11-evidence-and-claim-matrix.md)
is a separate evidence track. Its selected local correctness-only cell is
project linked-list Cholesky versus SuiteSparse `v7.12.2` / CHOLMOD 5.3.4 on
`tests/data/symmetric_4.mtx`. The [Day 10 preflight](planning/EPIC_19/SPRINT_215/artifacts/day10-selected-pilot-outcome.md)
was blocked by the absent v1 evidence schema and validator before either
solver ran; no external numerical result or timing sample was accepted. Do
not interpret the selected `bench_refactor_csc` freshness row, selected
source-controlled-helper comparison rows, or that blocked preflight as
external-library parity or a speed result. An observed external row requires
the separate validator, complete runtime provenance, and both Day 4 numerical
gates; publication also requires fixture attribution and CHOLMOD module-license
review. Keep the selected manifests and normalized index unchanged until a
separately reviewed promotion.

For this external track, the [Day 7 planning JSON](planning/EPIC_19/SPRINT_215/artifacts/day7-external-evidence-blueprint.example.json)
uses `record_kind=blueprint`, `evidence_origin=planning`,
`evidence_status=planned`, and `cell_id=null`; it is not a run. The opt-in
[`scripts/run_cholmod_pilot.py`](../scripts/run_cholmod_pilot.py) instead writes
an ignored `build/external-baseline/<selection_id>/<run_id>/attempt.json`
with `provisional_status`, `status_reason`, `schema_validation`, `sides`, and
`timing` fields. The Day 10 attempt has `provisional_status=blocked`,
`status_reason=schema_validation_unavailable`, `sides={}` and
`timing=not_run`. These provisional fields are **not** the proposed v1
`evidence_status` vocabulary and must not be mapped to selected report
`status=pass` or renamed to `evidence.json`.

The retry gate is: implement the v1 schema and semantic validator with its
negative fixtures; verify a complete cell ID, exact matrix/RHS and conversion,
project build and loaded CHOLMOD/transitive binary hashes, ABI, build/module
settings and effective ordering/backend/thread controls; retain command,
cwd, exit status and SHA-256-referenced raw stdout/stderr for both sides; then
apply the frozen Day 4 status, finite-solution, residual, oracle-error and
cross-solver checks. Only a validated, fully proven one-cell run can become
`correctness_observed`. Optional `measured` timing additionally needs the
separate Day 5 warmup, paired-trial, clock, dispersion and host-provenance
contract. `blocked`, `non_comparable`, or `timing_invalid` cannot be reported
as a pass or speed result. More matrices, solvers or platforms each require
new frozen cells and validated runs; state-of-the-art wording requires a
representative, fair, reproducible study rather than one measurement.

Selected performance repair workflow:

- if `make bench-canonical-report-freshness` fails, rerun it before editing
  documentation; stale or missing generated files should be repaired by the
  generator path, not by hand-editing ignored artifacts
- if `python3 tests/test_bench_canonical_freshness.py` fails, inspect whether
  the failure is selected row identity, threshold-free field drift,
  methodology-note drift, selected CSV mismatch, hosted metadata, unselected
  row locality, or manifest agreement
- if `python3 tests/test_selected_report_targets_manifest.py` fails for
  `SRT-BENCH-REFACTOR-CSC-NOS4`, keep the selected benchmark manifest tuple
  exact unless the same change updates docs, freshness tests, workflow
  metadata, and non-claim wording together
- if `python3 tests/test_selected_performance_docs.py` fails, fix the
  user-facing or maintainer-facing wording rather than weakening the
  threshold-free markers or forbidden-claim checks

Current bounded local sentinel bundle:

- `make performance-sentinels`
  - writes structured output under:
    - `build/bench-reports/sentinels/`
  - records branch, commit, platform, compiler, build mode,
    `OMP_NUM_THREADS`, `SPARSE_CHOL_DENSE_BACKEND`, and
    `SPARSE_LDLT_DENSE_BACKEND`
  - records per-row support tier, claim boundary, artifact, backend
    request/selection/fallback, dense-kernel descriptor, and panel-solver
    descriptor where applicable
  - appends `baseline_provenance`, `repeat_semantics`, `warmup`, `variance`,
    and `methodology_notes` for publication review
  - uses `n/a` for backend fields on rows such as S5/S6 that do not own a
    dense backend seam
  - treats S5 as the existing hard `wall-check` threshold gate
  - treats S6 as a broad local selected-lane smoke ceiling for
    `bench_refactor_csc tests/data/suitesparse/nos4.mtx --repeat 1`
  - treats S2 Cholesky CSC rows as threshold-free report context only
  - treats S3 LDLT KKT rows as threshold-free backend report context only
  - treats S5 status as meaningful only with the recorded baseline, threshold,
    fixture, command, baseline provenance, and machine context
  - treats S6 status as meaningful only with the selected fixture, command,
    local smoke ceiling, build mode, `OMP_NUM_THREADS`, and machine context
  - treats S2/S3 `status=report` rows as backend-context rows, not passing
    evidence
  - does not supply the hosted selected-performance baseline; local sentinel
    thresholds and hosted threshold-free freshness remain separate policy
    surfaces
  - should not add new hard timing thresholds without a fresh local-baseline
    or same-worktree comparison design
  - should not be described as portable performance evidence

Runtime/backend control boundary:

- public typed controls are limited to caller-meaningful backend or analysis
  decisions: Cholesky backend, LDLT backend, symmetric eigensolver backend,
  and analysis/reorder options
- legacy environment variables are compatibility or maintainer controls when a
  typed field exists; explicit typed values win when both are present
- `SPARSE_CHOL_DENSE_BACKEND` and `SPARSE_LDLT_DENSE_BACKEND` are dense-helper
  diagnostics/report controls, not public solver-backend API
- `SPARSE_SVD_LOWRANK_OUTER` remains a maintainer compatibility control, not
  a typed public API: unset or exact `on` selects the maintained per-cell
  reconstruction, exact `off` selects the dense-accumulator comparison route,
  and every other set value fails closed; finite nonpositive `drop_tol` uses
  `DBL_EPSILON * sigma_1`, values strictly below the threshold are dropped,
  and equality is retained; FM strategy/debug/profile variables, OpenMP
  runtime context, package/link settings, and test/benchmark opt-ins likewise
  remain maintainer-only or build/report controls
- the default low-rank route removes only the extra reconstruction accumulator;
  it retains dense economy factors, bidiagonalization work, matrix shell/maps,
  and output node slabs, so do not describe it as globally sparse-memory or
  lower-peak-memory without a separately accepted whole-call measurement
- Sprint 228's exact component counters establish zero default reconstruction
  scratch on the four frozen cells, but its square and wide timing cells fail
  the frozen limits; `bench_svd_lowrank_memory` and the packet collector are
  focused local evidence tools, not a portable speed, superiority, or release
  gate
- generated sentinel backend fields preserve request/selection/fallback
  context; they do not imply optional-backend availability, ABI support, or
  portable timing behavior

Report-index handoff:

- keep canonical report rows threshold-free even though the generated index
  now records platform, compiler, build mode, and `OMP_NUM_THREADS`
- preserve canonical row methodology fields in downstream summaries:
  `support_tier`, `claim_boundary`, `repeat_semantics`, `warmup`, `variance`,
  `baseline`, `threshold`, and `methodology_notes`
- preserve sentinel row `support_tier` and `claim_boundary` fields so reviewed
  thresholded rows, reviewed threshold-free rows, skips, and report-only rows
  remain distinguishable
- preserve sentinel row `baseline_provenance`, `repeat_semantics`, `warmup`,
  `variance`, and `methodology_notes`; S5 baseline provenance is part of the
  local-gate interpretation
- preserve backend `n/a`, `unknown`, selected, and fallback fields instead of
  inferring builtin or optional-backend availability from missing data
- keep generated benchmark, sentinel, and normalized-index artifacts under
  ignored `build/` paths unless a future sprint explicitly promotes a stable
  checked-in example with its own freshness and claim-boundary contract
- do not promote supplemental guardrail rows or benchmark-local rows into
  reviewed recurring evidence without a separate owner, runtime budget, and
  claim-boundary decision
- do not cite package/install, package-manager, shared-library, dynamic ABI,
  or runtime-loader proof as performance evidence

Current large-matrix structural guardrail bundle:

- `make large-matrix-guardrails`
  - writes structured output under:
    - `build/bench-reports/large-matrix-guardrails/`
  - records branch, commit, platform, compiler, timestamp, and whether
    supplemental mode was enabled
  - default reviewed lanes:
    - `G1`: `build/test_reorder_amd_qg`
    - `G2`: `build/test_reorder_nd`
    - `G3`: `build/test_graph`
    - `G4`: `build/bench_reorder --sprint86-slice --skip-factor`
  - default supplemental lanes:
    - `S1`: `build/bench_reorder --skip-factor`
    - `S2`: `build/bench_amd_qg --skip-bitset`
  - keeps `S1` and `S2` as explicit `skip` rows unless
    `SPARSE_LARGE_GUARDRAILS_SUPPLEMENTAL=1` is set
  - treats `G1` through `G3` as structural test guardrails, not benchmark
    timing claims
  - treats `G4` as bounded CSV-shape and fill-report evidence for
    `bcsstk14` and `Pres_Poisson`
  - should not add new hard timing, max-RSS, or full numeric-factor thresholds
    without a fresh baseline and machine-class design

Ownership split:

- benchmark binaries own the emitted fields and their semantics
- `benchmarks/README.md` owns the benchmark-local schema explanation
- `README.md` owns only the compact top-level canonical-surface summary
- this maintainer guide owns the authoritative canonical / runtime /
  exploratory classification

Interpretation:

- do not widen the canonical maintained performance surface casually
- do not turn the runtime lane into threshold-heavy pseudo-governance
- do not reinterpret `bench-canonical-report` as a pass/fail portability claim
- do not reinterpret `performance-sentinels` as a broader timing proof; its
  hard timing gates are the existing wall-check lane and the selected-lane
  local smoke ceiling
- do not reinterpret the Sprint 98 reorder/fill artifact as a replacement for
  the canonical maintained performance surface or as a portable timing claim
- do not reinterpret `large-matrix-guardrails` as broad large-matrix
  performance proof; its reviewed lanes are structural and bounded, and its
  supplemental lanes are opt-in reports
- do not let exploratory benchmark breadth blur the smaller claim-bearing
  maintained surface

## Normalized Report Index Workflow

Use the normalized report index when you need one cross-family view of
source-controlled report metadata and generated local report artifacts:

```sh
python3 scripts/normalize_report_index.py \
  --output build/report-index/normalized-index.tsv
python3 scripts/normalize_report_index.py --check
python3 scripts/normalize_report_index.py --check-freshness
```

Generated output belongs under ignored `build/report-index/`. Do not commit
the generated TSV unless a later sprint explicitly promotes a stable checked-in
example.

For performance rows, the focused freshness target remains authoritative:

```sh
make bench-canonical-report-freshness
```

Use normalized report-index output as a navigation surface after running the
focused checks. It should keep methodology fields visible in `configuration`,
including the selected canonical row and S6 local smoke ceiling, but it is not
hosted CI proof, package proof, ABI proof, broad platform proof, backend
superiority proof, OpenMP speedup evidence, or state-of-the-art evidence.

Common focused checks:

```sh
make report-index-oracle-freshness
make report-index-comparison-freshness
make bench-canonical-report-freshness
python3 scripts/normalize_report_index.py --family oracle --check-freshness
python3 scripts/normalize_report_index.py --family oracle --require-generated oracle --check-freshness
python3 scripts/normalize_report_index.py --family comparison --require-generated comparison --check-freshness
python3 scripts/normalize_report_index.py --family coverage --family deadcode --family package --check-freshness
python3 scripts/normalize_report_index.py --family runtime_backend --check-freshness
```

Read diagnostics as:

```text
freshness: <severity>: <row_id>: <state>: <reason>
```

Interpretation:

- `error` means a selected strict or required row failed freshness or a
  hard-gate row reports failure; for selected oracle rows this includes
  missing artifacts, stale source commits, failing comparison rows, selected
  row-count mismatches, missing solver families, and missing fixture keys
- for selected required oracle/comparison rows generated at the current
  source commit, `fresh` diagnostics mean the selected gate has current
  generated output; stale, missing, failing, skipped, deferred, duplicate,
  unexpected, or incomplete selected rows must not be treated as pass evidence
- `warning` means a strict generated family is absent or stale but was not
  explicitly required
- `advisory` means the row is local measurement, quality, documentation, or
  source-controlled context
- `skip` means optional data or prerequisites are unavailable by policy
- `defer` means the row is intentionally handed off, currently including
  runtime/backend governance for Sprint 142

The normalized index is not release proof by itself. It preserves row meaning,
artifact paths, freshness context, support tier, claim scope, and non-claim
boundaries so maintainers can decide which underlying generator or validation
command must be rerun.

For Sprint 152 selected oracle freshness, prefer
`make report-index-oracle-freshness` over hand-running the two underlying
commands. The Makefile target regenerates current local oracle output and runs
the required oracle freshness gate. Generated report-index and oracle outputs
remain ignored local artifacts. Sprint 159 adds reviewed Linux hosted execution
and split artifact upload for the selected oracle gate only; broad report-index
freshness and unselected generated families remain local/advisory.

For selected QR, partial-SVD, LU, and Cholesky comparison freshness, prefer
`make report-index-comparison-freshness` over hand-running the underlying
commands. The Makefile target regenerates current local comparison output for
the targets named in `tests/corpus/manifests/selected_report_targets.tsv` and
runs the required comparison freshness gate. Generated comparison and
report-index outputs remain ignored local artifacts by default.
The reviewed Linux and macOS hosted report-freshness lanes promote only this
selected comparison gate and their uploaded selected artifacts. Sprint 190 adds
one bounded Windows hosted workflow path for `cholesky-spd-tridiag-5`; Sprint
208 reviewed current hosted evidence for that exact path and strengthened
manifest, workflow/PowerShell, and normalizer guards. Sprint 223 aligns the
selected Cholesky manifest and generator; PR #247 records the exact-head
selected job and six-file artifact audit. Any later commit requires a new audit.
Sprint 209 added a bounded Windows QR incompatible evidence-collection lane
for `qr-incompatible-ls`; Sprint 224 accepts the single selected target with
Windows metadata and guarded hosted output. PR #248 records its final-head
MSVC run and six-file artifact audit; a later commit requires a new audit. It does not
promote selected oracle freshness on macOS,
selected oracle freshness on Windows, selected benchmark freshness on Windows,
broad Windows report freshness, broad report-index freshness, unselected
comparison families, package/ABI support, performance, release readiness,
external-library parity, or state-of-the-art status. The Windows claim remains
limited to the named QR fixture and strict hosted normalizer guards.
Any broader Windows report freshness promotion must add a Windows-safe
generation path, exact selected upload scope, selected-target manifest
metadata, and guard updates in the same reviewed change.
Optional NumPy/SciPy defers remain context, not pass evidence.

For Epic 16 closeout, keep missing generated local reports, optional dependency
defers, and unavailable local PowerShell checks out of pass evidence. They may
explain why a row is advisory, skipped, deferred, or residualized, but only the
manifest-selected generator plus its required freshness gate can support a
selected report freshness claim.

For selected canonical performance freshness, prefer
`make bench-canonical-report-freshness` over hand-running the report script.
The selected target authority is `SRT-BENCH-REFACTOR-CSC-NOS4` in
`tests/corpus/manifests/selected_report_targets.tsv`. The Makefile target
regenerates the canonical bundle and runs the selected freshness checker for
that manifest-selected row only. Benchmark-specific workload and methodology
fields remain owned by `scripts/check_bench_canonical_freshness.py` until the
manifest schema grows typed columns for them.

Generated benchmark outputs remain ignored local artifacts by default. The
reviewed Linux and macOS hosted selected-performance lanes promote only the
selected row freshness and uploaded canonical bundle metadata; they do not
promote raw timing values, timing comparisons across platforms, unselected
canonical rows, broad benchmark publication, external-library parity,
package/ABI support, broad platform proof, release proof, or state-of-the-art
performance.

## Stable Repo Norms

### Non-default option examples

Use designated initializers in README/tutorial/header/example snippets when
teaching non-default option behavior.

Reason:

- evolving option structs stay clearer and less brittle when examples name the
  non-default fields explicitly

### Historical evidence vs live test truth

Do not keep retired targets, old measurements, or dormant experiment evidence
as commented-out active-suite scaffolding.

Put that material in:

- `docs/planning/`

Live non-default test semantics stay with:

- `RUN_TEST_SLOW(...)`
- `RUN_TEST_EXPERIMENTAL(...)`
- `SKIP_TEST(...)`

in:

- `tests/test_framework.h`

### Tree-mutating local modes

Some local modes intentionally rebuild the tree in an alternate configuration,
for example:

- `make sanitize`
- `make asan`
- `make sanitize-all`
- `make tsan`
- `make omp`
- `make coverage`
- `make coverage-lcov`
- `make coverage-gcovr`

When returning to the normal direct or reviewed path, reset with:

```bash
make clean
```

## Cross-Reference Guidance

When editing docs, prefer this pattern:

1. keep local truth where the user needs it
2. keep maintainer-only policy here
3. link rather than repeat when the repeated text is not locally necessary

Good examples:

- README linking here for maintainer policy
- tutorial linking here for policy interpretation while keeping user-facing
  behavior guidance local
- headers keeping short caveats while avoiding long repeated repo-policy blocks

Bad examples:

- restating the full reviewed-baseline contract in multiple user-facing docs
- duplicating dead-code interpretation in README, scripts, and guide prose
- using README as both quick-start and full maintainer handbook
