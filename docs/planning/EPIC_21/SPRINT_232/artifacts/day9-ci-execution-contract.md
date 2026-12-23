# Day 9 — Enforced CI Inventory Completeness

Date: 2026-12-19. Branch: `sprint-232`, based on `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

The catalog now checks executable CI definitions rather than membership alone.
All ten Day 8 planned callers are registered. Source hashes, actual commands,
mutation results and local receipts are recorded in
[day9-verification.json](day9-verification.json). Static contract verification
and hosted execution are separate report fields; hosted execution remains
unverified for this working tree.

## Implemented enforcement

| Owner | Responsibility |
| --- | --- |
| `check_ci_suite_catalog.py` | Schema/reference checks, independent workflow/job/suite discovery, duplicate identities, declared upload identities and invocation of execution checks. Default mode enforces execution contracts; `--membership-only` preserves the Day 8 preflight. Small metadata readers supply declarations to neighboring tests without importing the YAML reader at module import. |
| `ci_suite_execution.py` | Structured job/step ownership, literal matrix expansion, bounded condition evaluation, root working directory, executable command matching, failure propagation, interpreter/dependency/history validation, focused candidate provenance and Make/CMake runtime indirection. |
| `check_ctest_discovery.py` | Full or exact-label discovery derived from Make owners and CMake aliases/properties. Real CTest JSON must have the expected identities, enabled state and executable commands. |
| `test_ci_suite_catalog.py` | Membership and execution mutations, with positive controls before/after changes and explicit coordinated-update examples. |

The existing structured workflow reader validates files and retains job/step,
shell, working-directory and environment ownership. Additional validated YAML
scalar data supplies matrix/condition/name fields. The checker compares every
workflow/job identity and affected suite owner in both directions, then matches
each required route to its named job/step and selected effective cells.

Commands are top-level simple invocations, not substrings. Comments, echo text,
early exits, nested/inert invocations, shell overrides, unresolved environment
mutation, unrelated jobs and failure-ignoring steps cannot satisfy a route.
Requirements pins and venv/install commands must precede the correct interpreter
call; required historical checkout depth is checked in the same job.

Focused C routes require the exact-candidate checkout ref/SHA environment and
an executable candidate comparison before tests. CMake configure/build roots,
compiler/configuration, index width, label and alias owner must agree with the
runtime CTest command. Discovery-only, disabled, commented or unsupported
conditional aliases fail. The canonical Make route must resolve to its actual
phony, unconditional, failure-propagating Python recipe.

Literal axes and include/exclude combinations are supported. Include additions
are distinct from original combinations; string comparisons ignore case, and
non-string matrix conditions reject instead of receiving guessed coercions.
These bounded rules were checked against GitHub's official
[matrix documentation](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations)
and [expression documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/expressions).
General context functions, dynamic matrices, arbitrary shell programs and
unsupported runner forms remain explicit errors for required routes.

## Registered callers and count-free migration

The existing Linux dependency-managed reader step now runs the catalog checker,
catalog tests, full normalizer regression, input/dispatch/module tests, frozen
compatibility, API coverage/routing, external claim-document guard and maintained
canonical Make regression target. No upload step or publication path is added.

Focused CG and MINRES discovery on Linux/macOS/Windows now calls the same
declaration-derived helper with `--label` and `--require-built`. Windows retains
Release configuration and explicit native exit-code checking. The helper uses
CTest's working directory, preserving compatibility with releases before
`--test-dir`.

The reader's literal workflow-name set and upload total are replaced by exact
declared path/upload identity comparisons. Policy-input tests compare actual
job/step identity sets with structured-reader records and declared uploads.
Differential caller jobs come from the registry. Fixture-local counts, source
locations and legitimate focused/platform subsets remain intentional contracts.

The changed MINRES registration guard is now explicitly in the affected scope
and has required callers at both widths on all three platforms. The current
observed inventory is five workflows, 31 jobs, 27 suites and 69 required routes,
with zero planned routes. Those totals are observations, not acceptance gates.

## Mutation and compatibility evidence

The catalog suite covers:

- Missing/renamed workflow, job or suite; duplicate identities and unregistered
  suite additions; equal totals cannot hide a missing owner.
- Missing/commented/echoed commands, nested false branches, early exits,
  function overrides, directory/environment changes and commands in unrelated
  jobs.
- False job/step conditions, continue-on-error, unknown expressions, runner or
  matrix drift, case-sensitive-comparison mistakes and boolean-as-string traps.
- Wrong interpreter, missing installation, changed requirement pin, shallow
  history, incorrect candidate checkout and non-executable candidate checks.
- Compile/discovery-only CTest calls, missing builds, wrong/commented/disabled
  aliases and inactive label registration; ineffective Make recipes.
- Extra uploads or changed receipt paths, preserving publication ownership.

Each negative mutation restores the original positive tree. Coordinated
workflow renames and a new suite plus real caller/declaration also restore a
pass, demonstrating a reviewable update path rather than a frozen global count.
The final suite and targeted membership controls are listed in the receipt.

The new canonical Make caller and full normalizer regressions pass locally;
the frozen 18-case compatibility suite, report-index boundary tests, reader,
policy-input, policy, differential, mutation and local-only guards pass. The
API coverage/routing and external claim-document callers pass. Windows workflow
ownership validation and all 12 selected PowerShell snippets pass portable
parsing; this is not native MSVC execution.

Both-width local focused CG/MINRES discovery passes with built executables,
and all six focused aliases execute successfully at each width. The C sources
are unchanged; these runs do not replace Day 5's historical full C quality and
sanitizer checks.

A draft CMake condition scanner rejected a valid multiline `if` declaration.
It was corrected to retain multiline nesting while rejecting unsupported active
guards, then the positive tree and negative label controls passed. The draft
failure log remains separate from final checks.

## Limits and handoff

This is a bounded static contract for required routes and the separately
declared affected suite families, not a general GitHub Actions/shell interpreter
or proof of every supplemental call site. It assumes the normal successful
dependency path. Native platform behavior, external tool availability, job
cancellation and actual hosted results require execution evidence.

Day 10 should complete the planned adversarial evidence and diagnostic matrix
using this enforced registry. Keep source-bound receipts and explicit unsupported-form errors;
do not relax a failure into a count-only or comment-based registration. No
numerical, external-library, performance, release or exact-head hosted claim is
promoted today. R21-06/10 remains open. The ten-hour Day 9 figure is estimated
effort, not measured runtime.
