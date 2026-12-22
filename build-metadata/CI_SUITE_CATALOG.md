# Affected CI suite execution contracts

Sprint 232's catalog declares workflow/job identities, affected executable suite
owners, runner indirection, matrix/platform scope, dependency environments and
publication expectations. `status=enforced` requires a passing static execution
contract. A passing contract does not replace hosted run results or promote
correctness, freshness, performance or release claims.

- `ci_suites.json`: reviewed declarations and required routes.
- `ci_suites.schema.json`: JSON Schema 2020-12 shape contract. The checker uses
  the bounded vocabulary present in this schema and rejects unknown keywords;
  it is not a general JSON Schema implementation.
- `ci_suite_scope.json`: independent affected-suite discovery rules. Every
  maintained `.github/workflows/*.yml` and `*.yaml` file is discovered.
- `ci_suite_completeness.json`: phased comparisons, implementation locations and
  the addition/rename/removal review procedure.

## Running checks

Use the pinned reader dependency:

```sh
python3 -m venv build/ci-suite-venv
build/ci-suite-venv/bin/python -m pip install -r requirements-api-docs.txt
build/ci-suite-venv/bin/python scripts/check_ci_suite_catalog.py
build/ci-suite-venv/bin/python tests/test_ci_suite_catalog.py
```

`--membership-only` retains the Day 8 shape/reference preflight. Normal checking
requires every route to be registered and executable in its declared lane. The
report distinguishes `execution_contract_verified` from
`hosted_execution_verified`; the latter remains false for this static check.

The existing Linux dependency-managed workflow step invokes the checker and its
mutation tests. It now also executes the previously planned normalizer,
compatibility, API coverage/routing and claim-document fixtures. The maintained
canonical regression target supplies its own Make prerequisites and runner.

## Identity and completeness

Workflow paths and job keys are stable identities. The checker compares actual
workflow/job and affected suite-file sets in both directions. Duplicate identities,
stale references and unregistered additions fail. Every job also declares its
runner, matrix and upload step identities/actions/inputs, preserving publication
scope without a manually edited total.

Required Linux ownership also has an independent baseline in
`scripts/ci_suite_linux.py`: shared suites retain their main Linux caller,
focused CG/MINRES owners retain both index widths, and the installed-route
harness retains its selected Linux job. The native Windows harness is the named
Windows-only exception. Deleting a Linux route together with its workflow caller
does not redefine this baseline, even if a macOS route remains.

Suite `owner` is the executable source/script, with supporting implementation,
helper or fixture files declared separately. Discovery covers the affected CG,
retained iterative/block/thread, MINRES registration, normalizer, API-doc,
external-evidence and inventory families. It does not claim all project tests or
every supplemental call site. New ownership families require scope review.

Each required route must match exactly one named run step in its declared job.
Comments, echo output, nested/inert commands, early exits, unrelated jobs and
failure-ignoring steps cannot satisfy it. Commands are parsed as top-level simple
bash/pwsh invocations, with the supported line continuations and matrix expansion.
Arbitrary shell indirection, functions, path/environment mutation and control
operators reject instead of being guessed executable.

POSIX here-document input is excluded before command matching, including quoted,
multiple and tab-stripping delimiters. Commands printed as here-document data
cannot satisfy a required route. Unterminated or unsupported delimiter forms and
here-strings reject; arbitrary shell evaluation remains outside this checker.

Runner shells and shell-option changes use explicit supported forms. Parse-only
wrappers, failure-swallowing templates, disabled `errexit`, execution overrides,
dynamic executable names and unsupported control flow cannot establish a route
or its prerequisites. POSIX branches reject; PowerShell accepts only the
maintained terminating source/native-exit guards, with no command interpolation.
PowerShell block comments, here-strings and other assignments reject. Shell
startup hooks and Python assertion-disabling environment overrides are forbidden.
Executable names are limited to the maintained native tools and pinned Python
caller; unknown shell directives and PowerShell argument expressions reject.

Make execution controls are protected names, regardless of their values:
`MAKEFLAGS`, `MFLAGS`, `GNUMAKEFLAGS`, `MAKEFILES`, `MAKEOVERRIDES`, `MAKE`,
`MAKELEVEL`, `MAKE_RESTARTS`, `MAKESHELL`, `SHELL` and `.SHELLFLAGS`.
Workflow/job/step environment declarations and literal script bindings reject,
including exports through `GITHUB_ENV` and setup steps outside suite routes.
This also covers the reviewed Make and CMake jobs, whose own steps may have no
Python-suite route. Name checks include case variants and treat dots literally;
unrelated names such as `TEST_MAKEFLAGS` remain ordinary configuration.
Required suite and reviewed Make jobs also reject unresolved `GITHUB_ENV`
mutation, so computed names and multiline exports cannot bypass the check.
The unrelated canonical CPU metadata collectors retain their existing scope.

Shell-function imports are forbidden at workflow, job and step scope. Every
`BASH_FUNC_` name is reserved regardless of suffix or value; literal legacy
function initializers and function exports reject too. Command-name checks alone
cannot prove a Python call when a shell function can replace that command.

Direct suite arguments and focused CTest runtime options are checked independently
of the route's command string. Changing both workflow and declaration to request
help, discovery or exclusion of tests cannot turn that mode into runtime proof.
The adversarial suite's scoped report output remains an explicit supported option.

## Supported execution language

Literal matrix axes and include/exclude combinations are expanded and checked
against declared selectors. Include additions do not receive later merges meant
for original combinations. Supported conditions are empty/default success,
boolean literals, and string-valued matrix equality/inequality with single-quoted
literals. String comparisons ignore case. Numeric/boolean matrix conditions,
dynamic contexts, general expression functions and unknown forms reject.
These rules follow the supported subset of GitHub's
[matrix semantics](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations)
and [expression semantics](https://docs.github.com/en/actions/reference/workflows-and-actions/expressions).

Required Python routes retain their declared interpreter, requirements pins,
preceding venv/install setup and checkout history. Required steps operate from
the repository root. Failure propagation is checked for default or explicit
fail-fast bash and for native PowerShell commands/guards. Focused C routes also
require exact-candidate checkout, the expected SHA environment and an executable
comparison before runtime execution.

The checker resolves the two maintained forms of runner indirection:

- A phony Make target with an unconditional, failure-propagating recipe that
  invokes the declared Python owner.
- A focused CTest label whose CMake alias maps to the declared executable owner,
  with matching configure/build directory, compiler/configuration and index
  width before execution. Compile-only/discovery commands, disabled aliases and
  unsupported conditional registration fail.

Focused CMake proof parses options rather than searching for matching text.
Compact/separated `-D` definitions and supported cache types normalize to one
variable name; duplicate definitions reject even when their values agree.
Repeated source/build-tree, generator, architecture and build configuration,
parallelism or target options also reject. Unknown cache/preload/passthrough
options cannot supply a build witness.

Each focused configure must match the declared source, tree, compiler/generator
and independent matrix width. Its corresponding build must follow it, include
the owner and use the runtime configuration (Release on Windows). A later
configure invalidates earlier build evidence; alternate tree spellings and
unrelated configurations cannot borrow a matching earlier command.

Focused discovery itself uses `check_ctest_discovery.py --label ... --require-built`.
It derives exact alias names and owners from maintained CMake label declarations,
compares real CTest JSON identities/commands and rejects missing/disabled owners.
Its use of CTest's working directory retains compatibility before `--test-dir`.

The bounded language is intentional: unsupported workflow, condition or runner
forms need an explicit implementation and restored positive test before use.
Normal successful dependency execution is assumed; static checking cannot prove
that external tools or hosted machines will succeed.

## Observed scope and controls

The current declaration contains five workflows, 31 jobs, 30 affected suite
owners and 87 required routes, including 32/64-bit GCC, Apple Clang and MSVC
focused lanes. All ten Day 8 planned callers are registered. These figures are
observations, not replacement count gates. Explicit platform subsets and the
focused CG/MINRES alias contracts remain maintained.

Tests preserve a positive control before and after negative mutations. They cover
missing/renamed workflows and suites, duplicates, inert/misowned/disabled calls,
unknown conditions, dependency/interpreter/history drift, runner/matrix drift,
wrong/disabled CTest owners, ineffective Make recipes, and upload identity/path
changes. A coordinated workflow rename or new suite/caller/declaration restores
a pass after the unreviewed form fails.

## Deliberate changes

1. Inspect identity-level changes and the affected ownership boundary.
2. Add the real file/job and executable caller before declaring its environment,
   matrix/platform scope, runner indirection and evidence contract.
3. Update a renamed identity, callers and declarations together; preserve a
   failing rename control and restored positive.
4. Explain removals/replacements and review support files and references.
5. Review scope changes separately. Deleting a discovery family or regenerating
   declarations from a failing tree is not completeness repair.
6. Preserve publication/claim restrictions and collect required exact-candidate
   hosted evidence before making any separate acceptance claim.

Day 10 adds the stage-specific adversarial runner and explicitly declares the
existing Unix/Windows installed-route harness callers. These retain qualified
compiler/linker diagnostics and success/failure receipt isolation; their source
audits are support dependencies, not new hosted acceptance.

Day 11 enforces the Linux source/receipt contract through `ci_suite_linux.py`.
The main check job, Make quality job and CMake parity job check out and verify
the candidate SHA before execution and have bounded job durations. Required
Python checks retain the isolated pinned environment. Compact check failure
artifacts are uploaded only after successful fresh source setup and before
Make cleanup; CMake failures retain only selected configure/CTest logs. The
catalog also checks the extracted C owners' Make/CMake membership and Make
test/sanitizer prerequisites. Omission controls remove every distinct required
Linux invocation and require rejection followed by a restored positive.

Day 12 adds every shared Linux Python/Make caller to the enforced macOS Apple
Clang cell, keeping Homebrew GCC supplemental. The portable leaf requires the
shared macOS declaration even if its command and declaration are both removed;
a new shared suite needs callers and declarations on both platforms. Required
macOS invocation omissions also reject and restore. The Windows full MSVC
subset now checks the built `cg_contract` aliases in Release, in addition to its
full identity inventory. Native Windows Make/pkg-config parity is not claimed.
See `docs/maintainer_guide.md` for ownership interpretation and dependency setup.
