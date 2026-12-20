# Day 11 — Linux CI Wiring from the Declared Inventory

Date: 2026-12-19. Branch `sprint-232`; changes remain uncommitted, based on
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

Days 9–10 registered the affected callers. Day 11 makes the remaining Linux
source, duration and failure-receipt obligations executable. The registry still
distinguishes static route verification from hosted execution. Commands, source
hashes, omission results and retained local receipt hashes are recorded in
[day11-verification.json](day11-verification.json).

## Linux execution and ownership

| Surface | Maintained invocation and enforcement |
| --- | --- |
| Make compile quality | `make quality-review-compile`, including source-list membership, formatting and strict library syntax checks; exact candidate checkout/comparison before tools and checks. |
| CMake parity | `make quality-review-cmake`, including clean library/test build, discovery/parity and full CTest; exact candidate checkout/comparison first. |
| Full Make runtime | `make test`; `test_cg_contract.c` stays in `TEST_SRCS`, with the extracted implementation in `LIB_SRCS`. |
| UBSan/ASan | Existing `make sanitize`/`make asan` inherit the same full test prerequisite chain. Both widths' dry expansions include the extracted implementation and test with the correct instrumentation and index macro. |
| Focused widths | Existing Linux GCC CG/MINRES CMake jobs retain their explicit 32/64 matrices, exact candidate guards, built-owner discovery and executable CTest aliases. |
| Evidence tools | Normalizer, boundary/import/frozen compatibility, adversarial, inventory, API policy/differential/mutation/local-only, external claim and timing fixtures remain real required commands in their declared Linux steps. |
| External evidence | Existing stdlib preflight/self-test, validator and pilot-wrapper fixtures remain in their own bounded step; no external numerical collection or evidence promotion is added. |

The Linux leaf `scripts/ci_suite_linux.py` supplements the existing per-route
checker: it rejects missing candidate guards, missing/invalid/excessive limits,
disabled quality/runtime invocations, missing or duplicate extracted C owners,
broken test/sanitizer prerequisites and failure-receipt scope/order drift.
Unsupported forms require an explicit reviewed contract update; these checks
are not a general Make, shell or GitHub Actions interpreter.

## Dependencies and limits

The existing requirements file remains `PyYAML==6.0.3`. The workflow creates an
isolated venv, installs that file and prints/verifies the actual interpreter and
PyYAML version. Every dependency-sensitive invocation and the shell guard's
`API_DOCS_PYTHON` use that interpreter. The canonical Make caller and external
fixtures remain stdlib-only; no new dependency is justified or introduced.

The main job is bounded at 90 minutes. Its dependency-managed Python step is
bounded at 15 minutes, external fixtures at five, and direct Make runtime,
UBSan and ASan at 20 each. Make quality and CMake parity jobs each have a
20-minute job limit. Existing focused GCC jobs retain their 15-minute limits
and 120-second per-test CTest timeout. These are enforced ceilings, not runtime
measurements or guarantees that artifact upload survives runner termination.

Local replay uses the existing isolated Python 3.14.5 venv, with an offline
requirements revalidation and explicit PyYAML version check. It does not claim
a fresh Linux dependency installation or native GCC/sanitizer execution.

## Failure receipts and publication scope

The main job verifies HEAD before creating `build/sprint232-linux-evidence`;
an existing destination rejects. It retains the source revision, static catalog
decision and adversarial report. Failure-only upload requires successful fresh
source setup and occurs before Make runtime/sanitizer/benchmark cleanup can
delete that directory. Full Python stderr remains in the Actions step log;
the compact artifact is supporting context, not a replacement for that log.

CMake parity failures retain only `LastTest.log`, `LastTestsFailed.log` and
`CMakeConfigureLog.yaml` when available. Both uploads use run/attempt names and
seven-day retention. The registry declares their exact names/actions/paths.
There are no new jobs and no generated API or external raw-evidence uploads.
Missing CMake logs during early configure failure are allowed explicitly.

## Verification and negative controls

The catalog tests remove each distinct required Linux invocation in a copied
tree, require a meaningful rejection, then restore a passing tree. Existing
comment/echo/inert-invocation controls and their rejection-rule precedence remain. Additional mutations cover exact
source guards, duration bounds, fresh destinations, failure-upload conditions,
quality commands, source membership and sanitizer prerequisites.

Real catalog CLI omission and echo-only controls return exit 1 with
`CI_EXEC_COMMAND`, without traceback or a passing decision file; the restored
control returns zero. Executing the local source-setup shell block confirms
success, rejection of reuse, and rejection of an incorrect expected SHA before
creating a destination. This identifies local HEAD plus separately hashed dirty
inputs, not an exact published hosted candidate.

Development regressions caught a fixed workflow filename and an ordering change
that hid the existing disabled/failure rule behind the new Linux source rule.
Linux ownership now resolves through the registry, and the new checks run after
the existing per-route checks. Initial failures remain separate from final
receipts; the established diagnostic expectations were not relaxed.

The affected Linux Python block and neighboring guards are replayed locally.
Both-width Make dry expansions and existing native CMake built-owner discovery
confirm the unchanged C owners' registration. Full C quality/sanitizer results
from Day 5 remain historical; no C/header changed on Day 11. Frozen goldens and
Day 10 retained receipts are preserved rather than regenerated.

Day 12 reconciles macOS routes and portable owners. Native Linux execution and
exact final-source hosted results remain later acceptance gates; R21-06/10 is
not closed by static wiring or local replay.
