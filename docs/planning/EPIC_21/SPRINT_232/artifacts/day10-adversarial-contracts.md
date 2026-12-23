# Day 10 — Adversarial Evidence and Diagnostic Contracts

Date: 2026-12-19. Branch: `sprint-232`, uncommitted changes based on
`4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

Day 10 completes the selected adversarial matrix and repairs an inherited
missing-archive diagnostic classification defect. The source identities, commands
and retained local receipt hashes are in [day10-verification.json](day10-verification.json).
These results do not establish hosted or native Windows acceptance.

## Matrix and rejection stages

`tests/test_sprint232_adversarial.py` records 41 observations in six test groups.
The hosted inputs are copies of the frozen Day 2 fixtures; the diagnostic
expectations are handwritten in
`tests/fixtures/sprint232_adversarial/missing-archive-diagnostics.json`.
Neither the frozen goldens nor the historical audit files were changed.

| Surface | Cases | Required observation |
| --- | ---: | --- |
| Hosted source/provenance | 6 | Sentinel/empty identities and manifest/summary conflicts reject at the field diagnostic on stderr; a coherent stale revision reaches freshness rejection on stdout. Exit 1, no traceback. |
| Hosted shape/selection/claims | 6 | Missing source column and malformed TSV reject at field/record parsing; missing row and failed selected status reach their distinct selection rules; contradictory scope/non-claims reject at their named fields. Exit 1. |
| Archive diagnostics | 22 | Ten qualified missing-file forms accept, twelve unrelated or insufficient forms reject. Positive classifier controls pass before/after every case. |
| Unix collector subprocess | 3 | A qualified diagnostic requires a nonzero process exit; zero exit and unrelated malformed-object errors cannot satisfy the intended negative control. |
| Receipt isolation | 2 | Both installed-route harnesses preserve a successful destination, reject reuse, and retain a new failure without success receipts. |
| Workflow publication | 2 | First-line `- uses` and flow-mapping upload steps both reject at the exact generated-API rule, job/step and line/column; restored workflows pass. |

Every hosted mutation first passes its valid control, changes actual bytes,
checks exit/channel/diagnostic, restores every input byte, and passes again.
The two workflow mutations similarly restore a passing valid control. Existing
catalog mutations cover changed workflow/job identities, unregistered uploads
and changed receipt paths; Windows ownership guards also cover extra inline
upload forms. The catalog's current observed inventory is five workflows,
31 jobs, 30 suites and 73 required routes, with no planned routes. These totals
are observations, not acceptance criteria.

## Inherited defect and correction

Before the correction, a Windows command trace naming `sparse_lu_ortho.lib`
combined with LNK1181 for an unrelated library was accepted. The Unix collector
also accepted a nonzero malformed-object diagnostic merely containing the
expected archive path. The separate pre-fix reproduction receipt identifies
the old driver hashes and both observed false positives. These simulated
diagnostics are not native MSVC results.

The Windows classifier now binds LNK1104/LNK1181's missing input to the exact
library basename, preserving case-insensitive Windows names and qualified
direct/imported-target CMake missing-file forms. The Unix classifier requires
a missing-file phrase and the exact archive path on the same diagnostic line.
Both skip command/echo trace lines and reject unrelated compiler/symbol/library
errors and suffix impostors. The Unix collector additionally requires a
nonzero exit. Classification is tightened without changing successful package
or numerical acceptance.

The maintained Windows audit imports the driver's classifier; all 13 Windows
diagnostic fixtures exercise that audit's archive-link rejection stage after
supplying its prerequisite markers. The Unix historical audit has no matching
text-classification entry point, so its classification column is explicitly
not applicable. Its installed observations retain their existing independent
numeric checks. No historical audit is rewritten or promoted by these tests.

## Fresh local checks

Fresh native macOS installed-route collection passed for Make and CMake at
both index widths: four producer/width cells, six consumer observations and
26 package-negative checks. This includes real missing-archive linker
diagnostics after compiling a known-good object, plus archive restoration and
subsequent valid controls. The work root is unique and separate from the repo;
retained evidence is under `build/sprint232-day10-evidence/installed-route/`.

The Unix and Windows installed-route harnesses pass all eight and nine groups.
The report writer also rejects an existing destination before running tests;
the retained report remains byte-identical after that attempted reuse.

The catalog regression, frozen compatibility, report-index boundary, reader,
policy-input, policy, differential and mutation suites pass, together with the
local-only fixtures/shell guard, selected-comparison guard and PowerShell
ownership/portable parsing guard. External-validator self-test, 67 validator
groups and 19 pilot-wrapper groups pass without collecting external evidence.
Exact commands and receipt identities accompany the verification record.

The Linux dependency-managed step now invokes the adversarial runner. Existing
Unix/Windows installed-route harness callers and their historical audit support
dependencies are explicitly cataloged. There are no new jobs or uploads.
Initial passing development runs are retained separately from the final
six-group/41-observation report; an initial test-loader duplication was removed
by importing harness modules rather than their TestCase classes.

## Preservation and handoff

All 36 retained Day 9 receipts and the 23 selected C/header/normalizer production
hashes remain unchanged. No C/header changed today, so full format/lint/test and
sanitizer runs were not repeated; Day 5's full C results remain historical.
No evidence verdict, claim restriction or frozen expected output was relaxed.

Day 11 reviews Linux Make/CMake, width and sanitizer wiring against the declared
inventory. Static route verification remains separate from exact final-source
hosted execution, native Windows execution and release acceptance. R21-06/10
remains open pending the later sprint closure gates.
