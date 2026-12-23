# Day 7 — Validation, Row and Rendering Owners

Date: 2026-12-19. Branch: `sprint-232`, based on `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

The normalizer ownership seam now has explicit parser, validator, row-construction and renderer modules. The maintained entry point keeps command orchestration and compatible exports. [day7-verification.json](day7-verification.json) binds local checks to working-tree hashes; this is not new hosted acceptance or external-evidence promotion.

## Implemented owners and interfaces

| Owner | Responsibility and explicit interface |
| --- | --- |
| `report_index_contract` | Shared constants/defaults and `ReportIndexError`. All 25 original constant expressions remain unchanged. The repository root still anchors to `scripts/`'s parent; imports do not load evidence or run commands. |
| `report_index_inputs` | Day 6's 14 input readers/converters and explicit path/Git discovery calls. Existing representation behavior is preserved. |
| `report_index_selection` | Selected-target rows and optional target keys → selected identity/artifact/count contracts and required-file diagnostics; raises existing domain errors for missing/duplicate selection metadata. Depends on inputs and the leaf contract. |
| `report_index_hosted` | Study path, loaded study rows, target key and hosted requirement → successful validation or the established provenance error. Loads manifest/summary only when called. Preserves source/run, baseline, ABI/configuration, row-count/identity, summary and claim restrictions before normalization. |
| `report_index_row_model` | Family contract, source identity, paths and overrides → normalized rows; row iterable → unique-ID validation. No evidence promotion or output writing. |
| `report_index_corpus` | Explicit corpus/root/source inputs → corpus fixture, generator, optional-data and expected-result rows. Uses input readers and the row model. |
| `report_index_generated` | Family contracts, build/repository roots and source identity → generated report-family rows. Selected hosted studies pass the hosted validator before their normalized rows are constructed. |
| `report_index_rows` | Family contracts and explicit root/selection/source options → assembled, sorted row list. Coordinates the corpus/generated/row-model owners; does not import CLI orchestration. |
| `report_index_freshness` | Rows, selected metadata, current commit, required families and policy options → freshness states, severities, diagnostic strings and failure flag. Keeps selected completeness/provenance and claim scope rules in the decision path; writes no output file. |
| `report_index_render` | Row list → stable sorted list; output `Path` and validated row dictionaries → existing TSV bytes. Depends only on the leaf field contract and standard library. Preserves fields, quoting, empty values, line endings, extra-key handling and row ordering. |
| `report_index_cli` | Day 5's injected dispatch/error adapter. Domain errors keep the existing prefix and exit code; argument-parser exits and unexpected exceptions propagate. |
| `normalize_report_index.py` | The original `main` remains here. All original helper and constant names are explicitly re-exported for consumers in direct-script and package modes. Command orchestration owns validation-before-output ordering and public console text. |

Eight new modules receive all 52 non-`main` definitions that remained in the Day 6 facade. The largest internal owners are the 547-line generated-family module and 539-line freshness module; the facade is 372 lines, including compatible import declarations. These are observed sizes, not new fixed-count gates.

The selected public output is TSV (`--format tsv`), with the frozen 22-field schema. External-evidence JSON retains its existing schema/tool owner. No new JSON output or evidence status is introduced by this normalizer extraction.

## Dependency and compatibility audit

[day7-module-ownership.json](day7-module-ownership.json) records each original definition's current owner, line and AST digest, the actual import graph, module sizes and the leaf-first dependency order.

- All 68 original function/class definitions occur once, with unchanged bodies, signatures and defaults. The command `main` body is unchanged.
- All 25 constant/default expressions move to the shared leaf unchanged. Facade exports reference the same objects as their implementation owners, including the domain error class.
- Internal modules do not import the compatibility facade; the actual dependency graph is acyclic. Explicit absolute/relative imports preserve direct-script and package invocation.
- The Day 6 pre-extraction facade and leaf snapshots match the earlier receipt's hashes. Selected C/header inputs and all 14 historical Day 6 raw receipt hashes remain unchanged.
- The Day 2 and Day 6 fixture sets remain unchanged. Their fixed expectations retain rejected inputs, diagnostic stages/wording, source identity checks, supported imported signatures and field ordering.

The structural audit covers moved definitions and constant expressions; runtime fixtures and downstream regressions independently cover the imported globals and orchestration behavior. A mechanical AST match alone is not treated as acceptance of external evidence.

## Validation and output controls

`tests/test_report_index_modules.py` adds eight boundary tests:

1. Compare actual definition owners with the approved Day 5 migration map, retaining `main` in the facade, and verify compatible exported object identities.
2. Check actual imports for reverse facade dependencies and cycles; the renderer depends only on the leaf contract.
3. Import every owner under both namespaces in fresh interpreters while argument parsing, subprocess execution, evidence reads/writes, path discovery and output directory creation are blocked. Verify error-class identity and silent imports.
4. Compare TSV field order with the frozen Day 2 header and exact bytes for tabs, quotes, embedded newlines, empty fields and ignored extra keys; verify the input row is unchanged.
5. Check stable sorting and preservation of the caller's input order/objects.
6. Check duplicate normalized rows and duplicate selected identities reject without mutating their inputs.
7. Check deferred, missing, stale and optional-data states remain unchanged, and strict current-source generated evidence stays unchecked at the existing evaluation stage.
8. Feed duplicate rows to command orchestration and verify rejection occurs before the output writer runs or an existing output is overwritten.

The inherited input import-side-effect test now uses a fresh interpreter. Reloading a shared error-class module in the test process would leave cached validators referring to the previous class; subprocess isolation tests real import behavior without changing those cached class identities. This is a test-lifetime correction, not a new runtime reload guarantee.

The three report-index unittest files also pass together: 22 tests in one discovery run. The existing eight frozen-compatibility groups replay all 18 CLI/evidence cases, including malformed input, invalid arguments, missing required evidence, valid hosted evidence, stale hosted evidence and contradictory summary provenance. The adapter explicitly rejects unexpected output files for rejection/check-only cases.

Full normalizer, canonical benchmark freshness and selected-comparison workflow regressions exercise the maintained import/CLI consumers and stricter provenance mutations. Individual final commands, exit codes and retained hashes are recorded in the verification receipt. A draft test file had an unmatched parenthesis, caught before execution and corrected; its failed syntax log is retained separately from final passing checks.

## Scope and Day 8 handoff

No solver/C/header changed on Day 7. Day 5's full C quality and both-width sanitizer results remain historical. The new executions are local Python/module/CLI checks on macOS; no native Linux/MSVC or exact final-source hosted result is claimed.

The normalizer's selected parser/validation/render ownership seam is locally implemented. Sprint-wide CI inventory, suite registration, mutation controls and final-source acceptance remain later work. R21-06/10 remains open. Earlier artifacts are historical and have not been rewritten.

For Day 8, close supported tool/import compatibility against the frozen contracts, then declare affected suite ownership and CI routes. Include the input, dispatch and module-boundary tests in that inventory. Preserve the existing hosted evidence requirements and output ordering when adding the CI callers. The 10-hour Day 7 figure remains an effort estimate, not measured execution time.
