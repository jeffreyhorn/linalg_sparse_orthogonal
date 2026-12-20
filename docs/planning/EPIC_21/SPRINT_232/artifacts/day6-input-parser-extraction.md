# Day 6 — Evidence Input Parsing Owner

Date: 2026-12-19. Branch: `sprint-232`, based on `4a726b9d093982cf4e470f3507fe21ec1f2e74f7`.

Day 6 extracts representation parsing and input discovery from the normalizer. It changes neither freshness policy nor output generation. Working-tree hashes and local outcomes are recorded in [day6-verification.json](day6-verification.json); this is not a published or hosted candidate acceptance.

## Implemented boundary

| Owner | Definitions and responsibility |
| --- | --- |
| `scripts/report_index_contract.py` | One `ReportIndexError` class, the repository-root anchor and generated-artifact prefixes. A passive leaf dependency; the root remains `Path(__file__).resolve().parents[1]` because the module stays in `scripts/`. |
| `scripts/report_index_inputs.py` | Fourteen representation readers/converters and explicit input-discovery helpers. The module is 151 lines and depends only on the leaf contract and the standard library. |
| `scripts/normalize_report_index.py` | Compatible entry point and helper re-exports; the remaining 53 original definitions include policy, row construction, rendering and orchestration. The removed parser/error definitions have no transitional duplicates. |
| `scripts/report_index_cli.py` | Existing Day 5 dispatch adapter. No additional command semantics are introduced today. |

The input module does not import the facade. Both direct-script and package imports select the matching leaf/input modules explicitly; they do not catch an unrelated import error and fall back. Within either invocation mode the facade and input owner expose identical function objects and the same error class.

### Explicit interfaces

| Helpers | Inputs → outputs and preserved effects |
| --- | --- |
| `read_tsv` | `Path` → ordered list of string-keyed rows. UTF-8 input, existing CSV quoting/newline behavior, original header order, width errors and duplicate-header diagnostics. File/decoding exceptions retain their native types. |
| `read_manifest` | `Path` → key/value dict. Missing file returns an empty dict; lines without `=` are ignored; split only the first `=`; trim key/value; last duplicate wins. Existing `Path.read_text` encoding behavior is unchanged. |
| `split_manifest_values`, `expected_int` | Manifest string → ordered nonempty parts, with the exact lowercase `none` sentinel; row/field → positive integer or the original target-labelled diagnostic and cause. |
| `configuration_value`, `configuration_field`, `configuration_fields` | Existing strings/ordered pairs → first matching raw field value or escaped/joined configuration text. No new trimming, decoding, escaping or duplicate policy. |
| `slug`, `is_generated_artifact_pattern` | String → original ASCII slug/fallback or literal-prefix test. A Windows separator does not silently become the metadata prefix `build/`. |
| `pattern_to_paths`, `display_path` | Explicit patterns and roots → sorted, resolved, deduplicated existing paths; path/root → original repository-relative POSIX display or outside-path display. Build and coverage routing, native pathlib separator semantics, missing-path omission and glob ordering remain unchanged. |
| `run_text`, `source_commit`, `source_branch` | Explicit subprocess arguments → stripped Git text, `unknown` on the existing process exceptions, or `detached` for a detached branch. Commands execute only when called and still use the repository root as their working directory. |

Configuration escaping is representation conversion, not report rendering. Positive-integer checks and TSV width/header checks remain representation validation. Required selected IDs, hosted provenance, row status, freshness promotion, claim restrictions and TSV writing stay in the facade until Day 7. No neighboring external-evidence schema changes are included.

## Compatibility evidence

[day6-parser-compatibility.json](day6-parser-compatibility.json) records:

- All 68 pre-extraction function/class bodies, signatures and defaults are AST-equivalent in their new owners, with no duplicate original definitions.
- Fourteen parser functions live only in the input module; the error class lives only in the leaf module; remaining definitions stay in the facade.
- Thirty-eight independent, checked-in parser cases match both their expected values/diagnostics and the actual pre-extraction Day 5 implementation. Observations include field order, domain-error text and exception cause type.
- The pre-extraction snapshot SHA-256 matches the Day 5 receipt. The snapshot is retained in ignored local evidence; the ongoing tests use checked-in expectations and do not require old Git objects or the local snapshot.
- Eleven selected C/header hashes still match Day 5. No C/header change was made today, so the previously passed C quality and sanitizer results remain historical rather than being claimed as new runs.

The parser fixtures cover truncated/extra columns, duplicate-header error precedence, empty fields/files, header-only input, CRLF, missing final newline, quoted tabs/newlines, Unicode/whitespace retention, missing/malformed integer fields, duplicate manifest/configuration values, empty configuration values, escaping and literal-prefix handling. The tests deliberately preserve existing acceptance of a blank header, an empty header name and an unclosed CSV quote. This extraction does not silently strengthen or weaken the schema policy layered above the reader.

Diagnostics retain the path and the existing logical CSV record index where available; no new physical-line source-location promise is made. Native-path tests construct paths with `Path`, including spaces, separate build/repository roots, globs and duplicate matches. They run on this macOS host; no native Windows execution is inferred from them.

Eight input-owner tests additionally check missing files, malformed UTF-8, explicit Git calls/fallbacks, detached branches, owner/error identity in both import modes, no reverse dependency/duplicate parser body, and passive imports. Six existing dispatch tests and the unchanged eight compatibility tests/18 CLI goldens cover the entry point. Full normalizer, canonical freshness and selected-workflow regressions exercise downstream consumers; final results and command receipts are in the verification record.

No Day 2 fixture, public CLI option, 22-field TSV schema/order, diagnostic wording, source-identity sentinel handling, selection requirement or claim boundary was changed. No new hosted result, performance claim or release-ready status is created.

## Day 7 handoff

Follow the [Day 5 module map](day5-normalizer-module-map.json) with this input/leaf dependency already implemented. The map remains a historical plan; do not rewrite it as if later modules had existed on Day 5.

1. Give selected/hosted provenance validation and freshness policy bounded owners that depend on this input layer, never the facade.
2. Extract row construction and TSV sorting/writing without changing validation-before-promotion/output ordering or compatible imports.
3. Preserve the remaining contract constants/defaults and the shared error identity when moving their users. Actual Day 6 ownership is recorded in the compatibility packet.
4. Compare frozen output/diagnostic cases and downstream consumers after each move, then remove superseded definitions. Do not recapture goldens to conceal drift.

The normalizer still contains 2,135 lines; the broader policy/render ownership task is not complete. New parser tests are locally exercised; whole-CI suite registration/inventory and final-source hosted acceptance remain later sprint gates. R21-06/10 stays open. The 10-hour Day 6 figure is estimated effort, not measured runtime.
