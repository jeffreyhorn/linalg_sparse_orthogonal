# Sprint 232 representation fixtures

`cases.json` contains fixed expected parser results and diagnostics, independent
of the extracted implementation. `manifest.json` records its identity. The
Day 6 audit also ran these cases against the pre-extraction Day 5 implementation;
it did not capture or rewrite expected values from the new parser.

Run `python3 tests/test_report_index_inputs.py` from the repository root. The test
uses temporary paths for `{path}` diagnostics, preserving record indices and
wording, and checks field order separately from dict equality. Additional tests
exercise filesystem paths and import/subprocess boundaries without embedding a
host-specific directory separator in a mutation string.

These cases preserve representation behavior, including permissive CSV and
duplicate handling. Required-field/provenance/freshness policy belongs above
this layer. The frozen Day 2 CLI and evidence fixtures remain unchanged.
