# Sprint 232 compatibility freeze

These are synthetic compatibility fixtures, not solver execution, external
baseline approval, timing evidence, or hosted freshness promotion.

Run from the repository root with Python and the pinned `requirements-api-docs.txt`
dependency installed:

```sh
python scripts/check_sprint232_compatibility.py
python tests/test_sprint232_compatibility.py
```

`cases.json` declares 18 CLI cases. The adapter compares exit status, both output
streams, TSV field order/row order/wording, and output-file presence with
`goldens/observations.json`. It has no capture/update mode and never loads an
older Git revision. Inputs are checked-in files; the hosted comparison inputs
were generated once from the maintained synthetic fixture builder, then frozen.

Only invocation-owned path spellings, labelled `current=HEAD` diagnostics, and
TSV source identity fields are canonicalized. TSV identity must first equal the
actual current checkout's identity. Recorded stale commits, timestamps, claims,
rule codes, JSON pointers, and source locations remain exact. A staged
`@CURRENT_HEAD@` token binds synthetic comparison inputs to the current checkout;
its hashes identify template bytes, not a real collected bundle. Mutations must
actually match their input text. Current HEAD is sufficient in a shallow clone;
no historical object or raw external bundle is needed.

`cg-invariants.json` defines exact-rational expectations independently of the
CG recurrence. Existing both-width C owner tests remain the execution proof;
Python checking the mathematics alone does not execute a solver. `imports.json`
freezes the normalizer attributes consumed by maintained Python callers.

`manifest.json` records baseline provenance and hashes every fixture file plus
selected public-header/schema/real-corpus contract inputs. Any deliberate golden
or contract change needs a separate explained review; do not rewrite expectations
to hide an extraction regression. The migration map and full status contract are
in the Sprint 232 Day 2 planning artifacts.
