#!/usr/bin/env python3
"""Check affected suite identities and bounded executable CI contracts.

Static validation checks real declared execution routes; it does not replace
hosted run results. --membership-only preserves the earlier catalog preflight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def declared_workflow_paths(root=ROOT):
    registry = json.loads((root / "build-metadata/ci_suites.json").read_text())
    return {entry["path"] for entry in registry["workflows"]}


def declared_uploads(root=ROOT):
    registry = json.loads((root / "build-metadata/ci_suites.json").read_text())
    return {(workflow["path"], job["id"], upload["step_name"]):
            (upload["action"], upload["inputs"])
            for workflow in registry["workflows"] for job in workflow["jobs"]
            for upload in job["uploads"]}


def declared_routes(owner, root=ROOT):
    registry = json.loads((root / "build-metadata/ci_suites.json").read_text())
    return [route for suite in registry["suites"] if suite["owner"] == owner
            for route in suite["routes"]]


def validate_shape(value, schema, document, pointer=""):
    """Validate the catalog schema's bounded vocabulary; reject unknown keywords."""
    if schema is True:
        return
    if schema is False:
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: forbidden value")
    supported = {"$schema", "title", "$defs", "$ref", "type", "required", "properties",
                 "additionalProperties", "items", "minItems", "minLength", "enum", "const"}
    if set(schema) - supported:
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: unsupported schema vocabulary")
    if "$ref" in schema:
        prefix = "#/$defs/"
        if not schema["$ref"].startswith(prefix):
            raise ValueError("CI_CATALOG_SCHEMA: only local definitions are supported")
        return validate_shape(value, document["$defs"][schema["$ref"][len(prefix):]],
                              document, pointer)
    types = {"object": dict, "array": list, "string": str}
    kind = schema.get("type")
    if kind and (kind not in types or not isinstance(value, types[kind])):
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: expected {kind}")
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: wrong constant")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: unexpected enum value")
    if isinstance(value, dict):
        missing = set(schema.get("required", [])) - value.keys()
        if missing:
            raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: missing {sorted(missing)}")
        properties = schema.get("properties", {})
        for name, item in value.items():
            escaped = name.replace("~", "~0").replace("/", "~1")
            validate_shape(item, properties.get(name, schema.get("additionalProperties", True)),
                           document, pointer + "/" + escaped)
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: too few items")
        for index, item in enumerate(value):
            validate_shape(item, schema.get("items", True), document, pointer + f"/{index}")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        raise ValueError(f"CI_CATALOG_SCHEMA {pointer or '/'}: empty string")


def unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f"CI_CATALOG_DUPLICATE {label}")
    return set(values)


def match_sets(expected, actual, label):
    if expected != actual:
        raise ValueError(f"CI_CATALOG_{label}: undeclared={sorted(actual - expected)}; "
                         f"missing={sorted(expected - actual)}")


def discover_suites(root, scope):
    return {path.relative_to(root).as_posix() for pattern in scope["suite_globs"]
            for path in root.glob(pattern) if path.is_file()}


def check_catalog(root, registry, scope, schema, enforce=True):
    from api_docs_workflow_reader import read_workflows

    validate_shape(registry, schema, schema)
    if scope.get("version") != 1 or not scope.get("suite_globs"):
        raise ValueError("CI_CATALOG_SCOPE: missing version or suite discovery rules")
    if scope.get("workflow_globs") != [".github/workflows/*.yml", ".github/workflows/*.yaml"]:
        raise ValueError("CI_CATALOG_SCOPE: maintained workflow discovery cannot be narrowed")
    workflows = read_workflows(root)
    actual = {record.path.relative_to(root).as_posix(): record for record in workflows}
    declared = unique([entry["path"] for entry in registry["workflows"]], "workflow paths")
    match_sets(declared, set(actual), "WORKFLOW_SET")
    jobs = {}
    for entry in registry["workflows"]:
        path = entry["path"]
        ids = unique([job["id"] for job in entry["jobs"]], f"{path} job IDs")
        for job in entry["jobs"]:
            unique([upload["step_name"] for upload in job["uploads"]], f"{path}:{job['id']} upload step names")
        match_sets(ids, {job.key for job in actual[path].jobs}, "JOB_SET")
        jobs[path] = ids
    environments = unique([entry["id"] for entry in registry["environments"]], "environments")
    for environment in registry["environments"]:
        for requirement in environment["requirements"]:
            if not (root / requirement["path"]).is_file():
                raise ValueError(f"CI_CATALOG_REQUIREMENTS: {requirement['path']}")
    unique([entry["id"] for entry in registry["suites"]], "suite IDs")
    owners = unique([entry["owner"] for entry in registry["suites"]], "suite owners")
    match_sets(owners, discover_suites(root, scope), "SUITE_SET")
    routes = []
    for suite in registry["suites"]:
        for path in suite["support_files"]:
            if not (root / path).is_file():
                raise ValueError(f"CI_CATALOG_SUPPORT_FILE: {path}")
        for route in suite["routes"]:
            routes.append(route)
            if route["workflow"] not in jobs or route["job_id"] not in jobs[route["workflow"]]:
                raise ValueError(f"CI_CATALOG_ROUTE_JOB: {route['id']}")
            if route["environment"] not in environments:
                raise ValueError(f"CI_CATALOG_ENVIRONMENT: {route['id']}")
            if route["invocation"]["kind"].startswith("indirect_") and not route["invocation"]["via"]:
                raise ValueError(f"CI_CATALOG_INDIRECTION: {route['id']}")
    unique([route["id"] for route in routes], "route IDs")
    result = {"stage": "catalog_membership_only", "execution_contract_verified": False,
            "hosted_execution_verified": False,
            "workflows": sorted(declared), "jobs": jobs_as_lists(jobs), "suites": sorted(owners),
            "observed_candidate_routes": sum(r["state"] == "observed_candidate" for r in routes),
            "planned_routes": [r["id"] for r in routes if r["state"] == "planned"]}
    if enforce:
        from ci_suite_execution import validate_execution
        result["validated_routes"] = validate_execution(root, actual, registry)
        result["stage"] = "static_execution_contract"
        result["execution_contract_verified"] = True
    return result


def jobs_as_lists(jobs):
    return {path: sorted(ids) for path, ids in sorted(jobs.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--membership-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        load = lambda name: json.loads((root / "build-metadata" / name).read_text(encoding="utf-8"))
        result = check_catalog(root, load("ci_suites.json"), load("ci_suite_scope.json"),
                               load("ci_suites.schema.json"), enforce=not args.membership_only)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"ci-suite-catalog: PASS ({result['stage']}; hosted execution unverified; "
              f"{len(result['planned_routes'])} planned routes)")
        return 0
    except (OSError, ValueError) as error:
        print(f"ci-suite-catalog: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
