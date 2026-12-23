"""Linux source, resource and failure-receipt checks for the affected CI lanes.

These checks supplement the catalog's per-suite execution contracts. They do
not assert that a hosted machine has executed the declared commands.
"""

import re


def bounded_timeout(value, limit):
    return bool(re.fullmatch(r"[1-9][0-9]*", str(value))) and int(value) <= limit


def validate_linux(root, workflows, registry):
    from ci_suite_execution import commands, fail

    # This baseline is independent of route declarations: deleting a caller
    # together with its declaration must not redefine required Linux coverage.
    focused = {
        "tests/test_cg_contract.c": "cg-contract",
        "tests/test_block_solvers.c": "cg-contract",
        "tests/test_threads.c": "cg-contract",
        "tests/test_cg_contract_gate_registration.py": "cg-contract",
        "tests/test_ctest_discovery.py": "cg-contract",
        "tests/test_iterative.c": "minres-contract",
        "tests/test_minres_contract_gate_registration.py": "minres-contract",
    }
    for suite in registry["suites"]:
        owner = suite["owner"]
        if owner == "tests/test_windows_idx_route_harness.py":
            continue  # Explicit native-Windows-only exception.
        if owner in focused:
            required = [(focused[owner], {"index_bits": bits}) for bits in ("32", "64")]
        else:
            job_id = ("selected-index-width-64" if owner == "tests/test_installed_idx_route_harness.py"
                      else "build-and-test")
            required = [(job_id, {})]
        for job_id, selector in required:
            routes = [route for route in suite["routes"] if route["platform"] == "linux"
                      and route["job_id"] == job_id and route["matrix_selector"] == selector]
            if len(routes) != 1:
                fail("LINUX_COVERAGE", f"{owner}: required {job_id} {selector}")

    paths = {route["workflow"] for suite in registry["suites"] for route in suite["routes"]
             if route["platform"] == "linux"}
    if len(paths) != 1:
        fail("LINUX_SOURCE", "expected one declared Linux workflow")
    workflow = workflows[next(iter(paths))]
    jobs = workflow["jobs"]
    if not {"build-and-test", "cmake-build-and-test", "lint"} <= jobs.keys():
        fail("LINUX_SOURCE", "missing Linux ownership job")
    head = "${{ github.event.pull_request.head.sha || github.sha }}"
    for key, limit in (("build-and-test", 90), ("cmake-build-and-test", 20), ("lint", 20)):
        job = jobs[key]
        if not bounded_timeout(job.get("timeout-minutes"), limit):
            fail("LINUX_LIMIT", key)
        checkout = next((s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")), {})
        if (job.get("if") or job.get("continue-on-error")
                or checkout.get("if") or checkout.get("continue-on-error")
                or checkout.get("with", {}).get("ref") != head
                or job.get("env", {}).get("EXPECTED_SOURCE_SHA") != head):
            fail("LINUX_SOURCE", key)
        guard = ["test", "$(git rev-parse HEAD)", "=", "$EXPECTED_SOURCE_SHA"]
        # Require a separate, unconditional, failure-propagating source step
        # immediately following checkout, before tools, tests or collection.
        if len(job["steps"]) < 2:
            fail("LINUX_SOURCE", key)
        step = job["steps"][1]
        if (step.get("if") or step.get("continue-on-error") or step.get("working-directory")
                or step.get("shell") or step.get("env") or job.get("defaults")
                or workflow.get("defaults")):
            fail("LINUX_SOURCE", key)
        parsed = commands(step.get("run", ""), "posix", {})
        if not parsed or parsed[0][1] != guard:
            fail("LINUX_SOURCE", key)
        if key != "build-and-test":
            command = "make quality-review-cmake" if key == "cmake-build-and-test" else "make quality-review-compile"
            runtime = [s for s in job["steps"] if s.get("run") == command]
            if len(runtime) != 1 or runtime[0].get("if") or runtime[0].get("continue-on-error"):
                fail("LINUX_C_OWNER", command)

    job = jobs["build-and-test"]
    steps = {s.get("name"): s for s in job["steps"]}
    limits = {"Validate structured API docs workflow reader": 15,
              "Validate optional external baseline evidence preflight": 5,
              "Run supplemental direct runtime path": 20,
              "Run supplemental UBSan path": 20, "Run supplemental ASan path": 20}
    if not (set(limits) | {"Retain Sprint 232 Linux check diagnostics",
                          "Run Windows PowerShell ownership guard"}) <= steps.keys():
        fail("LINUX_RECEIPT", "missing Linux check or receipt step")
    for name, limit in limits.items():
        if not bounded_timeout(steps[name].get("timeout-minutes"), limit):
            fail("LINUX_LIMIT", name)
    source = job["steps"][1]
    setup = [args for _, args in commands(source["run"], "posix", {})]
    required = [["test", "!", "-e", "build/sprint232-linux-evidence"],
                ["mkdir", "-p", "build/sprint232-linux-evidence"],
                ["git", "rev-parse", "HEAD", ">", "build/sprint232-linux-evidence/source.txt"]]
    if source.get("id") != "s232_source" or setup[1:] != required:
        fail("LINUX_RECEIPT", "missing fresh, source-bound destination")
    upload = steps.get("Retain Sprint 232 Linux check diagnostics", {})
    expected_if = "failure() && steps.s232_source.outcome == 'success'"
    if upload.get("if") != expected_if or upload.get("continue-on-error"):
        fail("LINUX_RECEIPT", "failure upload must follow successful fresh setup")
    values = upload.get("with", {})
    expected_paths = ["build/sprint232-linux-evidence/" + name for name in
                      ("source.txt", "catalog.json", "adversarial.json")]
    if (values.get("path", "").splitlines() != expected_paths
            or values.get("retention-days") != "7" or values.get("if-no-files-found") != "error"
            or "${{ github.run_id }}-${{ github.run_attempt }}" not in values.get("name", "")):
        fail("LINUX_RECEIPT", "unexpected failure artifact scope")
    positions = {s.get("name"): i for i, s in enumerate(job["steps"])}
    if not (positions["Run Windows PowerShell ownership guard"] < positions[upload["name"]]
            < positions["Run supplemental direct runtime path"]):
        fail("LINUX_RECEIPT", "retain check receipts before Make cleanup")
    block = steps["Validate structured API docs workflow reader"]["run"]
    wanted = ["$RUNNER_TEMP/api-docs-reader-venv/bin/python", "scripts/check_ci_suite_catalog.py",
              "--output", "build/sprint232-linux-evidence/catalog.json"]
    if wanted not in [args for _, args in commands(block, "posix", {})]:
        fail("LINUX_RECEIPT", "catalog must retain its static decision")

    # Keep the extracted owners in both build systems and the full Make test
    # prerequisite chain used by UBSan/ASan. Focused width routes are checked
    # separately by the declaration-driven CTest resolver.
    make = (root / "Makefile").read_text()
    cmake = (root / "CMakeLists.txt").read_text()
    manifest = (root / "build-metadata/library_sources.txt").read_text().splitlines()
    lib = re.search(r"(?ms)^LIB_SRCS\s*=\s*(.*?)(?=\n[A-Z0-9_]+\s*=|\n\n)", make)
    tests = re.search(r"(?ms)^TEST_SRCS\s*=\s*(.*?)(?=\nTEST_BINS\s*=)", make)
    library = re.search(r"add_library\(sparse_lu_ortho STATIC\s+(.*?)\n\)", cmake, re.S)
    if (manifest.count("src/sparse_cg_internal.c") != 1 or not lib or not tests or not library
            or lib[1].split().count("$(SRCDIR)/sparse_cg_internal.c") != 1
            or tests[1].split().count("$(TESTDIR)/test_cg_contract.c") != 1
            or library[1].split().count("src/sparse_cg_internal.c") != 1
            or not re.search(r"(?m)^add_sparse_test\(test_cg_contract\)$", cmake)):
        fail("LINUX_C_OWNER", "missing or duplicate extracted C implementation/test owner")
    for pattern in (r"^test: \$\(TEST_BINS\)$", r"^sanitize: clean test$", r"^asan: clean test$",
                    r"^ALL_SRC = \$\(LIB_SRCS\)", r"^\s+\$\(INCLUDE\) -fsyntax-only \$\(LIB_SRCS\)$"):
        if not re.search(pattern, make, re.M):
            fail("LINUX_C_OWNER", "Make quality/runtime/sanitizer prerequisite drift")
    for name, command in (("Run supplemental direct runtime path", "make test"),
                          ("Run supplemental UBSan path", "make sanitize"),
                          ("Run supplemental ASan path", "make asan")):
        if steps[name].get("run") != command or steps[name].get("if") or steps[name].get("continue-on-error"):
            fail("LINUX_C_OWNER", name)
