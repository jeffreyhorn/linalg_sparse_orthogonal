"""Shared Python coverage and the selected portable C ownership contract."""


def validate_portable(root, workflows, registry):
    from ci_suite_execution import commands, cmake_guards, fail
    from ci_suite_linux import bounded_timeout
    from check_ctest_discovery import declared_inventory

    mac_paths = {route["workflow"] for suite in registry["suites"] for route in suite["routes"]
                 if route["platform"] == "macos"}
    if len(mac_paths) != 1:
        fail("PORTABLE_SCOPE", "expected one declared macOS workflow")
    mac_path = next(iter(mac_paths))
    job = workflows[mac_path]["jobs"]["build-and-test"]
    step_name = "Validate structured API docs workflow reader (Apple Clang leg)"
    steps = {step.get("name"): step for step in job["steps"]}
    if step_name not in steps:
        fail("PORTABLE_SCOPE", "missing Apple Clang suite step")
    step = steps[step_name]
    for suite in registry["suites"]:
        shared = [route for route in suite["routes"] if route["platform"] == "linux"
                  and route["job_id"] == "build-and-test"]
        if not shared:
            continue
        mac = [route for route in suite["routes"] if route["workflow"] == mac_path
               and route["job_id"] == "build-and-test" and route["step_name"] == step_name]
        if (len(mac) != 1 or mac[0]["matrix_selector"] != {"compiler": "apple-clang"}
                or mac[0]["environment"] != ("make-c-and-python" if shared[0]["invocation"]["kind"]
                                              == "indirect_make" else "python-yaml-venv")):
            fail("PORTABLE_SCOPE", suite["owner"] + ": missing shared Apple Clang route")

    head = "${{ github.event.pull_request.head.sha || github.sha }}"
    checkout, source = job["steps"][:2]
    guard = ["test", "$(git rev-parse HEAD)", "=", "$EXPECTED_SOURCE_SHA"]
    setup = [args for _, args in commands(source.get("run", ""), "posix", {})]
    if (checkout.get("with", {}).get("ref") != head or job.get("env", {}).get("EXPECTED_SOURCE_SHA") != head
            or source.get("id") != "s232_source" or source.get("if") or source.get("continue-on-error")
            or not setup or setup[0] != guard):
        fail("PORTABLE_SOURCE", "Apple Clang source comparison must precede suites")
    if not bounded_timeout(job.get("timeout-minutes"), 90) or not bounded_timeout(step.get("timeout-minutes"), 30):
        fail("PORTABLE_LIMIT", "macOS job or suite step is unbounded")
    matrix = job.get("strategy", {}).get("matrix", {}).get("include", [])
    expected = {"apple-clang": ("cc", "true", "true", "true", "false"),
                "homebrew-gcc": ("gcc-15", "false", "false", "false", "true")}
    fields = ("cc", "run_sanitize", "run_reviewed_makefile", "run_reviewed_cmake", "run_direct_make_test")
    if {cell.get("compiler"): tuple(cell.get(field) for field in fields) for cell in matrix} != expected:
        fail("PORTABLE_SCOPE", "Apple Clang enforcement/GCC supplemental scope changed")
    required_setup = [["test", "!", "-e", "build/sprint232-macos-evidence"],
                      ["mkdir", "-p", "build/sprint232-macos-evidence"],
                      ["git", "rev-parse", "HEAD", ">", "build/sprint232-macos-evidence/source.txt"]]
    upload = steps.get("Retain Sprint 232 macOS check diagnostics", {})
    condition = "failure() && matrix.compiler == 'apple-clang' && steps.s232_source.outcome == 'success'"
    if setup[1:] != required_setup or upload.get("if") != condition:
        fail("PORTABLE_RECEIPT", "missing fresh source-bound failure receipts")
    if job["steps"].index(upload) != job["steps"].index(step) + 1:
        fail("PORTABLE_RECEIPT", "retain Python failures before build cleanup")

    # This owner must exist before any platform exclusion; Windows retains
    # native CMake/MSVC scope rather than Make or pkg-config execution claims.
    cmake = (root / "CMakeLists.txt").read_text()
    call = "\nadd_sparse_test(test_cg_contract)"
    if call not in cmake or cmake_guards(cmake[:cmake.index(call)]):
        fail("PORTABLE_C_OWNER", "focused C owner must be registered on Windows too")
    if declared_inventory(root, "cg_contract").get("cg_contract_iterative") != "test_cg_contract":
        fail("PORTABLE_C_OWNER", "moved CG alias does not resolve to its portable owner")
    win_paths = {route["workflow"] for suite in registry["suites"] for route in suite["routes"]
                 if route["platform"] == "windows"}
    if len(win_paths) != 1:
        fail("PORTABLE_SCOPE", "expected one declared Windows workflow")
    windows = workflows[next(iter(win_paths))]["jobs"]["build-and-test"]
    discovery = next((s for s in windows["steps"] if s.get("name") ==
                     "Inspect enforced Windows reviewed consumer CTest surface (ctest -N)"), {})
    command = "python scripts/check_ctest_discovery.py --build-root build --configuration Release --label cg_contract --require-built"
    if (discovery.get("shell") != "pwsh" or discovery.get("if") or discovery.get("continue-on-error")
            or command + '\nif ($LASTEXITCODE -ne 0) {\n  throw "Sprint 232 portable CG aliases must resolve to built MSVC owners."\n}'
            not in discovery.get("run", "")):
        fail("PORTABLE_C_OWNER", "missing enforced Windows CG alias discovery")
