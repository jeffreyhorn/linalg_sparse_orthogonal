#!/usr/bin/env python3
"""Catalog membership, executable routes and Linux receipt/ownership controls."""

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_ci_suite_catalog import check_catalog, discover_suites
from ci_suite_execution import (commands, PROTECTED_MAKE_ENV, validate_make_environment,
                                validate_shell_environment, cmake_options)


class CatalogTests(unittest.TestCase):
    def test_exported_shell_function_encodings_are_not_environment_data(self):
        for name, value in (("BASH_FUNC_python3%%", "() { exit 0; }"),
                            ("BASH_FUNC_python3()", "unused"),
                            ("bash_func_make%%", "unused"),
                            ("python3", "() { exit 0; }")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "CI_EXEC_ENVIRONMENT"):
                validate_shell_environment({"env": {name: value}})
        for text in ('export BASH_FUNC_python3="() { exit 0; }"',
                     'export SAFE=1 BASH_FUNC_python3="() { exit 0; }"',
                     'SAFE=1 BASH_FUNC_python3="() { exit 0; }" python3 ignored',
                     'export python3="() { exit 0; }"', 'export -f python3'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "CI_EXEC_ENVIRONMENT"):
                commands(text, "posix", {})
        validate_shell_environment({"env": {"CC": "cc", "BASH_FUNCTION_DATA": "ordinary data"}})

    def test_cmake_options_are_unique_after_spelling_normalization(self):
        base = ["-S", ".", "-B", "build/focus-64", "-DCMAKE_C_COMPILER=gcc", "-DSPARSE_IDX_BITS=64"]
        aliases = ["-S.", "-Bbuild/focus-64", "-D", "CMAKE_C_COMPILER:FILEPATH=gcc",
                   "-D", "SPARSE_IDX_BITS:STRING=64"]
        self.assertEqual(cmake_options(base), cmake_options(aliases))
        for suffix in (["-DSPARSE_IDX_BITS=32"], ["-DSPARSE_IDX_BITS:STRING=32"],
                       ["-D", "SPARSE_IDX_BITS:STRING=32"], ["-DSPARSE_IDX_BITS=64"],
                       ["-DCMAKE_C_COMPILER:FILEPATH=cc"], ["-Bother"], ["-S", "other"],
                       ["-G", "Ninja", "-G", "Unix Makefiles"], ["-A", "x64", "-A", "ARM64"],
                       ["-C", "override.cmake"], ["-U", "SPARSE_IDX_BITS"]):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "CI_EXEC_BUILD"):
                cmake_options(base + suffix)
        build = ["--build", "build/focus-64", "--config", "Release", "--parallel", "2", "--target", "test_cg_contract"]
        for suffix in (["--config", "Debug"], ["--build", "other"], ["--parallel", "1"],
                       ["--target", "other"], ["--", "-n"]):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "CI_EXEC_BUILD"):
                cmake_options(build + suffix, build=True)

    def test_make_control_names_cannot_change_execution(self):
        for name in PROTECTED_MAKE_ENV:
            for spelling in (name, name.lower()):
                with self.subTest(name=spelling), self.assertRaisesRegex(ValueError, "CI_EXEC_ENVIRONMENT"):
                    validate_make_environment({"env": {spelling: "-n"}})
            bindings = [f"{name}=-n", f"export {name}=-n", f"export SAFE=1 {name}=-n"]
            # Dotted Make variables are valid environment keys, but not POSIX
            # inline assignment words; test that channel for identifiers only.
            if name.isidentifier():
                bindings.append(f"SAFE=1 {name.lower()}=-n make bench-canonical-report-freshness-tests")
            for binding in bindings:
                with self.subTest(binding=binding), self.assertRaisesRegex(ValueError, "CI_EXEC_ENVIRONMENT"):
                    commands(binding, "posix", {})
        for binding in ('echo "MAKEFLAGS=-n" >> "$GITHUB_ENV"',
                        '$env:makeflags = "-n"', 'export GNUMAKEFLAGS=-i',
                        'echo "MAKEFLAGS<<EOF" >> "$GITHUB_ENV"'):
            with self.subTest(binding=binding), self.assertRaisesRegex(ValueError, "CI_EXEC_ENVIRONMENT"):
                validate_make_environment({"run": binding})
        # Protected dotted names are literal, not regular-expression wildcards.
        commands("XSHELLFLAGS=kept\nmake bench-canonical-report-freshness-tests", "posix", {})
        validate_make_environment({"env": {"BUILD_TAG": "review"},
                                   "run": "echo TEST_MAKEFLAGS=kept"})
        validate_make_environment({"run": 'echo "SPARSE_CANONICAL_CPU_MODEL=$cpu_model" >> "$GITHUB_ENV"'})

    def test_execution_overrides_and_failure_masking_are_rejected(self):
        command = "python3 tests/test_report_index_inputs.py"
        prefixes = ["exec true", "command exit 0", "builtin exit 0", "set -n",
                    "set -en", "set +o errexit", "set +ex", "set +e", "!",
                    "export BASH_ENV=ignored", "export SAFE=1 PYTHONOPTIMIZE=1",
                    "hash -p /usr/bin/true python3", "${{ 'exec' }} true",
                    "if true; then\nexec true\nfi", "SAFE=1 exec true", "SAFE=1 set +e"]
        for prefix in prefixes:
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "CI_EXEC_"):
                commands(prefix + "\n" + command, "posix", {})
        for prefix in ("set -e", "set -eu", "set -euo pipefail", "set -o pipefail"):
            self.assertIn(command.split(), [args for _, args in commands(prefix + "\n" + command, "posix", {})])
        for script in (f"<#\n{command}\n#>", f"$data = @'\n{command}\n'@"):
            with self.subTest(script=script), self.assertRaisesRegex(ValueError, "CI_EXEC_COMMAND"):
                commands(script, "powershell", {})
        self.assertNotIn(command.split(), [args for _, args in commands(
            "Exit 0\n" + command, "powershell", {})])
        self.assertNotIn(command.split(), [args for _, args in commands(
            "e''xit 0\n" + command, "posix", {})])
        for prefix in ("if ($true) { Exit 0 }", "$ignored = $(exit 0)",
                       'if ($LASTEXITCODE -ne 0) { throw "$(exit 0)" }',
                       "S''et-Alias python Write-Host", "iex 'exit 0'", "Break", "git (Exit 0)"):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "CI_EXEC_COMMAND"):
                commands(prefix + "\n" + command, "powershell", {})
        self.assertIn(command.split(), [args for _, args in commands(
            command + '\nif ($LASTEXITCODE -ne 0) { throw "failed: $LASTEXITCODE" }', "powershell", {})])

    def test_heredoc_bodies_do_not_supply_executable_commands(self):
        command = "python3 tests/test_report_index_inputs.py"
        target = command.split()
        cases = [
            f"cat <<EOF\n{command}\nEOF\n",
            f"cat <<'EOF'\n{command}\nEOF\n",
            f'cat <<"EOF"\n{command}\nEOF\n',
            f"cat <<-EOF\n\t{command}\n\tEOF\n",
            f"cat <<\\\nEOF\n{command}\nEOF\n",
            f"cat <<FIRST <<'SECOND'\n{command}\nFIRST\n{command}\nSECOND\n",
            f"cat <<'EOF'\nunmatched ' quote and a trailing \\\n{command}\nEOF\n",
            f"cat <<EOF\nEOF\r\n{command}\nEOF\n",
        ]
        for script in cases:
            with self.subTest(script=script):
                self.assertNotIn(target, [args for _, args in commands(script, "posix", {})])
                restored = script + command + "\n"
                self.assertIn(target, [args for _, args in commands(restored, "posix", {})])
        for script in (f"cat <<EOF\n{command}\n", "cat <<\n", "cat <<<payload\n",
                       f"cat <<--EOF\n{command}\n-EOF\n", f"cat <<EOF\r\n{command}\nEOF\n",
                       f"if false; then\ncat <<EOF\nfi\n{command}\nEOF\nfi\n"):
            with self.subTest(script=script), self.assertRaisesRegex(ValueError, "CI_EXEC_COMMAND"):
                commands(script, "posix", {})
        self.assertIn(target, [args for _, args in commands(
            "echo '<<EOF' # <<IGNORED\n" + command, "posix", {})])

    def setUp(self):
        load = lambda name: json.loads((ROOT / "build-metadata" / name).read_text())
        self.registry = load("ci_suites.json")
        self.scope = load("ci_suite_scope.json")
        self.schema = load("ci_suites.schema.json")

    def check(self, registry=None, root=ROOT):
        return check_catalog(root, registry if registry is not None else self.registry,
                             self.scope, self.schema, enforce=False)

    def test_current_catalog_is_complete_but_does_not_claim_execution(self):
        result = self.check()
        self.assertFalse(result["hosted_execution_verified"])
        self.assertFalse(result["execution_contract_verified"])
        self.assertFalse(result["planned_routes"])

    def test_omitted_workflow_and_suite_are_rejected(self):
        for key, rule in (("workflows", "WORKFLOW_SET"), ("suites", "SUITE_SET")):
            drifted = copy.deepcopy(self.registry)
            drifted[key].pop()
            with self.assertRaisesRegex(ValueError, rule):
                self.check(drifted)

    def test_duplicate_identity_and_missing_job_are_rejected(self):
        drifted = copy.deepcopy(self.registry)
        drifted["suites"].append(copy.deepcopy(drifted["suites"][0]))
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            self.check(drifted)
        drifted = copy.deepcopy(self.registry)
        job = next(job for workflow in drifted["workflows"] for job in workflow["jobs"] if job["uploads"])
        job["uploads"].append(copy.deepcopy(job["uploads"][0]))
        with self.assertRaisesRegex(ValueError, "DUPLICATE"):
            self.check(drifted)
        drifted = copy.deepcopy(self.registry)
        drifted["workflows"][0]["jobs"].pop()
        with self.assertRaisesRegex(ValueError, "JOB_SET"):
            self.check(drifted)

    def test_unknown_schema_fields_and_stale_route_references_are_rejected(self):
        drifted = copy.deepcopy(self.registry)
        drifted["suites"][0]["invented"] = True
        with self.assertRaisesRegex(ValueError, "SCHEMA"):
            self.check(drifted)
        drifted = copy.deepcopy(self.registry)
        drifted["suites"][0]["routes"][0]["job_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "ROUTE_JOB"):
            self.check(drifted)

    def test_file_discovery_rejects_equal_count_rename_and_unregistered_addition(self):
        with tempfile.TemporaryDirectory(prefix="s232-catalog-") as temp:
            root = Path(temp)
            shutil.copytree(ROOT / ".github/workflows", root / ".github/workflows")
            for name in discover_suites(ROOT, self.scope):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture\n")
            for suite in self.registry["suites"]:
                for name in suite["support_files"]:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("fixture\n")
            self.check(root=root)
            original = root / self.registry["workflows"][0]["path"]
            replacement = original.with_name("unregistered.yml")
            original.rename(replacement)
            with self.assertRaisesRegex(ValueError, "WORKFLOW_SET"):
                self.check(root=root)
            replacement.rename(original)
            addition = root / "tests/test_report_index_unregistered.py"
            addition.write_text("fixture\n")
            with self.assertRaisesRegex(ValueError, "SUITE_SET"):
                self.check(root=root)
            addition.unlink()
            self.check(root=root)


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_temp = tempfile.TemporaryDirectory(prefix="s232-execution-base-")
        cls.base = Path(cls.base_temp.name)
        registry = json.loads((ROOT / "build-metadata/ci_suites.json").read_text())
        names = {"Makefile", "CMakeLists.txt", "requirements-api-docs.txt"}
        names |= {str(path.relative_to(ROOT)) for path in (ROOT / "tests").glob("test_*.c")}
        names |= {str(path.relative_to(ROOT)) for path in (ROOT / "build-metadata").glob("ci_*.json")}
        names |= {workflow["path"] for workflow in registry["workflows"]}
        for suite in registry["suites"]:
            names.add(suite["owner"])
            names.update(suite["support_files"])
        for name in names:
            path = cls.base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)

    @classmethod
    def tearDownClass(cls):
        cls.base_temp.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="s232-execution-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        shutil.copytree(self.base, self.root)
        load = lambda name: json.loads((self.root / "build-metadata" / name).read_text())
        self.registry, self.scope, self.schema = [load(name) for name in
            ("ci_suites.json", "ci_suite_scope.json", "ci_suites.schema.json")]

    def check(self):
        return check_catalog(self.root, self.registry, self.scope, self.schema)

    def linux(self, edit):
        path = self.root / ".github/workflows/ci.yml"
        value = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        edit(value["jobs"]["build-and-test"], value)
        path.write_text(yaml.safe_dump(value, sort_keys=False))

    def block(self, job):
        return next(step for step in job["steps"] if step.get("name") == "Validate structured API docs workflow reader")

    def macos(self, edit):
        path = self.root / ".github/workflows/macos-ci.yml"
        raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        edit(raw["jobs"]["build-and-test"], raw)
        path.write_text(yaml.safe_dump(raw, sort_keys=False))

    def route(self, owner):
        return next(suite for suite in self.registry["suites"] if suite["owner"] == owner)["routes"][0]

    def control(self, edit, rule="CI_"):
        self.check()
        files = {path.relative_to(self.root): path.read_bytes()
                 for path in self.root.rglob("*") if path.is_file()}
        registry = copy.deepcopy(self.registry)
        try:
            edit()
            with self.assertRaisesRegex(ValueError, rule):
                self.check()
        finally:
            for path in self.root.rglob("*"):
                if path.is_file() and path.relative_to(self.root) not in files:
                    path.unlink()
            for name, content in files.items():
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            self.registry = registry
            self.check()

    def test_enforced_catalog_checks_routes_without_claiming_hosted_pass(self):
        result = self.check()
        self.assertTrue(result["execution_contract_verified"])
        self.assertFalse(result["hosted_execution_verified"])
        self.assertFalse(result["planned_routes"])

    def test_each_required_linux_invocation_rejects_omission_and_restores(self):
        invocations = {(route["job_id"], route["step_name"], route["invocation"]["command"])
                       for suite in self.registry["suites"] for route in suite["routes"]
                       if route["workflow"] == ".github/workflows/ci.yml"}
        for job_id, step_name, command in sorted(invocations):
            def edit():
                path = self.root / ".github/workflows/ci.yml"
                raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                step = next(s for s in raw["jobs"][job_id]["steps"] if s.get("name") == step_name)
                self.assertEqual(step["run"].count(command), 1)
                step["run"] = step["run"].replace(command, "# omitted required invocation")
                path.write_text(yaml.safe_dump(raw, sort_keys=False))
            with self.subTest(job=job_id, command=command):
                self.control(edit)
                print(f"linux-omission: rejected {job_id}: {command}; restored PASS", flush=True)

    def test_each_required_macos_invocation_rejects_omission_and_restores(self):
        calls = {(r["job_id"], r["step_name"], r["invocation"]["command"])
                 for s in self.registry["suites"] for r in s["routes"] if r["platform"] == "macos"}
        for job_id, step_name, command in sorted(calls):
            def edit():
                path = self.root / ".github/workflows/macos-ci.yml"
                raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                step = next(s for s in raw["jobs"][job_id]["steps"] if s.get("name") == step_name)
                self.assertEqual(step["run"].count(command), 1)
                step["run"] = step["run"].replace(command, "# omitted macOS caller")
                path.write_text(yaml.safe_dump(raw, sort_keys=False))
            with self.subTest(job=job_id, command=command):
                self.control(edit)
                print(f"macos-omission: rejected {job_id}: {command}; restored PASS", flush=True)

    def test_shared_macos_declaration_cannot_disappear_with_its_caller(self):
        def edit():
            suite = next(s for s in self.registry["suites"] if s["owner"] == "tests/test_report_index_inputs.py")
            route = next(r for r in suite["routes"] if r["platform"] == "macos")
            command = route["invocation"]["command"]
            suite["routes"].remove(route)
            self.macos(lambda j, raw: next(s for s in j["steps"] if s.get("name") ==
                "Validate structured API docs workflow reader (Apple Clang leg)").update(
                    run=next(s for s in j["steps"] if s.get("name") ==
                        "Validate structured API docs workflow reader (Apple Clang leg)")["run"].replace(command, "")))
        self.control(edit, "CI_EXEC_PORTABLE_SCOPE")

    def test_portable_environment_matrix_and_windows_owner_contract(self):
        def block(job):
            return next(s for s in job["steps"] if s.get("name") ==
                        "Validate structured API docs workflow reader (Apple Clang leg)")
        self.control(lambda: self.macos(lambda j, raw: block(j).update({"if": "false"})), "CI_EXEC_DISABLED")
        self.control(lambda: self.macos(lambda j, raw: block(j).update(
            run='\n'.join(s for s in block(j)["run"].splitlines() if '-m pip install' not in s))), "CI_EXEC_DEPENDENCY")
        def scope():
            self.macos(lambda j, raw: j["strategy"]["matrix"]["include"][1].update(run_reviewed_makefile="true"))
            workflow = next(w for w in self.registry["workflows"] if w["path"] == ".github/workflows/macos-ci.yml")
            next(j for j in workflow["jobs"] if j["id"] == "build-and-test")["matrix"]["include"][1]["run_reviewed_makefile"] = "true"
        self.control(scope, "CI_EXEC_PORTABLE_SCOPE")
        def windows():
            path = self.root / ".github/workflows/windows-ci.yml"
            text = path.read_text()
            command = "python scripts/check_ctest_discovery.py --build-root build --configuration Release --label cg_contract --require-built"
            self.assertIn(command, text)
            path.write_text(text.replace(command, "Write-Host 'discovery omitted'", 1))
        self.control(windows, "CI_EXEC_PORTABLE_C_OWNER")
        def excluded():
            path = self.root / "CMakeLists.txt"
            text = path.read_text()
            path.write_text(text.replace("\nadd_sparse_test(test_cg_contract)",
                "\nif(NOT WIN32)\nadd_sparse_test(test_cg_contract)\nendif()", 1))
        self.control(excluded, "CI_EXEC_PORTABLE_C_OWNER")

    def test_linux_source_limits_and_fresh_receipts_are_required(self):
        edits = [
            lambda j: j.pop("timeout-minutes"),
            lambda j: j["steps"][0]["with"].pop("ref"),
            lambda j: j["steps"][1].update(run="echo source verified"),
            lambda j: j["steps"][1].update({"if": "false"}),
            lambda j: self.block(j).pop("timeout-minutes"),
            lambda j: self.block(j).update({"timeout-minutes": "unbounded"}),
            lambda j: self.block(j).update({"timeout-minutes": None}),
            lambda j: j["steps"][1].update(run=j["steps"][1]["run"].replace(
                "test ! -e build/sprint232-linux-evidence\n", "")),
            lambda j: next(s for s in j["steps"] if s.get("name") ==
                          "Retain Sprint 232 Linux check diagnostics").update({"if": "always()"}),
            lambda j: next(s for s in j["steps"] if s.get("name") ==
                          "Run supplemental UBSan path").update(run="echo make sanitize"),
        ]
        for i, edit in enumerate(edits):
            with self.subTest(mutation=i):
                self.control(lambda: self.linux(lambda job, raw: edit(job)), "CI_EXEC_LINUX_")
        for job_id in ("lint", "cmake-build-and-test"):
            def edit():
                def change(job, raw):
                    target = raw["jobs"][job_id]
                    step = next(s for s in target["steps"] if s.get("run", "").startswith("make quality-review-"))
                    step["run"] = "echo " + step["run"]
                self.linux(change)
            with self.subTest(quality_job=job_id):
                self.control(edit, "CI_EXEC_LINUX_C_OWNER")

    def test_linux_extracted_c_owners_remain_in_full_build_and_sanitizer_paths(self):
        mutations = [("Makefile", "$(SRCDIR)/sparse_cg_internal.c", "$(SRCDIR)/missing.c"),
                     ("Makefile", "$(TESTDIR)/test_cg_contract.c", "$(TESTDIR)/missing.c"),
                     ("CMakeLists.txt", "src/sparse_cg_internal.c", "src/missing.c"),
                     ("build-metadata/library_sources.txt", "src/sparse_cg_internal.c", "src/missing.c"),
                     ("Makefile", "sanitize: clean test", "sanitize: clean all"),
                     ("Makefile", "asan: clean test", "asan: clean all")]
        for name, before, after in mutations:
            def edit():
                path = self.root / name
                text = path.read_text()
                self.assertIn(before, text)
                path.write_text(text.replace(before, after))
            with self.subTest(path=name, mutation=before):
                # The existing CTest resolver detects a missing Make test
                # owner before the Linux-specific membership check.
                rule = "CI_EXEC_CTEST" if before == "$(TESTDIR)/test_cg_contract.c" else "CI_EXEC_LINUX_C_OWNER"
                self.control(edit, rule)

    def test_missing_comment_echo_early_exit_and_nested_invocations_fail(self):
        owner = "tests/test_report_index_inputs.py"
        command = self.route(owner)["invocation"]["command"]
        replacements = ["", "# " + command, "echo " + command,
                        "exit 0\n" + command, "false\n" + command,
                        "if false; then\n" + command + "\nfi",
                        "cd elsewhere\n" + command,
                        "function python3() { :; }\n" + command]
        for replacement in replacements:
            with self.subTest(replacement=replacement):
                self.control(lambda: self.linux(lambda job, _: self.block(job).update(
                    run=self.block(job)["run"].replace(command, replacement))), "CI_EXEC_COMMAND")

    def test_required_linux_and_macos_invocations_cannot_be_heredoc_payload(self):
        command = self.route("tests/test_report_index_inputs.py")["invocation"]["command"]
        for edit_platform in (self.linux, self.macos):
            for replacement in (f"cat <<'NO_TESTS'\n{command}\nNO_TESTS",
                                f"cat <<-NO_TESTS\n\t{command}\n\tNO_TESTS"):
                with self.subTest(platform=edit_platform.__name__, replacement=replacement):
                    def edit(job, _):
                        step = next(step for step in job["steps"] if command in step.get("run", ""))
                        self.assertEqual(step["run"].count(command), 1)
                        step["run"] = step["run"].replace(command, replacement)
                    self.control(lambda: edit_platform(edit), "CI_EXEC_COMMAND")

    def test_required_suites_cannot_be_skipped_or_have_failures_masked(self):
        command = self.route("tests/test_report_index_inputs.py")["invocation"]["command"]
        for edit_platform in (self.linux, self.macos):
            for prefix in ("exec true", "set -n", "set +o errexit", "set +ex"):
                def edit(job, _):
                    step = next(step for step in job["steps"] if command in step.get("run", ""))
                    step["run"] = step["run"].replace(command, prefix + "\n" + command)
                with self.subTest(platform=edit_platform.__name__, prefix=prefix):
                    self.control(lambda: edit_platform(edit), "CI_EXEC_(COMMAND|FAILURE)")

    def test_required_and_setup_shell_wrappers_must_execute_fail_fast(self):
        command = self.route("tests/test_report_index_inputs.py")["invocation"]["command"]
        for edit_platform in (self.linux, self.macos):
            for shell in ("bash -e -n {0}", "bash -e {0} || true", "bash -e -c true {0}"):
                def edit(job, _):
                    step = next(step for step in job["steps"] if command in step.get("run", ""))
                    step["shell"] = shell
                with self.subTest(platform=edit_platform.__name__, shell=shell):
                    self.control(lambda: edit_platform(edit), "CI_EXEC_FAILURE")
        # Preceding setup commands cannot be borrowed from a parse-only step.
        def setup(job, _):
            index = next(i for i, step in enumerate(job["steps"]) if command in step.get("run", ""))
            job["steps"].insert(index, {"name": "inert setup", "shell": "bash -e -n {0}",
                                       "run": "python3 -m venv ignored"})
        self.control(lambda: self.linux(setup), "CI_EXEC_FAILURE")

    def test_linux_coverage_cannot_disappear_with_its_declaration(self):
        for owner, bits in (("tests/test_report_index_inputs.py", None),
                            ("tests/test_cg_contract.c", "64"),
                            ("tests/test_installed_idx_route_harness.py", None)):
            def edit():
                suite = next(suite for suite in self.registry["suites"] if suite["owner"] == owner)
                removed = [route for route in suite["routes"] if route["platform"] == "linux"
                           and (bits is None or route["matrix_selector"].get("index_bits") == bits)]
                self.assertTrue(removed)
                suite["routes"] = [route for route in suite["routes"] if route not in removed]
                if bits is None:
                    def remove(_, raw):
                        for route in removed:
                            step = next(step for step in raw["jobs"][route["job_id"]]["steps"]
                                        if step.get("name") == route["step_name"])
                            step["run"] = step["run"].replace(route["invocation"]["command"], "")
                    self.linux(remove)
            with self.subTest(owner=owner, bits=bits):
                self.control(edit, "CI_EXEC_LINUX_COVERAGE")

    def test_windows_inert_or_early_exit_blocks_cannot_own_suites(self):
        path = self.root / ".github/workflows/windows-ci.yml"
        command = "python tests/test_cg_contract_gate_registration.py"
        for prefix in ("if ($true) { Exit 0 }", "$ignored = $(Exit 0)", "<#\n" + command + "\n#>"):
            def edit():
                raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                step = next(step for step in raw["jobs"]["cg-contract"]["steps"]
                            if command in step.get("run", ""))
                step["run"] = step["run"].replace(command, prefix + "\n" + command)
                path.write_text(yaml.safe_dump(raw, sort_keys=False))
            with self.subTest(prefix=prefix):
                self.control(edit, "CI_EXEC_COMMAND")

    def test_shell_startup_and_assertion_environment_cannot_be_overridden(self):
        for name in ("BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS", "PYTHONOPTIMIZE", "Path", "PSModulePath"):
            with self.subTest(name=name):
                self.control(lambda: self.linux(lambda job, _: self.block(job).update(
                    env={name: "1"})), "CI_EXEC_ENVIRONMENT")

    def test_shell_function_overrides_reject_in_every_environment_scope(self):
        for platform, scope, job_id, name in (("linux", "workflow", "build-and-test", "BASH_FUNC_python3%%"),
                ("linux", "job", "build-and-test", "BASH_FUNC_python3%%"),
                ("linux", "step", "build-and-test", "BASH_FUNC_python3()"),
                ("linux", "job", "lint", "BASH_FUNC_make%%"),
                ("macos", "job", "build-and-test", "BASH_FUNC_python3%%"),
                ("macos", "step", "build-and-test", "python3")):
            def edit(job, raw):
                target = raw if scope == "workflow" else raw["jobs"][job_id]
                if scope == "step":
                    target = next(step for step in job["steps"] if "test_ci_suite_catalog.py" in step.get("run", ""))
                target.setdefault("env", {})[name] = "() { exit 0; }"
            with self.subTest(platform=platform, scope=scope, name=name):
                self.control(lambda: (self.linux if platform == "linux" else self.macos)(edit), "CI_EXEC_ENVIRONMENT")

    def test_duplicate_cmake_cache_options_cannot_weaken_width_lanes(self):
        for filename in ("ci.yml", "macos-ci.yml", "windows-ci.yml"):
            for suffix in ("-DSPARSE_IDX_BITS=32", "-DSPARSE_IDX_BITS:STRING=32",
                           "-D SPARSE_IDX_BITS:STRING=32"):
                def edit():
                    path = self.root / ".github/workflows" / filename
                    raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
                    step = next(step for step in raw["jobs"]["cg-contract"]["steps"]
                                if "-DSPARSE_IDX_BITS=" in step.get("run", ""))
                    before = "-DSPARSE_IDX_BITS=${{ matrix.index_bits }}"
                    self.assertEqual(step["run"].count(before), 1)
                    step["run"] = step["run"].replace(before, before + " " + suffix)
                    path.write_text(yaml.safe_dump(raw, sort_keys=False))
                with self.subTest(filename=filename, suffix=suffix):
                    self.control(edit, "CI_EXEC_BUILD")

    def test_cmake_witnesses_cannot_borrow_configuration_or_ignore_reconfigure(self):
        def duplicate_config():
            path = self.root / ".github/workflows/windows-ci.yml"
            raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            step = next(step for step in raw["jobs"]["cg-contract"]["steps"]
                        if "--config Release" in step.get("run", "") and "cmake --build" in step["run"])
            step["run"] = step["run"].replace("--config Release", "--config Release --config Debug")
            path.write_text(yaml.safe_dump(raw, sort_keys=False))
        self.control(duplicate_config, "CI_EXEC_BUILD")
        for mode in ("reordered-override", "late-configure", "tree-alias"):
            def edit(job, raw):
                step = next(step for step in raw["jobs"]["cg-contract"]["steps"]
                            if "-DSPARSE_IDX_BITS=" in step.get("run", ""))
                configure, build = step["run"].split("cmake --build", 1)
                if mode == "late-configure":
                    step["run"] += "\n" + configure
                else:
                    override = configure.replace("-DSPARSE_IDX_BITS=${{ matrix.index_bits }}", "-DSPARSE_IDX_BITS=32")
                    if mode == "reordered-override":
                        before = 'cmake -S . -B "build/cg-contract-${{ matrix.index_bits }}"'
                        after = 'cmake -B "build/cg-contract-${{ matrix.index_bits }}" -S .'
                        self.assertIn(before, override)
                        override = override.replace(before, after)
                    else:
                        override = override.replace('"build/cg-contract-', '"./build/cg-contract-')
                    step["run"] = configure + "\n" + override + "\ncmake --build" + build
            with self.subTest(mode=mode):
                self.control(lambda: self.linux(edit), "CI_EXEC_BUILD")

    def test_unique_typed_cmake_cache_options_remain_supported(self):
        def edit(job, raw):
            step = next(step for step in raw["jobs"]["cg-contract"]["steps"]
                        if "-DSPARSE_IDX_BITS=" in step.get("run", ""))
            step["run"] = step["run"].replace("-DCMAKE_C_COMPILER=gcc", "-D CMAKE_C_COMPILER:FILEPATH=gcc")
            step["run"] = step["run"].replace("-DSPARSE_IDX_BITS=", "-D SPARSE_IDX_BITS:STRING=")
        self.linux(edit)
        self.check()

    def test_make_overrides_reject_at_workflow_job_and_step_scope(self):
        cases = [(self.linux, "workflow", "build-and-test", "MAKEFLAGS", "-n"),
                 (self.linux, "job", "build-and-test", "MAKEFLAGS", "-i"),
                 (self.linux, "job", "lint", "MAKEFLAGS", "-n"),
                 (self.linux, "step", "cmake-build-and-test", ".SHELLFLAGS", "-nc"),
                 (self.macos, "job", "build-and-test", "GNUMAKEFLAGS", "-n"),
                 (self.macos, "step", "build-and-test", "makeflags", "-n")]
        for edit_platform, scope, job_id, name, value in cases:
            def edit(_, raw):
                job = raw["jobs"][job_id]
                target = raw if scope == "workflow" else job
                if scope == "step":
                    target = next(step for step in job["steps"] if step.get("run", "").startswith("make quality-review"))
                target.setdefault("env", {})[name] = value
            with self.subTest(platform=edit_platform.__name__, scope=scope, job=job_id, name=name):
                self.control(lambda: edit_platform(edit), "CI_EXEC_ENVIRONMENT")

    def test_make_overrides_in_setup_or_suite_scripts_reject_and_restore(self):
        for edit_platform in (self.linux, self.macos):
            def edit(job, _):
                step = next(step for step in job["steps"] if "test_ci_suite_catalog.py" in step.get("run", ""))
                step["run"] = "export MAKEFLAGS=-n\n" + step["run"]
            with self.subTest(platform=edit_platform.__name__):
                self.control(lambda: edit_platform(edit), "CI_EXEC_ENVIRONMENT")
        for binding in ('echo "MAKEFLAGS=-n" >> "$GITHUB_ENV"',
                        'printf "MAKE%s=-n" FLAGS >> "$GITHUB_ENV"'):
            def setup(_, raw):
                raw["jobs"]["lint"]["steps"].append({"name": "injected Make setup", "run": binding})
            with self.subTest(binding=binding):
                self.control(lambda: self.linux(setup), "CI_EXEC_ENVIRONMENT")

    def test_declared_nonexecution_modes_cannot_satisfy_runtime_routes(self):
        for owner, argument, rule in (("tests/test_report_index_inputs.py", "--help", "INTERPRETER"),
                                       ("tests/test_cg_contract.c", "--show-only=json-v1", "CTEST"),
                                       ("tests/test_cg_contract.c", "--help", "CTEST"),
                                       ("tests/test_cg_contract.c", "-E .*", "CTEST")):
            def edit():
                suite = next(suite for suite in self.registry["suites"] if suite["owner"] == owner)
                routes = [route for route in suite["routes"] if route["platform"] == "linux"]
                keys = {(route["workflow"], route["job_id"], route["step_name"],
                         route["invocation"]["command"]) for route in routes}
                def rewrite(_, raw):
                    for job_id, step_name, command in {
                            (route["job_id"], route["step_name"], route["invocation"]["command"])
                            for route in routes}:
                        step = next(step for step in raw["jobs"][job_id]["steps"] if step.get("name") == step_name)
                        step["run"] = step["run"].replace(command, command + " " + argument)
                self.linux(rewrite)
                # CTest calls are shared by several executable owners. Update
                # every corresponding declaration so rejection proves runtime
                # semantics, rather than an unrelated declaration mismatch.
                for candidate in self.registry["suites"]:
                    for route in candidate["routes"]:
                        if (route["workflow"], route["job_id"], route["step_name"],
                                route["invocation"]["command"]) in keys:
                            route["invocation"]["command"] += " " + argument
            with self.subTest(owner=owner, argument=argument):
                self.control(edit, "CI_EXEC_" + rule)

    def test_false_job_step_and_failure_ignoring_steps_fail(self):
        for target, key, value in [("job", "if", "false"), ("step", "if", "false"),
                                    ("step", "continue-on-error", "true")]:
            self.control(lambda: self.linux(lambda job, _: (job if target == "job" else self.block(job)).update({key: value})),
                         "CI_EXEC_(DISABLED|FAILURE)")

    def test_unrelated_job_cannot_own_the_required_command(self):
        command = self.route("tests/test_report_index_inputs.py")["invocation"]["command"]
        def edit(job, raw):
            self.block(job)["run"] = self.block(job)["run"].replace(command, "")
            raw["jobs"]["lint"]["steps"].append({"name": "unrelated", "run": command})
        self.control(lambda: self.linux(edit), "CI_EXEC_COMMAND")

    def test_duplicate_step_or_route_is_ambiguous(self):
        self.control(lambda: self.linux(lambda job, _: job["steps"].append(copy.deepcopy(self.block(job)))), "CI_EXEC_STEP")
        self.control(lambda: self.registry["suites"][0]["routes"].append(copy.deepcopy(self.registry["suites"][0]["routes"][0])), "DUPLICATE")

    def test_unknown_condition_and_wrong_runner_or_matrix_fail(self):
        self.control(lambda: self.linux(lambda job, _: self.block(job).update({"if": "contains(github.ref, 'master')"})), "CI_EXEC_CONDITION")
        self.control(lambda: self.linux(lambda job, _: job.update({"runs-on": "windows-2022"})), "CI_EXEC_RUNNER")
        self.control(lambda: self.linux(lambda job, raw: raw["jobs"]["cg-contract"]["strategy"]["matrix"].update(index_bits=["32"])), "CI_EXEC_MATRIX")

    def test_wrong_interpreter_setup_pin_history_or_environment_fails(self):
        owner = "tests/test_report_index_inputs.py"
        command = self.route(owner)["invocation"]["command"]
        def interpreter():
            replacement = "python3 " + owner
            self.linux(lambda job, _: self.block(job).update(run=self.block(job)["run"].replace(command, replacement)))
            self.route(owner)["invocation"]["command"] = replacement
        self.control(interpreter, "CI_EXEC_INTERPRETER")
        self.control(lambda: self.linux(lambda job, _: self.block(job).update(run="\n".join(
            line for line in self.block(job)["run"].splitlines() if "-m pip install" not in line))), "CI_EXEC_DEPENDENCY")
        self.control(lambda: (self.root / "requirements-api-docs.txt").write_text("PyYAML==0.0.1\n"), "CI_EXEC_DEPENDENCY")
        self.control(lambda: self.linux(lambda job, _: job["steps"][0]["with"].update({"fetch-depth": "1"})), "CI_EXEC_HISTORY")
        self.control(lambda: self.linux(lambda job, _: self.block(job).update(env={"PYTHONPATH": "elsewhere"})), "CI_EXEC_ENVIRONMENT")
        self.control(lambda: self.linux(lambda job, _: self.block(job).update(
            run='echo elsewhere >> "$GITHUB_PATH"\n' + self.block(job)["run"])), "CI_EXEC_ENVIRONMENT")

    def test_ctest_requires_runtime_build_owner_and_enabled_alias(self):
        def edit_command(job, raw):
            step = next(s for s in raw["jobs"]["cg-contract"]["steps"] if "Execute focused" in s.get("name", ""))
            step["run"] = step["run"].replace("ctest -V", "ctest -N")
            for suite in self.registry["suites"]:
                for route in suite["routes"]:
                    if route["workflow"] == ".github/workflows/ci.yml" and route["job_id"] == "cg-contract" and route["invocation"]["kind"] == "indirect_ctest":
                        route["invocation"]["command"] = step["run"]
        self.control(lambda: self.linux(edit_command), "CI_EXEC_CTEST")
        def no_build(job, raw):
            step = next(s for s in raw["jobs"]["cg-contract"]["steps"] if s.get("name", "").startswith("Configure and build"))
            step["run"] = "echo compile only"
        self.control(lambda: self.linux(no_build), "CI_EXEC_BUILD")
        path = self.root / "CMakeLists.txt"
        original = "add_test(NAME cg_contract_iterative COMMAND test_cg_contract)"
        for replacement in [original.replace("COMMAND test_cg_contract", "COMMAND test_iterative"),
                            "# " + original, "if(FALSE)\n" + original + "\nendif()"]:
            self.control(lambda: path.write_text(path.read_text().replace(original, replacement)), "CI_EXEC_CTEST")
        self.control(lambda: path.write_text(path.read_text().replace('LABELS "cg_contract;iterative"',
                           'LABELS "cg_contract;iterative" DISABLED TRUE')), "CI_EXEC_CTEST")
        def inactive_label():
            text = path.read_text()
            start = text.index("set_tests_properties(\n    cg_contract_iterative")
            end = text.index("TIMEOUT 120)", start) + len("TIMEOUT 120)")
            path.write_text(text[:start] + "if(FALSE)\n" + text[start:end] + "\nendif()" + text[end:])
        self.control(inactive_label, "CI_EXEC_CTEST")

    def test_focused_candidate_checkout_and_comparison_are_executable(self):
        self.control(lambda: self.linux(lambda _, raw: raw["jobs"]["cg-contract"]["steps"][0]["with"].update(
            ref="master")), "CI_EXEC_PROVENANCE")
        def comparison(_, raw):
            job = raw["jobs"]["cg-contract"]
            step = job["steps"][1]
            step["run"] = "\n".join("# " + line if line.strip().startswith('test "$(git rev-parse HEAD)') else line
                                    for line in step["run"].splitlines())
        self.control(lambda: self.linux(comparison), "CI_EXEC_PROVENANCE")

    def test_make_requires_an_executable_phony_recipe(self):
        path = self.root / "Makefile"
        old = "\t@python3 tests/test_bench_canonical_freshness.py"
        for replacement in ["\t@echo python3 tests/test_bench_canonical_freshness.py",
                            "\t@-python3 tests/test_bench_canonical_freshness.py", "\t@true"]:
            self.control(lambda: path.write_text(path.read_text().replace(old, replacement)), "CI_EXEC_MAKE")

    def test_unregistered_upload_or_changed_receipt_path_fails(self):
        def extra(job, _):
            job["steps"].append({"name": "extra publication", "uses": "actions/upload-artifact@v4", "with": {"path": "docs/api"}})
        self.control(lambda: self.linux(extra), "CI_EXEC_UPLOADS")
        def changed(job, raw):
            for data in raw["jobs"].values():
                step = next((step for step in data.get("steps", []) if step.get("uses", "").startswith("actions/upload-artifact@")), None)
                if step:
                    step["with"]["path"] = "another-receipt"
                    break
        self.control(lambda: self.linux(changed), "CI_EXEC_UPLOADS")

    def test_declared_and_actual_workflow_rename_can_restore_a_pass(self):
        old = ".github/workflows/ci.yml"
        new = ".github/workflows/renamed-ci.yml"
        (self.root / old).rename(self.root / new)
        with self.assertRaisesRegex(ValueError, "WORKFLOW_SET"):
            self.check()
        next(w for w in self.registry["workflows"] if w["path"] == old)["path"] = new
        for suite in self.registry["suites"]:
            for route in suite["routes"]:
                if route["workflow"] == old:
                    route["workflow"] = new
        self.check()

    def test_undeclared_suite_then_reviewed_caller_and_declaration(self):
        owner = "tests/test_report_index_added.py"
        (self.root / owner).write_text("# fixture owner\n")
        with self.assertRaisesRegex(ValueError, "SUITE_SET"):
            self.check()
        existing = next(s for s in self.registry["suites"] if s["owner"] == "tests/test_report_index_cli.py")
        suite = copy.deepcopy(existing)
        suite.update(id="test_report_index_added", owner=owner)
        for number, added in enumerate(suite["routes"]):
            added["id"] = f"reviewed-addition-{number}"
            added["invocation"]["command"] = added["invocation"]["command"].replace(existing["owner"], owner)
        route = suite["routes"][0]
        self.registry["suites"].append(suite)
        with self.assertRaisesRegex(ValueError, "CI_EXEC_COMMAND"):
            self.check()
        self.linux(lambda job, _: self.block(job).update(run=self.block(job)["run"] + "\n" + route["invocation"]["command"]))
        with self.assertRaisesRegex(ValueError, "CI_EXEC_COMMAND"):
            self.check()
        mac = next(r for r in suite["routes"] if r["platform"] == "macos")
        def add(job, raw):
            step = next(s for s in job["steps"] if s.get("name") == mac["step_name"])
            step["run"] += "\n" + mac["invocation"]["command"]
        self.macos(add)
        self.check()

    def test_matrix_include_exclude_and_unsupported_dynamic_forms(self):
        from ci_suite_execution import expand_matrix, enabled
        self.assertTrue(enabled("matrix.compiler == 'APPLE-CLANG'", {"compiler": "apple-clang"}))
        self.assertFalse(enabled("matrix.compiler != 'APPLE-CLANG'", {"compiler": "apple-clang"}))
        self.assertEqual(expand_matrix({"index_bits": ["32", "64"], "exclude": [{"index_bits": "64"}],
                                        "include": [{"index_bits": "64", "extra": "yes"}]}),
                         [{"index_bits": "32"}, {"index_bits": "64", "extra": "yes"}])
        self.assertEqual(expand_matrix({"index_bits": ["32"], "include": [
            {"index_bits": "128"}, {"flag": "yes"}]}),
            [{"index_bits": "32", "flag": "yes"}, {"index_bits": "128"}])
        for matrix in ({"index_bits": []}, {"index_bits": ["${{ github.sha }}"]}):
            with self.assertRaisesRegex(ValueError, "CI_EXEC_MATRIX"):
                expand_matrix(matrix)

    def test_unquoted_boolean_matrix_condition_is_not_treated_as_a_string(self):
        def edit():
            path = self.root / ".github/workflows/macos-ci.yml"
            raw = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
            job = raw["jobs"]["build-and-test"]
            job["strategy"]["matrix"]["include"][0]["run_reviewed_cmake"] = True
            step = next(step for step in job["steps"] if "test_api_docs_workflow_reader.py" in step.get("run", ""))
            step["if"] = "matrix.run_reviewed_cmake == 'true'"
            for suite in self.registry["suites"]:
                for route in suite["routes"]:
                    if route["workflow"] == ".github/workflows/macos-ci.yml" and route["job_id"] == "build-and-test":
                        route["condition"] = step["if"]
            path.write_text(yaml.safe_dump(raw, sort_keys=False))
        self.control(edit, "CI_EXEC_CONDITION")


if __name__ == "__main__":
    unittest.main()
