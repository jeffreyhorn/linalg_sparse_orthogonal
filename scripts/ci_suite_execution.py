"""Bounded static execution contracts for declared CI suites.

The structured reader owns workflow/job/step boundaries. Validated YAML scalar
data supplies matrix/condition fields the reader does not expose. Unsupported
expressions and shell control flow cannot satisfy a required route. This checks
executable declarations, not whether a hosted runner has actually passed them.
"""

from __future__ import annotations

import itertools
import re
import shlex

PROTECTED_MAKE_ENV = ("MAKEFLAGS", "MFLAGS", "GNUMAKEFLAGS", "MAKEFILES", "MAKEOVERRIDES",
                      "MAKE", "MAKELEVEL", "MAKE_RESTARTS", "MAKESHELL", "SHELL", ".SHELLFLAGS")
PROTECTED_ENV = ("PATH", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE",
                 "BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS", "PSMODULEPATH") + PROTECTED_MAKE_ENV


def fail(rule, detail):
    raise ValueError(f"CI_EXEC_{rule}: {detail}")


def shell_function_override(name, value=""):
    return (name.upper().startswith("BASH_FUNC_")
            or bool(re.match(r"^\s*\(\s*\)\s*\{", str(value))))


def validate_shell_environment(scope):
    for name, value in scope.get("env", {}).items():
        if shell_function_override(name, value):
            fail("ENVIRONMENT", "exported shell function override: " + name)


def expand_matrix(matrix):
    axes = {key: values for key, values in matrix.items() if key not in {"include", "exclude"}}
    for key, values in axes.items():
        if not isinstance(values, list) or not values or any(isinstance(v, (dict, list)) for v in values):
            fail("MATRIX", f"unsupported axis {key}")
    if not axes:
        cells = [dict(row) for row in matrix.get("include", [])] or [{}]
    else:
        cells = [dict(zip(axes, values)) for values in itertools.product(*axes.values())]
        cells = [row for row in cells if not any(all(row.get(k) == v for k, v in excluded.items())
                                                 for excluded in matrix.get("exclude", []))]
        original_cells = list(cells)
        additions = []
        for included in matrix.get("include", []):
            compatible = [row for row in original_cells if all(k not in axes or row.get(k) == v
                                                      for k, v in included.items())]
            if compatible:
                for row in compatible:
                    row.update(included)
            else:
                additions.append(dict(included))
        cells.extend(additions)
    if not cells or any("${{" in str(value) for row in cells for value in row.values()):
        fail("MATRIX", "empty or dynamic matrix")
    if len({tuple(sorted(row.items())) for row in cells}) != len(cells):
        fail("MATRIX", "duplicate effective lane")
    return cells


def expand(text, cell):
    def replace(match):
        key = match[1]
        if key not in cell:
            fail("MATRIX", f"missing matrix value {key}")
        return cell[key]
    result = re.sub(r"\$\{\{\s*matrix\.(\w+)\s*\}\}", replace, text)
    if "${{" in result:
        fail("EXPRESSION", result)
    return result


def enabled(condition, cell):
    condition = str(condition or "").strip()
    if condition.startswith("${{") and condition.endswith("}}"):
        condition = condition[3:-2].strip()
    if condition in ("", "true", "success()"):
        return True
    if condition == "false":
        return False
    match = re.fullmatch(r"matrix\.(\w+)\s*(==|!=)\s*'([^']*)'", condition)
    if not match or match[1] not in cell:
        fail("CONDITION", f"unsupported required condition {condition!r}")
    equal = cell[match[1]].casefold() == match[3].casefold()
    return equal if match[2] == "==" else not equal


def tokens(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    lexer.commenters = "#"
    try:
        return list(lexer)
    except ValueError as error:
        fail("COMMAND", str(error))


def without_heredoc_bodies(text):
    """Keep shell commands while excluding literal here-document input lines.

    Scan physical body lines before joining command continuations. Quoted and
    tab-stripping delimiters are supported; ambiguous forms fail closed.
    """
    pending, output, continued = [], [], ""
    for physical in text.splitlines(keepends=True):
        line = physical.removesuffix("\n")
        if pending:
            delimiter, strip_tabs = pending[0]
            if (line.lstrip("\t") if strip_tabs else line) == delimiter:
                pending.pop(0)
            continue
        if "\r" in line:
            fail("COMMAND", "unsupported carriage return in shell command")
        continued += line
        if physical.endswith("\n") and continued.endswith("\\"):
            continued = continued[:-1]
            continue
        lexer = shlex.shlex(continued, posix=False, punctuation_chars="<>-")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        try:
            args = list(lexer)
        except ValueError as error:
            fail("COMMAND", str(error))
        for index, arg in enumerate(args):
            if arg.startswith("<<") and arg not in {"<<", "<<-"}:
                fail("COMMAND", "unsupported here-document operator or here-string")
            if arg not in {"<<", "<<-"}:
                continue
            if index + 1 == len(args):
                fail("COMMAND", "missing here-document delimiter")
            raw = args[index + 1]
            if not (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw)
                    or (len(raw) >= 2 and raw[0] in {"'", '"'} and raw[-1] == raw[0])):
                fail("COMMAND", "unsupported here-document delimiter")
            delimiter = shlex.split(raw)
            if len(delimiter) != 1:
                fail("COMMAND", "ambiguous here-document delimiter")
            pending.append((delimiter[0], arg == "<<-"))
        output.append(continued)
        continued = ""
    if pending or continued:
        fail("COMMAND", "unterminated here-document or command continuation")
    return "\n".join(output)


def without_powershell_failure_guards(text):
    """Only the maintained terminating source/native-exit guards may branch."""
    pattern = (r'(?im)^[ \t]*if\s+\((?:\$LASTEXITCODE\s+-ne\s+0|'
               r'\$actual\s+-ne\s+\$env:EXPECTED_SOURCE_SHA)\)\s*\{\s*'
               r'throw\s+("[^"\n`]*"|\x27[^\x27\n]*\x27)\s*\}[ \t]*(?=\n|$)')
    def remove(match):
        if "$(" in match[1]:
            fail("COMMAND", "command interpolation in a failure guard")
        return ""
    return re.sub(pattern, remove, text)


def commands(text, shell, cell):
    """Return top-level simple commands only, excluding nested/inert invocations."""
    if shell not in {"posix", "powershell"}:
        fail("SHELL", shell)
    if shell == "posix":
        text = without_heredoc_bodies(text)
    text = re.sub(r"\\\r?\n|`\r?\n", " ", text)
    if shell == "powershell" and re.search(r"<#|#>|@['\"]|['\"]@", text):
        fail("COMMAND", "PowerShell block comments and here-strings are unsupported")
    if shell == "powershell":
        text = without_powershell_failure_guards(text)
    output = []
    for original in text.splitlines():
        line = original.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(?:alias|eval|source|trap|function|Set-Alias|New-Alias|cd|pushd|popd|Set-Location)\b|^\.\s|^\w+\s*\(\s*\)\s*\{", line, re.I):
            fail("COMMAND", "unsupported shell indirection or function override")
        if re.search(r"\bGITHUB_(?:ENV|PATH)\b", line):
            fail("ENVIRONMENT", "unresolved cross-step environment mutation")
        environment_names = "|".join(re.escape(name) for name in PROTECTED_ENV)
        if re.match(r"^(?:export\s+)?(?:" + environment_names + r")\s*=|^\$env:(?:"
                    + environment_names + r")\s*=", line, re.I):
            fail("ENVIRONMENT", "interpreter environment is shadowed")
        if re.match(r"^(?:export\s+)?BASH_FUNC_|^\$env:BASH_FUNC_", line, re.I):
            fail("ENVIRONMENT", "exported shell function override")
        if shell == "powershell":
            if re.match(r"^(?:if|else|elseif|foreach|for|while|switch|function|try|catch|trap)\b", line, re.I):
                fail("COMMAND", "unsupported PowerShell control flow")
        else:
            if re.match(r"^(?:if|elif|else|for|while|until|case|function|fi|done|esac)\b", line):
                fail("COMMAND", "unsupported POSIX control flow")
        # Source-provenance assignments may contain unrelated Git expressions;
        # they are not executable suite commands or environment setup evidence.
        if re.match(r"^\$\w+\s*=", line):
            if shell == "powershell" and re.fullmatch(r"\$actual = \(git rev-parse HEAD\)\.Trim\(\)", line):
                continue
            fail("COMMAND", "unsupported shell assignment")
        if re.match(r"^(?:exit|return|false)\b", line, re.I if shell == "powershell" else 0):
            break
        if "${{" in line and not re.search(r"\$\{\{\s*matrix\.", line):
            fail("EXPRESSION", "unsupported executable expression")
        expanded = expand(line, cell)
        args = tokens(expanded)
        command_args = args
        if shell == "posix":
            index = 0
            while index < len(args) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", args[index]):
                name, value = args[index].split("=", 1)
                if name.upper() in PROTECTED_ENV or shell_function_override(name, value):
                    fail("ENVIRONMENT", "interpreter environment is shadowed")
                index += 1
            command_args = args[index:]
        executable = (command_args[0].casefold() if command_args and shell == "powershell"
                      else command_args[0] if command_args else "")
        if executable in {"exit", "return", "false"}:
            break
        allowed_executables = {
            "posix": {"$RUNNER_TEMP/api-docs-reader-venv/bin/python", "bash", "cc", "cmake",
                      "gcc", "git", "make", "mkdir", "python3", "test", "cat", "echo",
                      "true", ":", "set", "export"},
            "powershell": {"cmake", "git", "python", "python3"},
        }
        if command_args and executable not in allowed_executables[shell]:
            fail("COMMAND", "unsupported executable or shell directive")
        if shell == "powershell" and any(any(char in arg for char in "(){}") for arg in command_args):
            fail("COMMAND", "PowerShell command expressions are unsupported")
        if shell == "powershell" and executable in {
                "set-alias", "new-alias", "invoke-expression", "iex", "set-item", "new-item",
                "set-variable", "set-location", "push-location", "pop-location", "import-module"}:
            fail("COMMAND", "unsupported PowerShell execution override")
        if "$" in executable and executable != "$RUNNER_TEMP/api-docs-reader-venv/bin/python":
            fail("COMMAND", "dynamic executable is unsupported")
        if shell == "posix" and command_args:
            if executable in {"exec", "command", "builtin", "enable", "readonly", "declare", "typeset",
                           "hash", "cd", "pushd", "popd", ".", "source", "eval", "trap", "alias", "!"}:
                fail("COMMAND", "unsupported shell execution override")
            if executable == "export":
                for arg in command_args[1:]:
                    name, _, value = arg.partition("=")
                    if (name.upper() in PROTECTED_ENV or shell_function_override(name, value)
                            or arg.startswith("-") and "f" in arg):
                        fail("ENVIRONMENT", "interpreter environment or shell function is shadowed")
            if executable == "set" and tuple(command_args[1:]) not in {
                    ("-e",), ("-u",), ("-eu",), ("-ue",), ("-euo", "pipefail"),
                    ("-eu", "-o", "pipefail"), ("-o", "errexit"),
                    ("-o", "nounset"), ("-o", "pipefail")}:
                fail("FAILURE", "unsupported shell option change")
        if any(arg in {";", "&&", "||", "|", "&", "{", "}", "(", ")"} for arg in args):
            fail("COMMAND", "unsupported control operators in required step")
        output.append((expanded, args))
    return output


def validate_shell(step):
    """Only known runner wrappers establish execution and failure propagation."""
    shell = tuple(tokens(step.effective_shell))
    if step.shell_family == "posix":
        allowed = {
            ("bash",), ("sh",), ("bash", "-e", "{0}"), ("sh", "-e", "{0}"),
            ("bash", "-eo", "pipefail", "{0}"),
            ("bash", "-e", "-o", "pipefail", "{0}"),
            ("bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "{0}"),
        }
    elif step.shell_family == "powershell":
        allowed = {("pwsh",), ("powershell",)}
    else:
        fail("SHELL", "unsupported required runner")
    if shell not in allowed:
        fail("FAILURE", "unsupported shell wrapper; execution/failure propagation unproven")


def raw_uploads(job):
    return [{"step_name": step.get("name", ""), "action": step["uses"],
             "inputs": step.get("with", {})}
            for step in job.get("steps", []) if step.get("uses", "").startswith("actions/upload-artifact@")]


def validate_make_environment(scope, forbid_cross_step=False):
    """Make controls may not turn declared execution into printing or ignoring."""
    for name in scope.get("env", {}):
        if name.upper() in PROTECTED_MAKE_ENV:
            fail("ENVIRONMENT", "protected Make environment override: " + name)
    # Include literal assignments exported through GITHUB_ENV or written by
    # setup steps that have no suite route of their own. Other environment
    # configuration (for example the maintained LLVM PATH setup) stays allowed.
    names = "|".join(re.escape(name) for name in PROTECTED_MAKE_ENV)
    script = scope.get("run", "")
    if re.search(r"(?<![A-Za-z0-9_.])(?:" + names + r")\s*(?:=|<<)", script, re.I):
        fail("ENVIRONMENT", "protected Make control binding in workflow script")
    if forbid_cross_step and re.search(r"\bGITHUB_ENV\b", script):
        fail("ENVIRONMENT", "unresolved cross-step environment mutation in required job")


def validate_jobs(records, raw, registry):
    for workflow in registry["workflows"]:
        path = workflow["path"]
        validate_make_environment(raw[path])
        validate_shell_environment(raw[path])
        required_jobs = {route["job_id"] for suite in registry["suites"] for route in suite["routes"]
                         if route["workflow"] == path}
        for declared in workflow["jobs"]:
            actual = raw[path]["jobs"][declared["id"]]
            validate_make_environment(actual)
            validate_shell_environment(actual)
            required = declared["id"] in required_jobs or any(
                re.match(r"make\s+quality-review(?:\b|-)", step.get("run", "").strip())
                for step in actual.get("steps", []))
            for step in actual.get("steps", []):
                validate_make_environment(step, forbid_cross_step=required)
                validate_shell_environment(step)
            if declared["runner"] != actual.get("runs-on", "reusable-job"):
                fail("RUNNER", f"{path}:{declared['id']}")
            if declared["matrix"] != actual.get("strategy", {}).get("matrix", {}):
                fail("MATRIX", f"{path}:{declared['id']}: declaration drift")
            expand_matrix(declared["matrix"])
            if declared["uploads"] != raw_uploads(actual):
                fail("UPLOADS", f"{path}:{declared['id']}: publication identity drift")


def sequence(needle, haystack):
    return any(haystack[index:index + len(needle)] == needle
               for index in range(len(haystack) - len(needle) + 1))


def cmake_guards(text):
    guards = []
    for line in text.splitlines():
        stripped = line.strip()
        opening = re.match(r"if\s*\((.*)", stripped)
        if opening:
            guards.append(opening[1].removesuffix(")").strip())
        elif re.match(r"endif\s*\(", stripped):
            if not guards:
                fail("CTEST", "unbalanced CMake condition")
            guards.pop()
    return guards


def preceding_commands(workflow, job, raw_job, index, cell):
    result = []
    for step in job.steps[:index + 1]:
        raw_step = raw_job["steps"][step.step_index]
        if not enabled(raw_step.get("if", ""), cell) or step.run_value is None:
            continue
        if step.working_directory and step.working_directory.value not in {".", "${{ github.workspace }}"}:
            continue
        validate_shell(step)
        if any(name.upper() in PROTECTED_ENV for name in dict(workflow.env + job.env + step.env)):
            fail("ENVIRONMENT", "setup interpreter environment is shadowed")
        result.extend(commands(step.run_value.value, step.shell_family, cell))
    return result


def validate_environment(root, route, environment, prior, expected, workflow, job, raw_job, index, cell):
    kind = route["invocation"]["kind"]
    if kind in {"direct_python", "direct_shell"}:
        interpreter = environment["interpreter_by_platform"].get(route["platform"])
        if not interpreter:
            fail("INTERPRETER", route["id"])
        if kind == "direct_python":
            wanted = [interpreter, route["owner"]]
            if route["owner"] == "tests/test_sprint232_adversarial.py":
                wanted += ["--report", f"build/sprint232-{route['platform']}-evidence/adversarial.json"]
            if expected != wanted:
                fail("INTERPRETER", "unsupported suite execution arguments: " + route["id"])
        if kind == "direct_shell" and expected != ["API_DOCS_PYTHON=" + interpreter, "bash", route["owner"]]:
            fail("INTERPRETER", route["id"])
    for requirement in environment["requirements"]:
        lines = {line.strip() for line in (root / requirement["path"]).read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")}
        if set(requirement["packages"]) != lines:
            fail("DEPENDENCY", requirement["path"])
        for setup in environment["setup"]:
            if tokens(setup) not in [args for _, args in prior]:
                fail("DEPENDENCY", f"{route['id']}: missing setup {setup}")
    if environment["requirements"]:
        checkout = [step for step in raw_job["steps"][:index]
                    if step.get("uses", "").startswith("actions/checkout@")
                    and enabled(step.get("if", ""), cell)]
        if not checkout or checkout[-1].get("with", {}).get("fetch-depth") != "0":
            fail("HISTORY", route["id"])
    if kind == "indirect_ctest":
        head = "${{ github.event.pull_request.head.sha || github.sha }}"
        checkout = [step for step in raw_job["steps"][:index]
                    if step.get("uses", "").startswith("actions/checkout@")
                    and enabled(step.get("if", ""), cell)]
        if (raw_job.get("env", {}).get("EXPECTED_SOURCE_SHA") != head or not checkout
                or checkout[-1].get("with", {}).get("ref") != head):
            fail("PROVENANCE", "focused route must check out the exact candidate")
        if route["platform"] != "windows":
            guard = ["test", "$(git rev-parse HEAD)", "=", "$EXPECTED_SOURCE_SHA"]
            if guard not in [args for _, args in prior]:
                fail("PROVENANCE", "missing executable candidate comparison")
        else:
            pattern = (r'^\$actual = \(git rev-parse HEAD\)\.Trim\(\)\s*'
                       r'if \(\$actual -ne \$env:EXPECTED_SOURCE_SHA\) \{\s*throw [^\n]+\s*\}')
            if not any(step.run_value and enabled(raw_job["steps"][step.step_index].get("if", ""), cell)
                       and re.match(pattern, step.run_value.value.strip()) for step in job.steps[:index]):
                fail("PROVENANCE", "missing executable PowerShell candidate comparison")
        if any(step.run_value and re.search(r"(?m)^\s*set\s+\+e\b", step.run_value.value)
               for step in job.steps[:index]):
            fail("PROVENANCE", "candidate comparison may ignore failures")


def cmake_options(arguments, build=False):
    """Normalize the maintained CMake vocabulary, never first-match options."""
    result, index = {}, 0
    valued = {"--build", "--config", "--parallel"} if build else {"-S", "-B", "-G", "-A"}
    while index < len(arguments):
        arg = arguments[index]
        index += 1
        if not build and arg.startswith("-D"):
            definition = arg[2:]
            if not definition:
                if index == len(arguments):
                    fail("BUILD", "missing CMake cache definition")
                definition = arguments[index]
                index += 1
            match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)(?::([A-Za-z_]+))?=(.*)", definition)
            types = {"SPARSE_IDX_BITS": {"", "STRING"}, "CMAKE_C_COMPILER": {"", "STRING", "FILEPATH"}}
            if not match or match[1] not in types or (match[2] or "").upper() not in types[match[1]]:
                fail("BUILD", "unsupported CMake cache definition")
            key, value = "-D" + match[1], match[3]
            if not value or match[1] == "SPARSE_IDX_BITS" and value not in {"32", "64"}:
                fail("BUILD", "unsupported CMake cache value")
        elif build and arg == "--target":
            key, targets = arg, []
            while index < len(arguments) and not arguments[index].startswith("-"):
                target = arguments[index]
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", target) or target in targets:
                    fail("BUILD", "invalid or duplicate CMake target")
                targets.append(target)
                index += 1
            if not targets:
                fail("BUILD", "missing CMake targets")
            value = tuple(targets)
        elif arg in valued:
            key = arg
            if index == len(arguments):
                fail("BUILD", "missing CMake option value")
            value = arguments[index]
            index += 1
            if not value or value.startswith("-"):
                fail("BUILD", "invalid CMake option value")
        elif not build and arg[:2] in valued and len(arg) > 2:
            key, value = arg[:2], arg[2:]
            if value.startswith("="):
                fail("BUILD", "unsupported CMake option spelling")
        else:
            fail("BUILD", "unsupported CMake option: " + arg)
        if key in result:
            fail("BUILD", "duplicate CMake option: " + key)
        if key == "--parallel" and not re.fullmatch(r"[1-9][0-9]*", value):
            fail("BUILD", "unsupported CMake parallelism")
        result[key] = value
    return result


def validate_cmake_history(route, prior, build, owner, cell):
    expected = {"-S": ".", "-B": build, "-DSPARSE_IDX_BITS": cell.get("index_bits")}
    expected_build = {"--config": "Release"} if route["platform"] == "windows" else {}
    for setting in route["environment_record"]["setup"]:
        args = tokens(expand(setting, cell))
        is_build = args[:1] == ["--config"]
        destination = expected_build if is_build else expected
        for key, value in cmake_options(args, build=is_build).items():
            if key in destination and destination[key] != value:
                fail("BUILD", "conflicting declared CMake setup")
            destination[key] = value
    configured, built = None, False
    for _, args in prior:
        if args[:1] != ["cmake"] or args[1:] == ["--version"]:
            continue
        is_build = args[1:2] == ["--build"]
        options = cmake_options(args[1:], build=is_build)
        if not is_build:
            if options != expected:
                fail("BUILD", "configure differs from the declared source, tree or lane")
            configured, built = options, False
        else:
            if (options.get("--build") != build or configured != expected
                    or owner not in options.get("--target", ())):
                fail("BUILD", "build lacks its matching lane configuration and owner")
            actual_build = {key: value for key, value in options.items()
                            if key not in {"--build", "--target", "--parallel"}}
            if actual_build != expected_build:
                fail("BUILD", "build configuration differs from the runtime lane")
            built = True
    if not built:
        fail("BUILD", "runtime requires a build after the final matching configure")


def validate_indirection(root, route, prior, args, cell):
    invocation = route["invocation"]
    if len(invocation["via"]) != 1:
        fail("INDIRECTION", route["id"])
    via = invocation["via"][0]
    if invocation["kind"] == "indirect_make":
        if args != ["make", via["selector"]] or via["path"] != "Makefile" or via["callee"] != route["owner"]:
            fail("MAKE", route["id"])
        text = (root / "Makefile").read_text()
        guards = []
        for line in text.splitlines():
            if re.match(r"^(?:ifeq|ifneq|ifdef|ifndef)\b", line):
                guards.append(line)
            elif re.match(r"^endif\b", line):
                guards.pop()
            elif line.startswith(via["selector"] + ":") and guards:
                fail("MAKE", "conditional recipe is unsupported")
        phony = re.findall(r"(?m)^\.PHONY:\s*([^\n]+)", text.replace("\\\n", " "))
        if via["selector"] not in " ".join(phony).split():
            fail("MAKE", "callee must be phony")
        pattern = r"(?m)^" + re.escape(via["selector"]) + r":[^\n]*\n((?:\t[^\n]*\n|\s*\n)*)"
        recipes = re.findall(pattern, text)
        if len(recipes) != 1 or any(line.lstrip().startswith(("-", "@-")) for line in recipes[0].splitlines()):
            fail("MAKE", "missing, ambiguous or failure-ignoring recipe")
        recipe = "\n".join(line.strip().removeprefix("@") for line in recipes[0].splitlines())
        actual = commands(recipe, "posix", {})
        if len(actual) != 1 or actual[0][1] != ["python3", route["owner"]]:
            fail("MAKE", "recipe does not execute declared owner")
        return
    from check_ctest_discovery import declared_inventory
    if args[:3] != ["cmake", "-E", "chdir"] or len(args) < 5 or args[4] != "ctest":
        fail("CTEST", route["id"])
    if "-N" in args or "--show-only" in args or "-L" not in args:
        fail("CTEST", "discovery is not execution")
    label = args[args.index("-L") + 1]
    if not re.fullmatch(r"\^[a-z_]+\$", label):
        fail("CTEST", "label must be exact")
    runtime = ["ctest"] + (["-C", "Release"] if route["platform"] == "windows" else [])
    runtime += ["-V", "-L", label, "--timeout", "120"]
    if args[4:] != runtime:
        fail("CTEST", "unsupported CTest runtime options or test filters")
    try:
        inventory = declared_inventory(root, label=label[1:-1])
    except ValueError as error:
        fail("CTEST", str(error))
    cmake = (root / "CMakeLists.txt").read_text()
    for match in re.finditer(r"set_tests_properties\(\s*([^()]*?)\s+PROPERTIES\s+([^()]*?)\)", cmake):
        names, properties = match[1], match[2]
        if via["selector"] in names.split() and any(guard not in {
            "TARGET test_threads", "TEST " + via["selector"]
        } for guard in cmake_guards(cmake[:match.start()])):
            fail("CTEST", "conditional label registration is unsupported")
        disabled = re.search(r"\bDISABLED\s+(\S+)", properties)
        if via["selector"] in names.split() and disabled and disabled[1].upper() not in {"FALSE", "OFF", "0"}:
            fail("CTEST", "required alias is disabled or unresolved")
    guards = []
    for line in cmake.splitlines():
        stripped = line.strip()
        if stripped.startswith("if("):
            guards.append(stripped[3:-1].strip())
        elif stripped.startswith("endif("):
            guards.pop()
        elif re.match(r"add_test\(\s*NAME\s+" + re.escape(via["selector"]) + r"\b", stripped):
            if any(guard != "TARGET test_threads" for guard in guards):
                fail("CTEST", "conditional alias is unsupported")
    owner = route["owner"].removeprefix("tests/").removesuffix(".c")
    if via["path"] != "CMakeLists.txt" or inventory.get(via["selector"]) != owner or via["callee"] != owner:
        fail("CTEST", "wrong alias or executable owner")
    validate_cmake_history(route, prior, args[3], owner, cell)


def validate_execution(root, records, registry):
    import yaml

    raw = {path: yaml.load(record.path.read_text(), Loader=yaml.BaseLoader)
           for path, record in records.items()}
    typed = {path: yaml.safe_load(record.path.read_text()) for path, record in records.items()}
    validate_jobs(records, raw, registry)
    if registry["status"] != "enforced":
        fail("STATE", "registry must be enforced")
    environments = {entry["id"]: entry for entry in registry["environments"]}
    validated = []
    for suite in registry["suites"]:
        for declared in suite["routes"]:
            if declared["state"] != "required":
                fail("STATE", f"unregistered route {declared['id']}")
            route = dict(declared, owner=suite["owner"], environment_record=environments[declared["environment"]])
            workflow = records[route["workflow"]]
            job = next(job for job in workflow.jobs if job.key == route["job_id"])
            raw_job = raw[route["workflow"]]["jobs"][job.key]
            runner = job.runs_on.value if job.runs_on else ""
            platform = "linux" if runner.startswith("ubuntu-") else "macos" if runner.startswith("macos-") else "windows" if runner.startswith("windows-") else "unknown"
            if platform != route["platform"]:
                fail("PLATFORM", route["id"])
            matching = [(index, step) for index, step in enumerate(raw_job.get("steps", []))
                        if step.get("name") == route["step_name"]]
            if len(matching) != 1:
                fail("STEP", route["id"])
            index, raw_step = matching[0]
            step = job.steps[index]
            if step.run_value is None or step.working_directory and step.working_directory.value not in {".", "${{ github.workspace }}"}:
                fail("STEP", "required step is not a repository-root run")
            validate_shell(step)
            if any(str(part.get("continue-on-error", "false")) != "false" for part in [raw_job, raw_step]):
                fail("FAILURE", "required route ignores failures")
            effective_env = dict(workflow.env + job.env + step.env)
            if any(name.upper() in PROTECTED_ENV for name in effective_env):
                fail("ENVIRONMENT", "required interpreter environment is shadowed")
            cells = [cell for cell in expand_matrix(raw_job.get("strategy", {}).get("matrix", {}))
                     if all(cell.get(k) == v for k, v in route["matrix_selector"].items())]
            if not cells:
                fail("MATRIX", route["id"])
            for cell in cells:
                typed_matrix = typed[route["workflow"]]["jobs"][job.key].get("strategy", {}).get("matrix", {})
                for condition in [raw_job.get("if", ""), raw_step.get("if", "")]:
                    for key in re.findall(r"matrix\.(\w+)", condition):
                        values = typed_matrix.get(key, []) + [row[key] for row in typed_matrix.get("include", []) if key in row]
                        if not values or any(not isinstance(value, str) for value in values):
                            fail("CONDITION", "only string-valued matrix comparisons are supported")
                if not enabled(raw_job.get("if", ""), cell) or not enabled(raw_step.get("if", ""), cell):
                    fail("DISABLED", route["id"])
                if str(raw_step.get("if", "")).strip() != route["condition"].strip():
                    fail("CONDITION", f"declaration drift: {route['id']}")
                wanted = tokens(expand(route["invocation"]["command"], cell))
                available = commands(step.run_value.value, step.shell_family, cell)
                positions = [pos for pos, (_, args) in enumerate(available) if args == wanted]
                if len(positions) != 1:
                    fail("COMMAND", f"missing/ambiguous executable command: {route['id']}")
                if any(token in wanted for token in [";", "&&", "||", "|", "&"]):
                    fail("COMMAND", "control operators cannot own a suite")
                if step.shell_family == "posix" and ("{0}" in step.effective_shell and "-e" not in step.effective_shell
                                                     or re.search(r"(?m)^\s*set\s+\+e\b", step.run_value.value)):
                    fail("FAILURE", "shell does not propagate failure")
                if step.shell_family == "powershell":
                    following = step.run_value.value.split(route["invocation"]["command"], 1)[-1].strip()
                    # A final native command is propagated by the default pwsh
                    # runner wrapper; earlier calls require an explicit guard.
                    if following and not re.match(r'if \(\$LASTEXITCODE -ne 0\) \{ throw ', following):
                        fail("FAILURE", route["id"])
                prior = preceding_commands(workflow, job, raw_job, index - 1, cell)
                prior += available[:positions[0]]
                validate_environment(root, route, route["environment_record"], prior, wanted,
                                     workflow, job, raw_job, index, cell)
                if route["invocation"]["kind"].startswith("indirect_"):
                    validate_indirection(root, route, prior, wanted, cell)
            validated.append(route["id"])
    from ci_suite_linux import validate_linux
    validate_linux(root, raw, registry)
    from ci_suite_portable import validate_portable
    validate_portable(root, raw, registry)
    return validated
