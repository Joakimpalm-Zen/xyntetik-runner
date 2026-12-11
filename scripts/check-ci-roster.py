#!/usr/bin/env python3
"""A new root test, fuzz harness or device target must have an execution entry."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def parse_make_file_list(make, var_name):
    """Parse a one-file-per-line sorted Makefile variable (or None if absent)."""
    lines = make.splitlines()
    header = re.compile(rf"^{re.escape(var_name)}\s*=\s*(.*)$")
    for idx, line in enumerate(lines):
        m = header.match(line)
        if not m:
            continue
        rest = m.group(1).strip()
        if rest not in ("", "\\"):
            raise SystemExit(f"{var_name}: expected '\\' with each entry on its own line")
        if rest == "":
            return []
        entries = []
        pos = idx + 1
        while pos < len(lines):
            raw = lines[pos]
            cont = raw.endswith("\\")
            body = raw[:-1] if cont else raw
            tokens = body.split()
            if len(tokens) != 1:
                raise SystemExit(
                    f"{var_name}: expected one file per line, got {len(tokens)} on line {pos + 1}")
            entries.append(tokens[0])
            pos += 1
            if not cont:
                break
        else:
            raise SystemExit(f"{var_name}: trailing backslash at end of Makefile")
        if len(entries) != len(set(entries)):
            raise SystemExit(f"{var_name}: contains duplicate entries")
        if entries != sorted(entries):
            raise SystemExit(f"{var_name}: entries must stay sorted")
        return entries
    return None


def main():
    make = (ROOT / "Makefile").read_text()
    workflows = "\n".join(p.read_text() for p in (ROOT / ".github/workflows").glob("*.yml"))
    recipes = "\n".join(line for line in make.splitlines()
                         if line.startswith("\t") and not line.lstrip().startswith("#"))
    executable_workflow = "\n".join(line for line in workflows.splitlines()
                                    if not line.lstrip().startswith("#"))
    named = set(re.findall(r"tests/test_[\w]+\.py", recipes + executable_workflow))
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_*.py")}
    if not actual:
        raise SystemExit("root test inventory is empty; no execution coverage was checked")
    root_tests = parse_make_file_list(make, "ROOT_PYTEST_TESTS")
    root_exclude = parse_make_file_list(make, "ROOT_PYTEST_EXCLUDE")
    if root_tests is not None or root_exclude is not None:
        if root_tests is None or root_exclude is None:
            raise SystemExit("Makefile must define both ROOT_PYTEST_TESTS and ROOT_PYTEST_EXCLUDE")
        if not re.search(r"\$\(ROOT_PYTEST_TESTS\)", recipes):
            raise SystemExit("ROOT_PYTEST_TESTS is defined in Makefile but never executed in a recipe")
        test_set = set(root_tests)
        exclude_set = set(root_exclude)
        overlap = sorted(test_set & exclude_set)
        if overlap:
            raise SystemExit("tests listed in both ROOT_PYTEST_TESTS and ROOT_PYTEST_EXCLUDE: "
                             + ", ".join(overlap))
        stale = sorted((test_set | exclude_set) - actual)
        if stale:
            raise SystemExit("ROOT_PYTEST_TESTS / ROOT_PYTEST_EXCLUDE name missing files: "
                             + ", ".join(stale))
        forgotten = sorted(actual - (test_set | exclude_set))
        if forgotten:
            raise SystemExit("root tests missing from ROOT_PYTEST_TESTS and ROOT_PYTEST_EXCLUDE: "
                             + ", ".join(forgotten))
        named |= test_set
    elif re.search(r"\$\(ROOT_PYTEST_TESTS\)", recipes):
        raise SystemExit("Makefile executes $(ROOT_PYTEST_TESTS) without defining ROOT_PYTEST_TESTS")
    named |= set(NOT_RUN)   # R6.161.17: run by nothing, with the reason
    missing = sorted(actual - named)
    if missing:
        raise SystemExit("root tests have no Makefile/workflow entry: " + ", ".join(missing))
    flat = make.replace("\\\n", " ")
    match = re.search(r"^FUZZ_TARGETS\s*=\s*(.*)$", flat, re.M)
    if not match:
        raise SystemExit("FUZZ_TARGETS is missing")
    targets = set(match[1].split())
    harnesses = {p.stem.removeprefix("fuzz_") for p in (ROOT / "tests/fuzz").glob("fuzz_*.c")}
    if targets != harnesses:
        raise SystemExit(f"fuzz roster mismatch: not run={sorted(harnesses-targets)}, missing={sorted(targets-harnesses)}")
    # The workflow groups must cover the same target set without duplicates.
    groups = re.findall(r"^\s+targets:\s*([a-z_ ]+)$", workflows, re.M)
    selected = [t for group in groups for t in group.split()]
    if set(selected) != targets or len(selected) != len(targets):
        raise SystemExit("CI fuzz groups omit or duplicate a registered target")
    devices = device_roster(make, flat)
    cuda_only = cuda_pytest_roster(make, flat)
    reached, shortcuts = run_roster(make, flat, workflows, actual, set(root_tests or ()))
    print(f"CI roster: {len(actual)} root test files, {len(targets)} fuzz targets, "
          f"{devices} device targets accounted for, {cuda_only} CUDA-only Inkling 2 pytest files in a CUDA gate step, "
          f"{reached} make targets reached from a workflow or the CUDA gate, {shortcuts} pytest shortcuts")
    return 0


# R6.161.17: a file named in some target's recipe is not thereby run. tests/test_weight_io_bench.py sat in
# ROOT_PYTEST_EXCLUDE from R6.96 on as "run under a dedicated target", and that target (test-weight-io-bench) was
# called by nothing, so nothing ran the file. What runs is what is REACHED: a make target a workflow step names, or a
# step of scripts/cuda-gate.sh, and from those every prerequisite and every target a recipe calls through $(MAKE),
# the Makefile's variables expanded and every branch of a conditional read (this check runs on one host and holds
# them all). Then:
#   (a) every tests/test_*.py is collected by the root suite (ROOT_PYTEST_TESTS, run by a reached target), or named in
#       the recipe of a reached target, or named by a workflow step's own pytest run, or in NOT_RUN with its reason;
#   (b) every make target whose recipe runs pytest is reached, or is in PYTEST_SHORTCUTS: a target that runs files
#       the root suite collects, on their own, for a quick local run.
NOT_RUN = {}   # tests/test_*.py that nothing runs, each with the reason: none today


def make_rules(flat):
    """{target: (prerequisites, recipe lines)} from the Makefile's text, continuations joined, variables expanded.
    A recipe runs to the next line that is not a recipe line, a conditional, a comment or blank."""
    rules, cur = {}, None
    for line in flat.split("\n"):
        if line.startswith("\t"):
            if cur is not None:
                for t in cur:
                    rules[t][1].append(line[1:])
            continue
        if not line.strip() or line.lstrip().startswith("#") or re.match(r"^\s*(ifeq|ifneq|ifdef|ifndef|else|endif)\b", line):
            continue
        m = re.match(r"^([^\s#=:][^=:]*?)\s*::?(?![=])\s*(.*)$", line)
        if not m or "=" in m[1] or re.match(r"^[\w.-]+\s*[:+?!]?=", line):
            cur = None
            continue
        head = make_expand(m[1], flat).split()
        rest = m[2]
        if re.search(r"(^|\s)[\w.-]+\s*[:+?!]?=", rest.split("|")[0]):   # a target-specific variable
            for t in head:
                rules.setdefault(t, (set(), []))
            cur = head
            continue
        prereqs = set(make_expand(rest.replace("|", " ").split(";")[0], flat).split())
        for t in head:
            rules.setdefault(t, (set(), []))[0].update(prereqs)
        cur = head
    return rules


def make_calls(recipe, flat):
    """The targets a recipe's $(MAKE) calls name (flags, assignments and quoted words left out)."""
    out = set()
    for m in re.finditer(r"\$\(MAKE\)([^;&|\n]*)", recipe):
        for tok in make_expand(m[1], flat).split():
            if tok.startswith("-") or "=" in tok or tok.startswith(("'", '"')) or "$" in tok:
                continue
            out.add(tok)
    return out


def run_roster(make, flat, workflows, actual, root_tests):
    rules = make_rules(flat)
    roots = set()
    for line in workflows.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for m in re.finditer(r"(?:^|[\s;&|(])(?:[\w./-]*/)?make\s+([^;&|\n]*)", line):
            roots |= {t for t in m[1].split() if re.match(r"^[\w./-]+$", t) and not t.startswith("-")}
    gate = ROOT / "scripts/cuda-gate.sh"
    if gate.exists():
        steps = re.search(r'^DEVICE_STEPS="([^"]*)"', gate.read_text(), re.M)
        if steps:
            roots |= {pair.split(":", 1)[1] for pair in steps[1].split()}
    seen, todo = set(), sorted(roots)
    while todo:
        t = todo.pop()
        if t in seen or t not in rules:
            seen.add(t)
            continue
        seen.add(t)
        prereqs, recipe = rules[t]
        todo += sorted(prereqs | make_calls("\n".join(recipe), flat))
    reached = seen & set(rules)
    m = re.search(r"^PYTEST_SHORTCUTS\s*=\s*(.*)$", flat, re.M)
    shortcuts = set(m[1].split()) if m else set()
    pytest_targets = {t: "\n".join(r) for t, (_, r) in rules.items() if re.search(r"-m pytest\b", "\n".join(r))}
    problems = []
    for t in sorted(shortcuts - set(rules)):
        problems.append(f"PYTEST_SHORTCUTS names {t}, which the Makefile does not define")
    run_files = set()
    for t, recipe in sorted(pytest_targets.items()):
        files = set(re.findall(r"tests/test_[\w]+\.py", make_expand(recipe, flat)))
        if t in reached:
            run_files |= files
            if "$(ROOT_PYTEST_TESTS)" in recipe:
                run_files |= root_tests
        elif t in shortcuts:
            outside = sorted(files - root_tests)
            if outside or not files:
                problems.append(f"{t} is a pytest shortcut, but the root suite does not collect "
                                + (", ".join(outside) if outside else "the files it runs"))
        else:
            problems.append(f"{t} runs pytest and no workflow step, CUDA gate step or reached target calls it; "
                            "call it from one, or list it in PYTEST_SHORTCUTS if the root suite collects its files")
    if root_tests and not any("$(ROOT_PYTEST_TESTS)" in r for t, r in pytest_targets.items() if t in reached):
        problems.append("no reached target runs $(ROOT_PYTEST_TESTS)")
    wf_lines = [l for l in workflows.splitlines() if not l.lstrip().startswith("#") and re.search(r"-m pytest\b", l)]
    import fnmatch
    wf_named = {g for l in wf_lines for g in re.findall(r"tests/test_[\w*]+\.py", l)}
    for f in sorted(actual):
        if f in run_files or any(fnmatch.fnmatch(f, g) for g in wf_named):
            continue
        if NOT_RUN.get(f):
            continue
        problems.append(f"{f} is run by nothing: no reached target's recipe or workflow step runs it and the root "
                        "suite does not collect it (or list it in NOT_RUN with the reason)")
    for f, why in NOT_RUN.items():
        if not why.strip():
            problems.append(f"NOT_RUN lists {f} without a reason")
    if problems:
        raise SystemExit("tests or targets nothing runs (R6.161.17):\n  " + "\n  ".join(problems))
    return len(reached), len(shortcuts)


# R6.144: a CUDA-only pytest file skips itself on every host without the device, CPU CI included, so only a CUDA
# gate step runs it; one in no step is run by nothing, and its failures go unseen (a stale session test lived for two
# releases that way). The rule read from the source: a pytest.skip / pytest.mark.skipif / pytest.mark.skip call in
# the file whose reason (any string in the call, a concatenation's parts included) names CUDA. Such a
# tests/test_inkling2*.py file must be named in the recipe of a target scripts/cuda-gate.sh's DEVICE_STEPS runs,
# with the Makefile's variables expanded. A skip made only through a helper defined in another module is not seen.
CUDA_SKIP = re.compile(r"(?i)\bcuda\b")


def skips_for_cuda(path):
    """Whether the file's own pytest skip calls give a reason that names CUDA."""
    import ast
    try:
        tree = ast.parse(path.read_text(), str(path))
    except SyntaxError as e:
        raise SystemExit(f"{path}: cannot be parsed for its skips: {e}")
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = []
        while isinstance(f, ast.Attribute):
            name.append(f.attr)
            f = f.value
        if isinstance(f, ast.Name):
            name.append(f.id)
        dotted = ".".join(reversed(name))
        if dotted not in ("pytest.skip", "pytest.mark.skipif", "pytest.mark.skip"):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and CUDA_SKIP.search(sub.value):
                return True
    return False


def make_expand(text, flat, depth=0):
    """$(VAR) references expanded from the Makefile's plain assignments, recursively."""
    if depth > 8:
        return text
    def value(m):
        d = re.search(rf"^{re.escape(m[1])}\s*[:?+]?=\s*(.*)$", flat, re.M)
        return make_expand(d[1], flat, depth + 1) if d else m[0]
    return re.sub(r"\$\(([A-Za-z_][\w]*)\)", value, text)


def cuda_pytest_roster(make, flat):
    files = sorted(p for p in (ROOT / "tests").glob("test_inkling2*.py") if skips_for_cuda(p))
    if not files:
        return 0
    gate = ROOT / "scripts/cuda-gate.sh"
    steps = re.search(r'^DEVICE_STEPS="([^"]*)"', gate.read_text(), re.M) if gate.exists() else None
    named = set()
    for pair in (steps[1].split() if steps else []):
        target = pair.split(":", 1)[1]
        recipe = re.search(rf"^{re.escape(target)}:.*\n((?:\t.*\n)*)", make, re.M)
        if recipe:
            named |= set(re.findall(r"tests/test_[\w]+\.py", make_expand(recipe[1], flat)))
    missing = [p.relative_to(ROOT).as_posix() for p in files if p.relative_to(ROOT).as_posix() not in named]
    if missing:
        raise SystemExit("CUDA-only pytest files (they skip without a CUDA device) that no step of "
                         "scripts/cuda-gate.sh runs: " + ", ".join(missing) + " (name each in the recipe of a "
                         "target in DEVICE_STEPS, such as test-cuda-ink2-pytest's INK2_CUDA_PYTEST)")
    return len(files)


def device_roster(make, flat):
    """Every test-cuda-* target is a step of scripts/cuda-gate.sh and every
    test-metal-* target is called by test-metal, unless DEVICE_OPT_IN names it.
    A device target no lane runs is a gate nothing runs."""
    defined = set(re.findall(r"^(test-(?:cuda|metal)-[\w-]+):", make, re.M))
    if not defined:
        return 0
    m = re.search(r"^DEVICE_OPT_IN\s*=\s*(.*)$", flat, re.M)
    opt_in = set(m[1].split()) if m else set()
    run = set()
    gate = ROOT / "scripts/cuda-gate.sh"
    if gate.exists():
        steps = re.search(r'^DEVICE_STEPS="([^"]*)"', gate.read_text(), re.M)
        if not steps:
            raise SystemExit("scripts/cuda-gate.sh has no DEVICE_STEPS list")
        run |= {pair.split(":", 1)[1] for pair in steps[1].split()}
    recipe = re.search(r"^test-metal:.*\n((?:\t.*\n)*)", make, re.M)
    if recipe:
        run |= set(re.findall(r"\$\(MAKE\)[^\n]*?\b(test-metal-[\w-]+)", recipe[1]))
    unknown = sorted((opt_in | run) - set(re.findall(r"^([\w-]+):", make, re.M)))
    if unknown:
        raise SystemExit("device lanes name targets the Makefile does not define: "
                         + ", ".join(unknown))
    missing = sorted(defined - run - opt_in)
    if missing:
        raise SystemExit("device targets no lane runs (add to test-metal, to "
                         "DEVICE_STEPS in scripts/cuda-gate.sh, or to DEVICE_OPT_IN "
                         "with the input they need): " + ", ".join(missing))
    return len(defined)


if __name__ == "__main__":
    raise SystemExit(main())
