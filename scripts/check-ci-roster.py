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
    print(f"CI roster: {len(actual)} root test files, {len(targets)} fuzz targets, "
          f"{devices} device targets accounted for, {cuda_only} CUDA-only Inkling 2 pytest files in a CUDA gate step")
    return 0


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
