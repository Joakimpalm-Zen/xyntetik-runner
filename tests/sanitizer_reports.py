"""Keep every sanitizer report a test's child processes write, and fail on any.

Loaded with `-p tests.sanitizer_reports` against a sanitized `./runner` (the
`make debug` build copied over it; `make test-python-sanitized` does that).
Most tests read a child's stderr for their own purposes and never look for a
report in it, and a server's report lands in a log the harness may delete, so
a leak or a memory error can pass a green suite unseen (R6.68.20: the muse
g.doc leak). This plugin moves the reports out of stderr into files:

- every child that inherits the run's ASAN_OPTIONS / UBSAN_OPTIONS gets
  `log_path=<dir>/<test id>` appended, so the file names the test that
  started the process (a module-scoped server is named after the first test
  that used it);
- a child whose env sets its own value for one of them keeps it untouched:
  a test that configures a sanitizer (a negative control) owns its output;
- LSAN_OPTIONS is passed through as the run set it (the suppressions file
  for the driver's process-lifetime allocations, tests/lsan.supp).

At the end of the session every report file is listed with its first
SUMMARY line and the run fails, even when every test passed.

The directory is SANITIZER_REPORTS_DIR, default .build/ci/sanitizer-reports;
it is emptied at the start so a report always belongs to this run.

Optional file-level sharding (`--sanitizer-shard K/N`, e.g. `1/2`, `2/2`)
partitions collected test files deterministically by sorted path index
(`idx % N == K - 1`), so every file runs intact on exactly one shard without
duplicating module-scoped fixtures and with full sanitizer reporting on every
shard.
"""
import os
import pathlib
import re
import shutil
import subprocess
import sys

try:
    import pytest
except ImportError:
    pytest = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
_DIR = pathlib.Path(os.environ.get("SANITIZER_REPORTS_DIR",
                                   ROOT / ".build" / "ci" / "sanitizer-reports"))
_KEYS = ("ASAN_OPTIONS", "UBSAN_OPTIONS")
_base = {}
_orig_init = subprocess.Popen.__init__


def _without_log_path(opts):
    return ":".join(o for o in opts.split(":") if o and not o.startswith("log_path="))


def _test_name():
    t = os.environ.get("PYTEST_CURRENT_TEST", "collection").split(" (")[0]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", t)[:180]


def _init(self, *args, **kwargs):
    env = kwargs.get("env")
    env = dict(os.environ if env is None else env)
    stem = _DIR / _test_name()
    for key in _KEYS:
        inherited = os.environ.get(key, "")
        if env.get(key, inherited) != inherited:
            continue  # the test set its own; leave it alone
        tag = key.split("_")[0].lower()
        env[key] = ":".join(filter(None, (_base[key], f"log_path={stem}.{tag}")))
    kwargs["env"] = env
    _orig_init(self, *args, **kwargs)


def _is_worker(config):
    # under pytest-xdist the controller owns the directory and the verdict;
    # a worker clearing it would delete another worker's reports
    return hasattr(config, "workerinput")


def _require_sanitized_runner():
    # every test runs ./runner; an optimized one there makes a clean run of
    # this plugin mean nothing (the first proof run of R6.68.21 had the
    # `runner` prerequisite copy the optimized build back over runner-debug)
    exe = ROOT / ("runner.exe" if sys.platform == "win32" else "runner")
    try:
        sanitized = b"__asan_init" in exe.read_bytes()
    except OSError as e:
        raise pytest.UsageError(f"sanitizer_reports: cannot read {exe}: {e}")
    if not sanitized:
        raise pytest.UsageError(
            f"sanitizer_reports: {exe} is not an ASan build; run `make "
            "test-python-sanitized`, which puts runner-debug there")


def parse_shard(spec):
    """Parse a 1-based shard spec 'K/N' -> (K, N), raising ValueError if invalid."""
    m = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", (spec or "").strip())
    if not m:
        raise ValueError(
            f"--sanitizer-shard must be K/N with 1 <= K <= N, got {spec!r}")
    index, total = int(m.group(1)), int(m.group(2))
    if index > total:
        raise ValueError(
            f"--sanitizer-shard index {index} exceeds total {total}")
    return index, total


def shard_paths(paths, index, total):
    """Select the file paths belonging to 1-based shard (index, total).

    Sorts unique normalized paths and takes every total-th path starting at
    index - 1, keeping all tests of each file together while balancing
    alphabetical filename clusters evenly across shards.
    """
    ordered = sorted({str(p) for p in paths})
    return {p for i, p in enumerate(ordered) if i % total == index - 1}


def pytest_addoption(parser):
    parser.addoption(
        "--sanitizer-shard",
        action="store",
        default=None,
        help="run 1-based file shard K/N (e.g. 1/2, 2/2) of collected tests",
    )


def pytest_configure(config):
    spec = config.getoption("sanitizer_shard", default=None)
    if spec is not None:
        try:
            parse_shard(spec)
        except ValueError as e:
            raise pytest.UsageError(str(e))
    _require_sanitized_runner()
    if not _is_worker(config):
        shutil.rmtree(_DIR, ignore_errors=True)
    _DIR.mkdir(parents=True, exist_ok=True)
    for key in _KEYS:
        _base[key] = _without_log_path(os.environ.get(key, ""))
    subprocess.Popen.__init__ = _init


def pytest_collection_modifyitems(session, config, items):
    spec = config.getoption("sanitizer_shard", default=None)
    if not spec:
        return
    try:
        index, total = parse_shard(spec)
    except ValueError as e:
        raise pytest.UsageError(str(e))
    if total == 1:
        return
    key_of = lambda item: str(item.path.resolve())
    keep_paths = shard_paths((key_of(it) for it in items), index, total)
    kept, deselected = [], []
    for item in items:
        (kept if key_of(item) in keep_paths else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def _summary(path):
    try:
        text = path.read_text(errors="replace")
    except OSError as e:
        return f"(unreadable: {e})"
    for line in text.splitlines():
        if line.startswith("SUMMARY:"):
            return line
    for line in text.splitlines():
        if "runtime error:" in line or "ERROR:" in line:
            return line.strip()
    return "(no SUMMARY line)"


def pytest_sessionfinish(session, exitstatus):
    subprocess.Popen.__init__ = _orig_init
    if _is_worker(session.config):
        return
    reports = sorted(p for p in _DIR.iterdir() if p.is_file())
    if not reports:
        return
    tr = session.config.pluginmanager.get_plugin("terminalreporter")
    lines = [f"{len(reports)} sanitizer report file(s) in {_DIR}:"]
    lines += [f"  {p.name}: {_summary(p)}" for p in reports]
    if tr is not None:
        tr.ensure_newline()
        tr.section("sanitizer reports", sep="=", red=True)
        for line in lines:
            tr.write_line(line)
    else:
        print("\n".join(lines))
    session.exitstatus = 1
