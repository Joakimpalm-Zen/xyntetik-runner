"""The release gate for pytest (R6.152.8, R6.152.10), loaded by tests/conftest.py and
python/tests/conftest.py.

Under RUNNER_RELEASE_GATE=1 a skip (a test's, a collector's (module, package, directory or
class) while it is collected, a deselection, or a never-run xfail such as
`@pytest.mark.xfail(run=False)` or `pytest.xfail(...)`) is a failure unless
tests/release-gate-skips.txt names it for this platform (OS, and the device `runner --caps`
reports) with its reason; scripts/release_gate_skips.py holds the format. An entry for this
platform whose test file this run collected, and that matches none of its tests, fails the
run too, so the list cannot outlive what it names. An entry matches the node id AND the
skip's own message. The summary prints passed, skipped-listed and skipped-unlisted, and
whether this platform is a release one. An xfail whose body ran and raised a non-XFailed
exception is not a skip. Without the variable nothing here changes a result.

Under pytest-xdist, each worker transfers its gate state back to the controller through
`workeroutput["release_gate"]` / `pytest_testnodedown`, so collection skips, deselections,
stale-entry checks, expected-suite checks, records, and terminal summary counts reach the
controller and govern the process exit status.

RUNNER_RELEASE_GATE=record judges and counts the same way and fails nothing: the
collection pass a platform's list is built from (a gated make stops at its first
failing step). RUNNER_RELEASE_GATE_RECORD=FILE appends every skip judged to FILE as JSON lines,
from every pytest session of the run (a platform's list is built from one such run).
RUNNER_RELEASE_GATE_COLLECTED=FILE appends every collected test file path (one per line) so
a multi-session run can verify full suite collection with `release_gate_skips.py --check-collected`.
RUNNER_RELEASE_GATE_SUITE={root,python,all} (or RUNNER_RELEASE_GATE_EXPECT_FILES, a test seam)
requires every file of that suite to be collected in this session.
RUNNER_RELEASE_GATE_ALLOWLIST names another allowlist file: tests/test_release_gate_skips.py's
seam, so the gate can be run on a throwaway test file.
"""
import fnmatch
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import release_gate_skips as gate  # noqa: E402


def _empty_state():
    return {
        "on": False,
        "enforce": False,
        "is_worker": False,
        "is_controller": False,
        "entries": [],
        "os": "",
        "device": "",
        "used": set(),
        "collected": set(),
        "collected_files": set(),
        "passed": 0,
        "test_listed": 0,
        "test_unlisted": 0,
        "collect_listed": set(),
        "unlisted_files": [],
        "test_records": [],
        "collect_records": [],
        "expected_files": None,
    }


_STATE = _empty_state()


def _norm(nodeid):
    if "::" in nodeid:
        head, tail = nodeid.split("::", 1)
        return head.replace("\\", "/") + "::" + tail
    return nodeid.replace("\\", "/")


def _canonical_nodeid(nodeid, path=None):
    """Anchor nodeids inside the repository to ROOT so `pytest python/tests/` (whose
    rootdir is `python/`) reports `python/tests/...`, never colliding with `tests/...`."""
    nid = _norm(nodeid)
    if path is not None:
        try:
            rel = pathlib.Path(path).resolve().relative_to(gate.ROOT.resolve()).as_posix()
            if "::" in nid:
                return rel + "::" + nid.split("::", 1)[1]
            return rel
        except ValueError:
            pass
    return nid


def _file_of(pattern):
    return _norm(pattern).split("::", 1)[0]


def _make_record(subject, text, listed):
    return {
        "platform": f"{_STATE['os']}:{_STATE['device']}",
        "subject": subject,
        "text": text,
        "listed": listed,
    }


def _flush_records():
    path = os.environ.get("RUNNER_RELEASE_GATE_RECORD")
    if not path:
        return
    rows = list(_STATE["test_records"])
    seen = set()
    for rec in _STATE["collect_records"]:
        key = (rec["platform"], rec["subject"], rec["text"], rec["listed"])
        if key not in seen:
            seen.add(key)
            rows.append(rec)
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec) + "\n")


def _flush_collected(files):
    path = os.environ.get("RUNNER_RELEASE_GATE_COLLECTED")
    if not path or not files:
        return
    with open(path, "a", encoding="utf-8") as f:
        for rel in sorted(files):
            f.write(rel + "\n")


def _expected_files_from_env():
    raw = os.environ.get("RUNNER_RELEASE_GATE_EXPECT_FILES")
    if raw is not None:
        return {_norm(x.strip()) for x in raw.replace(",", "\n").splitlines() if x.strip()}
    suite = os.environ.get("RUNNER_RELEASE_GATE_SUITE")
    if suite:
        try:
            return gate.expected_suite_files(suite, root=gate.ROOT)
        except ValueError as e:
            raise pytest.UsageError(f"release gate: {e}") from None
    return None


def pytest_configure(config):
    _STATE.clear()
    _STATE.update(_empty_state())
    mode = os.environ.get("RUNNER_RELEASE_GATE")
    if mode not in ("1", "record"):
        return
    _STATE["on"] = True
    _STATE["enforce"] = mode == "1"   # `record`: the collection pass, nothing fails
    _STATE["is_worker"] = config is not None and hasattr(config, "workerinput")
    opt = getattr(config, "option", None)
    _STATE["is_controller"] = (
        config is not None
        and not _STATE["is_worker"]
        and bool(getattr(opt, "numprocesses", None))
    )
    try:
        _STATE["os"], _STATE["device"] = gate.platform_os(), gate.platform_device()
    except gate.PlatformUnreadable as e:
        # the run ends with the reason, not a traceback: a gate that cannot read the OS or the device
        # cannot say which entries are this platform's (it used to read "none", or an unknown OS as
        # linux, and judge by those entries)
        raise pytest.UsageError(f"release gate: {e}") from None
    path = os.environ.get("RUNNER_RELEASE_GATE_ALLOWLIST") or gate.ALLOWLIST
    entries = gate.load(path)
    problems = gate.check_list(entries)
    if problems:
        raise pytest.UsageError("release gate: " + "; ".join(problems))
    _STATE["entries"] = gate.for_platform(entries, "pytest", _STATE["os"], _STATE["device"])
    _STATE["expected_files"] = _expected_files_from_env()


def pytest_collection_modifyitems(session, config, items):
    if _STATE["on"]:
        for item in items:
            nid = _canonical_nodeid(item.nodeid, getattr(item, "path", None))
            _STATE["collected"].add(nid)
            _STATE["collected_files"].add(_file_of(nid))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not _STATE["on"]:
        return
    if rep.passed and rep.when == "call":
        _STATE["passed"] += 1
    # An executed `@pytest.mark.xfail` runs the test body (`rep.when == "call"`) and fails with a
    # real exception (not `pytest.xfail.Exception`). `@pytest.mark.xfail(run=False)`, setup-phase
    # xfail, and imperative `pytest.xfail(...)` never run assertions and are judged as skips.
    ran_xfail = (
        hasattr(rep, "wasxfail")
        and rep.when == "call"
        and (call.excinfo is None or not issubclass(call.excinfo.type, pytest.xfail.Exception))
    )
    if not rep.skipped or ran_xfail:
        return
    if hasattr(rep, "wasxfail"):
        why = str(rep.wasxfail).strip() or "xfail (not run)"
    else:
        why = rep.longrepr[2] if isinstance(rep.longrepr, tuple) and len(rep.longrepr) == 3 else str(rep.longrepr)
        why = why.removeprefix("Skipped: ")
    nid = _canonical_nodeid(rep.nodeid, getattr(item, "path", None))
    entry = gate.match(_STATE["entries"], nid, why)
    _STATE["test_records"].append(_make_record(nid, why, entry is not None))
    if entry is not None:
        _STATE["used"].add(entry["line"])
        _STATE["test_listed"] += 1
        return
    _STATE["test_unlisted"] += 1
    if not _STATE["enforce"]:
        return
    if hasattr(rep, "wasxfail"):
        del rep.wasxfail
    rep.outcome = "failed"
    rep.longrepr = (f"release gate: skipped on {_STATE['os']}:{_STATE['device']} without an entry in "
                    f"tests/release-gate-skips.txt ({why})")


# Any non-Session collector skipped while collecting (pytest.Module, pytest.Package, Directory,
# Class, or custom collector via importorskip / module-level skip / collect hook) produces no test
# report, so the hook above never sees it. Its subject is the collector's nodeid.
@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    rep = outcome.get_result()
    if not _STATE["on"]:
        return
    nid = _canonical_nodeid(rep.nodeid, getattr(collector, "path", None))
    if isinstance(collector, pytest.Module) and not rep.failed:
        _STATE["collected_files"].add(nid)
    if not rep.skipped or isinstance(collector, pytest.Session):
        return
    why = rep.longrepr[2] if isinstance(rep.longrepr, tuple) and len(rep.longrepr) == 3 else str(rep.longrepr)
    why = why.removeprefix("Skipped: ")
    _STATE["collected"].add(nid)
    _STATE["collected_files"].add(_file_of(nid))
    entry = gate.match(_STATE["entries"], nid, why)
    _STATE["collect_records"].append(_make_record(nid, why, entry is not None))
    if entry is not None:
        _STATE["used"].add(entry["line"])
        _STATE["collect_listed"].add((nid, why))
        return
    pair = (nid, why)
    if pair not in _STATE["unlisted_files"]:
        _STATE["unlisted_files"].append(pair)


# A test this platform deselects (-k, --deselect, -m) is a test it does not run, held to
# the list like a skip, with the skip text `deselected` and the platform that runs it in the reason.
def pytest_deselected(items):
    if not _STATE["on"]:
        return
    for item in items:
        nid = _canonical_nodeid(item.nodeid, getattr(item, "path", None))
        _STATE["collected"].add(nid)
        _STATE["collected_files"].add(_file_of(nid))
        entry = gate.match(_STATE["entries"], nid, gate.DESELECTED)
        _STATE["collect_records"].append(_make_record(nid, gate.DESELECTED, entry is not None))
        if entry is not None:
            _STATE["used"].add(entry["line"])
            _STATE["collect_listed"].add((nid, gate.DESELECTED))
            continue
        pair = (nid, None)
        if pair not in _STATE["unlisted_files"]:
            _STATE["unlisted_files"].append(pair)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Merge an xdist worker's gate state back into the controller before sessionfinish."""
    if not _STATE["on"]:
        return
    wout = getattr(node, "workeroutput", None) or {}
    data = wout.get("release_gate")
    if not data:
        return
    _STATE["collected"].update(data["collected"])
    _STATE["collected_files"].update(data["collected_files"])
    _STATE["used"].update(data["used"])
    _STATE["passed"] += data["passed"]
    _STATE["test_listed"] += data["test_listed"]
    _STATE["test_unlisted"] += data["test_unlisted"]
    _STATE["collect_listed"].update(tuple(x) for x in data["collect_listed"])
    for pair in data["unlisted_files"]:
        tup = tuple(pair)
        if tup not in _STATE["unlisted_files"]:
            _STATE["unlisted_files"].append(tup)
    _STATE["test_records"].extend(data["test_records"])
    _STATE["collect_records"].extend(data["collect_records"])


def pytest_sessionfinish(session, exitstatus):
    if not _STATE["on"]:
        return
    if _STATE["is_worker"]:
        session.config.workeroutput["release_gate"] = {
            "collected": sorted(_STATE["collected"]),
            "collected_files": sorted(_STATE["collected_files"]),
            "used": sorted(_STATE["used"]),
            "passed": _STATE["passed"],
            "test_listed": _STATE["test_listed"],
            "test_unlisted": _STATE["test_unlisted"],
            "collect_listed": sorted(_STATE["collect_listed"]),
            "unlisted_files": [list(p) for p in _STATE["unlisted_files"]],
            "test_records": _STATE["test_records"],
            "collect_records": _STATE["collect_records"],
        }
        return

    _flush_records()
    files = set(_STATE["collected_files"]) | {_file_of(n) for n in _STATE["collected"]}
    _flush_collected(files)

    expected = _STATE["expected_files"]
    missing = sorted(expected - files) if expected is not None else []
    scope_files = files | (expected or set())
    stale = [e for e in _STATE["entries"]
             if e["line"] not in _STATE["used"]
             and any(fnmatch.fnmatchcase(f, _file_of(e["subject"])) for f in scope_files)
             and not any(fnmatch.fnmatchcase(n, e["subject"]) for n in _STATE["collected"])]
    for f in missing:
        print(f"\nrelease gate: expected test file was never collected on "
              f"{_STATE['os']}:{_STATE['device']}: {f}", file=sys.stderr)
    for e in stale:
        print(f"\nrelease gate: allowlist entry (line {e['line']}) matches no collected test on "
              f"{_STATE['os']}:{_STATE['device']}: {e['subject']}", file=sys.stderr)
    for nodeid, why in _STATE["unlisted_files"]:
        what = "was deselected" if why is None else "was skipped while it was collected"
        print(f"\nrelease gate: {nodeid} {what} on {_STATE['os']}:{_STATE['device']} without an entry in "
              f"tests/release-gate-skips.txt{'' if why is None else f' ({why})'}", file=sys.stderr)
    if (missing or stale or _STATE["unlisted_files"]) and _STATE["enforce"]:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _STATE["on"] or _STATE["is_worker"]:
        return
    listed = _STATE["test_listed"] + len(_STATE["collect_listed"])
    unlisted = _STATE["test_unlisted"] + len(_STATE["unlisted_files"])
    terminalreporter.write_line(
        f"release gate on {gate.platform_note(_STATE['os'], _STATE['device'])}: {_STATE['passed']} passed, "
        f"{listed} skipped-listed, {unlisted} skipped-unlisted (failures)")
