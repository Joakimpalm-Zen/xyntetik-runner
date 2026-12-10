"""The release gate for root pytest (R6.152.8), loaded by tests/conftest.py.

Under RUNNER_RELEASE_GATE=1 a skip (a test's, a whole file's while it is collected,
or a deselection) is a failure unless tests/release-gate-skips.txt
names it for this platform (OS, and the device `runner --caps` reports) with its
reason; scripts/release_gate_skips.py holds the format. An entry for this platform
whose test file this run collected, and that matches none of its tests, fails the
run too, so the list cannot outlive what it names. An entry matches the node id AND
the skip's own message. The summary prints passed, skipped-listed and
skipped-unlisted, and whether this platform is a release one. An xfail is not a
skip. Without the variable nothing here changes a result.

RUNNER_RELEASE_GATE=record judges and counts the same way and fails nothing: the
collection pass a platform's list is built from (a gated make stops at its first
failing step). RUNNER_RELEASE_GATE_RECORD=FILE appends every skip judged to FILE as JSON lines,
from every pytest session of the run (a platform's list is built from one such run).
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

_STATE = {"on": False, "enforce": False, "entries": [], "os": "", "device": "", "used": set(), "collected": set(),
          "passed": 0, "listed": 0, "unlisted": 0, "unlisted_files": []}


def _record(subject, text, listed):
    """RUNNER_RELEASE_GATE_RECORD=FILE: one JSON line per skip judged, appended from every pytest
    session of a run (make's own pytest steps too), the raw material of a platform's list."""
    path = os.environ.get("RUNNER_RELEASE_GATE_RECORD")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"platform": f"{_STATE['os']}:{_STATE['device']}", "subject": subject,
                            "text": text, "listed": listed}) + "\n")


def pytest_configure(config):
    mode = os.environ.get("RUNNER_RELEASE_GATE")
    if mode not in ("1", "record"):
        return
    _STATE["on"] = True
    _STATE["enforce"] = mode == "1"   # `record`: the collection pass, nothing fails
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


def pytest_collection_modifyitems(session, config, items):
    if _STATE["on"]:
        _STATE["collected"].update(item.nodeid for item in items)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not _STATE["on"]:
        return
    if rep.passed and rep.when == "call":
        _STATE["passed"] += 1
    if not rep.skipped or hasattr(rep, "wasxfail"):
        return
    why = rep.longrepr[2] if isinstance(rep.longrepr, tuple) and len(rep.longrepr) == 3 else str(rep.longrepr)
    why = why.removeprefix("Skipped: ")
    entry = gate.match(_STATE["entries"], rep.nodeid, why)
    _record(rep.nodeid, why, entry is not None)
    if entry is not None:
        _STATE["used"].add(entry["line"])
        _STATE["listed"] += 1
        return
    _STATE["unlisted"] += 1
    if not _STATE["enforce"]:
        return
    rep.outcome = "failed"
    rep.longrepr = (f"release gate: skipped on {_STATE['os']}:{_STATE['device']} without an entry in "
                    f"tests/release-gate-skips.txt ({why})")


# A whole file skipped while it is collected (pytest.importorskip, a module-level
# pytest.skip) produces no test report, so the hook above never sees it; until this
# hook a missing torch or numpy passed the gate unseen. Its subject is the file.
@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    rep = outcome.get_result()
    if not _STATE["on"] or not rep.skipped or not isinstance(collector, pytest.Module):
        return
    why = rep.longrepr[2] if isinstance(rep.longrepr, tuple) and len(rep.longrepr) == 3 else str(rep.longrepr)
    why = why.removeprefix("Skipped: ")
    _STATE["collected"].add(rep.nodeid)
    entry = gate.match(_STATE["entries"], rep.nodeid, why)
    _record(rep.nodeid, why, entry is not None)
    if entry is not None:
        _STATE["used"].add(entry["line"])
        _STATE["listed"] += 1
        return
    _STATE["unlisted"] += 1
    _STATE["unlisted_files"].append((rep.nodeid, why))


# A test this platform deselects (-k, --deselect, -m) is a test it does not run, held to
# the list like a skip, with the skip text `deselected` and the platform that runs it in the reason.
def pytest_deselected(items):
    if not _STATE["on"]:
        return
    for item in items:
        _STATE["collected"].add(item.nodeid)
        entry = gate.match(_STATE["entries"], item.nodeid, gate.DESELECTED)
        _record(item.nodeid, gate.DESELECTED, entry is not None)
        if entry is not None:
            _STATE["used"].add(entry["line"])
            _STATE["listed"] += 1
            continue
        _STATE["unlisted"] += 1
        _STATE["unlisted_files"].append((item.nodeid, None))


def _file_of(pattern):
    return pattern.split("::", 1)[0]


def pytest_sessionfinish(session, exitstatus):
    if not _STATE["on"]:
        return
    files = {_file_of(n) for n in _STATE["collected"]}
    stale = [e for e in _STATE["entries"]
             if e["line"] not in _STATE["used"]
             and any(fnmatch.fnmatchcase(f, _file_of(e["subject"])) for f in files)
             and not any(fnmatch.fnmatchcase(n, e["subject"]) for n in _STATE["collected"])]
    for e in stale:
        print(f"\nrelease gate: allowlist entry (line {e['line']}) matches no collected test on "
              f"{_STATE['os']}:{_STATE['device']}: {e['subject']}", file=sys.stderr)
    for nodeid, why in _STATE["unlisted_files"]:
        what = "was deselected" if why is None else "was skipped while it was collected"
        print(f"\nrelease gate: {nodeid} {what} on {_STATE['os']}:{_STATE['device']} without an entry in "
              f"tests/release-gate-skips.txt{'' if why is None else f' ({why})'}", file=sys.stderr)
    if (stale or _STATE["unlisted_files"]) and _STATE["enforce"]:
        session.exitstatus = 1


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not _STATE["on"]:
        return
    terminalreporter.write_line(
        f"release gate on {gate.platform_note(_STATE['os'], _STATE['device'])}: {_STATE['passed']} passed, "
        f"{_STATE['listed']} skipped-listed, {_STATE['unlisted']} skipped-unlisted (failures)")
