#!/usr/bin/env python3
"""The release gate's skip allowlist (R6.152.8, R6.152.6).

Under the release gate a skip is a FAILURE unless the committed allowlist,
tests/release-gate-skips.txt, names it for this platform with its reason. A skip
nobody argued for in a diff is how a test ran nowhere for months (R6.152 found
84 root pytest ids and 17 C gate lines skipped in every environment it read).

The allowlist holds one entry a line; blank lines and lines starting with '#'
are comments:

    <kind> | <where> | <subject> | <skip text> | <reason>

  kind       `pytest` (a root pytest case) or `c` (a C gate's skip line)
  where      comma-separated platforms the skip is allowed on: an OS (`linux`,
             `darwin`, `win32`) with an optional device after a colon
             (`linux:cuda`, `darwin:metal`, `win32:none`), the device being what
             `runner --caps` reports as gpu.backend (`none` without one)
  subject    pytest: the node id (a file skipped while it is collected: the
             file's path); c: the make-echoed command the line came under
             (normalised, see c_norm); matched with fnmatch, so `*` is any run
             of characters and a parameter's `[` is written `[[]`
  skip text  pytest: the skip's own message, or `deselected` for a test this
             platform's run deselects (-k, --deselect, -m), whose reason then
             names the release platform that runs it (`runs on OS:device`);
             c: the skip line (normalised). An entry matches on the subject AND
             this text, so a new case in a listed file that skips for another
             reason is not covered.
  reason     starts with `platform:` (the skip is what this platform is) or
             `design:` (the case cannot apply here by construction), then why;
             a C entry on every release platform names, after a `;`, the
             test-<name> file or command that does run the arm

Checks:
  the list     (--check-list, and tests/test_release_gate_skips.py): every
               entry parses, and no pytest subject is skipped on every release
               platform (RELEASE_PLATFORMS): a test no release platform runs is
               not a test, so it cannot be listed into the gate.
  root pytest  RUNNER_RELEASE_GATE=1 (tests/release_gate_plugin.py): an
               unlisted skip fails with its own skip reason (a file skipped
               while it is collected and a deselected test too), an entry for this
               platform matching no collected test of a file it collected
               fails, and the summary prints passed, skipped-listed and
               skipped-unlisted, and whether this platform is a release one.
  C gates      `python3 scripts/release_gate_skips.py --c-log LOG`: every skip
               line of a make log, keyed by its command; the same rules. A log
               that shows a failed step (make's `***` line, a pytest failure or
               error, a step's nonzero exit) fails too: it is no gate record.
  the OS       linux, darwin or win32 from sys.platform; any other (MSYS2's
               "msys", Cygwin's "cygwin") is an error, as an unreadable runner is.

Building or refreshing a platform's entries: a gated make stops at its first
failing step, so the collection pass runs the gate in its record mode, which
judges and counts the same way and fails nothing:

    RUNNER_RELEASE_GATE=record RUNNER_RELEASE_GATE_RECORD=$PWD/skips.jsonl \
        make -k STRICT=1 test 2>&1 | tee make.log
    python3 scripts/release_gate_skips.py --c-log make.log

Every skips.jsonl line with "listed": false, and every C line the second
command names, is a skip to argue for here (platform: or design:) or to remove
at its cause; an environment gap is never listed.
"""
import argparse
import fnmatch
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "tests" / "release-gate-skips.txt"
KINDS = ("pytest", "c")
OSES = ("linux", "darwin", "win32")
DEVICES = ("cuda", "metal", "none")
REASON_KINDS = ("platform:", "design:")
# the platforms the release checklist runs the gate on: a run elsewhere (a
# Linux box without a card) states that it is not the gate, whatever it skips
RELEASE_PLATFORMS = ("linux:cuda", "win32:cuda", "darwin:metal")
# the skip text of a deselection (-k, --deselect): listed like a skip, and its reason names the release
# platform that does run the test (`runs on OS:device`), never one of the entry's own
DESELECTED = "deselected"


class AllowlistError(ValueError):
    pass


def parse(text, source="tests/release-gate-skips.txt"):
    """The entries, as dicts {kind, where, subject, text, reason, line};
    raises AllowlistError naming the line of any malformed entry."""
    entries = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) != 5:
            raise AllowlistError(f"{source}:{n}: an entry is `kind | where | subject | skip text | reason`, "
                                 f"got {raw!r}")
        kind, where, subject, text, reason = parts
        if kind not in KINDS:
            raise AllowlistError(f"{source}:{n}: kind {kind!r} is not one of {', '.join(KINDS)}")
        places = [w.strip() for w in where.split(",") if w.strip()]
        if not places:
            raise AllowlistError(f"{source}:{n}: no platform named")
        for w in places:
            os_, _, dev = w.partition(":")
            if os_ not in OSES or (dev and dev not in DEVICES):
                raise AllowlistError(f"{source}:{n}: platform {w!r} is not an OS ({', '.join(OSES)}) "
                                     f"or OS:device ({', '.join(DEVICES)})")
        if not subject or not text:
            raise AllowlistError(f"{source}:{n}: an empty subject or skip text")
        if not reason.startswith(REASON_KINDS) or not reason.split(":", 1)[1].strip():
            raise AllowlistError(f"{source}:{n}: the reason starts with platform: or design: and says why")
        if text == DESELECTED:
            runs = re.search(r"\bruns on (\S+:\S+?)[.;,)]?(\s|$)", reason)
            if not runs or runs.group(1) not in RELEASE_PLATFORMS or runs.group(1) in places:
                raise AllowlistError(f"{source}:{n}: a deselection's reason names the release platform that "
                                     f"runs the test (`runs on OS:device`, one of {', '.join(RELEASE_PLATFORMS)}, "
                                     f"not the entry's own)")
        # a C skip on every release platform is a design entry for one file or case, and it names the
        # file or command that does run the arm (`test-<name> ... run`), or the arm may run nowhere
        everywhere = all(any(w == rp or w == rp.partition(":")[0] for w in places) for rp in RELEASE_PLATFORMS)
        if kind == "c" and everywhere and not (re.search(r"\btest-[\w.*-]+", reason.split(";", 1)[-1])
                                               and re.search(r"\bruns?\b", reason)):
            raise AllowlistError(f"{source}:{n}: a C entry on every release platform names where its arm runs "
                                 f"(the test-<name> file or command that runs it), after the reason's `;`")
        entries.append({"kind": kind, "where": places, "subject": subject, "text": text, "reason": reason,
                        "line": n})
    return entries


def load(path=ALLOWLIST):
    return parse(pathlib.Path(path).read_text(encoding="utf-8"), str(path))


class PlatformUnreadable(RuntimeError):
    """The gate cannot say which platform it runs on, so it cannot say which entries are this
    platform's: an error, never a platform it guessed."""


class PlatformUnknown(PlatformUnreadable):
    """sys.platform names an OS the gate does not know."""


class RunnerUnreadable(PlatformUnreadable):
    """The runner the platform is read from could not say which device it has."""


def platform_os():
    """linux, darwin or win32. Any other sys.platform is an error: MSYS2's /usr/bin/python3 says
    "msys" and Cygwin's "cygwin" on a Windows host, and read as linux they held a Windows host's
    skips to linux:cuda's entries (R6.152.8, from an independent review)."""
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform in ("darwin", "win32"):
        return sys.platform
    raise PlatformUnknown(f"sys.platform {sys.platform!r} is no OS this gate knows (linux, darwin, win32): "
                          "run it with the platform's own Python (on Windows, not MSYS2's or Cygwin's)")


def platform_device(runner=None):
    """gpu.backend from `runner --caps`. "none" only when the binary itself reports no device
    (`"gpu": null`). A runner that does not exist, cannot be run, exits non-zero, or whose --caps is
    not JSON naming a known backend raises RunnerUnreadable: graded "none", a CUDA host's skips were
    held to no entry of its own (R6.152.8, a relative `--runner ./runner`: pathlib dropped the `./`,
    so subprocess searched PATH for `runner`, and the OSError read as no device)."""
    if runner:
        # resolved against the caller's directory, not ROOT (the run's cwd), and never left to a
        # PATH search
        exe = os.path.abspath(runner)
    else:
        exe = str(ROOT / ("runner.exe" if sys.platform == "win32" else "runner"))
    if not os.path.isfile(exe):
        raise RunnerUnreadable(f"{runner or exe}: no runner binary there to read the device from")
    try:
        p = subprocess.run([exe, "--caps"], cwd=ROOT, capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RunnerUnreadable(f"{exe} --caps could not be run: {e}") from e
    if p.returncode != 0:
        raise RunnerUnreadable(f"{exe} --caps exited {p.returncode}: "
                               f"{p.stderr.decode(errors='replace').strip()[-300:]}")
    try:
        caps = json.loads(p.stdout)
    except ValueError as e:
        raise RunnerUnreadable(f"{exe} --caps printed no JSON: {p.stdout[:120]!r}") from e
    gpu = caps.get("gpu") if isinstance(caps, dict) else None
    if not isinstance(caps, dict) or "gpu" not in caps:
        raise RunnerUnreadable(f"{exe} --caps names no gpu field")
    if gpu is None:
        return "none"
    backend = gpu.get("backend") if isinstance(gpu, dict) else None
    if backend not in DEVICES or backend == "none":
        raise RunnerUnreadable(f"{exe} --caps names a device this gate does not know: {gpu!r}")
    return backend


def applies(entry, os_, device):
    for w in entry["where"]:
        o, _, d = w.partition(":")
        if o == os_ and (not d or d == device):
            return True
    return False


def for_platform(entries, kind, os_, device):
    return [e for e in entries if e["kind"] == kind and applies(e, os_, device)]


def match(entries, subject, text):
    """The first entry whose subject and skip text both match, or None."""
    for e in entries:
        if fnmatch.fnmatchcase(subject, e["subject"]) and fnmatch.fnmatchcase(text, e["text"]):
            return e
    return None


def skipped_everywhere(entries):
    """pytest subjects the list skips on every release platform: (subject,
    text, [lines]). Entries are joined by their exact subject; a subject that
    no release platform runs is not a test."""
    by = {}
    for e in entries:
        if e["kind"] != "pytest":
            continue
        cover = by.setdefault(e["subject"], {"plats": set(), "lines": []})
        cover["lines"].append(e["line"])
        for rp in RELEASE_PLATFORMS:
            o, _, d = rp.partition(":")
            if applies(e, o, d):
                cover["plats"].add(rp)
    return [(s, v["lines"]) for s, v in by.items() if v["plats"] == set(RELEASE_PLATFORMS)]


def check_list(entries):
    return [f"the list skips {s} on every release platform ({', '.join(RELEASE_PLATFORMS)}), "
            f"lines {lines}: a test no release platform runs is not a test"
            for s, lines in skipped_everywhere(entries)]


def platform_note(os_, device):
    key = f"{os_}:{device}"
    return (f"{key} (a release platform)" if key in RELEASE_PLATFORMS
            else f"{key}, NOT a release platform: this run is not the release gate")


# ---------------------------------------------------------------- C gate logs

# a skip as a status: the word skip, skipped or SKIP (not "skips", which a pass
# line may say of what a plan leaves out), on a line that is not a pass line or
# the gate harness's own record
_SKIP = re.compile(r"\b(?:skip|skipped|SKIP|SKIPPED)\b")
_NOT_A_SKIP = re.compile(r"^\s*(?:ok\b|GATE_RECIPE\b)")
# pytest's own summary and -ra lines: its skips are the pytest hook's to judge
# and its failure output, the hook's own words among it ("release gate: skipped on ...")
_PYTEST_LINE = re.compile(r"\b\d+ skipped\b|^SKIPPED \[|^(?:FAILED|ERROR) \S|^E\s|^release gate")
# a step that failed, in the log the C check reads (R6.152.8, from an independent review): make's own `***` line (not
# a `-` recipe's, which make ignores by design), ci-run.py's status line with a nonzero exit or a
# timeout, and pytest's failed and errored tests, its usage errors, crashes, interrupted runs and
# failing summaries. The skip scan above leaves these to the pytest hook; this check does not, since
# a run whose C lines were all listed passed it even when test-python failed after them.
_FAILED = re.compile(
    r"^\S*make(?:\.exe)?(?:\[\d+\])?: \*\*\* (?!.*\(ignored\)\s*$)"
    r"|^[\w.-]+: \d+(?:\.\d+)?s, exit (?:-?[1-9]\d*|[^\d,-]\S*), timeout="
    r"|^[\w.-]+: \d+(?:\.\d+)?s, exit \S+, timeout=True\s*$"
    r"|^(?:FAILED|ERROR) \S|^ERROR: |^INTERNALERROR>|^Interrupted: "
    r"|\b[1-9]\d* (?:failed|errors?)\b.*\bin \d+(?:\.\d+)?s\b")
_BUILD = re.compile(r"\.build[/\\][0-9]+[/\\]")
_EXE = re.compile(r"\.exe\b")
# a make-echoed test command: env assignments, then a ./test-* program
_COMMAND = re.compile(r"^(?:[A-Z_][A-Z0-9_]*=\S*\s+)*\./\S*test-[\w.-]+")


def c_norm(text):
    """One spelling of a command or a line on every platform: the build
    directory's hash and the .exe suffix go, backslashes become slashes, runs
    of spaces become one."""
    text = _BUILD.sub(".build/*/", text.replace("\\", "/"))
    text = _EXE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def c_skips(log_text):
    """(command, line) for every skip line of a make log: the last
    make-echoed test command above it and the line, both normalised. A line
    before any command keys under `?`."""
    command = "?"
    out = []
    for raw in log_text.splitlines():
        line = raw.rstrip()
        if _COMMAND.match(line) and not line.startswith(" "):
            command = c_norm(line)
            continue
        if _SKIP.search(line) and not _NOT_A_SKIP.search(line) and not _PYTEST_LINE.search(line):
            out.append((command, c_norm(line)))
    return out


def c_failures(log_text):
    """The lines of a make log that show a step failed (_FAILED), as they stand."""
    return [line.strip() for line in log_text.splitlines() if _FAILED.search(line.strip())]


def check_c_log(log_text, entries, os_, device):
    """The failures: lines showing a failed step, unlisted skip lines, and entries
    for this platform that matched no line. Empty when the gate passes."""
    mine = for_platform(entries, "c", os_, device)
    used = set()
    problems = [f"the log shows a failed step, so this run is no gate record: {line}"
                for line in c_failures(log_text)]
    for command, line in c_skips(log_text):
        e = match(mine, command, line)
        if e is None:
            problems.append(f"skip line with no allowlist entry for {os_}:{device}: {command} => {line}")
        else:
            used.add(e["line"])
    for e in mine:
        if e["line"] not in used:
            problems.append(f"allowlist entry (line {e['line']}) matched no skip line on {os_}:{device}: "
                            f"{e['subject']} => {e['text']}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description="the release gate's check of C gate skip lines")
    ap.add_argument("--c-log", help="a make log of the C gates (test-gates-core and the like)")
    ap.add_argument("--check-list", action="store_true", help="check the list alone: format, and no test "
                    "skipped on every release platform")
    ap.add_argument("--runner", help="the runner binary whose --caps names the device (default ./runner)")
    ap.add_argument("--allowlist", default=str(ALLOWLIST))
    args = ap.parse_args(argv)
    entries = load(args.allowlist)
    problems = check_list(entries)
    if args.c_log:
        try:
            os_, device = platform_os(), platform_device(args.runner)
        except PlatformUnreadable as e:
            print(f"release gate: ERROR: {e}", file=sys.stderr)
            return 2
        text = pathlib.Path(args.c_log).read_text(encoding="utf-8", errors="replace")
        problems += check_c_log(text, entries, os_, device)
        skips = c_skips(text)
        mine = for_platform(entries, "c", os_, device)
        listed = sum(match(mine, c, l) is not None for c, l in skips)
        print(f"release gate (C) on {platform_note(os_, device)}: {len(skips)} skip line(s), "
              f"{listed} listed, {len(skips) - listed} unlisted")
    elif not args.check_list:
        ap.error("give --c-log LOG or --check-list")
    for p in problems:
        print(f"release gate: {p}", file=sys.stderr)
    print(f"release gate: {len(entries)} list entries, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
