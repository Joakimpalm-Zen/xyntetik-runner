"""A RUNNER_* variable no source reads is named once and ignored (R6.162).

`RUNNER_GPU=off` was set beside `--gpu off` in four places for months; nothing
read it, and Runner said nothing. Worse, every RUNNER_ name outside the inert
set counted as a switch, so a name nothing reads still changed the route
identity (the key of every persisted row) and entered a training record.

Now the names a source reads are compiled in (src/runner_switches.h, written
by scripts/capability-inventory.py, whose check keeps it current). Any other
RUNNER_ variable prints one warning at startup and is ignored: it changes no
output and no route identity. A training record leaves it out
(tests/test_train.py) and an older record naming one still replays
(tests/test_train_replay.py).
"""
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import RunnerServer  # noqa: E402

MADE_UP = "RUNNER_NOT_A_SWITCH_R6162"


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_") and not k.startswith("XR_")}
    env.update(extra)
    return env


def _warning(name):
    return f"warning: {name} is not a Runner switch; ignored"


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("unknown-switch") / "model.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(path)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    return path


def _generate(runner_bin, model, env):
    return subprocess.run([str(runner_bin), "-m", str(model), "-p", "the cat", "-n", "8", "--temp", "0",
                           "--gpu", "off", "-t", "2"], cwd=ROOT, env=env, capture_output=True, text=True,
                          errors="replace", timeout=120)


def test_a_name_no_source_reads_is_named_once_and_changes_nothing(runner_bin, model):
    clean = _generate(runner_bin, model, _clean_env())
    named = _generate(runner_bin, model, _clean_env(**{MADE_UP: "1", "RUNNER_GPU": "off"}))
    assert clean.returncode == named.returncode == 0, clean.stderr + named.stderr
    for name in (MADE_UP, "RUNNER_GPU"):
        assert named.stderr.count(_warning(name)) == 1, named.stderr
    assert "is not a Runner switch" not in clean.stderr, clean.stderr
    assert named.stdout == clean.stdout


def test_the_warning_prints_the_name_through_the_safe_printer(runner_bin):
    """The name is the caller's string: a control byte in it never reaches the terminal raw."""
    hostile = "RUNNER_NOT_A_SWITCH\x1b[31mR6162"
    p = subprocess.run([str(runner_bin), "--version"], cwd=ROOT, env=_clean_env(**{hostile: "1"}),
                       capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert b"\x1b" not in p.stderr, p.stderr
    assert p.stderr.count(b"warning: RUNNER_NOT_A_SWITCH") == 1 and b"[31mR6162 is not a Runner switch" in p.stderr, \
        p.stderr


def _read_names():
    text = (ROOT / "src" / "runner_switches.h").read_text(encoding="utf-8")
    names = re.findall(r'^\s*"(RUNNER_[A-Z0-9_]+)",$', text, re.M)
    assert len(names) > 100, len(names)   # a pattern that matched nothing would pass below vacuously
    return names


def _inert_names():
    src = (ROOT / "src" / "compat.c").read_text(encoding="utf-8")
    i = src.index("RUNNER_SWITCH_INERT[] = {")
    names = re.findall(r'"(RUNNER_[A-Z0-9_]+)"', src[i:src.index("};", i)])
    assert "RUNNER_OS" in names and "RUNNER_EXE" in names, names
    return names


def test_no_name_runner_knows_is_warned(runner_bin):
    """Every name a source reads, and every inert one (the test harness's, a CI runner's), set at once: not
    one is named. `--version` returns before anything else reads them; the warning runs before it."""
    env = _clean_env(**{n: "0" for n in _read_names() + _inert_names()}, **{MADE_UP: "1"})
    p = subprocess.run([str(runner_bin), "--version"], cwd=ROOT, env=env, capture_output=True, text=True,
                       errors="replace", timeout=60)
    assert p.returncode == 0, p.stderr
    warned = re.findall(r"warning: (RUNNER_[A-Z0-9_]+) is not a Runner switch; ignored", p.stderr)
    assert warned == [MADE_UP], warned   # the made-up name is the live control


def test_sanitized_suite_binary_override_does_not_warn(runner_bin):
    # The sanitized suite's recursive make exports this binary selection.
    p = subprocess.run([str(runner_bin), "--help"], cwd=ROOT,
                       env=_clean_env(RUNNER_COPY_FROM="runner-debug"),
                       capture_output=True, timeout=60)
    assert p.returncode == 0 and p.stdout.startswith(b"usage:"), p
    assert p.stderr == b"", p.stderr


def _client_names():
    """Every RUNNER_ name a client reads, by a scan of their sources (the Python package and the TypeScript
    client), plus every one the manual or the README tells a user to export beside a running server (the
    Codex setup's env_key)."""
    names = set()
    for d in (ROOT / "python" / "src", ROOT / "clients" / "typescript" / "src"):
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".ts", ".mjs", ".js"):
                names |= set(re.findall(r"\b(RUNNER_[A-Z0-9_]+)\b", p.read_text(encoding="utf-8")))
    for doc in ("MANUAL.md", "README.md"):
        names |= set(re.findall(r"\bexport (RUNNER_[A-Z0-9_]+)=", (ROOT / doc).read_text(encoding="utf-8")))
    return names


def test_a_name_a_client_reads_is_not_warned(runner_bin):
    """The Python client reads RUNNER_UNVERIFIED_LEASE_TTL (MANUAL's environment table), and the manual's
    Codex setup exports RUNNER_API_KEY before starting the server: a runner started in that environment
    must not call them ignored. A made-up name beside them still warns."""
    names = _client_names()
    # the scans found what they exist for (a pattern that matched nothing would pass vacuously)
    assert {"RUNNER_UNVERIFIED_LEASE_TTL", "RUNNER_API_KEY"} <= names, names
    env = _clean_env(**{n: "5" for n in names}, **{MADE_UP: "1"})
    p = subprocess.run([str(runner_bin), "--version"], cwd=ROOT, env=env, capture_output=True, text=True,
                       errors="replace", timeout=60)
    assert p.returncode == 0, p.stderr
    warned = re.findall(r"warning: (RUNNER_[A-Z0-9_]+) is not a Runner switch; ignored", p.stderr)
    assert warned == [MADE_UP], warned


def _preamble_snapshot(runner_bin, model, snaps, env):
    """The automatic preamble snapshot's file name, which carries the route identity of the rows it holds
    (tests/test_kv_snapshots.py)."""
    system = "you are a careful assistant. facts: the cat is grey; the dog is brown; the owl is white; " \
             "the key is under the mat; the lamp is on the desk; the book is on the shelf."
    with RunnerServer(runner_bin, model, ctx=512, env=env, extra_args=[
            "--gpu", "off", "-t", "2", "--chat-template", "chatml",
            "--kv-snapshots", str(snaps), "--kv-snapshots-auto", "32"]) as srv:
        import json
        import urllib.request
        req = urllib.request.Request(srv.base_url + "/v1/chat/completions", data=json.dumps({
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": "List the files."}],
            "max_tokens": 4, "temperature": 0}).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            assert r.status == 200
        import time
        for _ in range(200):
            kv = sorted(p.name for p in snaps.glob("pre-*.kv") if p.is_file())
            if kv and all((snaps / (k + ".json")).exists() for k in kv):
                return kv
            time.sleep(0.1)
    raise AssertionError(f"no preamble snapshot in {snaps}: {list(snaps.iterdir()) if snaps.exists() else []}")


def test_a_name_no_source_reads_leaves_the_route_identity(runner_bin, model, tmp_path):
    clean = _preamble_snapshot(runner_bin, model, tmp_path / "clean", _clean_env())
    named = _preamble_snapshot(runner_bin, model, tmp_path / "named", _clean_env(**{MADE_UP: "1"}))
    assert named == clean, (clean, named)
    # the live control: a switch a source reads (the schema compiler's member order) is part of the identity
    switch = _preamble_snapshot(runner_bin, model, tmp_path / "switch", _clean_env(RUNNER_SCHEMA_ORDERED="1"))
    assert switch != clean, (clean, switch)
