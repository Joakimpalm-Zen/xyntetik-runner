"""A run refused by its own argument check must not leave a tray behind.

The tray is detached on purpose, so one raised by a process that then exits
outlives it and holds the executable open against the next relink -- a
failure this project has already fixed once from a different direction
(aa359e2). `main.c` says as much beside the call: "a two-second process
should not leave a menu-bar icon behind it". It was doing exactly that,
because the raise sat above `-s 0`, the yarn-factor conflicts and the
unknown-`--chat-template` check, all of which refuse a serve or interactive
run after it.

Observable through the instance registry, which a raised tray registers
itself in: point HOME (APPDATA on Windows) at an empty directory, run a
refused interactive invocation on a terminal, and no tray may appear.

On Linux (R18.15) the raise also needs a desktop session: a session bus, a
display and a tray host on that bus. The cases run inside a private one (a
dbus-daemon of their own and the fake tray host tests/test_tray_linux.c
--hold-watcher, as tests/test_tray_not_raised_without_console.py does), so
the desktop's own bus is never touched, and a raised tray is seen through
the icon-dump seam: with XYNTETIK_TRAY_ICON_DUMP set it writes its glyphs
and exits before it would register. A control in the same session runs an
interactive invocation that is not refused (its model then fails to load,
after the raise) and must see a tray, so a session that stopped raising
fails the test instead of passing it vacuously.

Skips where it cannot mean anything: no tray backend on the platform, no
dbus-daemon or test-tray-linux helper on Linux, and no pty (the raise is
gated on a terminal).
"""

import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAY_PLATFORMS = ("darwin", "win32", "linux")
LINUX = sys.platform.startswith("linux")


@pytest.fixture(scope="module")
def desktop():
    """Linux: a private desktop session (a bus of its own, a display named, a
    fake tray host on the bus), as the environment variables a raise reads.
    Elsewhere: nothing to add."""
    if not LINUX:
        yield {}
        return
    helper = ROOT / "test-tray-linux"
    if not shutil.which("dbus-daemon") or not helper.exists():
        pytest.skip("needs dbus-daemon and the test-tray-linux helper (make test-tray-linux)")
    # an abstract socket: no filesystem path, so no sockaddr_un length limit
    bus = subprocess.Popen(["dbus-daemon", "--session", "--nofork",
                            f"--address=unix:abstract=/xyntetik-runner-tray-test/refusal-{os.getpid()}",
                            "--print-address=1"], stdout=subprocess.PIPE, text=True)
    holder = None
    try:
        addr = bus.stdout.readline().strip()
        assert addr, "the private bus printed no address"
        session = {"DBUS_SESSION_BUS_ADDRESS": addr, "DISPLAY": ":424242"}
        env = {k: v for k, v in os.environ.items()
               if k not in ("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY")}
        env.update(session)
        holder = subprocess.Popen([str(helper), "--hold-watcher"], env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        assert holder.stdout.readline().strip() == "ready", "the fake tray host did not start"
        yield session
    finally:
        if holder:
            holder.stdin.close()
            holder.wait(timeout=15)
        bus.terminate()
        bus.wait(timeout=15)


@pytest.fixture
def registry(tmp_path, desktop):
    """An empty instance registry, so nothing pre-existing hides a spawn; on
    Linux also the private desktop session and an empty icon-dump directory."""
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), APPDATA=str(home))
    inner = "xyntetik/runner/instances" if sys.platform == "win32" \
        else ".xyntetik/runner/instances"
    icons = None
    if LINUX:
        for k in ("DBUS_SESSION_BUS_ADDRESS", "DISPLAY", "WAYLAND_DISPLAY"):
            env.pop(k, None)
        run = tmp_path / "run"
        run.mkdir()
        icons = tmp_path / "icons"
        icons.mkdir()
        env.update(desktop, XDG_CONFIG_HOME=str(tmp_path / "config"), XDG_RUNTIME_DIR=str(run),
                   XYNTETIK_TRAY_ICON_DUMP=str(icons))
    return env, home / inner, icons


def _dumped(icons):
    return sorted(p.name for p in icons.glob("tray-*.png")) if icons and icons.is_dir() else []


def _trays(instances_dir):
    if not instances_dir.is_dir():
        return []
    out = []
    for p in instances_dir.glob("*.json"):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if rec.get("mode") == "tray":
            out.append(rec)
    return out


# One refusal from every check a serve or interactive run passes after the
# mode guard and before the model loads: the prompt file, the serving
# configuration (receipts, adapters), the rewrite flags and the eval
# requirement. (The seed's refusal stood here until seed 0 was accepted.)
REFUSALS = [
    (["-i", "-f", "no-such-prompt.txt"], b"cannot read no-such-prompt.txt"),
    (["--serve", "--receipts-keep", "3"], b"--record-keep keeps the newest receipts and needs --serve --record DIR"),
    (["--serve", "--adapter", "a=a.gguf", "--lora", "a.gguf"], b"--adapter and --lora are exclusive"),
    (["--serve", "--merge-allow-erased"], b"--merge-allow-erased requires --rewrite OUT --merge-lora"),
    (["--serve", "--require-eval", "fidelity"], b"--require-eval fidelity"),
]


def _on_a_terminal(argv, env):
    """Runs argv with a pty as its terminal; returns (exit status, output)."""
    import pty
    pid, fd = pty.fork()
    if pid == 0:                      # child: the pty IS its terminal
        os.execve(argv[0], argv, env)
        os._exit(127)
    output = b""
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            output += chunk
    finally:
        os.close(fd)
        _, status = os.waitpid(pid, 0)
    return status, output


def _needs_a_tray_and_a_pty():
    if not sys.platform.startswith(TRAY_PLATFORMS):
        pytest.skip("no tray backend on this platform (the call compiles out)")
    try:
        import pty  # noqa: F401
    except ImportError:
        pytest.skip("no pty module; the raise is gated on a terminal")


EXPECTED_ICONS = ["tray-idle.png", "tray-loaded.png", "tray-running.png"]


def _wait_for_a_tray(instances, icons, *, expect_all=False, wait=3):
    # a spawn is detached and registers itself (or, on Linux here, dumps its
    # glyphs) asynchronously; give it room to appear rather than racing it.
    # The icon dump writes the three PNGs one after another, so the positive
    # control waits for the full set rather than returning mid-dump.
    deadline = time.time() + wait
    while time.time() < deadline:
        trays = _trays(instances)
        dumped = _dumped(icons)
        if trays or (dumped == EXPECTED_ICONS if expect_all else bool(dumped)):
            return trays, dumped
        time.sleep(0.05)
    return _trays(instances), _dumped(icons)


@pytest.mark.skipif(not LINUX, reason="the control runs in the private desktop session Linux's cases use")
def test_the_session_raises_a_tray_for_a_run_that_is_not_refused(runner_bin, registry, tmp_path):
    """Control: the same session and seam see the tray an accepted run raises
    (the run passes every argument check, raises, then fails to load its
    model), so the cases below cannot pass for want of a tray that could rise."""
    _needs_a_tray_and_a_pty()
    env, instances, icons = registry
    # a GGUF header with no keys and no tensors: it passes the reads before the
    # raise, and the load after it refuses the file (no architecture)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(64))
    status, output = _on_a_terminal([str(runner_bin), "-m", str(model), "-i", "--gpu", "off"], env)
    assert status != 0, "a model that is not one was supposed to fail its load"
    _, dumped = _wait_for_a_tray(instances, icons, expect_all=True, wait=5)
    assert dumped == EXPECTED_ICONS, (
        "an accepted interactive run in a desktop session raised no tray: the "
        "cases below would pass blind (%r; output %r)" % (dumped, output[-300:]))


@pytest.mark.parametrize("args,refusal", REFUSALS, ids=[" ".join(a) for a, _ in REFUSALS])
def test_an_argument_refusal_raises_no_tray(runner_bin, registry, tmp_path, args, refusal):
    _needs_a_tray_and_a_pty()
    env, instances, icons = registry
    model = tmp_path / "m.gguf"
    model.write_bytes(b"not a model")

    # each is refused AFTER the mode guard, and -i or --serve makes it a
    # session the tray would otherwise follow
    status, output = _on_a_terminal([str(runner_bin), "-m", str(model), *args], env)

    assert status != 0, "the run was supposed to be refused"
    assert refusal in output, output[-400:]

    found, dumped = _wait_for_a_tray(instances, icons)
    for rec in found:                 # never leave one behind on a failure
        pid_ = rec.get("pid")
        if isinstance(pid_, int) and pid_ > 0:
            try:
                os.kill(pid_, 15)
            except OSError:
                pass
    assert not found and not dumped, (
        "a refused run raised %d tray process(es)%s; the raise is above an "
        "argument check again" % (len(found), " (it dumped %s)" % ", ".join(dumped) if dumped else ""))
