from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

from xyntetik_runner import (
    ManagedRunner,
    RunnerCancelledError,
    RunnerEndpoint,
    RunnerProtocolError,
    RunnerStallError,
    ServerLaunch,
    StartupLease,
    build_server_args,
    model_registry_argument,
    query_system_capabilities,
    spawn_detached,
)
from xyntetik_runner.lease import lease_holder

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_BIN = REPO_ROOT / ("runner.exe" if os.name == "nt" else "runner")
# smallest first: the integration test only needs a model runner will begin
# loading, and the smallest one starts serving soonest; include the tree-root
# test.gguf that `make test-python` builds so the test runs in fresh checkouts
_MODEL_CANDIDATES = list((REPO_ROOT / "models").glob("*.gguf"))
if (REPO_ROOT / "test.gguf").is_file():
    _MODEL_CANDIDATES.append(REPO_ROOT / "test.gguf")
MODELS = sorted(_MODEL_CANDIDATES, key=lambda p: p.stat().st_size)


def free_port() -> int:
    """A port nothing answers on, so health checks fail the way a
    still-loading runner's do."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TypedPackageTests(unittest.TestCase):
    def test_pep561_marker_is_packaged(self):
        self.assertTrue(files("xyntetik_runner").joinpath("py.typed").is_file())


class StartupLeaseTests(unittest.TestCase):
    def test_live_owner_keeps_a_second_claim_from_overwriting_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            first = StartupLease(path)
            second = StartupLease(path)

            self.assertTrue(first.acquire())
            original = (path / "owner.json").read_text(encoding="utf-8")
            self.assertFalse(second.acquire())
            second.release()
            self.assertEqual((path / "owner.json").read_text(encoding="utf-8"), original)
            first.release()
            self.assertFalse(path.exists())

    def test_dead_owner_record_is_reclaimed_without_reaping_a_child(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": 2147483647, "token": "stale"}),
                encoding="utf-8",
            )

            lease = StartupLease(path)

            self.assertTrue(lease.acquire())
            self.assertNotEqual(json.loads((path / "owner.json").read_text())["token"], "stale")
            lease.release()

    def test_release_is_token_safe(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            owner = StartupLease(path)
            non_owner = StartupLease(path)

            self.assertTrue(owner.acquire())
            non_owner.release()

            self.assertTrue(path.exists())

    def test_release_rechecks_the_token_after_moving_the_lease(self):
        # Ownership can change between release's initial read and its rename.
        # The old owner must not delete the replacement it actually moved.
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            owner = StartupLease(path)
            self.assertTrue(owner.acquire())
            original_move = owner._move_aside
            replacement = {
                "owner_pid": os.getpid(),
                "owner_start": owner.owner_start,
                "token": "replacement-owner",
            }

            def replace_then_move(target):
                # Deterministically place a rival in the exact race window
                # after release read owner.token but before it moves the path.
                import shutil
                shutil.rmtree(target)
                target.mkdir()
                (target / "owner.json").write_text(
                    json.dumps(replacement), encoding="utf-8")
                return original_move(target)

            with patch.object(owner, "_move_aside", side_effect=replace_then_move):
                owner.release()

            self.assertTrue(path.exists())
            self.assertEqual(
                json.loads((path / "owner.json").read_text(encoding="utf-8")),
                replacement,
            )

    def test_reused_pid_does_not_block_startup(self):
        # A record naming a LIVE pid (our own) but a start time that does not
        # match that process is a reused PID, not the real owner — the lease
        # must be reclaimable rather than "live" forever (RNR-017).
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": os.getpid(),
                            "owner_start": "definitely-not-the-real-start",
                            "token": "stale"}),
                encoding="utf-8",
            )
            lease = StartupLease(path)
            self.assertTrue(lease.acquire())
            self.assertNotEqual(
                json.loads((path / "owner.json").read_text())["token"], "stale")
            lease.release()

    def test_matching_start_time_still_blocks(self):
        # The same live pid WITH the correct start time is a genuine owner.
        from xyntetik_runner.lease import _process_start_time
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": os.getpid(),
                            "owner_start": _process_start_time(os.getpid()),
                            "token": "held"}),
                encoding="utf-8",
            )
            self.assertFalse(StartupLease(path).acquire())

    def test_start_time_identity_is_not_rendered_for_the_caller(self):
        # `ps -o lstart=` formats an absolute instant in the CALLER's timezone
        # and LC_TIME, so the same live process yields a different string to a
        # supervisor started by launchd (no TZ) than to an interactive shell.
        # _still_owned compares those strings, so a mismatch reads as "the pid
        # was reused" and the live owner's lease is taken away from it - the
        # exact inversion of the guard RNR-017 added.
        from xyntetik_runner.lease import _process_start_time
        if os.name == "nt" or Path("/proc/self/stat").exists():
            self.skipTest("this identity does not come from ps on this platform")
        base = _process_start_time(os.getpid())
        self.assertTrue(base)
        for tz, loc in (("Asia/Tokyo", "C"), ("UTC", "de_DE.UTF-8"),
                        ("America/New_York", "C")):
            saved = {k: os.environ.get(k) for k in ("TZ", "LC_ALL", "LC_TIME")}
            os.environ["TZ"] = tz
            os.environ["LC_ALL"] = loc
            os.environ["LC_TIME"] = loc
            try:
                self.assertEqual(_process_start_time(os.getpid()), base,
                                 f"start identity moved under TZ={tz} LC={loc}")
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_unverifiable_record_is_honoured_only_while_fresh(self):
        # Decided 2026-08-27 (owner): a record whose ownership can be neither
        # proven nor disproven (no owner_start) is honoured within the TTL and
        # taken over past it. Forever-honour resurrected the RNR-017 deadlock
        # on hosts without readable start times; immediate takeover would
        # steal live leases on those same hosts. The file mtime is the
        # silence clock, so a live-but-unverifiable owner keeps its lease by
        # refresh(); a dead one goes silent and ages out.
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": os.getpid(), "token": "legacy"}),
                encoding="utf-8",
            )
            self.assertFalse(StartupLease(path).acquire())   # fresh: honoured
            old = time.time() - 10_000
            os.utime(path, (old, old))                        # silent past TTL
            lease = StartupLease(path)
            self.assertTrue(lease.acquire())                  # aged out
            lease.release()

    def test_a_record_dated_ahead_of_the_clock_is_no_fresher_than_now(self):
        # An mtime ahead of the clock is age 0, not negative: a file can be
        # stamped finer than the clock reads, so a record written this
        # instant can read ahead of it, and a negative age stayed under a
        # TTL of 0 (the C lease's CI flake, 2026-10-31).
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": os.getpid(), "token": "legacy"}),
                encoding="utf-8",
            )
            ahead = time.time() + 1
            os.utime(path, (ahead, ahead))
            saved = os.environ.get("RUNNER_UNVERIFIED_LEASE_TTL")
            os.environ["RUNNER_UNVERIFIED_LEASE_TTL"] = "0"
            try:
                lease = StartupLease(path)
                self.assertTrue(lease.acquire())
                lease.release()
            finally:
                if saved is None:
                    os.environ.pop("RUNNER_UNVERIFIED_LEASE_TTL", None)
                else:
                    os.environ["RUNNER_UNVERIFIED_LEASE_TTL"] = saved

    def test_a_malformed_ttl_falls_back_to_the_default_and_never_escapes_acquire(self):
        # float() of a non-numeric RUNNER_UNVERIFIED_LEASE_TTL raised
        # ValueError out of acquire() (sweep, 2026-11-02). It now reads the
        # value as the C lease does (env_f64: a finite number in [0, 1e12]):
        # anything else is warned about and the default TTL applies.
        for bad in ("soon", "", "nan", "inf", "-5", "1e13"):
            with self.subTest(ttl=bad), tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "runner.lease"
                path.write_text(json.dumps({"owner_pid": os.getpid(), "token": "legacy"}),
                                encoding="utf-8")
                saved = os.environ.get("RUNNER_UNVERIFIED_LEASE_TTL")
                os.environ["RUNNER_UNVERIFIED_LEASE_TTL"] = bad
                try:
                    with contextlib.redirect_stderr(io.StringIO()) as err:
                        self.assertFalse(StartupLease(path).acquire())   # fresh under the default
                    self.assertIn("RUNNER_UNVERIFIED_LEASE_TTL", err.getvalue())
                    old = time.time() - 10_000
                    os.utime(path, (old, old))
                    with contextlib.redirect_stderr(io.StringIO()):
                        lease = StartupLease(path)
                        self.assertTrue(lease.acquire())             # aged out under the default
                    lease.release()
                finally:
                    if saved is None:
                        os.environ.pop("RUNNER_UNVERIFIED_LEASE_TTL", None)
                    else:
                        os.environ["RUNNER_UNVERIFIED_LEASE_TTL"] = saved

    def test_refresh_keeps_an_unverifiable_lease_alive(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            lease = StartupLease(path)
            self.assertTrue(lease.acquire())
            record_path = path / "owner.json"
            data = json.loads(record_path.read_text(encoding="utf-8"))
            data.pop("owner_start", None)                     # simulate host
            data.pop("_path", None)
            record_path.write_text(json.dumps(data), encoding="utf-8")
            old = time.time() - 10_000
            os.utime(record_path, (old, old))
            self.assertTrue(lease.refresh())                  # owner touches
            self.assertFalse(StartupLease(path).acquire())    # fresh again
            lease.release()

    def test_verifiable_ownership_never_ages_out(self):
        # The TTL exists ONLY for the unverifiable case: a provable owner
        # holds its lease regardless of how old the file is.
        from xyntetik_runner.lease import _process_start_time
        start = _process_start_time(os.getpid())
        if start is None:
            self.skipTest("start time unreadable on this host")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "runner.lease"
            path.write_text(
                json.dumps({"owner_pid": os.getpid(), "owner_start": start,
                            "token": "held"}),
                encoding="utf-8",
            )
            old = time.time() - 100_000
            os.utime(path, (old, old))
            self.assertFalse(StartupLease(path).acquire())

    def test_zombie_owner_does_not_keep_the_lease(self):
        # kill(pid, 0) reports a zombie as existing, but it cannot refresh or
        # release anything and must not deadlock every later launch.
        if os.name == "nt":
            self.skipTest("POSIX zombie-state regression")
        from xyntetik_runner.lease import _process_start_time

        child = subprocess.Popen([
            sys.executable, "-c", "import time; time.sleep(0.05)"
        ])
        try:
            start = _process_start_time(child.pid)
            if start is None:
                self.skipTest("child start time unreadable on this host")
            deadline = time.monotonic() + 5
            state = ""
            while time.monotonic() < deadline:
                observed = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(child.pid)],
                    capture_output=True, text=True, timeout=2,
                )
                state = observed.stdout.strip()
                if state.startswith("Z"):
                    break
                time.sleep(0.01)
            self.assertTrue(state.startswith("Z"), f"child state was {state!r}")

            with tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / "runner.lease"
                path.write_text(json.dumps({
                    "owner_pid": child.pid,
                    "owner_start": start,
                    "token": "zombie",
                }), encoding="utf-8")
                lease = StartupLease(path)
                self.assertTrue(lease.acquire())
                lease.release()
        finally:
            child.wait(timeout=5)


class _Response:
    def __init__(self, lines=(), payload=None):
        self._lines = list(lines)
        self._body = json.dumps(payload or {}).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self):
        return self._body


class EndpointTests(unittest.TestCase):
    def test_explicit_zero_timeout_is_not_replaced_by_the_default(self):
        seen = []
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            timeout=600,
            opener=lambda request, timeout: (
                seen.append(timeout) or _Response(payload={"ok": True})
            ),
        )

        self.assertEqual(endpoint.get_json("/health", timeout=0), {"ok": True})
        self.assertEqual(seen, [0])

    def test_pre_cancelled_stream_never_opens_request(self):
        cancelled = threading.Event()
        cancelled.set()
        opened = []
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda *args, **kwargs: opened.append(True))

        with self.assertRaises(RunnerCancelledError):
            endpoint.stream_chat({"messages": []}, cancel_event=cancelled)

        self.assertEqual(opened, [])

    def test_stream_cancellation_preserves_partial_and_closes_response(self):
        cancelled = threading.Event()
        response = _Response([
            b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"ignored"},"finish_reason":"stop"}]}\n',
        ])
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080", opener=lambda *args, **kwargs: response)

        with self.assertRaises(RunnerCancelledError) as caught:
            endpoint.stream_chat(
                {"messages": []}, cancel_event=cancelled,
                on_delta=lambda piece: cancelled.set())

        self.assertEqual(caught.exception.partial, "partial")

    def test_stream_cancellation_interrupts_a_blocked_read(self):
        """Cancellation must wake a caller even when the SSE iterator has no
        line to yield; otherwise the event is not observed until the server's
        multi-minute first-byte timeout."""
        class BlockingResponse(_Response):
            def __init__(self):
                super().__init__()
                self.reading = threading.Event()
                self.released = threading.Event()

            def __iter__(self):
                self.reading.set()
                self.released.wait(5)
                return iter(())

            def close(self):
                self.released.set()

        cancelled = threading.Event()
        response = BlockingResponse()
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080", opener=lambda *args, **kwargs: response)
        caught = []

        def consume():
            try:
                endpoint.stream_chat({"messages": []}, cancel_event=cancelled)
            except Exception as error:  # asserted below, across the thread
                caught.append(error)

        worker = threading.Thread(target=consume)
        worker.start()
        self.assertTrue(response.reading.wait(1))
        cancelled.set()
        worker.join(0.5)
        self.addCleanup(response.released.set)
        self.addCleanup(worker.join, 5)

        self.assertFalse(worker.is_alive(), "cancel left the SSE read blocked")
        self.assertEqual(len(caught), 1)
        self.assertIsInstance(caught[0], RunnerCancelledError)

    def test_capabilities_are_runner_identified_and_expose_context(self):
        seen = {}

        def open_request(request, *, timeout):
            seen["timeout"] = timeout
            return _Response(payload={
                "object": "runner.capabilities",
                "context": 6144,
                "features": {"json_schema": True},
            })

        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=open_request,
        )

        self.assertEqual(endpoint.context_size(), 6144)
        self.assertIsNone(endpoint.version())
        self.assertTrue(endpoint.healthy())
        self.assertEqual(seen["timeout"], 2.0)

    def test_capabilities_expose_the_running_build(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response(payload={
                "object": "runner.capabilities",
                "version": "1.0.2",
            }),
        )

        self.assertEqual(endpoint.version(), "1.0.2")

    def test_stream_collects_content_and_requires_terminal_marker(self):
        lines = [
            b'data: {"choices":[{"delta":{"content":"hel"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n',
        ]
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080", opener=lambda request, timeout: _Response(lines)
        )
        seen = []

        result = endpoint.stream_chat({"messages": []}, on_delta=seen.append)

        self.assertEqual(result.text, "hello")
        self.assertEqual(seen, ["hel", "lo"])
        self.assertEqual(result.finish_reason, "stop")

    def test_stream_assembles_fragmented_tool_calls(self):
        # id+name arrive first, then arguments stream in pieces across chunks —
        # the client must assemble them by index (RNR-016).
        lines = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
            b'"function":{"name":"get_weather","arguments":"{\\"ci"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            b'"function":{"arguments":"ty\\":\\"Paris\\"}"}}]}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
        ]
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080", opener=lambda request, timeout: _Response(lines)
        )

        result = endpoint.stream_chat({"messages": []})

        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(len(result.tool_calls), 1)
        call = result.tool_calls[0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.name, "get_weather")
        self.assertEqual(json.loads(call.arguments), {"city": "Paris"})

    def test_stream_assembles_multiple_parallel_tool_calls(self):
        lines = [
            b'data: {"choices":[{"delta":{"tool_calls":['
            b'{"index":0,"id":"a","function":{"name":"f","arguments":"{}"}},'
            b'{"index":1,"id":"b","function":{"name":"g","arguments":"{}"}}]}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
        ]
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080", opener=lambda request, timeout: _Response(lines)
        )

        result = endpoint.stream_chat({"messages": []})

        self.assertEqual([c.name for c in result.tool_calls], ["f", "g"])
        self.assertEqual([c.id for c in result.tool_calls], ["a", "b"])

    def test_stream_rejects_malformed_tool_call_fragments_with_partial(self):
        malformed = (
            '"not-a-list"',
            '["not-an-object"]',
            '[{"index":-1,"function":{}}]',
            '[{"index":"0","function":{}}]',
            '[{"index":0,"id":7,"function":{}}]',
            '[{"index":0,"function":"not-an-object"}]',
            '[{"index":0,"function":{"name":7}}]',
            '[{"index":0,"function":{"arguments":{}}}]',
        )
        for fragments in malformed:
            lines = [
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
                ('data: {"choices":[{"delta":{"tool_calls":' + fragments
                 + '}}]}\n').encode(),
            ]
            endpoint = RunnerEndpoint(
                "http://127.0.0.1:8080",
                opener=lambda request, timeout, lines=lines: _Response(lines),
            )
            with self.subTest(fragments=fragments):
                with self.assertRaises(RunnerProtocolError) as caught:
                    endpoint.stream_chat({"messages": []})
                self.assertEqual(caught.exception.partial, "partial")

    def test_stream_rejects_non_string_finish_reason_with_partial(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n',
                b'data: {"choices":[{"delta":{},"finish_reason":7}]}\n',
            ]),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "partial")

    def test_stream_rejects_premature_eof_with_partial_text(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
            ]),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "partial")

    def test_prefill_silence_does_not_trip_a_tight_stall_window(self):
        # Decided 2026-08-27 (owner): Runner emits the role-only delta BEFORE
        # prefill, so a long prompt's legitimate silence sits between the
        # first frame and the first content frame. That gap is governed by
        # the generous first-byte window; the stall window starts at content.
        class SlowPrefill(_Response):
            def __iter__(self):
                def gen():
                    yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
                    time.sleep(0.25)               # "prefill"
                    yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                    yield b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n'
                    yield b"data: [DONE]\n"
                return gen()
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: SlowPrefill())
        result = endpoint.stream_chat({"messages": []}, stall_seconds=0.05)
        self.assertEqual(result.text, "hi")

    def test_stall_window_governs_once_content_has_flowed(self):
        class MidStreamStall(_Response):
            def __iter__(self):
                def gen():
                    yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n'
                    time.sleep(0.25)               # silence AFTER content
                    yield b'data: {"choices":[{"delta":{"content":"b"}}]}\n'
                return gen()
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: MidStreamStall())
        with self.assertRaises(RunnerStallError) as caught:
            endpoint.stream_chat({"messages": []}, stall_seconds=0.05)
        self.assertEqual(caught.exception.partial, "a")

    def test_socket_timeout_is_a_stall_with_partial_text(self):
        class StallingResponse(_Response):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
                raise socket.timeout("stalled")

        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: StallingResponse(),
        )

        with self.assertRaises(RunnerStallError) as caught:
            endpoint.stream_chat({"messages": []}, stall_seconds=3)

        self.assertEqual(caught.exception.partial, "partial")

    def test_stall_message_reports_measured_idle_time_not_the_window(self):
        """The old message asserted "no bytes for N seconds" using the
        configured window, a number nothing had measured. A stall report has
        to state how long the stream was actually silent."""
        class StallingResponse(_Response):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
                time.sleep(0.2)
                raise socket.timeout("stalled")

        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: StallingResponse(),
        )

        with self.assertRaises(RunnerStallError) as caught:
            endpoint.stream_chat({"messages": []}, stall_seconds=0.1)

        message = str(caught.exception)
        match = re.search(
            r"no stream data for ([0-9.]+)s \(stall window 0\.1s\)", message
        )
        self.assertIsNotNone(match, message)
        # The measured figure, not an exact one: sleep(0.2) guarantees at
        # least 0.2s of silence, but CI schedulers overshoot it (macOS
        # runners measured 0.3s). What the old bug reported was the 0.1s
        # window itself; any genuinely measured value clears 0.15 and stays
        # far under the seconds a wall-clock-vs-monotonic mixup would show.
        idle = float(match.group(1))
        self.assertGreaterEqual(idle, 0.15)
        self.assertLess(idle, 2.0)

    def test_a_gap_between_events_is_a_stall_even_when_bytes_resume(self):
        """A real inactivity watchdog fires on the gap itself. urllib's
        per-socket-operation timeout does not see one that ends on its own."""
        class SlowResponse(_Response):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"before"}}]}\n'
                time.sleep(0.3)
                yield b'data: {"choices":[{"delta":{"content":"after"},"finish_reason":"stop"}]}\n'

        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: SlowResponse(),
        )

        with self.assertRaises(RunnerStallError) as caught:
            endpoint.stream_chat({"messages": []}, stall_seconds=0.1)

        self.assertEqual(caught.exception.partial, "before")

    def test_malformed_json_frame_raises_with_the_partial_response(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"good"}}]}\n',
                b'data: {"choices":[{"delta":{"con\n',
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
            ]),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "good")

    def test_invalid_utf8_frame_is_not_silently_replaced(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"good"}}]}\n',
                b'data: {"choices":[{"delta":{"content":"\xff"},'
                b'"finish_reason":"stop"}]}\n',
            ]),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "good")

    def test_chunk_without_choices_raises_instead_of_completing_the_stream(self):
        """The dangerous shape: a corrupt frame skipped, then a later
        finish_reason marks a truncated stream "finished"."""
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"good"}}]}\n',
                b'data: {"object":"chat.completion.chunk"}\n',
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
                b'data: [DONE]\n',
            ]),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "good")

    def test_usage_only_tail_chunk_is_not_malformed(self):
        """stream_options.include_usage makes runner send one chunk with an
        empty choices array. That is the contract, not corruption."""
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n',
                b'data: {"choices":[],"usage":{"total_tokens":7}}\n',
                b'data: [DONE]\n',
            ]),
        )

        self.assertEqual(endpoint.stream_chat({"messages": []}).text, "hi")

    def test_non_data_sse_lines_are_still_ignored(self):
        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: _Response([
                b": keep-alive\n",
                b"\n",
                b"event: ping\n",
                b"id: 4\n",
                b"retry: 1000\n",
                b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n',
                b"data: [DONE]\n",
            ]),
        )

        self.assertEqual(endpoint.stream_chat({"messages": []}).text, "hi")

    def test_a_non_http_squatter_reads_as_unhealthy_rather_than_raising(self):
        """The port a runner is expected on can be held by something that is
        not an HTTP server at all. http.client raises HTTPException there, and
        that is neither OSError nor RuntimeError, so it escaped healthy() and
        out of ManagedRunner.start() instead of reading as "not a runner"."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)

        def greet_and_hang_up():
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                connection.sendall(b"SSH-2.0-OpenSSH_9.0\r\n")

        server = threading.Thread(target=greet_and_hang_up, daemon=True)
        server.start()
        self.addCleanup(server.join, 5)

        endpoint = RunnerEndpoint(f"http://127.0.0.1:{listener.getsockname()[1]}")

        self.assertFalse(endpoint.healthy(timeout=5))

    def test_a_truncated_stream_body_raises_a_protocol_error_with_partial(self):
        """http.client reports a body cut short mid-chunk as IncompleteRead.
        It carries the same meaning as a malformed frame — the answer has a
        hole in it — so it must arrive as RunnerProtocolError with the text
        received so far, not as a raw http.client exception."""
        class TruncatedResponse(_Response):
            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n'
                raise http.client.IncompleteRead(b"data: {\"cho")

        endpoint = RunnerEndpoint(
            "http://127.0.0.1:8080",
            opener=lambda request, timeout: TruncatedResponse(),
        )

        with self.assertRaises(RunnerProtocolError) as caught:
            endpoint.stream_chat({"messages": []})

        self.assertEqual(caught.exception.partial, "partial")


class _PrivateStateRoot(unittest.TestCase):
    """A ManagedRunner takes the startup lease under the Runner's state root
    by default; these tests keep that root private."""

    def setUp(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        env = patch.dict(os.environ, {"HOME": root, "APPDATA": root})
        env.start()
        self.addCleanup(env.stop)
        self.leases = (Path(root) / "xyntetik" / "runner" / "leases" if os.name == "nt"
                       else Path(root) / ".xyntetik" / "runner" / "leases")


class _AnsweringChild:
    pid = 3003

    def __init__(self):
        self.running = True

    def poll(self):
        return None if self.running else 0

    def terminate(self):
        self.running = False

    def kill(self):
        self.running = False

    def wait(self, timeout=None):
        return 0


class _AnsweringEndpoint:
    def capabilities(self, timeout=2):
        return {"object": "runner.capabilities", "pid": 3003}


class ManagedRunnerLeaseTests(_PrivateStateRoot):
    """R4.12.24: the lease the tray and the Suite take, taken here too, so
    arbitration between launchers on one port is two-sided."""

    def _managed(self, spawned, **kw):
        return ManagedRunner(
            ServerLaunch("runner", "model.gguf", 8090),
            spawn=lambda args: spawned.append(args) or _AnsweringChild(),
            endpoint_factory=lambda url: _AnsweringEndpoint(),
            **kw,
        )

    def test_start_takes_the_lease_and_stop_releases_it(self):
        spawned = []
        managed = self._managed(spawned)
        self.assertTrue(managed.start(timeout=0.1, interval=0.01))
        path = self.leases / "runner-8090.pid"
        self.assertEqual(lease_holder(path), os.getpid())
        managed.stop()
        self.assertFalse(path.exists())

    def test_a_held_lease_refuses_the_start_without_spawning(self):
        other = StartupLease(self.leases / "runner-8090.pid")
        self.assertTrue(other.acquire())
        spawned = []
        managed = self._managed(spawned)
        self.assertFalse(managed.start(timeout=0.1, interval=0.01))
        self.assertEqual(spawned, [])
        self.assertEqual(managed.lease_holder, os.getpid())
        other.release()
        self.assertTrue(managed.start(timeout=0.1, interval=0.01))
        self.assertIsNone(managed.lease_holder)
        managed.stop()

    def test_the_lease_can_be_declined(self):
        other = StartupLease(self.leases / "runner-8090.pid")
        self.assertTrue(other.acquire())
        self.addCleanup(other.release)
        spawned = []
        managed = self._managed(spawned, lease=False)
        self.assertTrue(managed.start(timeout=0.1, interval=0.01))
        managed.stop()


class ManagedRunnerOwnershipTests(_PrivateStateRoot):
    def test_start_refuses_a_healthy_runner_owned_by_another_process(self):
        """A listener that was already on the requested port must not certify
        the newly spawned child. Otherwise the child can lose bind(), die, and
        leave this wrapper routing requests to somebody else's model."""
        class Process:
            pid = 2002

            def __init__(self):
                self.running = True

            def poll(self):
                return None if self.running else 1

            def terminate(self):
                self.running = False

            def wait(self, timeout=None):
                return 1

        class Endpoint:
            def capabilities(self, timeout=2):
                return {"object": "runner.capabilities", "pid": 1001}

            def healthy(self, timeout=2):
                return True

        process = Process()
        managed = ManagedRunner(
            ServerLaunch("runner", "model.gguf", 8090),
            spawn=lambda args: process,
            endpoint_factory=lambda url: Endpoint(),
        )

        self.assertFalse(managed.start(timeout=0.03, interval=0.01))
        self.assertFalse(process.running)
        self.assertIsNone(managed.process)

    def test_failed_start_leaves_no_child_process_behind(self):
        """A False start must not hand the caller an orphan. The child here
        never answers, exactly like a runner still loading weights when the
        health deadline expires."""
        spawned = []

        def spawn(args):
            process = spawn_detached(
                [sys.executable, "-c", "import time; time.sleep(120)"]
            )
            spawned.append(process)
            return process

        managed = ManagedRunner(
            ServerLaunch("runner", "model.gguf", free_port()), spawn=spawn
        )

        self.assertFalse(managed.start(timeout=0.3, interval=0.05))

        self.assertIsNotNone(spawned[0].poll(), "start() orphaned its child")
        self.assertIsNone(managed.process)
        self.assertFalse(managed.alive())

    @unittest.skipUnless(
        RUNNER_BIN.exists() and MODELS, "needs a built runner and a model"
    )
    def test_failed_start_leaves_no_runner_serve_process(self):
        """The reported failure, with the real binary: a runner that cannot
        become answerable in time must not survive holding memory."""
        launch = ServerLaunch(
            executable=RUNNER_BIN,
            model=MODELS[0],
            port=free_port(),
            gpu="off",
        )
        spawned = []

        def spawn(args):
            process = spawn_detached(args, cwd=RUNNER_BIN.parent)
            spawned.append(process)
            return process

        managed = ManagedRunner(launch, spawn=spawn)

        # timeout=0 expires the health deadline deterministically, before this
        # runner can answer — the same path a slow-loading model takes, without
        # racing a load that happens to be fast on this box
        self.assertFalse(managed.start(timeout=0.0, interval=0.1))

        self.assertIsNotNone(
            spawned[0].poll(), "a runner --serve process outlived a failed start()"
        )
        self.assertIsNone(managed.process)
        self.assertFalse(managed.alive())


class LaunchTests(_PrivateStateRoot):
    def test_default_spawn_preserves_caller_relative_paths(self):
        args = [str(Path("bin") / "runner"), "-m",
                str(Path("models") / "model.gguf")]

        with patch("xyntetik_runner.process.spawn_detached") as spawn:
            ManagedRunner._default_spawn(args)

        spawn.assert_called_once_with(args)

    def test_system_capabilities_are_parsed_from_runner_binary(self):
        seen = []

        class Completed:
            stdout = json.dumps({
                "os": "windows",
                "arch": "x86_64",
                "cpu_cores": 8,
                "ram_bytes": 16 * 1024**3,
                "gpu": {"backend": "cuda", "name": "RTX", "vram_bytes": 8 * 1024**3},
                "quants": ["Q4_K"],
                "gpu_quants": ["Q4_K"],
            })

        caps = query_system_capabilities(
            "runner.exe", run=lambda args, **kwargs: seen.append((args, kwargs)) or Completed()
        )

        self.assertEqual(caps["gpu"]["backend"], "cuda")
        self.assertEqual(seen[0][0], ["runner.exe", "--caps"])

    def test_registry_argument_is_stable_and_rejects_reserved_names(self):
        self.assertEqual(
            model_registry_argument({"worker": "C:/models/w.gguf", "planner": "C:/models/p.gguf"}),
            "planner=C:/models/p.gguf,worker=C:/models/w.gguf",
        )
        with self.assertRaises(ValueError):
            model_registry_argument({"bad,name": "model.gguf"})
        # match the native limits: reject what the server would truncate/drop
        with self.assertRaises(ValueError):
            model_registry_argument({"n" * 64: "model.gguf"})        # name too long
        with self.assertRaises(ValueError):
            model_registry_argument({"m": "p" * 1024})               # path too long
        with self.assertRaises(ValueError):
            model_registry_argument({f"m{i}": "x.gguf" for i in range(17)})  # too many
        # aggregate spec must also fit the server's tmp[4096] (RNP-4): a dozen
        # near-max entries pass every per-entry limit but overflow the joined
        # string, which the server would drop.
        with self.assertRaises(ValueError):
            model_registry_argument(
                {f"m{i}": "p" * 1000 for i in range(12)})

    def test_registry_argument_applies_native_limits_to_utf8_bytes(self):
        # The C server measures argv with strlen(), so a multibyte value that
        # fits by Python character count can still overflow the native field.
        with self.assertRaises(ValueError):
            model_registry_argument({"å" * 32: "model.gguf"})
        with self.assertRaises(ValueError):
            model_registry_argument({"m": "å" * 512})
        with self.assertRaises(ValueError):
            model_registry_argument({f"m{i}": "å" * 500 for i in range(5)})

    def test_server_args_use_runner_owned_fit_and_parent_lifetime(self):
        launch = ServerLaunch(
            executable="runner.exe",
            model="model.gguf",
            port=8090,
            reserve_pct=55,
            threads=6,
            parent_pid=1234,
        )

        args = build_server_args(launch)

        self.assertEqual(args[:2], ["runner.exe", "--serve"])
        self.assertNotIn("--no-tray", args)   # R25.1: the flag is gone; Runner refuses it
        self.assertEqual(args[args.index("-c") + 1], "0")
        self.assertEqual(args[args.index("--reserve") + 1], "55")
        self.assertEqual(args[args.index("--parent-pid") + 1], "1234")

    def test_managed_runner_waits_for_readiness_and_stops_owned_child(self):
        class Process:
            pid = 2002

            def __init__(self):
                self.running = True
                self.terminated = False

            def poll(self):
                return None if self.running else 0

            def terminate(self):
                self.terminated = True
                self.running = False

            def wait(self, timeout=None):
                return 0

        class Endpoint:
            def capabilities(self, timeout=2):
                return {"object": "runner.capabilities", "pid": 2002}

        process = Process()
        seen = []
        managed = ManagedRunner(
            ServerLaunch("runner.exe", "model.gguf", 8090),
            spawn=lambda args: seen.append(args) or process,
            endpoint_factory=lambda url: Endpoint(),
        )

        self.assertTrue(managed.start(timeout=0.1, interval=0.01))
        self.assertIn("--parent-pid", seen[0])
        managed.stop()
        self.assertTrue(process.terminated)


if __name__ == "__main__":
    unittest.main()
