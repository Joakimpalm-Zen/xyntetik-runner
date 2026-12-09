from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

_RECORD = "owner.json"


class StartupLease:
    """Token-owned process lease with atomic claims and stale-owner recovery."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.owner_pid = os.getpid()
        self.owner_start = _process_start_time(self.owner_pid)
        self.token = uuid.uuid4().hex

    def acquire(self) -> bool:
        """Claim the lease, or return False while its recorded owner is alive."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(8):
            claim = self._prepare_claim()
            try:
                try:
                    claim.rename(self.path)
                    return True
                except (FileExistsError, OSError):
                    if not self.path.exists():
                        continue
                    record = self._read_record(self.path)
                    if _still_owned(record):
                        return False
                    stale = self._move_aside(self.path)
                    if stale is not None:
                        # between judging the record stale and moving it, a
                        # rival may have reclaimed and re-claimed: only delete
                        # the exact record we judged; put a fresh one back
                        moved = self._read_record(stale)
                        if moved.get("token") != record.get("token"):
                            try:
                                stale.rename(self.path)
                            except OSError:
                                pass  # a third claim landed; leave theirs be
                            continue
                        _remove_tree(stale)
            finally:
                _remove_tree(claim)
        return False

    def refresh(self) -> bool:
        """Touch the lease so an UNVERIFIABLE ownership claim stays fresh.

        Owners on hosts where process start times are readable never need
        this: their ownership is proven directly and does not age. On hosts
        where it is not, calling refresh() at any cadence shorter than the
        TTL keeps the lease honoured; a crashed owner stops refreshing and
        ages out, which is the whole point of the window."""
        record = self._read_record(self.path)
        if record.get("token") != self.token:
            return False
        source = record.get("_path")
        try:
            os.utime(source if source else self.path, None)
            return True
        except OSError:
            return False

    def release(self) -> None:
        """Release only when the current record still carries this token."""
        record = self._read_record(self.path)
        if record.get("token") != self.token:
            return
        stale = self._move_aside(self.path)
        if stale is not None:
            moved = self._read_record(stale)
            if moved.get("token") != self.token:
                # The path changed after the read above. Put back the record
                # we actually moved if nobody else has already claimed the
                # canonical path; it belongs to another owner, not to us.
                try:
                    stale.rename(self.path)
                except OSError:
                    pass
                return
            _remove_tree(stale)

    def _prepare_claim(self) -> Path:
        claim = self.path.with_name(f".{self.path.name}.{self.token}.claim")
        _remove_tree(claim)
        claim.mkdir()
        (claim / _RECORD).write_text(json.dumps({
            "owner_pid": self.owner_pid,
            "owner_start": self.owner_start,
            "token": self.token,
            "created": time.time(),
        }), encoding="utf-8")
        return claim

    def _read_record(self, path: Path) -> dict[str, Any]:
        try:
            source = path / _RECORD if path.is_dir() else path
            data = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                # the record remembers where it was read from so the
                # unverified-ownership TTL can use the file's mtime as its
                # silence clock without a second path argument everywhere
                data["_path"] = str(source)
                return data
            return {}
        except (OSError, ValueError):
            return {}

    def _move_aside(self, path: Path) -> Path | None:
        stale = path.with_name(f".{path.name}.{uuid.uuid4().hex}.stale")
        try:
            path.rename(stale)
            return stale
        except OSError:
            return None


def lease_holder(path: Path) -> int | None:
    """The pid a lease's record names as its owner, if any."""
    return _record_owner_pid(StartupLease(Path(path))._read_record(Path(path)))


# How long an UNVERIFIABLE claim of ownership stays honoured. Applies only
# when the start-time check cannot run (record has no owner_start, or the
# host cannot read process start times): a fresh unverifiable lease is
# honoured, a silent one ages out. Verifiable ownership never expires — the
# start-time comparison is the authority whenever it is available. Owners on
# unverifiable hosts keep their lease alive past the window by calling
# StartupLease.refresh(); the window is deliberately long enough that any
# reasonable refresh cadence (or a re-launch supervisor) beats it.
UNVERIFIED_LEASE_TTL_SECONDS = 900.0


def _unverified_ttl() -> float:
    """RUNNER_UNVERIFIED_LEASE_TTL as the engine's lease read it before R25.1
    removed that side: a finite number of seconds in [0, 1e12], else a
    warning and the default. A bare float() raised ValueError out of acquire() on a
    value like "soon", and took "nan" (never fresh) or "inf" (fresh for ever)
    as given."""
    raw = os.environ.get("RUNNER_UNVERIFIED_LEASE_TTL")
    if raw is None:
        return UNVERIFIED_LEASE_TTL_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and 0.0 <= value <= 1e12):
        print(f"warning: RUNNER_UNVERIFIED_LEASE_TTL='{raw}' is not a finite number in "
              f"[0, 1e+12]; using {UNVERIFIED_LEASE_TTL_SECONDS:g}", file=sys.stderr)
        return UNVERIFIED_LEASE_TTL_SECONDS
    return value


def _unverified_still_fresh(record: dict[str, Any]) -> bool:
    """Bounded-age fallback when ownership can be neither proven nor
    disproven. Decided 2026-08-27 (owner): the previous behaviour honoured
    such records forever, which resurrects the RNR-017 deadlock on hosts
    without readable process start times; immediate takeover instead would
    steal live leases on those same hosts. The middle path: the file's mtime
    is the silence clock — deadlocks self-heal after the window, and theft
    requires the owner to also have been silent that long."""
    path = record.get("_path")
    if path is None:
        return False
    try:
        age = time.time() - Path(path).stat().st_mtime
    except OSError:
        return False  # cannot even read the clock: do not honour blindly
    ttl = _unverified_ttl()
    # an mtime ahead of the clock is age 0, not negative (a file can be
    # stamped finer than the clock reads; a negative age stayed under a TTL
    # of 0)
    return max(age, 0.0) < ttl


def _still_owned(record: dict[str, Any]) -> bool:
    """True only if the record's owner process is genuinely still running.

    Comparing the PID alone is not enough: after an unclean exit the OS can
    reuse that PID for an unrelated process, which would keep the lease "live"
    forever and block startup (RNR-017). So when the record carries the owner's
    process start time, it must also match the live process's start time; a
    mismatch means the PID was reused and the lease is stale. When the
    comparison cannot run at all, ownership is honoured only within a bounded
    age — see _unverified_still_fresh.
    """
    owner_pid = _record_owner_pid(record)
    if owner_pid is None or not _process_alive(owner_pid):
        return False
    rec_start = record.get("owner_start")
    if rec_start is None:
        return _unverified_still_fresh(record)
    live_start = _process_start_time(owner_pid)
    if live_start is None:
        return _unverified_still_fresh(record)
    return str(live_start) == str(rec_start)  # differ => PID reused => not the owner


def _process_start_time(pid: int) -> str | None:
    """A stable per-process start identity, or None if it cannot be read.

    Combined with the PID this distinguishes an original owner from an unrelated
    process that later inherited the same PID.
    """
    if os.name == "nt":
        try:
            kernel32 = ctypes.WinDLL(  # type: ignore[attr-defined]
                "kernel32", use_last_error=True
            )
            kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFO
            if not handle:
                return None
            try:
                creation = ctypes.c_ulonglong(0)
                exit_t = ctypes.c_ulonglong(0)
                kern_t = ctypes.c_ulonglong(0)
                user_t = ctypes.c_ulonglong(0)
                ok = kernel32.GetProcessTimes(
                    ctypes.c_void_p(handle), ctypes.byref(creation),
                    ctypes.byref(exit_t), ctypes.byref(kern_t), ctypes.byref(user_t))
                return str(creation.value) if ok else None
            finally:
                kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                kernel32.CloseHandle(ctypes.c_void_p(handle))
        except OSError:
            return None
    # Linux: field 22 of /proc/<pid>/stat is starttime (clock ticks since boot).
    # The comm field (2) may contain spaces and parens, so split after the last
    # ')': the remaining fields start at field 3 (state), making starttime
    # index 19.
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
        rparen = data.rfind(b")")
        if rparen >= 0:
            fields = data[rparen + 2:].split()
            return fields[19].decode()
    except (OSError, IndexError, ValueError):
        pass
    # macOS / BSD: no /proc — ask ps for the start timestamp (second precision,
    # which together with the PID is enough to catch reuse).
    # LC_ALL and TZ are pinned because `lstart` is a RENDERING of an absolute
    # instant, not the instant itself: the same live process reads as
    # "Thu Aug 27 07:10:48 2026" to a launchd-started supervisor with no TZ set
    # and "Thu Aug 27 09:10:48 2026" to an interactive shell in Europe, or
    # "Do. 27 Aug. ..." under a German LC_TIME. _still_owned compares those
    # strings, so an unpinned rendering reads as "the pid was reused" and the
    # LIVE owner's lease is moved aside and claimed - the exact inversion of
    # the guard this identity exists to be.
    try:
        env = dict(os.environ, LC_ALL="C", TZ="UTC")
        env.pop("LC_TIME", None)
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5, env=env)
        stamp = out.stdout.strip()
        return stamp or None
    except (OSError, subprocess.SubprocessError):
        return None


def _record_owner_pid(record: dict[str, Any]) -> int | None:
    # ``clu_pid`` accepts records written by the former Clu-local lease during
    # migration; Runner owns no other part of that legacy schema.
    value = record.get("owner_pid", record.get("clu_pid"))
    if value is None:
        return None
    try:
        pid = int(value)
    except (TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def _process_state(pid: int) -> str | None:
    """Return the POSIX process state, when the host exposes one."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
        rparen = data.rfind(b")")
        if rparen >= 0:
            fields = data[rparen + 2:].split()
            return fields[0].decode() if fields else None
    except (OSError, UnicodeError):
        pass
    try:
        env = dict(os.environ, LC_ALL="C")
        env.pop("LC_TIME", None)
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5, env=env)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _process_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except PermissionError:
            pass  # exists, owned by someone else; still reject a zombie
        except OSError:
            return False
        state = _process_state(pid)
        return not (state and state.startswith("Z"))

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if handle:
        try:
            exit_code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(
                ctypes.c_void_p(handle), ctypes.byref(exit_code))
            return not ok or exit_code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    return bool(ctypes.get_last_error() == 5)  # type: ignore[attr-defined]


def _remove_tree(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        pass
