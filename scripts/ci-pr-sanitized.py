#!/usr/bin/env python3
"""Measure a time-bounded selection of PR tests under the Linux debug runner."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from _no_device import NO_DEVICE  # noqa: E402  (the one no-device environment, R6.152.8.1)


FLOOR = (
    "tests/test_session_image_refusal.py",
    "tests/test_inkling2_prompt_dev.py",
    "tests/test_muse_auto_toolchoice.py",
)


def select_tests(root, base, head):
    changed = subprocess.check_output(
        ["git", "diff", "--no-renames", "--diff-filter=AM", "--name-only", "-z", base, head, "--"],
        cwd=root,
    )
    tests = []
    for path in map(os.fsdecode, filter(None, changed.split(b"\0"))):
        name = PurePosixPath(path).name
        if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
            tests.append(path)
    floor = [path for path in FLOOR if (root / path).is_file()]
    if not floor:
        raise ValueError("the fixed sanitizer panel is absent from the tested tree")
    selection = [(path, "changed + panel" if path in floor else "changed") for path in tests]
    selection.extend((path, "panel") for path in floor if path not in tests)
    return selection


def run_file(root, path, artifacts, timeout):
    env = os.environ.copy()
    env.update(
        ASAN_OPTIONS="detect_leaks=1",
        UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1",
        LSAN_OPTIONS=f"suppressions={root / 'tests/lsan.supp'}",
        **NO_DEVICE,
        RUNNER_TEST_GPU_OFF="1",
        RUNNER_TEST_TIMEOUT_SCALE="8",
        PYTHONPATH=os.pathsep.join(str(root / p) for p in ("tests", "python/src")),
        SANITIZER_REPORTS_DIR=str(artifacts / "sanitizer-reports"),
    )
    artifacts.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "sanitizer_reports",
         "--junitxml", str(artifacts / "pytest.xml"), "--", path],
        env=env, cwd=root, start_new_session=True,
    ) as child:
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            return None



def junit_counts(path):
    if not path.is_file():
        return {}
    suites = list(ElementTree.parse(path).iter("testsuite"))
    return {key: sum(int(suite.get(key, "0")) for suite in suites)
            for key in ("tests", "skipped", "failures", "errors")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="first parent of the tested PR merge")
    parser.add_argument("--head", default="HEAD", help="tested PR merge for file selection")
    parser.add_argument("--worktree", type=Path, default=Path.cwd(), help="tree to test")
    parser.add_argument("--artifacts", type=Path, default=Path(".build/ci/pr-sanitized"))
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--list", action="store_true", help="show selection without running")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    root = args.worktree.resolve()
    files = select_tests(root, args.base, args.head)
    print("Selected pytest files:", flush=True)
    for path, group in files:
        print(f"  [{group}] {path}", flush=True)
    if args.list:
        return 0

    artifacts = args.artifacts.resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results = []
    for index, (path, group) in enumerate(files):
        file_started = time.monotonic()
        remaining = args.seconds - (file_started - started)
        if remaining <= 0:
            break
        print(f"Sanitized pytest [{group}]: {path} ({remaining:.1f} seconds left)", flush=True)
        file_artifacts = artifacts / str(index + 1)
        status = run_file(root, path, file_artifacts, remaining)
        counts = junit_counts(file_artifacts / "pytest.xml") if status is not None else {}
        results.append({"path": path, "group": group, "exit": status, "seconds": time.monotonic() - file_started,
                        **counts})
        if counts and counts["tests"] == counts["skipped"]:
            print(f"::warning::No selected tests executed in {path}. See its skip reasons.", flush=True)
        if status is None:
            break
    incomplete = [(r["path"], r["group"]) for r in results if r["exit"] is None] + files[len(results):]
    elapsed = time.monotonic() - started
    summary = {"seconds": elapsed, "cap_seconds": args.seconds, "results": results, "incomplete": [{"path": p, "group": g} for p, g in incomplete]}
    (artifacts / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Sanitized PR selection took {elapsed:.2f} seconds", flush=True)
    if incomplete:
        print("::warning::Sanitized PR time cap reached. Dispatch the full CI suite for this revision.", flush=True)
        print("Files without a complete result:", flush=True)
        for path, group in incomplete:
            print(f"  [{group}] {path}", flush=True)
    failures = [r["path"] for r in results if r["exit"] not in (0, None)]
    if failures:
        print("::warning::Sanitized PR pytest or child sanitizer reports failed.", flush=True)
        print("Files with failed pytest or sanitizer results:", *failures, sep="\n  ", flush=True)
    return 1 if failures or incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
