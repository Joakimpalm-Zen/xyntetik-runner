"""DSpark is opt-in, target-exact and refuses incompatible companions."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from dspark_tiny import make

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("dspark")
    target = d / "inkling.gguf"
    subprocess.run([sys.executable, str(ROOT / "tests/inkling2_tiny.py"), str(target),
                    "--dense", "q8_0", "--verify"], check=True)
    return target, make(d / "draft.gguf"), make(d / "bad-vocab.gguf", vocab_mismatch=True), make(d / "bad-tap.gguf", bad_tap=True)


def run(runner_bin, target, *args, **extra):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("RUNNER_INKLING2_", "RUNNER_SPEC_", "RUNNER_TEST_DSPARK_"))}
    env.update(RUNNER_SPEC_PROF="1", **extra)
    return subprocess.run([str(runner_bin), "-m", str(target), "--gpu", "off", *args],
                          cwd=ROOT, env=env, capture_output=True, timeout=180)


def generation_args(n=256):
    return ["-c", "320", "-b", "16", "-t", "2", "--temp", "0", "--repeat-penalty", "1",
            "--ignore-eos", "-p", "test context for DSpark", "-n", str(n)]


def test_greedy_bytes_same_with_and_without_breaker(runner_bin, pair):
    target, draft, *_ = pair
    args = generation_args()
    solo = run(runner_bin, target, *args)
    assert solo.returncode == 0, solo.stderr
    assert b"dspark-prof:" not in solo.stderr
    for off in ("1", "0"):
        spec = run(runner_bin, target, *args, "--draft", str(draft), "--draft-required",
                   RUNNER_TEST_DSPARK_BREAKER_OFF=off)
        assert spec.returncode == 0, spec.stderr
        assert spec.stdout == solo.stdout
        summary = re.search(rb"dspark-prof: .*rounds=(\d+) drafted=(\d+) accepted=(\d+)"
                            rb" pauses=(\d+) probes=(\d+) solos=(\d+)", spec.stderr)
        assert summary, spec.stderr
        rounds, drafted, accepted, pauses, probes, solos = map(int, summary.groups())
        assert rounds > 0 and drafted == 7 * rounds and accepted <= drafted
        if off == "1":
            assert pauses == probes == 0
        else:
            assert solos >= 8


@pytest.mark.parametrize("which,reason", [(2, b"vocabulary mismatch"), (3, b"DSpark dflash companion")])
def test_bad_companion_refused(runner_bin, pair, which, reason):
    r = run(runner_bin, pair[0], *generation_args(16), "--draft", str(pair[which]), "--draft-required")
    assert r.returncode != 0 and reason in r.stderr


@pytest.mark.parametrize("args,reason", [
    (["--draft-k", "4"], b"DSpark"),
    (["--temp", "0.5"], b"greedy --temp 0"),
    (["--json"], b"DSpark"),
])
def test_unsupported_combinations_refused(runner_bin, pair, args, reason):
    r = run(runner_bin, pair[0], *generation_args(16), "--draft", str(pair[1]), *args)
    assert r.returncode != 0 and reason in r.stderr


def test_fit_charges_companion(runner_bin, pair):
    target, draft, *_ = pair
    args = ["--info", "fit", "--format", "json", "-c", "320", "-b", "16"]
    base = run(runner_bin, target, *args)
    spec = run(runner_bin, target, *args, "--draft", str(draft))
    assert base.returncode == spec.returncode == 0, (base.stderr, spec.stderr)
    b, s = json.loads(base.stdout), json.loads(spec.stdout)
    assert "dspark_host_bytes" not in b["detail"]["inkling2_loop"]
    assert s["detail"]["inkling2_loop"]["dspark_host_bytes"] >= draft.stat().st_size
    assert s["detail"]["inkling2_loop"]["dspark_device_reservation_bytes"] > 0
