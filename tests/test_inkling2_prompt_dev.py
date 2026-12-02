"""R4.48.47 stage A: the resident prompt (the decode step's program at T positions) on a CUDA host.

The fit charges the resident prompt's program, at the widest width that fits beside every weight on the device: the
chunk's (-b), then halved while it stays at least 64. A prompt buffer never takes a weight off the device: the
placement is decided without it, and when no width fits the prompt keeps today's route. --info fit names the width
and its bytes ('dev prompt'). TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1 keeps today's route.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

CTX = 512


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("ink2prompt")
    return _write(d / "tiny.gguf", _kvs(), _tensors())


def _env(**extra):
    e = dict(os.environ, RUNNER_INKLING2_CUDA="1")
    e.pop("RUNNER_INKLING2_ROUTE", None)
    for k in ("RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV", "RUNNER_INKLING2_CUDA_TEST_FREE",
              "RUNNER_INKLING2_CUDA_TEST_PROMPT_T", "RUNNER_INKLING2_CUDA_TEST_LOGITS_G"):
        e.pop(k, None)
    e.update(extra)
    return e


def _fit(runner_bin, model, batch, *, ctx=CTX, **extra):
    out = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(ctx), "-b", str(batch),
                          "--kv", "q8", "--info", "fit"], capture_output=True, encoding="utf-8", errors="replace",
                         env=_env(**extra), timeout=600).stdout
    if "CUDA route:" not in out:
        pytest.skip("no CUDA device here: the device fit is a CUDA host's")
    terms = {}
    for k in ("dev weights", "dev buffers", "dev logits", "dev small", "dev slots", "dev kept", "non-weight"):
        m = re.search(re.escape(k) + r"\s+[0-9.]+ GiB \((\d+) bytes", out)
        assert m, (k, out)
        terms[k] = int(m.group(1))
    m = re.search(r"dev prompt\s+[0-9.]+ GiB \((\d+) bytes: the resident prompt's program at T (\d+);", out)
    terms["prompt"] = (int(m.group(1)), int(m.group(2))) if m else None
    n = re.search(r"dev prompt\s+none \(([^)]*)\)", out)
    terms["prompt none"] = n.group(1) if n else None
    terms["whole"] = "CUDA route: every weight on the device" in out
    return terms, out


def test_the_fit_charges_the_resident_prompt_at_the_chunk(runner_bin, tiny):
    """Condition 1: --info fit names the program's width (the chunk's, -b 8) and its bytes, counted in non-weight;
    the TEST-ONLY switch takes the term away and says so, and nothing else in the fit moves."""
    on, out = _fit(runner_bin, tiny, 8)
    assert on["prompt"] and on["prompt"][1] == 8 and on["prompt"][0] > 0, out
    off, out_off = _fit(runner_bin, tiny, 8, RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV="1")
    assert off["prompt"] is None and off["prompt none"] == "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1", out_off
    assert on["non-weight"] - off["non-weight"] == on["prompt"][0], (on, off)
    for k in ("dev weights", "dev small", "dev slots", "dev kept"):
        assert on[k] == off[k], (k, on, off)
    capped, out_c = _fit(runner_bin, tiny, 8, RUNNER_INKLING2_CUDA_TEST_PROMPT_T="4")   # the TEST-ONLY width cap
    assert capped["prompt"] and capped["prompt"][1] == 4 and capped["prompt"][0] < on["prompt"][0], out_c


def test_a_prompt_buffer_never_takes_a_weight_off_the_device(runner_bin, tiny):
    """The weights-first rule: with the room between the program's bytes at 256 and at 128 positions, the fit picks
    128; with room for none (even 64), the prompt keeps today's route. In both, every weight stays on the device and
    the weights' bytes do not move."""
    full, out = _fit(runner_bin, tiny, 256)
    assert full["prompt"] and full["prompt"][1] == 256 and full["whole"], out
    base = full["dev weights"] + full["dev small"] + full["dev slots"] + full["dev kept"]
    between, out_b = _fit(runner_bin, tiny, 256, RUNNER_INKLING2_CUDA_TEST_FREE=str(base + full["prompt"][0] - 1))
    assert between["prompt"] and between["prompt"][1] == 128 and between["prompt"][0] < full["prompt"][0], out_b
    assert between["whole"] and between["dev weights"] == full["dev weights"], out_b
    none, out_n = _fit(runner_bin, tiny, 256, RUNNER_INKLING2_CUDA_TEST_FREE=str(base + 1))
    assert none["prompt"] is None and none["prompt none"] and "fits beside every weight" in none["prompt none"], out_n
    assert none["whole"] and none["dev weights"] == full["dev weights"], out_n
    # and LIVE, by tensor list (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_PLACEMENT): the loads at 128 and at none hold the
    # very views today's route holds, and the load line says which width or why none
    lists = {}
    for name, extra in (("off", {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV": "1"}),
                        ("between", {"RUNNER_INKLING2_CUDA_TEST_FREE": str(base + full["prompt"][0] - 1)}),
                        ("none", {"RUNNER_INKLING2_CUDA_TEST_FREE": str(base + 1)})):
        pl = tiny.parent / f"place-{name}.txt"
        r = subprocess.run([str(runner_bin), "-m", str(tiny), "--gpu", "auto", "-c", str(CTX), "-b", "256", "--kv", "q8",
                            "-p", "hello", "-n", "1", "--temp", "0"], capture_output=True, encoding="utf-8",
                           errors="replace", env=_env(RUNNER_INKLING2_CUDA_TEST_PLACEMENT=str(pl), **extra), timeout=600)
        assert r.returncode == 0, (name, r.stderr[-2000:])
        lists[name] = (pl.read_text(), r.stderr)
    assert lists["off"][0] and lists["between"][0] == lists["off"][0] and lists["none"][0] == lists["off"][0], lists
    assert "a program of 128 positions a call" in lists["between"][1], lists["between"][1][-2000:]
    assert "the prompt keeps today's route (no program fits beside every weight" in lists["none"][1], lists["none"][1][-2000:]


def test_the_session_image_after_a_resident_prompt_is_todays(runner_bin, tiny, tmp_path):
    """(aq): --session-out keeps an inkling2_loop run on the CPU route (the image is written from the host's cache), so
    no resident prompt precedes a save: with the resident prompt requested, the run takes the CPU and the image equals
    the one TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV=1 writes, byte for byte. If a save ever runs on the
    device, the first assertion says so and the hand-over before it needs its own check."""
    # R4.48.57: --session-out writes no inkling2_loop image (--resume would refuse it): with the resident prompt
    # requested or not, the save refuses at the start, so no image after a resident prompt can arise
    for name, extra in (("on", {}), ("off", {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV": "1"})):
        sess = tmp_path / f"refused-{name}.sess"
        r = subprocess.run([str(runner_bin), "-m", str(tiny), "--gpu", "auto", "-c", str(CTX), "-b", "8", "-t", "2",
                            "-p", "hello world, the resident prompt", "-n", "3", "--temp", "0", "--session-out",
                            str(sess)], capture_output=True, encoding="utf-8", errors="replace", env=_env(**extra),
                           timeout=600)
        assert r.returncode == 1 and "cannot be resumed" in r.stderr and not sess.exists(), (name, r.stderr[-2000:])
    # and the image TEST-ONLY RUNNER_TEST_SESSION_WRITE_UNRESUMABLE=1 writes (as 1.22.0 and 1.22.1 did) still equals
    # NO_PROMPT_DEV's, byte for byte
    imgs = {}
    for name, extra in (("on", {}), ("off", {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV": "1"})):
        sess = tmp_path / f"{name}.sess"
        r = subprocess.run([str(runner_bin), "-m", str(tiny), "--gpu", "auto", "-c", str(CTX), "-b", "8", "-t", "2",
                            "-p", "hello world, the resident prompt", "-n", "3", "--temp", "0", "--session-out",
                            str(sess)], capture_output=True, encoding="utf-8", errors="replace",
                           env=_env(RUNNER_TEST_SESSION_WRITE_UNRESUMABLE="1", **extra), timeout=600)
        assert r.returncode == 0, (name, r.stderr[-2000:])
        assert "inkling2_loop: the weights on CUDA" not in r.stderr, (name, r.stderr[-2000:])
        imgs[name] = sess.read_bytes()
    # the image: 16 bytes, the header's length, the JSON header, the state, the sha256 of what precedes it. The header's
    # route record hashes every RUNNER_* switch of the process, the TEST-ONLY one among them, so it is the one field
    # that differs by design; the rest of the header and the state byte for byte
    import json
    import struct
    parts = {}
    for name, raw in imgs.items():
        hl = struct.unpack_from("<I", raw, 16)[0]
        hdr = json.loads(raw[20:20 + hl].decode("utf-8"))
        hdr.pop("route", None)
        parts[name] = (raw[:16], hdr, raw[20 + hl:-32])
    assert parts["on"][0] == parts["off"][0] and parts["on"][1] == parts["off"][1], (parts["on"][1], parts["off"][1])
    assert parts["on"][2] == parts["off"][2], (len(parts["on"][2]), len(parts["off"][2]))


def test_logits_rung_uses_only_spare_after_prompt(runner_bin, tmp_path):
    ctx = 65536
    tiny = _write(tmp_path / "long-context.gguf", _kvs(ctx=ctx), _tensors())
    floor, out = _fit(runner_bin, tiny, 256, ctx=ctx, RUNNER_INKLING2_CUDA_TEST_LOGITS_G="0")
    assert floor["whole"] and floor["prompt"], out
    grown, out = _fit(runner_bin, tiny, 256, ctx=ctx)
    assert grown["whole"] and grown["dev logits"] > floor["dev logits"], out
    assert grown["non-weight"] - floor["non-weight"] == grown["dev logits"] - floor["dev logits"], out
    for term in ("dev weights", "dev buffers", "dev small", "dev slots", "dev kept", "prompt"):
        assert grown[term] == floor[term], (term, grown, floor)
    cap = floor["dev weights"] + floor["dev small"] + floor["dev slots"] + floor["dev kept"] + floor["prompt"][0]
    limited, out = _fit(runner_bin, tiny, 256, ctx=ctx, RUNNER_INKLING2_CUDA_TEST_FREE=str(cap))
    assert limited == floor, out
