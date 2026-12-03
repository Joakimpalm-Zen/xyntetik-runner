"""R4.48.64.21: the prompt's attention in two passes keeps the bits of the pair it replaced.

At T > 1 (a prompt's chunks, and their sliding calls) the CUDA route runs k_ink2_attn_pmax[_q8] and
k_ink2_attn_pcore[_q8] where it ran k_ink2_attn_logits_q8_t / k_ink2_attn_logits_t and k_ink2_attn[_q8], at Inkling 2
Mini's attention shape only (head_dim 128, 3 heads a K/V head). TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1
keeps the pair, so the same binary holds the new kernels to the old ones' bytes. The CLI's rows
(RUNNER_INKLING2_ROWS: every prompt row and each decode row) with and without the switch, byte for byte, on the tiny
inkling2_loop file written at that shape (6 heads on 2 K/V heads, head_dim 128; a sliding window of 8), with:
- the K/V rings in float32 and in q8;
- -b 8 and -b 64 (chunks of 8 and 64 positions: blocks of 16 queries whole and cut short).
A 320-token prompt takes the full layers' blocks over several 32-key tiles and wraps the sliding rings, and every row's
own lo sits at each residue of a tile. The kernels' own byte tests against the reference kernel are
tests/test_inkling2_cuda.c (pc). A CUDA host's test: it skips without a CUDA device, and scripts/cuda-gate.sh's
ink2-prompt-core step (make test-cuda-ink2-prompt-core) allows no such skip.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_tiny  # noqa: E402

# 320 byte-level tokens (the tiny file's vocabulary is bytes)
PROMPT = ("the river turns west below the old mill where the water slows and the reeds grow thick along both "
          "banks; a heron stands in the shallows and the light goes amber over the far field before the rain. ") * 2
PROMPT = PROMPT[:320]


def _env(extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_INKLING2_")}
    env["RUNNER_INKLING2_CUDA"] = "1"
    env.update(extra)
    return env


def _rows(runner_bin, model, tmp_path, tag, kv, batch, extra):
    out = tmp_path / f"rows-{tag}.f32"
    r = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "512", "-b", str(batch), "--kv", kv,
                        "-t", "2", "-p", PROMPT, "-n", "16", "--temp", "0", "--no-tray"],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=600,
                       env=_env({"RUNNER_INKLING2_ROWS": str(out), **extra}))
    assert r.returncode == 0, (tag, r.stderr[-2000:])
    return r, out.read_bytes()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    # Inkling 2 Mini's attention shape on the tiny file: the writer's module constants, restored after
    t = inkling2_tiny
    saved = (t.NH, t.NKV, t.HD)
    t.NH, t.NKV, t.HD = 6, 2, 128
    try:
        return t._write(tmp_path_factory.mktemp("ink2pcore") / "tiny-hd128.gguf", t._kvs(ctx=512), t._tensors())
    finally:
        t.NH, t.NKV, t.HD = saved


@pytest.mark.parametrize("kv", ["f32", "q8"])
@pytest.mark.parametrize("batch", [8, 64])
def test_the_prompt_core_keeps_the_pairs_rows(runner_bin, tiny, tmp_path, kv, batch):
    new, rows_new = _rows(runner_bin, tiny, tmp_path, "new", kv, batch, {})
    if "inkling2_loop: the weights on CUDA" not in new.stderr:
        pytest.skip("no CUDA device here: the prompt's attention in two passes is a CUDA host's")
    old, rows_old = _rows(runner_bin, tiny, tmp_path, "old", kv, batch,
                          {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE": "1"})
    assert "inkling2_loop: the weights on CUDA" in old.stderr, old.stderr[-2000:]
    # every prompt row and the decode's were dumped (a short dump would compare nothing)
    assert len(rows_new) >= 320 * 264 * 4, len(rows_new)
    assert rows_new == rows_old, f"the rows differ (kv {kv}, -b {batch})"
    assert new.stdout == old.stdout


def _stderr(runner_bin, model, extra):
    r = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "512", "-b", "8", "--kv", "q8",
                        "-t", "2", "-p", PROMPT[:40], "-n", "1", "--temp", "0", "--no-tray"],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=600, env=_env(extra))
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stderr


def test_the_fallback_names_its_reason_and_the_retired_rung_switch_says_so_once(runner_bin, tiny, tmp_path):
    """With the logits rung retired, a load that will not take the two-pass core at two or more queries says why in
    one line, and RUNNER_INKLING2_CUDA_TEST_LOGITS_G (the rung's switch) prints its retirement note once."""
    plain = _stderr(runner_bin, tiny, {"RUNNER_INKLING2_CUDA_TEST_LOGITS_G": "64"})
    if "inkling2_loop: the weights on CUDA" not in plain:
        pytest.skip("no CUDA device here: the prompt's attention in two passes is a CUDA host's")
    assert plain.count("RUNNER_INKLING2_CUDA_TEST_LOGITS_G retired") == 1, plain
    assert "not the two-pass core" not in plain, plain
    off = _stderr(runner_bin, tiny, {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE": "1"})
    assert off.count("not the two-pass core (TEST-ONLY RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_CORE=1)") == 1, off
    # the tiny file at its own shape (head_dim 32, 2 heads on 1 K/V head): the pair, for the shape
    other = inkling2_tiny._write(tmp_path / "tiny-hd32.gguf", inkling2_tiny._kvs(ctx=512), inkling2_tiny._tensors())
    shape = _stderr(runner_bin, other, {})
    assert shape.count("not the two-pass core (this file's attention is not head_dim 128 with 3 heads a K/V head)") == 1, shape
