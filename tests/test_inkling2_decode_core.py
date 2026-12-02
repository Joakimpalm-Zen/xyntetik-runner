"""R4.48.64.20: the decode's attention by K/V head keeps the bits of the pair it replaced.

At one query (each decode step and its sliding calls) the CUDA route runs k_ink2_attn_dlg[_q8] and
k_ink2_attn_dcore[_q8] where it ran k_ink2_attn_logits[_q8] and k_ink2_attn[_q8]. TEST-ONLY
RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE=1 keeps the pair, so the same binary holds the new kernels to the old ones'
bytes. The CLI's rows (RUNNER_INKLING2_ROWS: every prompt row and each decode row) with and without the switch, byte
for byte, on the tiny inkling2_loop file (head_dim 32, 2 heads on 1 K/V head, a sliding window of 8), with:
- the K/V rings in float32 and in q8;
- the resident step and the per-op route;
- -b 1 (every position at one query) and -b 8.
A 320-token prompt takes the global calls past the q8 core's tile of 256 keys and wraps the sliding rings. The
kernels' own byte tests against the reference kernel are tests/test_inkling2_cuda.c (n), (n8) and (dc). A CUDA host's
test: it skips without a CUDA device, and scripts/cuda-gate.sh's ink2-decode-core step (make
test-cuda-ink2-decode-core) allows no such skip.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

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
    receipt = tmp_path / f"route-{tag}.json"
    r = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", "512", "-b", str(batch), "--kv", kv,
                        "-t", "2", "-p", PROMPT, "-n", "16", "--temp", "0", "--no-tray", "--record", str(receipt)],
                       capture_output=True, encoding="utf-8", errors="replace", timeout=600,
                       env=_env({"RUNNER_INKLING2_ROWS": str(out), **extra}))
    assert r.returncode == 0, (tag, r.stderr[-2000:])
    route = json.loads(receipt.read_text())["profile"]["route"]
    return r, out.read_bytes(), route


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _write(tmp_path_factory.mktemp("ink2dcore") / "tiny.gguf", _kvs(ctx=512), _tensors())


@pytest.mark.parametrize("kv", ["f32", "q8"])
@pytest.mark.parametrize("step", ["on", "off"])
@pytest.mark.parametrize("batch", [1, 8])
def test_the_decode_core_keeps_the_pairs_rows(runner_bin, tiny, tmp_path, kv, step, batch):
    base = {"RUNNER_INKLING2_CUDA_TEST_STEP": "1"} if step == "on" else {}   # R4.48.64.18: the step is opt-in
    new, rows_new, new_route = _rows(runner_bin, tiny, tmp_path, "new", kv, batch, base)
    if "inkling2_loop: the weights on CUDA" not in new.stderr:
        pytest.skip("no CUDA device here: the decode's attention by K/V head is a CUDA host's")
    old, rows_old, old_route = _rows(runner_bin, tiny, tmp_path, "old", kv, batch,
                          {**base, "RUNNER_INKLING2_CUDA_TEST_NO_DECODE_CORE": "1"})
    assert "inkling2_loop: the weights on CUDA" in old.stderr, old.stderr[-2000:]
    for route in (new_route, old_route):
        assert f"step={step}" in route["backend_detail"].split(), route
    # the prompt's rows and the decode's were dumped, past the q8 core's tile of 256 keys (a short dump would compare
    # nothing)
    assert len(rows_new) >= 300 * 264 * 4, len(rows_new)
    assert rows_new == rows_old, f"the rows differ (kv {kv}, step {step}, -b {batch})"
    assert new.stdout == old.stdout
