"""The CUDA prompt keeps the same model rows with the floor and fitted logits buffers."""

import os
import subprocess

import pytest

from inkling2_tiny import _kvs, _tensors, _write


@pytest.mark.parametrize("kv", ["f32", "q8"])
def test_prompt_rows_at_the_logits_floor_and_default(runner_bin, tmp_path, kv):
    ctx = 65536
    model = _write(tmp_path / "long.gguf", _kvs(ctx=ctx), _tensors())
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("the river turns west below the old mill. " * 240)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_INKLING2_")}
    env["RUNNER_INKLING2_CUDA"] = "1"

    def run(label, extra):
        rows = tmp_path / f"{label}.f32"
        result = subprocess.run(
            [str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(ctx),
             "-b", "256", "--kv", kv, "-t", "2", "-f", str(prompt),
             "-n", "4", "--temp", "0", "--no-tray"],
            env={**env, **extra, "RUNNER_INKLING2_ROWS": str(rows)},
            capture_output=True, timeout=600,
        )
        assert result.returncode == 0, result.stderr[-2500:]
        return result, rows

    fitted, fitted_rows = run("fitted", {})
    if b"the weights on CUDA" not in fitted.stderr:
        pytest.skip("CUDA device unavailable for logits rung comparison")
    floor, floor_rows = run("floor", {"RUNNER_INKLING2_CUDA_TEST_LOGITS_G": "0"})
    assert b"stored attention logits for 32 queries" in floor.stderr, floor.stderr[-2500:]
    assert b"stored attention logits for 32 queries" not in fitted.stderr, fitted.stderr[-2500:]
    assert b"the resident prompt on the device" in fitted.stderr and b"the resident prompt on the device" in floor.stderr
    # The fixture has a byte tokenizer. Beyond 8192 keys, the floor
    # cannot hold all 256 queries even though the fitted buffer can.
    assert fitted_rows.stat().st_size > 8192 * 264 * 4
    assert fitted_rows.read_bytes() == floor_rows.read_bytes()
    assert fitted.stdout == floor.stdout
