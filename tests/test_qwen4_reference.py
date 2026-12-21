"""scripts/qwen4-reference.py: the CPU float32 reference driver for Qwen4-35B-A3B (qwen4_moe) and Qwen3.8-Flash-Next
(qwen4_exp), through its --self-test.

The self-test needs torch and the pinned publisher library (Transformers 5.27.0), which the CI images do not
install, so this test skips there. Where they are installed, the driver builds a tiny random-weight model with the
publisher's config class, writes it in the published sharded BF16 layout (the n-gram table in numbered shards
included), reads it back through its own mapping code, and requires its logits and its routed-expert and
selected-group traces to equal the publisher's own stock forward of the same store bit for bit, in float32 and in
BF16, at one chunk and at several, past the tiny sparse budget. The absolute anchor is the publisher's unmodified
forward (AGENTS.md section 3). It does so for both families, after holding the two generated publisher modules to the
same definitions (all but PreTrainedModel), and checks its metadata plan (--plan: the text forward bound to a store's
index, vision and the MTP head left out) on the tiny store, refusing an index with a key missing or a stray one."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_self_test_equals_the_publishers_stock_forward():
    if transformers.__version__ != "5.27.0":
        pytest.skip(f"the driver pins Transformers 5.27.0, found {transformers.__version__}")
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "qwen4-reference.py"), "--self-test"],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-4000:]
    assert run.stdout.count("bit-identical logits and traces past the sparse budget") == 4, run.stdout
    for family in ("qwen4_moe", "qwen4_exp"):
        for dtype in ("float32", "bfloat16"):
            assert f"tiny sharded {family} torch.{dtype}: " in run.stdout, run.stdout
    assert "qwen4_exp and qwen4_moe modules: " in run.stdout and "the same but for PreTrainedModel" in run.stdout
