"""scripts/qwen4-reference.py: the CPU float32 reference driver for Qwen4-35B-A3B, through its --self-test.

The self-test needs torch and the pinned publisher library (Transformers 5.27.0), which the CI images do not
install, so this test skips there. Where they are installed, the driver builds a tiny random-weight model with the
publisher's config class, writes it in the published sharded BF16 layout (the n-gram table in numbered shards
included), reads it back through its own mapping code, and requires its logits and its routed-expert and
selected-group traces to equal the publisher's own stock forward of the same store bit for bit, in float32 and in
BF16, at one chunk and at several, past the tiny sparse budget. The absolute anchor is the publisher's unmodified
forward (AGENTS.md section 3)."""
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
    assert run.stdout.count("bit-identical logits and traces past the sparse budget") == 2, run.stdout
