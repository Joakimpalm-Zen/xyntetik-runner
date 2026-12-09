"""Tiny reference output fixtures for the section 41 comparison CLI."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qwen4-reference-compare.py"


def write_run(path, row=None, gap_steps=1, winner_changes=False):
    path.mkdir()
    count = 4
    (path / "reference.json").write_text(json.dumps({
        "schema": "xyntetik.qwen4-reference.v1", "input_sha256": "fixture", "positions": count,
        "chunk_length": 2, "vocab_size": 4, "top_k": 2, "logits_dtype": "float32",
        "experts_per_row": 1, "selected_groups_per_row": 1,
        "trace_layers": {"routed-experts": [0], "selected-groups": []}, "files": {},
    }))
    ids = np.tile([0, 1], (count, 1))
    experts = np.zeros(count, dtype="<i4")
    gaps = np.full(count, 1.0, dtype="<f4")
    if row is not None:
        gaps.view("<u4")[row] += gap_steps
        experts[row] = 1
    if winner_changes:
        ids[row] = [1, 0]
    ids.astype("<i4").tofile(path / "top-ids.i32")
    logprobs = np.tile(np.log([.5, .25]), (count, 1)).astype("<f4")
    tail = np.full(count, np.log(.25), dtype="<f4")
    if row is not None:
        shift = np.log(1.125)
        logprobs[row] += shift
        tail[row] += shift
    logprobs.tofile(path / "top-logprobs.f32")
    tail.tofile(path / "tail-logmass.f32")
    experts.tofile(path / "experts-00.i32")
    gaps.tofile(path / "expert-gap-00.f32")


@pytest.mark.parametrize("row,steps,changed_winner,result,exit_code", [
    (None, 1, False, "bit_identical", 0),
    (2, 1, False, "within_registered_spread", 0),
    (1, 1, False, "review", 1),
    (2, 32, False, "review", 1),
    (2, 1, True, "review", 1),
])
def test_reference_comparison(tmp_path, row, steps, changed_winner, result, exit_code):
    left, right = tmp_path / "left", tmp_path / "right"
    write_run(left)
    write_run(right, row, steps, changed_winner)
    run = subprocess.run([sys.executable, SCRIPT, left, right], capture_output=True, text=True, timeout=30)
    assert run.returncode == exit_code, run.stderr
    report = json.loads(run.stdout)
    assert report["result"] == result
    assert report["first_chunk_bit_identical"] == (row is None or row >= 2)
    if row is not None:
        first = report["first_difference"]
        assert (first["row"], first["layer"]) == (row, 0)
        gap = next(d for d in first["files"] if d["file"] == "expert-gap-00.f32")
        assert gap["ulps"] == steps
        remainder = report["from_first_difference"]
        # If the winner swaps, exactly one row swaps masses of 1/2 and 1/4.
        expected = .25 * np.log(2) / (4 - row) if changed_winner else 0
        assert remainder["mean_pooled_kld_left_to_right"] == pytest.approx(expected, abs=1e-8)
        assert remainder["top1_agreement"] == (0.5 if changed_winner else 1)
