"""Exercise exact agreement, small late divergence, and review of larger differences."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "qwen4-reference-compare.py"
SETTINGS = {
    "threads": 8, "dtype_mode": "float32_from_checkpoint", "torch_version": "fixture",
    "transformers_commit": "fixture", "torch_cpu_capability": "AVX2",
    "dispatch_environment": {"ATEN_CPU_CAPABILITY": "avx2"},
}


def write_run(path, row=None, gap_steps=1, winner_changes=False):
    path.mkdir()
    count = 4
    (path / "reference.json").write_text(json.dumps({
        "schema": "xyntetik.qwen4-reference.v1", "input_sha256": "fixture", "positions": count,
        "chunk_length": 2, "vocab_size": 4, "top_k": 2, "logits_dtype": "float32",
        "experts_per_row": 1, "selected_groups_per_row": 1,
        "trace_layers": {"routed-experts": [0], "selected-groups": []}, "files": {},
        **SETTINGS,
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
        assert remainder["top1_disagreements"] == int(changed_winner)
        if changed_winner:
            # The input log-probabilities are serialized as float32.
            assert remainder["max_pooled_kld_left_to_right"] == pytest.approx(.25 * np.log(2), abs=2e-8)
            assert remainder["max_pooled_kld_row"] == row


@pytest.mark.parametrize("gap_steps,kept_steps,result,exit_code", [
    (1, 1, "within_registered_spread", 0),
    (4, 1, "review", 1),
    (1, 3, "review", 1),
])
def test_group_gap_uses_absolute_score_delta(tmp_path, gap_steps, kept_steps, result, exit_code):
    left, right = tmp_path / "left", tmp_path / "right"
    for path in (left, right):
        write_run(path)
        sidecar = path / "reference.json"
        meta = json.loads(sidecar.read_text())
        meta["trace_layers"]["selected-groups"] = [1]
        sidecar.write_text(json.dumps(meta))
        groups = np.zeros(4, dtype="<i4")
        gaps = np.full(4, 2 ** -9, dtype="<f4")
        kept = np.full(4, 10, dtype="<f4")
        if path == right:
            groups[2] = 1
            gaps[2] += gap_steps * np.spacing(np.float32(10))
            kept.view("<u4")[2] += kept_steps
        groups.tofile(path / "groups-01.i32")
        gaps.tofile(path / "group-gap-01.f32")
        kept.tofile(path / "group-kept-01.f32")

    run = subprocess.run([sys.executable, SCRIPT, left, right], capture_output=True, text=True, timeout=30)
    assert run.returncode == exit_code, run.stdout
    report = json.loads(run.stdout)
    assert report["result"] == result
    first = report["first_difference"]
    assert (first["row"], first["layer"]) == (2, 1)
    gap = next(d for d in first["files"] if d["file"] == "group-gap-01.f32")
    assert gap["ulps"] == gap_steps * 4096


@pytest.mark.parametrize("key,value", [
    ("threads", 4), ("dtype_mode", "bf16_no_upcast"), ("torch_version", "other"),
    ("transformers_commit", "other"), ("torch_cpu_capability", "AVX512"),
    ("dispatch_environment", {"ATEN_CPU_CAPABILITY": "avx512"}),
])
def test_reference_comparison_refuses_settings_changes(tmp_path, key, value):
    left, right = tmp_path / "left", tmp_path / "right"
    write_run(left)
    write_run(right)
    sidecar = right / "reference.json"
    meta = json.loads(sidecar.read_text())
    meta[key] = value
    sidecar.write_text(json.dumps(meta))
    run = subprocess.run([sys.executable, SCRIPT, left, right], capture_output=True, text=True, timeout=30)
    assert run.returncode == 2
    assert f"run sidecars disagree on {key}" in run.stderr


def test_reference_comparison_reports_a_difference_with_no_trace(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    write_run(left)
    write_run(right)
    path = right / "tail-logmass.f32"
    tail = np.fromfile(path, dtype="<f4")
    tail.view("<u4")[2] += 1
    tail.tofile(path)
    run = subprocess.run([sys.executable, SCRIPT, left, right], capture_output=True, text=True, timeout=30)
    assert run.returncode == 1
    first = json.loads(run.stdout)["first_difference"]
    assert (first["row"], first["layer"]) == (2, None)
    assert first["note"] == "No trace witnesses the first difference."
