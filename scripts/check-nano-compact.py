#!/usr/bin/env python3
"""Check the published Nano Compact models on a Metal Mac, one at a time."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path


def check_split(runner, model):
    cmd = [runner, "-m", model, "--info", "fit", "--format", "json"]
    # Omit both switches. The stored boundary leaves slot 103 on Metal
    # and makes 104 the first CPU slot, even on a large-memory Mac.
    default = json.loads(subprocess.check_output(cmd))
    assert default["detail"]["nemochonk"]["hot_experts_per_layer"] == 104
    assert default["model"]["nextn_blocks_declared"] == 0
    for option in (["--hot-experts", "60"], ["--hot-experts", "105"], ["--gpu", "off"],
                   ["--parallel", "2"], ["--pcie-frac", "0.1"], ["--draft", "mtp"]):
        refused = subprocess.run(cmd + option, capture_output=True)
        assert refused.returncode == 1 and json.loads(refused.stdout)["refusal"]["code"] == "loader_refuses", option

    # An identity permutation would read the wrong experts. Exercise only
    # the planner on a sparse copy of the published header.
    with tempfile.TemporaryDirectory() as tmp:
        broken = Path(tmp) / "missing-permutation.gguf"
        tag = b"nemochonk.expert_permutation"
        with model.open("rb") as src, broken.open("wb") as dst:
            header = src.read(20 << 20)
            assert header.count(tag) == 1
            dst.write(header.replace(tag, b"x" + tag[1:]))
            dst.truncate(model.stat().st_size)
        cmd[2] = broken
        refused = subprocess.run(cmd, capture_output=True)
        assert refused.returncode == 1 and "expert_permutation" in json.loads(refused.stdout)["refusal"]["message"]


def fit(runner, model, hot):
    cmd = [runner, "-m", model, "--gpu", "auto", "-c", "250000", "-b", "256",
           "--hot-experts", str(hot), "--no-mtp", "--info", "fit", "--format", "json"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(result.stdout + result.stderr)
    detail = json.loads(result.stdout)["detail"]["nemochonk"]
    if hot == 104:
        check_split(runner, model)
    assert detail["hot_experts_per_layer"] == hot
    assert detail["warm_experts_per_layer"] == 512 - hot
    # The published GGUFs place the cold banks last, without tail padding.
    assert detail["ram_exps_warm_mlock_bytes"] == model.stat().st_size - detail["warm_region_offset"]


def score(runner, model, hot, reference):
    # Independent publisher-weight FP32 rows, including the final input token.
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "scores.json"
        cmd = [runner, "-m", model, "--gpu", "auto", "-b", "256", "-c", "250000",
               "--no-mtp", "--hot-experts", str(hot), "--score", "20", "--score-out", output,
               "-f", reference / "gold-prefix-2048.txt", "--score-tokens", "2048",
               "--score-ref", reference / "nemochonk-2048.ref.json"]
        env = dict(os.environ, RUNNER_GPU_FALLBACK="fail", RUNNER_SCORE_CHUNKED="1")
        subprocess.run(cmd, check=True, env=env)
        data = json.loads(output.read_text())
    assert data["ref_logits_sha256"] == "02baf5b26fd865515d17271c90f43c6926a5b157c4e970ee51fa8edbcdfed5a4"
    assert data["score_route"]["backend"] == "metal"
    assert data["ref_kl_method"] == "full-vocab-f64"
    assert data["ref_kl_version"] == 1 and data["ref_kl_direction"] == "reference||candidate"
    assert data["ref_manifest_sha256"] == hashlib.sha256((reference / "nemochonk-2048.ref.json").read_bytes()).hexdigest()
    rows = data["ref_rows"]
    clear = [row for row in rows if row["gold_margin"] > 0.5]
    assert len(rows) == 2047 and len(clear) == 1481
    kl = statistics.mean(row["kld"] for row in rows)
    hits = sum(row["agree"] for row in clear)
    print(model.name, "mean KL", kl, "clear top-1", hits, "/", len(clear))
    assert kl <= (0.05 if hot == 104 else 0.007) and hits >= (1445 if hot == 104 else 1480)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("--reference", type=Path, help="directory with the 2048-token FP32 reference and prefix")
    args = parser.parse_args()
    for suffix, hot in [("MXFP4-IQ3-H104", 104), ("Q4K-Embed-Q5K-Head-MXFP4", 60)]:
        path = args.models / f"NemoChonk-Nano-95B-A7B-Preview-{suffix}.gguf"
        fit(args.runner.resolve(), path, hot)
        print(suffix, "fit passed")
        if args.reference:
            score(args.runner.resolve(), path, hot, args.reference)
