"""Check both prefill routes in addition to the model's single-row checks.

The model tests supply the independent CPU anchor. The matvec arm has the
same 1e-4 log-probability bound as single-row scoring. Reassociation in
the dense matrix tiles can change expert selection. Compare the optimized
batch against the CPU using the project's top-20 distribution criteria.
"""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]


# The comparison script adds its own directory to sys.path.
_previous_path = sys.path[:]
try:
    score_pair = runpy.run_path(str(ROOT / "scripts" / "kld-compare-raw.py"))["score_pair"]
finally:
    sys.path[:] = _previous_path


def check_prefill(runner, model, text, *extra, grouped=False):
    results = {}
    for mode in ("cpu", "matvec", "tiled"):
        env = dict(os.environ, RUNNER_SCORE_CHUNKED="1", RUNNER_METAL_MOE_MM="1",
                   RUNNER_METAL_MM="0" if mode == "matvec" else "1")
        proc = subprocess.run([runner, "-m", model, "--gpu", "off" if mode == "cpu" else "99",
                               "-t", "2", "-c", "512", "-b", "64", *extra, "--score", "20", "-p", text],
                              cwd=ROOT, env=env, capture_output=True, timeout=300)
        err = proc.stderr.decode(errors="replace")
        assert proc.returncode == 0, err[-800:]
        route = next(json.loads(s[len("score: route "):]) for s in err.splitlines()
                     if s.startswith("score: route "))
        assert route["paths"]["keep"]["rows_max"] > 1, route
        if mode == "cpu":
            assert route["backend"] == "cpu"
        else:
            assert route["backend"] == "metal" and not route["fallback"]
            assert route["gpu_layers"] == route["layers"] > 0 and not route["experts_on_host"]
            if grouped:
                assert "MoE grouped-MMA prefill kernels on" in err
            if "--lora" in extra:
                assert "gpu: adapter on device" in err
        doc = results[mode] = json.loads(proc.stdout)
        assert len(doc["tokens"]) - 1 == len(doc["logprobs"]) == len(doc["top"]) > 0
        assert doc["tokens"] == results["cpu"]["tokens"]
        assert all(math.isfinite(x) and x <= 0 for x in doc["logprobs"])
    cpu, matvec, tiled = results["cpu"], results["matvec"], results["tiled"]
    gap = max(abs(a - b) for a, b in zip(cpu["logprobs"], matvec["logprobs"]))
    assert gap < 1e-4, gap
    rows = [score_pair(dict(a), dict(b)) for a, b in zip(tiled["top"], cpu["top"])]
    kld = sum(row[0] for row in rows) / len(rows)
    agreement = sum(row[2] for row in rows) / len(rows)
    assert agreement >= 0.97 and kld <= 0.05, (agreement, kld)
