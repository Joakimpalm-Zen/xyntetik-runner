"""Check the Qwen4 host router and CUDA slot products against individual launches."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def score(runner, model, batch, eager):
    env = dict(os.environ, RUNNER_GPU_FALLBACK="fail", RUNNER_DEBUG_ROUTE="1",
               RUNNER_ALLOW_UNVERIFIED_QWEN4="1")
    env.pop("RUNNER_MOE_EAGER", None)
    if eager:
        env["RUNNER_MOE_EAGER"] = "1"
    if batch > 1:
        env["RUNNER_SCORE_CHUNKED"] = "1"
    else:
        env.pop("RUNNER_SCORE_CHUNKED", None)
    result = subprocess.run(
        [runner, "-m", model, "-c", "128", "-b", str(batch), "--score", "8",
         "-p", "One router picks several experts. Compare every prediction including the tail."],
        stdout=subprocess.PIPE, env=env, check=True)
    data = json.loads(result.stdout)
    route = data.pop("score_route")
    label = "moe=eager" if eager else "moe=eager+slots"
    if route["backend"] != "cuda" or label not in route["backend_detail"].split():
        raise AssertionError((label, route))
    if data["n_scored"] < 32 or not data["top"]:
        raise AssertionError("insufficient score coverage")
    return data


def main(runner):
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "experts.gguf"
        env = dict(os.environ, QWEN4EXP_TEST_EMBD="256", QWEN4EXP_TEST_FF_EXP="256",
                   QWEN4EXP_TEST_FUSED="1", QWEN4EXP_TEST_Q2_EXPERTS="1",
                   QWEN4EXP_TEST_EXPERTS="4", QWEN4EXP_TEST_USED="3")
        subprocess.run([sys.executable, "scripts/make-test-qwen4exp.py", model], env=env, check=True)
        for width in (1, 4, 17):
            ref = score(runner, model, width, True)
            if ref != score(runner, model, width, False):
                raise AssertionError(f"Q2_K host routing drift at batch {width}")
            print(f"Qwen4 Q2_K batch {width}: {ref['n_scored']} scores identical to eager")


if __name__ == "__main__":
    main(sys.argv[1])
