#!/usr/bin/env python3
"""Optional cross-check: Runner CPU vs llama-server on all nine IQ types.

This script is an OPTIONAL comparison tool, never a build, test, or release
gate. Runner's own i-quant gates (tests/test_iquants.py, make test-cuda-iquants,
make test-metal-iquants) are self-contained and require no llama.cpp binary.

Usage:
    python3 scripts/compare-iquants-llamacpp.py \
        --runner ./runner \
        --llama-server /path/to/llama-server
"""
import argparse
import json
import math
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
IQ_TYPES = ["IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M",
            "IQ4_XS", "IQ4_NL"]
RUNNER_QUANT_TYPES = {"IQ3_XXS": "iq3_xxs", "IQ4_NL": "iq4_nl"}
LOGPROB_TOL = 0.05


def _tensor_types(model):
    out = subprocess.run(
        [sys.executable, ROOT / "scripts/gguf-inspect.py", str(model)],
        check=True, cwd=ROOT, stdout=subprocess.PIPE, text=True).stdout
    for line in out.splitlines():
        if line.startswith("tensor type histogram"):
            return set(re.findall(r"'([A-Z0-9_]+)'", line))
    raise AssertionError(f"no tensor type histogram for {model}")


def build_fixtures(runner_bin, tmp):
    base = tmp / "base.gguf"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-model.py", "--wide", str(base)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    files = {}
    for t in IQ_TYPES:
        out = tmp / f"m-{t}.gguf"
        if t in RUNNER_QUANT_TYPES:
            subprocess.run(
                [str(runner_bin), "-m", str(base), "--quantize", str(out),
                 "--quant", RUNNER_QUANT_TYPES[t]],
                check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=300)
        else:
            subprocess.run(
                [sys.executable, ROOT / "scripts/make-test-model.py",
                 "--quant", t.lower(), str(out)],
                check=True, cwd=ROOT, stdout=subprocess.DEVNULL, timeout=300)
        files[t] = (out, _tensor_types(out))
    return files


def _server(llama_server, model):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [str(llama_server), "-m", str(model),
         "--port", str(port), "--host", "127.0.0.1"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return proc, port
        except OSError:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server did not come up")


def _ref_logprobs(llama_server, model, tokens, n_vocab):
    ban = [[3 + b, False] for b in range(0x80, 0x100) if 3 + b < n_vocab]
    proc, port = _server(llama_server, model)
    try:
        out = []
        for i in range(len(tokens) - 1):
            body = json.dumps({
                "prompt": tokens[:i + 1], "n_predict": 1, "n_probs": n_vocab,
                "temperature": 0, "cache_prompt": False, "logit_bias": ban,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.loads(r.read())
            top = d["completion_probabilities"][0]["top_logprobs"]
            lp = [q["logprob"] for q in top if q["id"] == tokens[i + 1]]
            assert lp, f"position {i}: token {tokens[i + 1]} not in top_logprobs"
            out.append(lp[0])
        return out
    finally:
        proc.kill()
        proc.wait()


def worst_deviation(ours, ref, n_expected):
    assert len(ours) == n_expected, f"runner scored {len(ours)} of {n_expected}"
    assert len(ref) == n_expected, f"reference scored {len(ref)} of {n_expected}"
    for i, (a, b) in enumerate(zip(ours, ref)):
        assert isinstance(a, (int, float)) and math.isfinite(a), f"runner logprob {i}: {a!r}"
        assert isinstance(b, (int, float)) and math.isfinite(b), f"reference logprob {i}: {b!r}"
    devs = [abs(a - b) for a, b in zip(ours, ref)]
    assert all(math.isfinite(d) for d in devs), devs
    return max(devs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runner", type=pathlib.Path, required=True)
    ap.add_argument("--llama-server", type=pathlib.Path, required=True)
    ap.add_argument("--tol", type=float, default=LOGPROB_TOL)
    args = ap.parse_args()
    runner = args.runner.resolve()
    llama_server = args.llama_server.resolve()

    with tempfile.TemporaryDirectory(prefix="iq-compare-") as td:
        files = build_fixtures(runner, pathlib.Path(td))
        failed = []
        for t in IQ_TYPES:
            model, types = files[t]
            ours = subprocess.run(
                [str(runner), "-m", str(model), "-p", "hello world",
                 "--score", "--gpu", "off"],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
            if ours.returncode != 0:
                raise RuntimeError(ours.stderr.decode(errors="replace"))
            score = json.loads(ours.stdout.decode())
            n_expected = len(score["tokens"]) - 1
            assert n_expected >= 8 and score["n_scored"] == n_expected, score
            ref = _ref_logprobs(llama_server, model, score["tokens"], score["n_vocab"])
            worst = worst_deviation(score["logprobs"], ref, n_expected)
            status = "PASS" if worst <= args.tol else "FAIL"
            print(f"{t:8s} ({','.join(sorted(types))}): worst |dlogprob| = {worst:.4g} [{status}]")
            if worst > args.tol:
                failed.append((t, worst))
        if failed:
            sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
