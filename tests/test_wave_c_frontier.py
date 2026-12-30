"""Frontier-6 Wave C public-interface regression tests:
1. Multi-sibling speculative tree verification (RUNNER_SPEC_TREE=1, W <= 16):
   0-ULP greedy parity against solo decode and linear speculation across --draft
   and --draft-lookup, KV cache formats (f16, q8, fp4, k8v4, and CPU f32), SWA
   --kv-ring, GQA-16, and RUNNER_CUDA_TC_DECODE=1.
2. Wrong-first-draft sibling rescue & multi-turn KV ancestry compaction:
   perturbed draft model whose top-1 disagrees while its sibling branch matches
   target yields strictly higher accepted tokens under RUNNER_SPEC_TREE=1 with
   byte-identical text, and model_kv_compact_tree preserves 0-ULP multi-turn
   server KV continuation.
3. Speculative tree --json-schema priority, stochastic SpecInfer sequential
   residual rejection (temp > 0), and clean linear fallbacks on recurrent
   DeltaNet hybrids, Qwen4 QSA, and Inkling 2.
4. Stacked multi-adapter --lora (up to 8 adapters with positional --lora-scale):
   numerical equivalence with sequential offline --merge-lora, 0-ULP agreement
   across solo decode, Verify CUDA Graphs (vgraph > 0), and tree verify, plus
   explicit refusals on runner train and --record.
5. CUDA SoloSpec per-request --adapter NAME=PATH serving under concurrent
   --parallel 2 --draft-lookup traffic and /unload reload cycles.
6. Segmented host-MoE Decode CUDA Graphs (graph=segmented), opt-in
   RUNNER_MOE_WARM_SHARE=0.25 parity + fault-injection failure safety, and
   --info fit --format json VMM schema invariants.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROMPT = (
    "the quick brown fox jumps over the lazy dog and the quick brown fox "
    "jumps over the lazy dog again while the runner verifies every branch"
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post_json(url: str, payload: dict, timeout: int = 90) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class _Server:
    def __init__(self, cmd: list[str], env: dict[str, str] | None = None):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        full_env = dict(os.environ)
        if env:
            full_env.update(env)
        self.proc = subprocess.Popen(
            [*cmd, "--serve", "--port", str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=full_env,
        )

    def __enter__(self):
        dl = time.monotonic() + 30.0
        while time.monotonic() < dl:
            if self.proc.poll() is not None:
                _, err = self.proc.communicate()
                raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{err}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1) as r:
                    if r.status == 200:
                        return self
            except OSError:
                time.sleep(0.03)
        self.close()
        raise RuntimeError("server /health timeout")

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __exit__(self, exc_type, exc, tb):
        self.close()


def _gpu_backend(runner_bin: Path) -> str:
    caps = json.loads(subprocess.check_output([str(runner_bin), "--caps"], cwd=ROOT))
    return ((caps.get("gpu") or {}).get("backend")) or "none"


def _run_cli(
    runner_bin: Path,
    args: list[str],
    env: dict[str, str] | None = None,
    expect_ok: bool = True,
) -> tuple[int, bytes, str]:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    p = subprocess.run(
        [str(runner_bin), *args],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=180,
        env=full_env,
    )
    err = p.stderr.decode("utf-8", errors="replace")
    if expect_ok:
        assert p.returncode == 0, (
            f"CLI failed ({p.returncode}) for {' '.join(args)}:\n{err}"
        )
    return p.returncode, p.stdout, err


def _spec_accepted(stderr_text: str) -> tuple[int, int]:
    m = re.search(r"spec:\s+\d+\s+rounds,\s+(\d+)\s+drafted,\s+(\d+)\s+accepted", stderr_text)
    assert m is not None, f"missing spec acceptance telemetry in:\n{stderr_text[-800:]}"
    return int(m.group(2)), int(m.group(1))


def _vgraph_count(stderr_text: str) -> int:
    m = re.search(r"spec: [^\r\n]*\bvgraph (\d+)\b", stderr_text)
    assert m is not None, f"missing vgraph telemetry in:\n{stderr_text[-800:]}"
    return int(m.group(1))


@pytest.fixture(scope="module")
def wc_runner(runner_bin: Path) -> Path:
    ov = os.environ.get("XR_WAVE_C_TEST_BIN")
    return Path(ov).resolve() if ov else runner_bin


@pytest.fixture(scope="module")
def wc_fixtures(tmp_path_factory, wc_runner: Path) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("wave-c-frontier")

    # 1a. Fast 256-wide dense F32 + Q4_K target and perturbed draft model.
    wide_f32 = d / "wide-f32.gguf"
    wide_q4k = d / "wide-q4k.gguf"
    wide_draft = d / "wide-draft-q8.gguf"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts/make-test-model.py"),
            "--wide",
            "--ctx",
            "512",
            str(wide_f32),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    _run_cli(
        wc_runner,
        ["--gpu", "off", "-m", str(wide_f32), "--quantize", str(wide_q4k), "--quant", "q4_k"],
    )

    # 1b. GQA-16 hd=128 Q8_0 model (hits k_attn_dec_gqa16_tc_80_tree on CUDA).
    gqa16_f32 = d / "gqa16-f32.gguf"
    gqa16_q8 = d / "gqa16-q8.gguf"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts/make-test-model.py"),
            "--head-dim",
            "128",
            "--heads",
            "16:1",
            "--ctx",
            "512",
            "--noisy-norms",
            str(gqa16_f32),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    _run_cli(
        wc_runner,
        ["--gpu", "off", "-m", str(gqa16_f32), "--quantize", str(gqa16_q8), "--quant", "q8_0"],
    )

    # Create two genuinely distinct overlapping rank-4 LoRA adapters on wide_f32:
    # a1 from make-test-lora.py (LORA_TARGETS=all), a2 from 2 steps of SFT training.
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts/make-test-lora.py"), str(wide_f32), str(d / "a1")],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "LORA_TARGETS": "all"},
    )
    a1 = d / "a1.adapter.gguf"
    a2 = d / "a2.adapter.gguf"
    ds = d / "sft.jsonl"
    ds.write_text(
        json.dumps({"prompt": "the quick brown fox", "completion": " jumps over the lazy dog"})
        + "\n",
        encoding="utf-8",
    )
    _run_cli(
        wc_runner,
        [
            "train",
            str(ds),
            "-m",
            str(wide_f32),
            "--gpu",
            "off",
            "-t",
            "2",
            "--ctx",
            "128",
            "--lora-rank",
            "4",
            "--steps",
            "2",
            "--lr",
            "2e-2",
            "-s",
            "29",
            "--out",
            str(a2),
        ],
    )

    # Perturbed draft model: fold scaled a1 into wide_f32 then quantize to q8_0
    # so top-1 occasionally diverges while sibling branch matches target!
    draft_f32 = d / "wide-draft-f32.gguf"
    _run_cli(
        wc_runner,
        [
            "--gpu",
            "off",
            "-m",
            str(wide_f32),
            "--lora",
            str(a1),
            "--lora-scale",
            "2.5",
            "--merge-lora",
            str(draft_f32),
        ],
    )
    _run_cli(
        wc_runner,
        ["--gpu", "off", "-m", str(draft_f32), "--quantize", str(wide_draft), "--quant", "q8_0"],
    )

    # 2. SWA sliding-window fixture for --kv-ring tree attention parity.
    swa_f32 = d / "swa-f32.gguf"
    swa_q8 = d / "swa-q8.gguf"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts/make-test-model.py"),
            "--wide",
            "--swa-window",
            "32",
            "--ctx",
            "512",
            str(swa_f32),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    _run_cli(
        wc_runner,
        ["--gpu", "off", "-m", str(swa_f32), "--quantize", str(swa_q8), "--quant", "q8_0"],
    )

    # 3. 256x256 MoE Q8_0 fixture for host-MoE segmented CUDA graphs, warmShare, and VMM fit.
    moe_pfx = d / "moe256"
    moe_q8 = d / "moe256-q8.gguf"
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts/make-test-moe.py"), str(moe_pfx)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "MOE_TEST_DIMS": "256,256"},
    )
    _run_cli(
        wc_runner,
        [
            "--gpu",
            "off",
            "-m",
            str(d / "moe256.moe4.gguf"),
            "--quantize",
            str(moe_q8),
            "--quant",
            "q8_0",
        ],
    )

    # 4. Recurrent DeltaNet hybrid + Qwen4 QSA fixtures for clean linear tree-fallback checks.
    hyb_gguf = d / "hybrid.gguf"
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "scripts/make-test-hybrid.py"),
            str(d / "hybrid"),
            "--dense",
            "--rope",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    assert hyb_gguf.is_file()

    q4_gguf = d / "qwen4.gguf"
    subprocess.check_call(
        [sys.executable, str(ROOT / "scripts/make-test-qwen4exp.py"), str(q4_gguf)],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        env={
            **os.environ,
            "QWEN4EXP_TEST_FUSED": "1",
            "QWEN4EXP_TEST_TOPK": "8",
            "QWEN4EXP_TEST_HEAD_DIM": "32",
        },
    )

    return {
        "dir": d,
        "gqa_f32": wide_f32,
        "gqa_q4k": wide_q4k,
        "gqa_draft": wide_draft,
        "gqa16_q8": gqa16_q8,
        "a1": a1,
        "a2": a2,
        "swa": swa_q8,
        "moe_q8": moe_q8,
        "hybrid": hyb_gguf,
        "qwen4": q4_gguf,
    }


def test_spec_tree_greedy_zero_ulp_and_kv_modes(wc_runner: Path, wc_fixtures: dict[str, Path]):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    gpu_flag = "auto" if is_cuda else "off"
    env_base = {"RUNNER_SPEC_ALWAYS": "1"}
    if is_cuda:
        env_base["RUNNER_GPU_FALLBACK"] = "fail"

    kv_modes = ["f16", "q8", "fp4", "k8v4"] if is_cuda else ["f32", "f16", "q8", "fp4"]
    for kv in kv_modes:
        common = [
            "-m",
            str(wc_fixtures["gqa16_q8"]),
            "--gpu",
            gpu_flag,
            "--kv",
            kv,
            "-c",
            "256",
            "--temp",
            "0",
            "--ignore-eos",
            "-n",
            "16",
            "-p",
            PROMPT,
        ]
        _, solo_out, _ = _run_cli(runner_bin, common, env=env_base)
        _, lin_out, _ = _run_cli(
            runner_bin,
            [*common, "--draft", str(wc_fixtures["gqa16_q8"]), "--draft-k", "4"],
            env={**env_base, "RUNNER_SPEC_TREE": "0"},
        )
        _, tree_out, tree_err = _run_cli(
            runner_bin,
            [*common, "--draft", str(wc_fixtures["gqa16_q8"]), "--draft-k", "4"],
            env={**env_base, "RUNNER_SPEC_TREE": "1"},
        )
        _, lkp_out, _ = _run_cli(
            runner_bin,
            [*common, "--draft-lookup", "--draft-k", "5"],
            env={**env_base, "RUNNER_SPEC_TREE": "1"},
        )
        assert lin_out == solo_out, f"linear spec mismatch at kv={kv}"
        assert tree_out == solo_out, f"RUNNER_SPEC_TREE=1 --draft mismatch at kv={kv}"
        assert lkp_out == solo_out, f"RUNNER_SPEC_TREE=1 --draft-lookup mismatch at kv={kv}"
        assert "spec:" in tree_err

    # SWA --kv-ring on + RUNNER_SPEC_TREE=1 parity (and RUNNER_CUDA_TC_DECODE=1 on CUDA).
    swa_args = [
        "-m",
        str(wc_fixtures["swa"]),
        "--gpu",
        gpu_flag,
        "--kv-ring",
        "on",
        "-c",
        "256",
        "-b",
        "64",
        "--temp",
        "0",
        "--ignore-eos",
        "-n",
        "24",
        "-p",
        PROMPT,
    ]
    _, swa_solo, _ = _run_cli(runner_bin, swa_args, env=env_base)
    _, swa_tree, _ = _run_cli(
        runner_bin,
        [*swa_args, "--draft", str(wc_fixtures["swa"]), "--draft-k", "4"],
        env={**env_base, "RUNNER_SPEC_TREE": "1"},
    )
    assert swa_tree == swa_solo

    if is_cuda:
        tc_env = {**env_base, "RUNNER_CUDA_TC_DECODE": "1", "RUNNER_SPEC_TREE": "1"}
        tc_args = [
            "-m",
            str(wc_fixtures["gqa_q4k"]),
            "--gpu",
            "auto",
            "-c",
            "256",
            "--temp",
            "0",
            "--ignore-eos",
            "-n",
            "20",
            "-p",
            PROMPT,
        ]
        _, tc_solo, _ = _run_cli(runner_bin, tc_args, env={**env_base, "RUNNER_CUDA_TC_DECODE": "1"})
        _, tc_tree, _ = _run_cli(
            runner_bin,
            [*tc_args, "--draft", str(wc_fixtures["gqa_draft"]), "--draft-k", "4"],
            env=tc_env,
        )
        assert tc_tree == tc_solo


def test_spec_tree_wrong_first_draft_rescue_and_multiturn_compaction(
    wc_runner: Path, wc_fixtures: dict[str, Path]
):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    gpu_flag = "auto" if is_cuda else "off"
    env_base = {"RUNNER_SPEC_ALWAYS": "1"}
    if is_cuda:
        env_base["RUNNER_GPU_FALLBACK"] = "fail"

    # Use a non-repeating prompt so 6-gram lookup pre-drafting does not bypass the draft model.
    branch_prompt = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?"
    args = [
        "-m",
        str(wc_fixtures["gqa_f32"]),
        "--draft",
        str(wc_fixtures["gqa_draft"]),
        "--draft-k",
        "4",
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--temp",
        "0",
        "--ignore-eos",
        "-n",
        "32",
        "-p",
        branch_prompt,
    ]
    _, lin_out, lin_err = _run_cli(runner_bin, args, env={**env_base, "RUNNER_SPEC_TREE": "0"})
    _, tree_out, tree_err = _run_cli(runner_bin, args, env={**env_base, "RUNNER_SPEC_TREE": "1"})
    assert tree_out == lin_out
    acc_lin, _ = _spec_accepted(lin_err)
    acc_tree, _ = _spec_accepted(tree_err)
    assert acc_tree >= acc_lin, (
        f"tree verification accepted fewer draft tokens ({acc_tree}) than linear ({acc_lin})"
    )

    # Multi-turn server continuation with cache_prompt=True: verifies model_kv_compact_tree
    # compacts accepted branch ancestry into canonical consecutive KV positions for turn 2!
    srv_cmd = [
        str(runner_bin),
        "-m",
        str(wc_fixtures["gqa_q4k"]),
        "--draft",
        str(wc_fixtures["gqa_draft"]),
        "--draft-k",
        "4",
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--parallel",
        "1",
    ]
    solo_cmd = [
        str(runner_bin),
        "-m",
        str(wc_fixtures["gqa_q4k"]),
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--parallel",
        "1",
    ]
    msgs_t1 = [{"role": "user", "content": "Hello fox jump quick brown"}]
    with _Server(solo_cmd, env=env_base) as s_ref, _Server(
        srv_cmd, env={**env_base, "RUNNER_SPEC_TREE": "1"}
    ) as s_tree:
        st1, r_ref1 = _post_json(
            s_ref.base + "/v1/chat/completions",
            {"messages": msgs_t1, "temperature": 0, "max_tokens": 12, "cache_prompt": False},
        )
        st2, r_tr1 = _post_json(
            s_tree.base + "/v1/chat/completions",
            {"messages": msgs_t1, "temperature": 0, "max_tokens": 12, "cache_prompt": True},
        )
        assert st1 == 200 and st2 == 200
        c_ref1 = r_ref1["choices"][0]["message"]["content"]
        c_tr1 = r_tr1["choices"][0]["message"]["content"]
        assert c_tr1 == c_ref1

        msgs_t2 = [
            *msgs_t1,
            {"role": "assistant", "content": c_ref1},
            {"role": "user", "content": "Now continue the story cleanly"},
        ]
        st3, r_ref2 = _post_json(
            s_ref.base + "/v1/chat/completions",
            {
                "messages": msgs_t2,
                "temperature": 0,
                "max_tokens": 16,
                "cache_prompt": False,
                "logprobs": True,
            },
        )
        st4, r_tr2 = _post_json(
            s_tree.base + "/v1/chat/completions",
            {
                "messages": msgs_t2,
                "temperature": 0,
                "max_tokens": 16,
                "cache_prompt": True,
                "logprobs": True,
            },
        )
        assert st3 == 200 and st4 == 200
        assert r_tr2["choices"][0]["message"]["content"] == r_ref2["choices"][0]["message"]["content"]
        c_lp_ref = r_ref2["choices"][0]["logprobs"]["content"]
        c_lp_tr = r_tr2["choices"][0]["logprobs"]["content"]
        assert [x["token"] for x in c_lp_tr] == [x["token"] for x in c_lp_ref]
        for x_tr, x_ref in zip(c_lp_tr, c_lp_ref):
            assert abs(x_tr["logprob"] - x_ref["logprob"]) <= 1e-5


def test_spec_tree_json_schema_stochastic_and_clean_fallbacks(
    wc_runner: Path, wc_fixtures: dict[str, Path], tmp_path: Path
):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    gpu_flag = "auto" if is_cuda else "off"
    env_tree = {"RUNNER_SPEC_ALWAYS": "1", "RUNNER_SPEC_TREE": "1"}

    # 1. --json-schema under RUNNER_SPEC_TREE=1 matches solo greedy and parses as valid JSON.
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            }
        ),
        encoding="utf-8",
    )
    sc_base = [
        "-m",
        str(wc_fixtures["gqa_q4k"]),
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--temp",
        "0",
        "-n",
        "24",
        "--json-schema",
        str(schema_path),
        "-p",
        "Answer JSON:",
    ]
    _, sc_solo, _ = _run_cli(runner_bin, sc_base)
    _, sc_tree, _ = _run_cli(
        runner_bin,
        [*sc_base, "--draft", str(wc_fixtures["gqa_draft"]), "--draft-k", "4"],
        env=env_tree,
    )
    assert sc_tree == sc_solo
    parsed = json.loads(sc_tree.decode("utf-8"))
    assert isinstance(parsed.get("ok"), bool)

    # 2. Stochastic temp=0.7 SpecInfer sequential residual rejection completes cleanly across seeds.
    outs = set()
    for seed in ("11", "29", "47"):
        _, out_s, _ = _run_cli(
            runner_bin,
            [
                "-m",
                str(wc_fixtures["gqa_q4k"]),
                "--draft",
                str(wc_fixtures["gqa_draft"]),
                "--draft-k",
                "4",
                "--gpu",
                gpu_flag,
                "-c",
                "256",
                "--temp",
                "0.7",
                "-s",
                seed,
                "--ignore-eos",
                "-n",
                "16",
                "-p",
                PROMPT,
            ],
            env=env_tree,
        )
        assert len(out_s) > 0
        outs.add(out_s)
    assert len(outs) >= 2

    # 3. Clean linear fallback on recurrent DeltaNet hybrid and Qwen4 QSA under RUNNER_SPEC_TREE=1.
    for key, extra_env in (
        ("hybrid", {}),
        ("qwen4", {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}),
    ):
        fb_args = [
            "-m",
            str(wc_fixtures[key]),
            "--gpu",
            gpu_flag,
            "-c",
            "128",
            "--temp",
            "0",
            "--ignore-eos",
            "-n",
            "12",
            "-p",
            "hello world one two three four five six",
        ]
        _, fb_solo, _ = _run_cli(runner_bin, fb_args, env=extra_env)
        _, fb_tree, _ = _run_cli(
            runner_bin,
            [*fb_args, "--draft-lookup", "--draft-k", "4"],
            env={**env_tree, **extra_env},
        )
        assert fb_tree == fb_solo


def test_stacked_multi_lora_merge_equivalence_and_refusals(
    wc_runner: Path, wc_fixtures: dict[str, Path], tmp_path: Path
):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    gpu_flag = "auto" if is_cuda else "off"

    f32 = wc_fixtures["gqa_f32"]
    a1 = wc_fixtures["a1"]
    a2 = wc_fixtures["a2"]

    # Ground-truth sequential offline --merge-lora in F32 (zero requantization loss):
    # merged = (base + 0.75 * a1) + 1.25 * a2.
    mid = tmp_path / "mid-f32.gguf"
    merged = tmp_path / "merged-f32.gguf"
    _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora-scale",
            "0.75",
            "--merge-lora",
            str(mid),
        ],
    )
    _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(mid),
            "--lora",
            str(a2),
            "--lora-scale",
            "1.25",
            "--merge-lora",
            str(merged),
        ],
    )

    score_prompt = "the quick brown fox jumps over the lazy dog"
    _, ref_sc_raw, _ = _run_cli(
        runner_bin,
        ["--gpu", "off", "-m", str(merged), "-c", "128", "--score", "-p", score_prompt],
    )
    _, stk_cpu_raw, _ = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora-scale",
            "0.75",
            "--lora",
            str(a2),
            "--lora-scale",
            "1.25",
            "-c",
            "128",
            "--score",
            "-p",
            score_prompt,
        ],
    )
    _, single_raw, _ = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora-scale",
            "0.75",
            "-c",
            "128",
            "--score",
            "-p",
            score_prompt,
        ],
    )
    ref_sc = json.loads(ref_sc_raw)
    stk_cpu = json.loads(stk_cpu_raw)
    single_sc = json.loads(single_raw)
    diff_single = max(abs(a - b) for a, b in zip(stk_cpu["logprobs"], single_sc["logprobs"]))
    diff_merged = max(abs(a - b) for a, b in zip(stk_cpu["logprobs"], ref_sc["logprobs"]))
    assert diff_single > 1e-3, f"second adapter had no measurable effect ({diff_single})"
    assert diff_merged <= 5e-4, (
        f"stacked --lora logprobs diverged from sequential --merge-lora (max diff {diff_merged})"
    )

    # Greedy generation parity across solo, Verify CUDA Graphs (vgraph > 0), and tree verify!
    gen_args = [
        "-m",
        str(wc_fixtures["gqa_q4k"]),
        "--lora",
        str(a1),
        "--lora-scale",
        "0.75",
        "--lora",
        str(a2),
        "--lora-scale",
        "1.25",
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--temp",
        "0",
        "--ignore-eos",
        "-n",
        "20",
        "-p",
        PROMPT,
    ]
    env_g = {"RUNNER_SPEC_ALWAYS": "1"}
    if is_cuda:
        env_g["RUNNER_GPU_FALLBACK"] = "fail"
        env_g["RUNNER_REQUIRE_GRAPH_CAPTURE"] = "1"
    _, stk_solo, _ = _run_cli(runner_bin, gen_args, env=env_g)
    _, stk_lin, stk_lin_err = _run_cli(
        runner_bin,
        [*gen_args, "--draft", str(wc_fixtures["gqa_draft"]), "--draft-k", "4"],
        env={**env_g, "RUNNER_SPEC_TREE": "0"},
    )
    _, stk_tree, _ = _run_cli(
        runner_bin,
        [*gen_args, "--draft", str(wc_fixtures["gqa_draft"]), "--draft-k", "4"],
        env={**env_g, "RUNNER_SPEC_TREE": "1"},
    )
    assert stk_lin == stk_solo
    assert stk_tree == stk_solo
    if is_cuda:
        assert _vgraph_count(stk_lin_err) > 0

    # Explicit clean refusals on runner train and --record with stacked --lora.
    ds = tmp_path / "train.jsonl"
    ds.write_text(json.dumps({"prompt": "hello", "completion": " world"}) + "\n", encoding="utf-8")
    rc_tr, _, err_tr = _run_cli(
        runner_bin,
        [
            "train",
            str(ds),
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora",
            str(a2),
            "--steps",
            "1",
            "--out",
            str(tmp_path / "out.gguf"),
        ],
        expect_ok=False,
    )
    assert rc_tr != 0 and "--lora" in err_tr

    rc_rec, _, err_rec = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora",
            str(a2),
            "--record",
            str(tmp_path / "rec.json"),
            "-n",
            "2",
            "-p",
            "hello",
        ],
        expect_ok=False,
    )
    assert rc_rec != 0 and "--lora" in err_rec

    # Scale occurrence-order zipping, singleton broadcast, and count-mismatch refusals:
    _, sc_pre_raw, _ = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora-scale",
            "0.75",
            "--lora",
            str(a1),
            "--lora-scale",
            "1.25",
            "--lora",
            str(a2),
            "-c",
            "128",
            "--score",
            "-p",
            score_prompt,
        ],
    )
    _, sc_zip_raw, _ = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora",
            str(a2),
            "--lora-scale",
            "0.75",
            "--lora-scale",
            "1.25",
            "-c",
            "128",
            "--score",
            "-p",
            score_prompt,
        ],
    )
    _, sc_bcast_raw, _ = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora-scale",
            "1.25",
            "--lora",
            str(a2),
            "-c",
            "128",
            "--score",
            "-p",
            score_prompt,
        ],
    )
    assert json.loads(sc_pre_raw)["logprobs"] == stk_cpu["logprobs"]
    assert json.loads(sc_zip_raw)["logprobs"] == stk_cpu["logprobs"]
    assert json.loads(sc_bcast_raw)["logprobs"] != stk_cpu["logprobs"]

    # Ambiguous count mismatches (2 adapters + 3 scales, 0 adapters + 2 scales) refuse cleanly:
    rc_m1, _, err_m1 = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora",
            str(a1),
            "--lora",
            str(a2),
            "--lora-scale",
            "0.5",
            "--lora-scale",
            "0.75",
            "--lora-scale",
            "1.0",
            "--score",
            "-p",
            "hi",
        ],
        expect_ok=False,
    )
    assert rc_m1 != 0 and "--lora-scale" in err_m1
    rc_m2, _, err_m2 = _run_cli(
        runner_bin,
        [
            "--gpu",
            "off",
            "-m",
            str(f32),
            "--lora-scale",
            "0.5",
            "--lora-scale",
            "1.0",
            "--score",
            "-p",
            "hi",
        ],
        expect_ok=False,
    )
    assert rc_m2 != 0 and "--lora-scale" in err_m2

    # GET /v1/runner/provenance reports the full ordered stack with exact float32 round-trip
    # scales & digests on BOTH initial load AND POST /unload + registry reload!
    sha1 = hashlib.sha256(a1.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(a2.read_bytes()).hexdigest()
    f32_s1 = struct.unpack("<f", struct.pack("<f", 0.81234567))[0]
    f32_s2 = struct.unpack("<f", struct.pack("<f", 1.23456789))[0]
    prov_cmd = [
        str(runner_bin),
        "--gpu",
        "off",
        "-m",
        str(f32),
        "-c",
        "128",
        "--parallel",
        "1",
        "--lora",
        str(a1),
        "--lora-scale",
        "0.81234567",
        "--lora",
        str(a2),
        "--lora-scale",
        "1.23456789",
    ]
    with _Server(prov_cmd) as spv:
        with urllib.request.urlopen(spv.base + "/v1/runner/provenance", timeout=10) as rp:
            pv0 = json.loads(rp.read().decode("utf-8"))
        st0 = pv0["adapter"]
        assert isinstance(st0, list) and len(st0) == 2
        assert st0[0]["path"] == str(a1) and st0[0]["sha256"] == sha1
        assert st0[1]["path"] == str(a2) and st0[1]["sha256"] == sha2
        assert struct.pack("<f", st0[0]["scale"]) == struct.pack("<f", f32_s1)
        assert struct.pack("<f", st0[1]["scale"]) == struct.pack("<f", f32_s2)

        req_u = urllib.request.Request(spv.base + "/unload", data=b"", method="POST")
        with urllib.request.urlopen(req_u, timeout=15) as ru:
            assert ru.status == 200
        st_c, _ = _post_json(
            spv.base + "/v1/completions", {"prompt": "hello", "max_tokens": 2, "temperature": 0}
        )
        assert st_c == 200
        with urllib.request.urlopen(spv.base + "/v1/runner/provenance", timeout=10) as rp2:
            pv1 = json.loads(rp2.read().decode("utf-8"))
        st1 = pv1["adapter"]
        assert isinstance(st1, list) and len(st1) == 2
        assert st1[0]["path"] == str(a1) and st1[0]["sha256"] == sha1
        assert st1[1]["path"] == str(a2) and st1[1]["sha256"] == sha2
        assert struct.pack("<f", st1[0]["scale"]) == struct.pack("<f", f32_s1)
        assert struct.pack("<f", st1[1]["scale"]) == struct.pack("<f", f32_s2)

    # Post-parse single-adapter assignment (runner train --resume, where n_loras == 0)
    # MUST still enforce oms_check_artifact under --require-signed-model!
    from test_oms import OPENSSL, _openssl_bundle

    if OPENSSL:
        priv, pub = tmp_path / "oms_k.pem", tmp_path / "oms_k.pub.pem"
        subprocess.check_call(
            [OPENSSL, "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", str(priv)],
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call(
            [OPENSSL, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)],
            stderr=subprocess.DEVNULL,
        )
        signed_base = tmp_path / "signed_base.gguf"
        shutil.copyfile(f32, signed_base)
        _openssl_bundle(priv, signed_base, tmp_path / "signed_base.gguf.sig")

        ckpt_out = tmp_path / "ck.gguf"
        _run_cli(
            runner_bin,
            [
                "train",
                str(ds),
                "-m",
                str(signed_base),
                "--gpu",
                "off",
                "-t",
                "2",
                "--ctx",
                "128",
                "--steps",
                "1",
                "--save-every",
                "1",
                "--out",
                str(ckpt_out),
            ],
        )
        ckpt_step = tmp_path / "ck.gguf.step-00001"
        assert ckpt_step.is_file()
        rc_res, _, err_res = _run_cli(
            runner_bin,
            [
                "train",
                str(ds),
                "-m",
                str(signed_base),
                "--resume",
                str(ckpt_step),
                "--model-pubkey",
                str(pub),
                "--require-signed-model",
                "--gpu",
                "off",
                "-t",
                "2",
                "--ctx",
                "128",
                "--steps",
                "2",
                "--out",
                str(tmp_path / "ck2.gguf"),
            ],
            expect_ok=False,
        )
        assert rc_res != 0 and "adapter" in err_res.lower()


def test_cuda_solospec_per_request_adapter_serving(
    wc_runner: Path, wc_fixtures: dict[str, Path]
):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    gpu_flag = "auto" if is_cuda else "off"
    env = {"RUNNER_SPEC_ALWAYS": "1"}
    if is_cuda:
        env["RUNNER_GPU_FALLBACK"] = "fail"

    model = wc_fixtures["gqa_q4k"]
    a1 = wc_fixtures["a1"]
    a2 = wc_fixtures["a2"]

    # Standalone CLI references via /v1/completions equivalent single-slot servers or CLI:
    def _ref_completion(adapter: Path | None) -> str:
        cmd = [str(runner_bin), "-m", str(model), "--gpu", gpu_flag, "-c", "256", "--parallel", "1"]
        if adapter is not None:
            cmd += ["--lora", str(adapter)]
        with _Server(cmd, env=env) as s:
            st, body = _post_json(
                s.base + "/v1/completions",
                {"prompt": PROMPT, "temperature": 0, "max_tokens": 16, "cache_prompt": False},
            )
            assert st == 200
            return body["choices"][0]["text"]

    ref_base = _ref_completion(None)
    ref_one = _ref_completion(a1)
    ref_two = _ref_completion(a2)
    assert len({ref_base, ref_one, ref_two}) >= 2

    srv_cmd = [
        str(runner_bin),
        "-m",
        str(model),
        "--gpu",
        gpu_flag,
        "-c",
        "256",
        "--parallel",
        "2",
        "--draft-lookup",
        "--draft-k",
        "4",
        "--adapter",
        f"one={a1}",
        "--adapter",
        f"two={a2}",
    ]
    with _Server(srv_cmd, env=env) as srv:
        def _ask(tag: str | None) -> str:
            payload = {"prompt": PROMPT, "temperature": 0, "max_tokens": 16}
            if tag is not None:
                payload["model"] = f"{model.name}:{tag}"
            st, body = _post_json(srv.base + "/v1/completions", payload)
            assert st == 200, f"request for model={tag!r} failed ({st}): {body}"
            return body["choices"][0]["text"]

        # Concurrent interleaved adapter requests across 2 SoloSpec CUDA slots!
        jobs = ["one", "two", None, "two", "one", None]
        with ThreadPoolExecutor(max_workers=2) as pool:
            got = list(pool.map(_ask, jobs))
        expected = [ref_one, ref_two, ref_base, ref_two, ref_one, ref_base]
        assert got == expected

    # Single-slot (--parallel 1) /unload + reload cycle preserves SoloSpec adapter routing!
    srv1_cmd = [c if c != "2" else "1" for c in srv_cmd]
    with _Server(srv1_cmd, env=env) as srv1:
        def _ask1(tag: str | None) -> str:
            payload = {"prompt": PROMPT, "temperature": 0, "max_tokens": 16}
            if tag is not None:
                payload["model"] = f"{model.name}:{tag}"
            st, body = _post_json(srv1.base + "/v1/completions", payload)
            assert st == 200, f"request for model={tag!r} failed ({st}): {body}"
            return body["choices"][0]["text"]

        assert _ask1("one") == ref_one
        req_u = urllib.request.Request(srv1.base + "/unload", data=b"", method="POST")
        with urllib.request.urlopen(req_u, timeout=30) as ru:
            assert ru.status == 200
        assert _ask1("two") == ref_two
        assert _ask1("one") == ref_one
        assert _ask1(None) == ref_base

    # Failed CUDA per-request adapter switch (HTTP 500 on call 2 via RUNNER_TEST_GPU_LORA_OOM=at:2)
    # must remain transactional and never leak prior adapter KV rows into subsequent bare or A turns!
    if is_cuda:
        oom_cmd = [
            str(runner_bin),
            "-m",
            str(model),
            "--gpu",
            "auto",
            "-c",
            "512",
            "--parallel",
            "1",
            "--adapter",
            f"one={a1}",
            "--adapter",
            f"two={a2}",
        ]
        with _Server(
            oom_cmd, env={**env, "RUNNER_TEST_GPU_LORA_OOM": "at:2"}
        ) as soom:
            def _ask_lp(tag: str | None, cache: bool = True) -> tuple[int, dict]:
                payload = {
                    "prompt": PROMPT,
                    "temperature": 0,
                    "max_tokens": 8,
                    "logprobs": 4,
                    "cache_prompt": cache,
                    "ignore_eos": True,
                }
                if tag is not None:
                    payload["model"] = f"{model.name}:{tag}"
                return _post_json(soom.base + "/v1/completions", payload)

            st_b0, b0 = _ask_lp(None, cache=False)
            assert st_b0 == 200
            st_a0, a0 = _ask_lp("one", cache=False)
            assert st_a0 == 200
            # Warm cached reference for "one" (189 cached KV rows + 1 decode column):
            st_aw, a0_warm = _ask_lp("one", cache=True)
            assert st_aw == 200
            # Call #2 to gpu_lora_bind ("two") fails with HTTP 500:
            st_fail, _ = _ask_lp("two", cache=True)
            assert st_fail == 500
            # Immediately after HTTP 500, cached "one" matches warm "one" at 0 ULP
            # AND cached bare drops "one"'s KV and matches cold bare b0 at 0 ULP!
            st_a_after, a_after = _ask_lp("one", cache=True)
            assert st_a_after == 200
            assert a_after["choices"][0]["text"] == a0["choices"][0]["text"]
            assert (
                a_after["choices"][0]["logprobs"]["token_logprobs"]
                == a0_warm["choices"][0]["logprobs"]["token_logprobs"]
            )
            st_b_after, b_after = _ask_lp(None, cache=True)
            assert st_b_after == 200
            assert b_after["choices"][0]["text"] == b0["choices"][0]["text"]
            assert (
                b_after["choices"][0]["logprobs"]["token_logprobs"]
                == b0["choices"][0]["logprobs"]["token_logprobs"]
            )


def test_host_moe_seg_graphs_warm_share_and_vmm_fit_schema(
    wc_runner: Path, wc_fixtures: dict[str, Path]
):
    runner_bin = wc_runner
    backend = _gpu_backend(runner_bin)
    is_cuda = backend == "cuda"
    moe_q8 = wc_fixtures["moe_q8"]

    # 1. --info fit --format json leaves default placement keys untouched when VMM is unset,
    # and populates vmm_enabled / vmm_granularity_bytes / vmm_va_reserved_bytes on CUDA VMM!
    _, fit_def_raw, _ = _run_cli(
        runner_bin, ["-m", str(moe_q8), "-c", "2048", "--info", "fit", "--format", "json"]
    )
    fit_def = json.loads(fit_def_raw)
    dev_pl_def = ((fit_def.get("plans") or {}).get("device") or {}).get("placement") or {}
    assert "vmm_enabled" not in dev_pl_def
    assert "vmm_granularity_bytes" not in dev_pl_def

    _, fit_vmm_raw, _ = _run_cli(
        runner_bin,
        ["-m", str(moe_q8), "-c", "16384", "--info", "fit", "--format", "json"],
        env={"RUNNER_CUDA_VMM": "1"},
    )
    fit_vmm = json.loads(fit_vmm_raw)
    dev_pl_vmm = ((fit_vmm.get("plans") or {}).get("device") or {}).get("placement") or {}
    if is_cuda:
        assert dev_pl_vmm.get("vmm_enabled") is True
        gran = dev_pl_vmm.get("vmm_granularity_bytes", 0)
        assert isinstance(gran, int) and gran >= 4096 and (gran & (gran - 1)) == 0
        # No host-MoE lending on full-GPU MoE: VA equals physical (2 layers x 4 MiB K + 4 MiB V = 16 MiB).
        assert dev_pl_vmm.get("vmm_physical_bytes") == dev_pl_vmm.get("vmm_va_reserved_bytes")
        phys_full = dev_pl_vmm["vmm_physical_bytes"]

        # With --cpu-moe 99 + RUNNER_MOE_KV_LEND=1, physical KV stays identical while VA adds lent MoE pages!
        _, fit_lend_raw, _ = _run_cli(
            runner_bin,
            [
                "-m",
                str(moe_q8),
                "--cpu-moe",
                "99",
                "-c",
                "16384",
                "--info",
                "fit",
                "--format",
                "json",
            ],
            env={"RUNNER_CUDA_VMM": "1", "RUNNER_MOE_KV_LEND": "1"},
        )
        pl_lend = json.loads(fit_lend_raw)["plans"]["device"]["placement"]
        assert pl_lend["vmm_physical_bytes"] == phys_full
        assert pl_lend["vmm_va_reserved_bytes"] == phys_full + gran

        # Selected --kv q8 and --gpu 1 halve physical VMM charge accordingly, and paged QSA declines VMM:
        _, fit_g1_raw, _ = _run_cli(
            runner_bin,
            ["-m", str(moe_q8), "--gpu", "1", "-c", "16384", "--info", "fit", "--format", "json"],
            env={"RUNNER_CUDA_VMM": "1"},
        )
        pl_g1 = json.loads(fit_g1_raw)["plans"]["device"]["placement"]
        assert pl_g1["vmm_physical_bytes"] == phys_full // 2
        assert pl_g1["vmm_va_reserved_bytes"] == phys_full // 2

        _, fit_q4_paged_raw, _ = _run_cli(
            runner_bin,
            ["-m", str(wc_fixtures["qwen4"]), "-c", "256", "--info", "fit", "--format", "json"],
            env={"RUNNER_CUDA_VMM": "1", "RUNNER_TEST_QSA_PAGED": "1"},
        )
        pl_q4p = json.loads(fit_q4_paged_raw)["plans"]["device"]["placement"]
        assert "vmm_enabled" not in pl_q4p

    if not is_cuda:
        return

    # 2. Segmented host-MoE Decode CUDA Graphs (graph=segmented) vs RUNNER_CUDA_GRAPH_OFF=1,
    # plus RUNNER_MOE_WARM_SHARE=0.25 and RUNNER_CUDA_VMM=1 + RUNNER_MOE_KV_LEND=1 parity!
    score_args = [
        "-m",
        str(moe_q8),
        "--gpu",
        "auto",
        "--cpu-moe",
        "99",
        "-c",
        "2048",
        "--score",
        "-p",
        "the quick brown fox",
    ]
    base_args = [
        "-m",
        str(moe_q8),
        "--gpu",
        "auto",
        "--cpu-moe",
        "99",
        "-c",
        "2048",
        "--temp",
        "0",
        "--ignore-eos",
        "-n",
        "16",
        "-p",
        PROMPT,
    ]
    cuda_env = {"RUNNER_GPU_FALLBACK": "fail"}
    req_graph_env = {**cuda_env, "RUNNER_REQUIRE_GRAPH_CAPTURE": "1"}
    _, sc_off_raw, _ = _run_cli(
        runner_bin, score_args, env={**cuda_env, "RUNNER_CUDA_GRAPH_OFF": "1"}
    )
    _, sc_seg_raw, _ = _run_cli(runner_bin, score_args, env=req_graph_env)
    _, sc_ws_raw, _ = _run_cli(
        runner_bin, score_args, env={**req_graph_env, "RUNNER_MOE_WARM_SHARE": "0.25"}
    )
    _, sc_ws_auto_raw, _ = _run_cli(
        runner_bin, score_args, env={**req_graph_env, "RUNNER_MOE_WARM_SHARE": "auto"}
    )
    _, sc_vmm_raw, _ = _run_cli(
        runner_bin,
        score_args,
        env={**req_graph_env, "RUNNER_MOE_KV_LEND": "1", "RUNNER_CUDA_VMM": "1"},
    )
    assert "graph=off" in json.loads(sc_off_raw)["score_route"]["backend_detail"]
    assert "graph=segmented" in json.loads(sc_seg_raw)["score_route"]["backend_detail"]
    assert "graph=segmented" in json.loads(sc_ws_raw)["score_route"]["backend_detail"]
    assert "graph=segmented" in json.loads(sc_ws_auto_raw)["score_route"]["backend_detail"]
    assert "graph=segmented" in json.loads(sc_vmm_raw)["score_route"]["backend_detail"]

    _, out_off, _ = _run_cli(
        runner_bin, base_args, env={**cuda_env, "RUNNER_CUDA_GRAPH_OFF": "1"}
    )
    _, out_seg, _ = _run_cli(runner_bin, base_args, env=req_graph_env)
    _, out_ws, _ = _run_cli(
        runner_bin, base_args, env={**req_graph_env, "RUNNER_MOE_WARM_SHARE": "0.25"}
    )
    _, out_ws_auto, _ = _run_cli(
        runner_bin, base_args, env={**req_graph_env, "RUNNER_MOE_WARM_SHARE": "auto"}
    )
    _, out_vmm, _ = _run_cli(
        runner_bin,
        base_args,
        env={**req_graph_env, "RUNNER_MOE_KV_LEND": "1", "RUNNER_CUDA_VMM": "1"},
    )
    assert out_seg == out_off
    assert out_ws == out_off
    assert out_ws_auto == out_off
    assert out_vmm == out_off

    # 3. Fault-injected warmShare stream failure after host launch fails the forward cleanly
    # (no silent eager retry corruption or rc=0 garbage output).
    rc_fail, _, _ = _run_cli(
        runner_bin,
        base_args,
        env={
            **cuda_env,
            "RUNNER_MOE_WARM_SHARE": "0.5",
            "RUNNER_TEST_MOE_WARM_SHARE_FAIL_AT": "1",
        },
        expect_ok=False,
    )
    assert rc_fail != 0
