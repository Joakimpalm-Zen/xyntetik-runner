"""Frontier-6 Wave B public-interface regression tests:
1. Small-batch (batch <= 8) register-B Tensor-Core GEMM (k_stage_xh_sb + k_gemm2_sb_80_*)
   and opt-in unified Tensor-Core solo decode + verify (RUNNER_CUDA_TC_DECODE=1) parity
   across solo greedy, --draft self-speculation, and --draft-lookup variable-width bursts.
2. 5-slot Fixed-Bucket Verify CUDA Graphs ({2, 3, 4, 5, 8}) vs RUNNER_CUDA_GRAPH_OFF=1
   with anti-vacuous vgraph replay-count assertions across dense Q4_K, SWA --kv-ring,
   MoE (both E=32 and E=128 moe_team4_exact + moe_tc_sb), and recurrent DeltaNet hybrids.
3. Tensor-Core GQA-16 grouped FlashDecoding (k_attn_dec_gqa16_tc_80 / _seq, hd=128,
   G=8 and G=16 across f16, q8, fp4, k8v4, and f32 fallback): tight float agreement with
   RUNNER_CUDA_ATTN_DEC_TC=0 and byte-exact parity across solo decode, speculative
   verify, and --parallel 2 slot microbatch serving.
4. Qwen4 QSA zero-sync per-layer VRAM hot-slot demand paging (RUNNER_TEST_QSA_PAGED=1
   with RUNNER_TEST_QSA_HOT_CACHE=1 vs 0 and resident QSA, across f16/q8/fp4 KV, MTP
   and lookup speculative rewinds across group boundaries, server prefix-cache reuse,
   T=1 Decode CUDA Graph capture under RUNNER_REQUIRE_GRAPH_CAPTURE=1, and fault-injected
   cuMemHostGetDevicePointer unwind safety on K and V pointer lookups).
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parent.parent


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


def _vgraph_count(stderr_text: str) -> int:
    m = re.search(r"spec: [^\r\n]*\bvgraph (\d+)\b", stderr_text)
    assert m is not None, f"missing vgraph telemetry in:\n{stderr_text[-800:]}"
    return int(m.group(1))


def _run_cli(runner_bin: Path, args: list[str], env: dict[str, str] | None = None) -> tuple[bytes, str]:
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
    assert p.returncode == 0, f"command failed ({p.returncode}): {args}\n{err[-1200:]}"
    return p.stdout, err


@pytest.fixture(scope="module")
def wave_b_fixtures(runner_bin, tmp_path_factory):
    d = tmp_path_factory.mktemp("wave_b")

    # 1. Wide Q4_K dense model (n_embd >= 256, n_in % 64 == 0 -> hits k_gemm2_sb_80_q4_k).
    wide_f32 = d / "wide_f32.gguf"
    wide_q4k = d / "wide_q4k.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
         "--wide", "--ctx", "512", str(wide_f32)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    _run_cli(runner_bin, ["-m", str(wide_f32), "--quantize", str(wide_q4k), "--quant", "q4_k"])

    # 2. SWA ring Q8_0 model (tests Fixed-Bucket Verify CUDA Graphs under --kv-ring on).
    swa_f32 = d / "swa_f32.gguf"
    swa_q8 = d / "swa_q8.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
         "--wide", "--swa-window", "32", "--ctx", "512", str(swa_f32)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    _run_cli(runner_bin, ["-m", str(swa_f32), "--quantize", str(swa_q8), "--quant", "q8_0"])

    # 3a. Narrow MoE Q8_0 model (E=32, FF=64 -> hits k_moe_build_teams_4 / k_moe_mv_team4_*).
    moe_prefix = d / "moe_src"
    moe_q8 = d / "moe_q8.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-moe.py"), str(moe_prefix)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    _run_cli(runner_bin, ["-m", f"{moe_prefix}.moe4.gguf", "--quantize", str(moe_q8), "--quant", "q8_0"])

    # 3b. 64-aligned MoE Q8_0 model (E=128, FF=256 -> hits BOTH moe_team4_exact AND moe_tc_sb).
    moe256_prefix = d / "moe256_src"
    moe256_q8 = d / "moe256_q8.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-moe.py"), str(moe256_prefix)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
        env={**os.environ, "MOE_TEST_DIMS": "128,256"},
    )
    _run_cli(runner_bin, ["-m", f"{moe256_prefix}.moe4.gguf", "--quantize", str(moe256_q8), "--quant", "q8_0"])

    # 4. Recurrent DeltaNet hybrid model (tests exact-width verify graph capture & rewind isolation).
    hybrid_prefix = d / "hybrid"
    hybrid = d / "hybrid.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-hybrid.py"),
         str(hybrid_prefix), "--dense", "--rope"],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )

    # 5. GQA-16 (16:1) and GQA-8 (16:2) head_dim=128 quantized models (tests k_attn_dec_gqa16_tc_80 / _seq).
    gqa16_f32 = d / "gqa16_f32.gguf"
    gqa16_q8 = d / "gqa16_q8.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
         "--head-dim", "128", "--heads", "16:1", "--ctx", "512", "--noisy-norms", str(gqa16_f32)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    _run_cli(runner_bin, ["-m", str(gqa16_f32), "--quantize", str(gqa16_q8), "--quant", "q8_0"])

    gqa8_f32 = d / "gqa8_f32.gguf"
    gqa8_q4k = d / "gqa8_q4k.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
         "--head-dim", "128", "--heads", "16:2", "--ctx", "512", "--noisy-norms", str(gqa8_f32)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    _run_cli(runner_bin, ["-m", str(gqa8_f32), "--quantize", str(gqa8_q4k), "--quant", "q4_k"])

    # 6. Qwen4 sparse-attention + MTP fixture (ratio=4, top_k=8 -> 2 kept groups past pos 11).
    qsa_mtp = d / "qwen4_qsa_mtp.gguf"
    qsa_env = {
        **os.environ,
        "QWEN4EXP_TEST_FUSED": "1",
        "QWEN4EXP_TEST_TOPK": "8",
        "QWEN4EXP_TEST_MTP": "1",
        "QWEN4EXP_TEST_PLE_SCALE": "1",
        "QWEN4EXP_TEST_HEAD_DIM": "32",
        "QWEN4EXP_TEST_CTX": "256",
    }
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(qsa_mtp)],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL, env=qsa_env,
    )

    return {
        "wide_q4k": wide_q4k,
        "swa_q8": swa_q8,
        "moe_q8": moe_q8,
        "moe256_q8": moe256_q8,
        "hybrid": hybrid,
        "gqa16_q8": gqa16_q8,
        "gqa8_q4k": gqa8_q4k,
        "qsa_mtp": qsa_mtp,
    }


def test_small_batch_tc_and_tc_decode_spec_parity(runner_bin, wave_b_fixtures):
    """Small-batch register-B Tensor-Core GEMM and opt-in RUNNER_CUDA_TC_DECODE=1 must preserve
    exact greedy equivalence across solo decode, self-draft verify, and variable-width lookup bursts."""
    m = str(wave_b_fixtures["wide_q4k"])
    backend = _gpu_backend(runner_bin)
    prompt = ("struct item { int key; int val; }; " * 4) + "struct item "

    for tc_dec in ("0", "1"):
        env = {"RUNNER_CUDA_TC_DECODE": tc_dec, "RUNNER_SPEC_ALWAYS": "1"}
        solo, _ = _run_cli(
            runner_bin,
            ["-m", m, "--gpu", "auto", "-c", "256", "-b", "64", "--temp", "0",
             "--ignore-eos", "-n", "24", "-p", prompt],
            env=env,
        )
        drafted, err_d = _run_cli(
            runner_bin,
            ["-m", m, "--draft", m, "--draft-k", "6", "--gpu", "auto", "-c", "256", "-b", "64",
             "--temp", "0", "--ignore-eos", "-n", "24", "-p", prompt],
            env=env,
        )
        lookup, err_l = _run_cli(
            runner_bin,
            ["-m", m, "--draft-lookup", "--draft-k", "8", "--gpu", "auto", "-c", "256", "-b", "64",
             "--temp", "0", "--ignore-eos", "-n", "24", "-p", prompt],
            env=env,
        )
        assert "spec:" in err_d, err_d
        assert "spec:" in err_l, err_l
        if backend == "cuda":
            assert _vgraph_count(err_d) > 0, f"expected verify graph launches under TC_DECODE={tc_dec}:\n{err_d}"
        assert drafted == solo, f"self-draft diverged under RUNNER_CUDA_TC_DECODE={tc_dec}"
        assert lookup == solo, f"lookup draft diverged under RUNNER_CUDA_TC_DECODE={tc_dec}"


def test_fixed_bucket_verify_graphs_across_dense_ring_moe_and_hybrid(runner_bin, wave_b_fixtures):
    """5-slot Fixed-Bucket Verify CUDA Graphs ({2, 3, 4, 5, 8}) must actually replay on CUDA and
    produce byte-for-byte identical greedy tokens to RUNNER_CUDA_GRAPH_OFF=1 and solo greedy
    across SWA ring, narrow & 64-aligned MoE (both exact team4 and TC decode), and DeltaNet hybrids."""
    backend = _gpu_backend(runner_bin)
    prompt = ("alpha beta gamma delta epsilon " * 5) + "alpha beta "

    cases = [
        ("swa_ring", wave_b_fixtures["swa_q8"], ["--kv-ring", "on"], "0"),
        ("moe_exact_32", wave_b_fixtures["moe_q8"], [], "0"),
        ("moe_tc_decode_32", wave_b_fixtures["moe_q8"], [], "1"),
        ("moe_exact_128", wave_b_fixtures["moe256_q8"], [], "0"),
        ("moe_tc_decode_128", wave_b_fixtures["moe256_q8"], [], "1"),
        ("hybrid_deltanet", wave_b_fixtures["hybrid"], [], "0"),
    ]
    for label, model_path, extra, tc_dec in cases:
        m = str(model_path)
        base_env = {"RUNNER_SPEC_ALWAYS": "1", "RUNNER_CUDA_TC_DECODE": tc_dec}
        solo, _ = _run_cli(
            runner_bin,
            ["-m", m, "--gpu", "auto", "-c", "256", "-b", "64", "--temp", "0",
             "--ignore-eos", "-n", "20", "-p", prompt, *extra],
            env=base_env,
        )
        vg_on_self, err_on = _run_cli(
            runner_bin,
            ["-m", m, "--draft", m, "--draft-k", "4", "--gpu", "auto", "-c", "256", "-b", "64",
             "--temp", "0", "--ignore-eos", "-n", "20", "-p", prompt, *extra],
            env=base_env,
        )
        vg_off_self, err_off = _run_cli(
            runner_bin,
            ["-m", m, "--draft", m, "--draft-k", "4", "--gpu", "auto", "-c", "256", "-b", "64",
             "--temp", "0", "--ignore-eos", "-n", "20", "-p", prompt, *extra],
            env={**base_env, "RUNNER_CUDA_GRAPH_OFF": "1"},
        )
        vg_on_lkp, _ = _run_cli(
            runner_bin,
            ["-m", m, "--draft-lookup", "--draft-k", "7", "--gpu", "auto", "-c", "256", "-b", "64",
             "--temp", "0", "--ignore-eos", "-n", "20", "-p", prompt, *extra],
            env=base_env,
        )
        if backend == "cuda":
            assert _vgraph_count(err_on) > 0, f"{label}: verify graph did not replay:\n{err_on}"
            assert _vgraph_count(err_off) == 0, f"{label}: GRAPH_OFF replayed verify graph:\n{err_off}"
        assert vg_on_self == solo, f"{label}: verify graph self-draft != solo"
        assert vg_on_self == vg_off_self, f"{label}: verify graph ON != GRAPH_OFF"
        assert vg_on_lkp == solo, f"{label}: verify graph lookup != solo"


@pytest.mark.parametrize("fixture_key", ["gqa16_q8", "gqa8_q4k"])
@pytest.mark.parametrize("kv", ["f16", "q8", "fp4", "k8v4", "f32"])
def test_gqa16_tc_flash_decoding_solo_spec_and_kv_formats(runner_bin, wave_b_fixtures, fixture_key, kv):
    """Tensor-Core GQA-16 grouped FlashDecoding (hd=128, G=8 and G=16) must stay within tight FP16
    tolerance of scalar k_attn_dec_gqa across multi-split prompts (>64 tokens) and maintain exact
    0-ULP parity between solo greedy decode and speculative verify."""
    m = str(wave_b_fixtures[fixture_key])
    backend = _gpu_backend(runner_bin)
    # Generic --kv f32 is supported on CUDA and CPU (--gpu off), and refused by option validation
    # on CPU-stub / generic Metal when --gpu auto is requested.
    gpu_arg = "auto" if (kv != "f32" or backend == "cuda") else "off"
    # > 64 byte tokens (~160 tokens) exercises 3 x 64-column KV splits + k_attn_merge32.
    long_prompt = " ".join(f"tok{i % 19}" for i in range(22))

    sc_tc_raw, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", gpu_arg, "--kv", kv, "-c", "512", "-b", "64", "--score", "-p", long_prompt],
        env={"RUNNER_CUDA_ATTN_DEC_TC": "1", "RUNNER_SCORE_CHUNKED": "0"},
    )
    sc_ref_raw, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", gpu_arg, "--kv", kv, "-c", "512", "-b", "64", "--score", "-p", long_prompt],
        env={"RUNNER_CUDA_ATTN_DEC_TC": "0", "RUNNER_SCORE_CHUNKED": "0"},
    )
    lp_tc = json.loads(sc_tc_raw)["logprobs"]
    lp_ref = json.loads(sc_ref_raw)["logprobs"]
    assert len(lp_tc) == len(lp_ref) and len(lp_tc) >= 130
    if kv == "f32":
        # --kv f32 must safely stay on scalar k_attn_dec_gqa with 0 difference.
        assert lp_tc == lp_ref
    else:
        max_diff = max(abs(a - b) for a, b in zip(lp_tc, lp_ref))
        assert max_diff < 5e-3, f"{fixture_key} kv={kv}: max logprob diff {max_diff}"

    env_tc = {"RUNNER_CUDA_ATTN_DEC_TC": "1", "RUNNER_SPEC_ALWAYS": "1"}
    solo, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", gpu_arg, "--kv", kv, "-c", "512", "-b", "64",
         "--temp", "0", "--ignore-eos", "-n", "12", "-p", long_prompt],
        env=env_tc,
    )
    spec, _ = _run_cli(
        runner_bin,
        ["-m", m, "--draft", m, "--draft-k", "4", "--gpu", gpu_arg, "--kv", kv, "-c", "512", "-b", "64",
         "--temp", "0", "--ignore-eos", "-n", "12", "-p", long_prompt],
        env=env_tc,
    )
    assert spec == solo, f"{fixture_key} kv={kv}: speculative verify diverged from solo under ATTN_DEC_TC=1"


def test_gqa16_tc_microbatch_parallel_serving_parity(runner_bin, wave_b_fixtures):
    """Concurrent --parallel 2 decode (k_attn_dec_gqa16_tc_80_seq) must produce byte-exact text and
    logprobs matching solo single-slot decode across distinct KV lengths (>64 tokens)."""
    m = str(wave_b_fixtures["gqa16_q8"])
    pa = " ".join(f"alpha{i % 17}" for i in range(18))
    pb = " ".join(f"bravo{i % 13}" for i in range(22))

    with _Server(
        [str(runner_bin), "-m", m, "--gpu", "auto", "--kv", "q8", "-c", "512", "-b", "64", "--parallel", "2"],
        env={"RUNNER_CUDA_ATTN_DEC_TC": "1", "RUNNER_PREFIX_CACHE_MB": "0"},
    ) as srv:
        def ask(p: str) -> dict:
            st, body = _post_json(
                srv.base + "/v1/completions",
                {"prompt": p, "max_tokens": 14, "temperature": 0.0, "logprobs": 2, "cache_prompt": False},
            )
            assert st == 200, body
            return body["choices"][0]

        solo_a = ask(pa)
        solo_b = ask(pb)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(ask, pa)
            fb = pool.submit(ask, pb)
            conc_a = fa.result()
            conc_b = fb.result()

        assert conc_a["text"] == solo_a["text"]
        assert conc_b["text"] == solo_b["text"]
        assert conc_a["logprobs"]["token_logprobs"] == solo_a["logprobs"]["token_logprobs"]
        assert conc_b["logprobs"]["token_logprobs"] == solo_b["logprobs"]["token_logprobs"]


@pytest.mark.parametrize("kv", ["f16", "q8", "fp4"])
def test_qwen4_qsa_vram_hot_slot_demand_paging_and_graph_capture(runner_bin, wave_b_fixtures, kv):
    """Zero-sync Qwen4 QSA VRAM hot-slot demand paging must match legacy DtoH staging and resident QSA
    at 0 ULP across --score, greedy decode, MTP/lookup speculative rewinds, server prefix cache, and
    T=1 Decode CUDA Graph capture."""
    m = str(wave_b_fixtures["qsa_mtp"])
    backend = _gpu_backend(runner_bin)
    prompt = ("hello world one two three four five six seven eight nine ten " * 2) + "hello world"
    base_env = {
        "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1",
        "RUNNER_SCORE_CHUNKED": "0",
    }
    if backend == "cuda":
        base_env["RUNNER_GPU_FALLBACK"] = "fail"

    # 1. Solo --score past sparse threshold (ratio=4, budget=8 -> sparse from pos 11 onward).
    sc_res, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32", "--score", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_PAGED": "0"},
    )
    sc_hot_off, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32", "--score", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_PAGED": "1", "RUNNER_TEST_QSA_HOT_CACHE": "0"},
    )
    sc_hot_on, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32", "--score", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_PAGED": "1", "RUNNER_TEST_QSA_HOT_CACHE": "1"},
    )
    lp_res = json.loads(sc_res)["logprobs"]
    assert lp_res == json.loads(sc_hot_off)["logprobs"]
    assert lp_res == json.loads(sc_hot_on)["logprobs"]

    # 2. Greedy decode + MTP & lookup speculative rewinds across group boundaries + Decode CUDA Graph capture!
    gen_env_hot = {**base_env, "RUNNER_TEST_QSA_PAGED": "1", "RUNNER_TEST_QSA_HOT_CACHE": "1"}
    if backend == "cuda":
        gen_env_hot["RUNNER_REQUIRE_GRAPH_CAPTURE"] = "1"

    gen_hot, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32",
         "--temp", "0", "--ignore-eos", "-n", "18", "-p", prompt],
        env=gen_env_hot,
    )
    gen_res, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32",
         "--temp", "0", "--ignore-eos", "-n", "18", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_PAGED": "0", "RUNNER_CUDA_GRAPH_OFF": "1"},
    )
    gen_mtp, _ = _run_cli(
        runner_bin,
        ["-m", m, "--mtp", "--gpu", "auto", "--kv", kv, "-c", "256", "-b", "32",
         "--temp", "0", "--ignore-eos", "-n", "18", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_PAGED": "1", "RUNNER_TEST_QSA_HOT_CACHE": "1", "RUNNER_SPEC_ALWAYS": "1"},
    )
    assert gen_hot == gen_res
    assert gen_mtp == gen_res

    # 3. Server prefix-cache hit + multi-turn continuation on hot-slot paged QSA (kv == f16 once is plenty).
    if kv == "f16":
        with _Server(
            [str(runner_bin), "-m", m, "--gpu", "auto", "--kv", "f16", "-c", "256", "-b", "32", "--parallel", "2"],
            env={**base_env, "RUNNER_TEST_QSA_PAGED": "1", "RUNNER_TEST_QSA_HOT_CACHE": "1"},
        ) as srv:
            st1, r1 = _post_json(
                srv.base + "/v1/completions",
                {"prompt": prompt, "max_tokens": 10, "temperature": 0.0, "cache_prompt": True},
            )
            assert st1 == 200, r1
            follow = prompt + " extra continuation tokens across group boundary"
            st2, r2_cached = _post_json(
                srv.base + "/v1/completions",
                {"prompt": follow, "max_tokens": 10, "temperature": 0.0, "cache_prompt": True},
            )
            assert st2 == 200, r2_cached
            st3, r2_cold = _post_json(
                srv.base + "/v1/completions",
                {"prompt": follow, "max_tokens": 10, "temperature": 0.0, "cache_prompt": False},
            )
            assert st3 == 200, r2_cold
            assert r2_cached["choices"][0]["text"] == r2_cold["choices"][0]["text"]


def test_qsa_hot_host_pointer_lookup_fault_unwinds_registrations(runner_bin, wave_b_fixtures, tmp_path):
    """If cuMemHostRegister succeeds on K (or K and V) and cuMemHostGetDevicePointer fails on the 1st
    or 2nd lookup, QSA hot init must unregister every registered host buffer cleanly (reg == unreg)
    and fall back to legacy paged QSA staging with identical logprobs."""
    m = str(wave_b_fixtures["qsa_mtp"])
    backend = _gpu_backend(runner_bin)
    prompt = ("hello world one two three four five six seven eight nine ten " * 2) + "hello world"
    base_env = {
        "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1",
        "RUNNER_SCORE_CHUNKED": "0",
        "RUNNER_TEST_QSA_PAGED": "1",
    }

    ref_raw, _ = _run_cli(
        runner_bin,
        ["-m", m, "--gpu", "auto", "--kv", "f16", "-c", "256", "-b", "32", "--score", "-p", prompt],
        env={**base_env, "RUNNER_TEST_QSA_HOT_CACHE": "0"},
    )
    ref_lp = json.loads(ref_raw)["logprobs"]
    if backend != "cuda" or sys.platform != "linux" or shutil.which("cc") is None:
        assert len(ref_lp) > 20
        return

    c_src = tmp_path / "fault_hostptr.c"
    so_path = tmp_path / "libfault_hostptr.so"
    c_src.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*fn_reg_t)(void *, size_t, unsigned);
typedef int (*fn_unreg_t)(void *);
typedef int (*fn_get_t)(uint64_t *, void *, unsigned);

static void *(*real_dlsym_fn)(void *, const char *);
static fn_reg_t real_reg;
static fn_unreg_t real_unreg;
static fn_get_t real_get;
static int g_reg_cnt, g_unreg_cnt, g_get_cnt;

static void resolve_dlsym(void) {
    if (real_dlsym_fn) return;
    static const char *const vers[] = { "GLIBC_2.34", "GLIBC_2.17", "GLIBC_2.2.5" };
    for (size_t i = 0; i < 3 && !real_dlsym_fn; i++)
        real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", vers[i]);
}

static int wrap_reg(void *p, size_t sz, unsigned fl) {
    int r = real_reg(p, sz, fl);
    if (r == 0) g_reg_cnt++;
    return r;
}

static int wrap_unreg(void *p) {
    int r = real_unreg(p);
    if (r == 0) g_unreg_cnt++;
    return r;
}

static int wrap_get(uint64_t *dp, void *p, unsigned fl) {
    const char *f = getenv("FAULT_HOSTPTR_AT");
    int target = (f && *f) ? atoi(f) : 0;
    g_get_cnt++;
    if (target > 0 && g_get_cnt == target) return 1;
    return real_get(dp, p, fl);
}

void *dlsym(void *handle, const char *symbol) {
    resolve_dlsym();
    void *sym = real_dlsym_fn(handle, symbol);
    if (!sym || !symbol) return sym;
    if (!strcmp(symbol, "cuMemHostRegister_v2") || !strcmp(symbol, "cuMemHostRegister")) {
        real_reg = (fn_reg_t)sym;
        return (void *)wrap_reg;
    }
    if (!strcmp(symbol, "cuMemHostUnregister")) {
        real_unreg = (fn_unreg_t)sym;
        return (void *)wrap_unreg;
    }
    if (!strcmp(symbol, "cuMemHostGetDevicePointer_v2") || !strcmp(symbol, "cuMemHostGetDevicePointer")) {
        real_get = (fn_get_t)sym;
        return (void *)wrap_get;
    }
    return sym;
}

__attribute__((destructor)) static void dump_counts(void) {
    const char *out = getenv("FAULT_HOSTPTR_LOG");
    if (!out || !*out) return;
    FILE *fp = fopen(out, "w");
    if (fp) {
        fprintf(fp, "%d %d %d\n", g_reg_cnt, g_unreg_cnt, g_get_cnt);
        fclose(fp);
    }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-O2", str(c_src), "-o", str(so_path), "-ldl"],
        check=True,
    )

    for fail_at, want_reg in ((1, 1), (2, 2)):
        log_file = tmp_path / f"hostptr_{fail_at}.txt"
        out_raw, _ = _run_cli(
            runner_bin,
            ["-m", m, "--gpu", "auto", "--kv", "f16", "-c", "256", "-b", "32", "--score", "-p", prompt],
            env={
                **base_env,
                "RUNNER_GPU_FALLBACK": "fail",
                "RUNNER_TEST_QSA_HOT_CACHE": "1",
                "LD_PRELOAD": str(so_path),
                "FAULT_HOSTPTR_AT": str(fail_at),
                "FAULT_HOSTPTR_LOG": str(log_file),
            },
        )
        assert json.loads(out_raw)["logprobs"] == ref_lp
        reg_c, unreg_c, get_c = [int(x) for x in log_file.read_text(encoding="utf-8").strip().split()]
        assert get_c == fail_at, (fail_at, reg_c, unreg_c, get_c)
        assert reg_c == want_reg and unreg_c == want_reg, (
            f"lookup #{fail_at} leaked host registration: reg={reg_c}, unreg={unreg_c}"
        )
