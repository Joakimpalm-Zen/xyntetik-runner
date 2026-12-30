"""Darwin Metal regression gates for Wave 1-4 speedups and lossless DFlash2 block drafting.

Covers:
1. Ordinary chunked scoring (`RUNNER_SCORE_CHUNKED=1`, `spec_want_all` without `spec_exact`)
   across multiple full chunks plus a partial tail vs solo `--score`.
2. Per-layer variable `feed_forward_length` (`[1024, 1056]`) `hb`/`hb2` stride-skew bounds and
   `RUNNER_METAL_MM=0 RUNNER_METAL_MV=1` fused FFN verify exactness.
3. Qwen4 `spec_exact` verify across the QSA dense->sparse boundary (`qsa_kraw != NULL`,
   `gpu_metal_qwen4_qsa_dispatches() > 0`) and `hv=sk=64` non-128 state refold fallback.
4. Inkling-2 `E=512` grouped MoE histogram bounds (`T>=2` verify and `T>=16` MPP prefill) plus
   `28/28` `O(1)` fast partial verify commits on both `f32` and `q8` KV rings.
5. Synthetic `DFlash2DraftModel` end-to-end proposals (`drafted > 0` and `0-ULP` solo parity)
   and explicit load-time decline when `q4_fast_eligible` is false.
6. Modulo-2048 `DFlash2` KV/feature ring wrap -> rewind -> propose lower-bound invariant
   (`[0,2048) -> [2048,2052) -> rewind(2040) -> row 2040 -> propose(2041)` matching unwrapped
   `[4,2041)` draft IDs with `ring_lo == 4`) and `config.json` identity isolation in the shared
   weight cache across hardlinked `model.safetensors`.
"""
import filecmp
import json
import math
import os
import pathlib
import random
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from _nested_make import nested_make_env  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "conformance"))
from harness import find_runner  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="Darwin Metal regression suite")


@pytest.fixture(scope="module")
def runner_bin():
    exe = pathlib.Path(find_runner(ROOT))
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True, check=True).stdout)
    if not caps.get("gpu"):
        pytest.skip("Metal GPU unavailable")
    return str(exe)


@pytest.fixture(scope="module")
def probe_objects(runner_bin):
    # Helper builds can switch config.stamp. Match the executable under test
    # and ask make for its link inputs, excluding other tests' objects.
    linked = next((p for p in (ROOT / ".build").glob("*/runner")
                   if p.is_file() and filecmp.cmp(p, runner_bin, shallow=False)), None)
    assert linked, f"no matching build for {runner_bin}"
    result = subprocess.run(
        ["make", "-s", "--no-print-directory", f"OBJDIR={linked.parent.relative_to(ROOT)}",
         "print-dflash-objects"], cwd=ROOT, env=nested_make_env(),
        capture_output=True, text=True, check=True)
    objs = [str(ROOT / name) for name in result.stdout.splitlines()]
    assert objs and all(pathlib.Path(obj).is_file() for obj in objs), objs
    return objs


@pytest.fixture(scope="module")
def spec_id_bin(runner_bin):
    p = ROOT / "test-spec-identity"
    if not p.exists():
        subprocess.run(["make", f"PYTHON={sys.executable}", "test-spec-identity"],
                       cwd=ROOT, env=nested_make_env(), check=True)
    return str(p)


@pytest.fixture(scope="module")
def ink2_verify_bin(runner_bin):
    p = ROOT / "test-inkling2-verify"
    if not p.exists():
        subprocess.run(["make", f"PYTHON={sys.executable}", "test-inkling2-verify"],
                       cwd=ROOT, env=nested_make_env(), check=True)
    return str(p)


def _f32_to_bf16_bytes(vals):
    out = bytearray(len(vals) * 2)
    for i, v in enumerate(vals):
        bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        bf = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        struct.pack_into("<H", out, 2 * i, bf & 0xFFFF)
    return bytes(out)


def _write_dflash2_checkpoint(out_dir: pathlib.Path, hidden=256, inter=256, layers=2,
                              n_head=2, n_kv=1, vocab=264, block_size=8,
                              target_ids=(0, 1), is_causal=True, seed=7):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    q_dim = n_head * 128
    kv_dim = n_kv * 128
    dyn_dim = 4 * (hidden // 16)

    tensors = []

    def add_tensor(name, shape, scale=0.04):
        n = 1
        for d in shape:
            n *= d
        if len(shape) == 1 and ("norm" in name):
            vals = [1.0 + 0.05 * math.sin(i * 0.13) for i in range(n)]
        else:
            vals = [(rng.random() * 2.0 - 1.0) * scale for _ in range(n)]
        raw = _f32_to_bf16_bytes(vals)
        pad = (16 - (len(raw) % 16)) % 16
        tensors.append((name, list(shape), raw, pad))

    add_tensor("fc.weight", [hidden, len(target_ids) * hidden])
    add_tensor("hidden_norm.weight", [hidden])
    add_tensor("norm.weight", [hidden])
    add_tensor("mask_embedding", [hidden], scale=0.1)
    add_tensor("candidate_selector.hidden_projection.weight", [256, hidden])
    add_tensor("candidate_selector.predecessor_codebook", [vocab, 256])
    add_tensor("candidate_selector.successor_codebook", [vocab, 256])

    for l in range(layers):
        add_tensor(f"layers.{l}.input_layernorm.weight", [hidden])
        add_tensor(f"layers.{l}.attention_conv.base_kernel", [2, 2, hidden], scale=0.15)
        add_tensor(f"layers.{l}.attention_conv.kernel_projection.weight", [dyn_dim, hidden], scale=0.15)
        add_tensor(f"layers.{l}.self_attn.q_proj.weight", [q_dim, hidden], scale=0.15)
        add_tensor(f"layers.{l}.self_attn.k_proj.weight", [kv_dim, hidden], scale=0.15)
        add_tensor(f"layers.{l}.self_attn.v_proj.weight", [kv_dim, hidden], scale=0.15)
        add_tensor(f"layers.{l}.self_attn.q_norm.weight", [128])
        add_tensor(f"layers.{l}.self_attn.k_norm.weight", [128])
        add_tensor(f"layers.{l}.self_attn.o_proj.weight", [hidden, q_dim], scale=0.15)
        add_tensor(f"layers.{l}.post_attention_layernorm.weight", [hidden])
        add_tensor(f"layers.{l}.mlp_conv.base_kernel", [2, 2, hidden], scale=0.15)
        add_tensor(f"layers.{l}.mlp_conv.kernel_projection.weight", [dyn_dim, hidden], scale=0.15)
        add_tensor(f"layers.{l}.mlp.gate_proj.weight", [inter, hidden], scale=0.15)
        add_tensor(f"layers.{l}.mlp.up_proj.weight", [inter, hidden], scale=0.15)
        add_tensor(f"layers.{l}.mlp.down_proj.weight", [hidden, inter], scale=0.15)

    hdr_obj = {}
    off = 0
    for name, shape, raw, pad in tensors:
        hdr_obj[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw) + pad
    hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
    hpad = (16 - ((8 + len(hdr_bytes)) % 16)) % 16
    hdr_bytes += b" " * hpad

    with open(out_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, raw, pad in tensors:
            f.write(raw)
            if pad:
                f.write(b"\x00" * pad)

    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_kv,
        "head_dim": 128,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "is_causal": is_causal,
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": 1,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": list(target_ids),
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def test_chunked_score_matches_solo_on_metal(runner_bin, tmp_path):
    gguf = tmp_path / "dense256.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
                    "--layers", "2", "--n-embd", "256", "--n-ff", "512", "--head-dim", "64",
                    "--heads", "4:2", str(gguf)], check=True)
    txt = tmp_path / "corpus.txt"
    txt.write_text(
        "The lighthouse keeper recorded wind direction cloud cover swell height and fog hour "
        "every morning across forty eight tokens spanning two full chunks and a trailing tail.\n",
        encoding="utf-8",
    )
    pin = {
        **os.environ,
        "RUNNER_GPU_FALLBACK": "fail",
        "RUNNER_METAL_MM": "0",
        "RUNNER_METAL_MV": "0",
        "RUNNER_METAL_MVG": "0",
        "RUNNER_METAL_FUSE": "0",
        "RUNNER_METAL_ATTN_COOP": "0",
        "RUNNER_METAL_ATTN_TILE": "0",
        "RUNNER_METAL_ATTN_CHUNK": "0",
    }
    s0 = subprocess.run([runner_bin, "-m", str(gguf), "-c", "256", "--score", "8", "-f", str(txt)],
                        capture_output=True, text=True, check=True, env={**pin, "RUNNER_SCORE_CHUNKED": "0"})
    s1 = subprocess.run([runner_bin, "-m", str(gguf), "-c", "256", "--score", "8", "-f", str(txt)],
                        capture_output=True, text=True, check=True, env={**pin, "RUNNER_SCORE_CHUNKED": "1"})
    j0, j1 = json.loads(s0.stdout), json.loads(s1.stdout)
    assert j0["n_scored"] >= 35
    assert j0["score_route"]["backend"] == "metal"
    assert j1["score_route"]["backend"] == "metal"
    assert "solo" in j0["score_route"]["paths"]
    assert "keep" in j1["score_route"]["paths"]
    assert j1["score_route"]["paths"]["keep"]["rows_max"] >= 8
    assert j0["tokens"] == j1["tokens"]
    assert j0["logprobs"] == j1["logprobs"]
    assert j0["argmax"] == j1["argmax"]
    assert j0["top"] == j1["top"]
    for k in ("top1", "top1_rate", "nll_total", "nll_mean", "ppl"):
        assert j0[k] == j1[k]

    # Unpinned default Metal route must also populate all rows 0..n-1 with zero fallback
    def_env = {**os.environ, "RUNNER_GPU_FALLBACK": "fail"}
    d0 = json.loads(subprocess.run([runner_bin, "-m", str(gguf), "-c", "256", "--score", "8", "-f", str(txt)],
                                   capture_output=True, text=True, check=True,
                                   env={**def_env, "RUNNER_SCORE_CHUNKED": "0"}).stdout)
    d1 = json.loads(subprocess.run([runner_bin, "-m", str(gguf), "-c", "256", "--score", "8", "-f", str(txt)],
                                   capture_output=True, text=True, check=True,
                                   env={**def_env, "RUNNER_SCORE_CHUNKED": "1"}).stdout)
    assert d0["score_route"]["backend"] == "metal" and d1["score_route"]["backend"] == "metal"
    assert "keep" in d1["score_route"]["paths"] and d1["score_route"]["paths"]["keep"]["rows_max"] >= 8
    # Unpinned n=16 uses FP16-staged prefill GEMM vs n=1 FP32 GEMV; every row must be populated within FP16 tol
    assert d0["logprobs"] == pytest.approx(d1["logprobs"], abs=5e-3)
    assert sum(a == b for a, b in zip(d0["argmax"], d1["argmax"])) >= len(d0["argmax"]) - 2


def test_variable_ffn_widths_stride_skew_and_mm0_mv1_spec_identity(runner_bin, spec_id_bin, tmp_path):
    # 1. Exact codex-2 [1024, 1056] bound (3*1088 + 1024 = 4288 > 4*1056 = 4224) in F32
    gguf_1056 = tmp_path / "varff_1056.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
                    "--layers", "2", "--n-embd", "256", "--ffn-widths", "1024,1056",
                    "--head-dim", "64", "--heads", "4:2", str(gguf_1056)], check=True)
    r_1056 = subprocess.run([spec_id_bin, str(gguf_1056)], capture_output=True, text=True,
                            env={**os.environ, "RUNNER_GPU_FALLBACK": "fail"})
    assert r_1056.returncode == 0, r_1056.stdout + r_1056.stderr
    assert "byte-identical to solo steps" in r_1056.stdout

    # 2. 256-aligned variable [1024, 1280] quantized to Q4_K under RUNNER_METAL_MM=0 RUNNER_METAL_MV=1
    gguf_f32 = tmp_path / "varff_1280_f32.gguf"
    gguf_q4k = tmp_path / "varff_1280_q4k.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
                    "--layers", "2", "--n-embd", "256", "--ffn-widths", "1024,1280",
                    "--head-dim", "64", "--heads", "4:2", str(gguf_f32)], check=True)
    subprocess.run([runner_bin, "-m", str(gguf_f32), "--quantize", str(gguf_q4k), "--quant", "q4_k"],
                   capture_output=True, text=True, check=True)

    env = {**os.environ, "RUNNER_METAL_MM": "0", "RUNNER_METAL_MV": "1", "RUNNER_GPU_FALLBACK": "fail"}
    r = subprocess.run([spec_id_bin, str(gguf_q4k)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "byte-identical to solo steps" in r.stdout


def test_qwen4_spec_identity_qsa_boundary_and_state64_refold(spec_id_bin, tmp_path):
    # 1. Eligible 128-state Qwen4 crossing dense->sparse QSA boundary (TOPK=16)
    q4_qsa = tmp_path / "q4_qsa16.gguf"
    env_gen_128 = {
        **os.environ,
        "QWEN4EXP_TEST_EMBD": "256",
        "QWEN4EXP_TEST_FF_EXP": "256",
        "QWEN4EXP_TEST_STATE": "128",
        "QWEN4EXP_TEST_FUSED": "1",
        "QWEN4EXP_TEST_TOPK": "16",
        "QWEN4EXP_TEST_USED": "4",
    }
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(q4_qsa)],
                   check=True, env=env_gen_128)
    r_qsa = subprocess.run([spec_id_bin, str(q4_qsa)], capture_output=True, text=True,
                           env={**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1",
                                "RUNNER_TEST_QSA_CROSS": "1"})
    assert r_qsa.returncode == 0, r_qsa.stdout + r_qsa.stderr
    assert "byte-identical to solo steps" in r_qsa.stdout

    # 2. Non-128 state (hv=sk=64): must decline device keep rows cleanly and refold at 0-ULP
    q4_s64 = tmp_path / "q4_state64.gguf"
    env_gen_64 = {**env_gen_128, "QWEN4EXP_TEST_STATE": "64"}
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(q4_s64)],
                   check=True, env=env_gen_64)
    r_64 = subprocess.run([spec_id_bin, str(q4_s64)], capture_output=True, text=True,
                          env={**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"})
    assert r_64.returncode == 0, r_64.stdout + r_64.stderr
    assert "byte-identical to solo steps" in r_64.stdout


def test_inkling2_512_experts_and_fast_partial_commits(runner_bin, ink2_verify_bin, probe_objects, tmp_path):
    ink_512 = tmp_path / "ink2_e512.gguf"
    subprocess.run([sys.executable, str(ROOT / "tests" / "inkling2_tiny.py"),
                    str(ink_512), "--dense", "q8_0", "--verify", "--experts", "512", "--wide"], check=True)
    # T>=2 grouped verify + 28/28 O(1) Metal fast partial commits on f32 and q8
    for kv in ("f32", "q8"):
        rv = subprocess.run([ink2_verify_bin, str(ink_512), "cuda", kv],
                            capture_output=True, text=True)
        assert rv.returncode == 0, rv.stdout + rv.stderr
        assert "44 accept cases" in rv.stdout

    # T>=16 MPP prefill at E=512: verify first-use vs repeat T=24 prefill takes identical route & bits
    probe_c = tmp_path / "ink2_first_use.c"
    probe_bin = tmp_path / "ink2_first_use"
    probe_c.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runner.h"
#include "model.h"
#include "dflash.h"
#include "quants.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    f16_init();
    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.gpu_mode = GPU_AUTO;
    mp.n_ctx = 256;
    mp.n_batch = 64;
    model_t M;
    memset(&M, 0, sizeof M);
    assert(model_load(&M, argv[1], &mp));
    int nv = M.n_vocab;
    int32_t toks[24];
    for (int i = 0; i < 24; i++) toks[i] = (int32_t)((3 + 5 * i) % nv);
    float *r1 = malloc(sizeof(float) * (size_t)nv);
    float *r2 = malloc(sizeof(float) * (size_t)nv);
    assert(r1 && r2);

    unsigned long d0 = gpu_ink2_mpp_moe_dispatches();
    float *l1 = model_forward_batch(&M, toks, 24, 0, true);
    assert(l1 && !model_forward_failed(&M));
    memcpy(r1, l1, sizeof(float) * (size_t)nv);
    unsigned long d1 = gpu_ink2_mpp_moe_dispatches() - d0;

    // Exercise T=4 grouped Regime 1 in between, then re-run identical T=24 prefill at pos=0
    float *lm = model_forward_batch(&M, toks, 4, 0, true);
    assert(lm && !model_forward_failed(&M));

    unsigned long dm = gpu_ink2_mpp_moe_dispatches();
    float *l2 = model_forward_batch(&M, toks, 24, 0, true);
    assert(l2 && !model_forward_failed(&M));
    memcpy(r2, l2, sizeof(float) * (size_t)nv);
    unsigned long d2 = gpu_ink2_mpp_moe_dispatches() - dm;

    printf("mpp_capable=%d mpp_moe_dispatches first=%lu second=%lu\n",
           gpu_ink2_mpp_available() ? 1 : 0, d1, d2);
    assert(d1 == d2);
    if (gpu_ink2_mpp_available()) assert(d1 > 0);
    else assert(d1 == 0);
    assert(memcmp(r1, r2, sizeof(float) * (size_t)nv) == 0);
    free(r1);
    free(r2);
    model_free(&M);
    return 0;
}
""", encoding="utf-8")
    subprocess.run(["cc", "-O2", "-std=gnu11", "-DRUNNER_GPU_METAL", "-I", str(ROOT / "src"),
                    str(probe_c), *probe_objects, "-o", str(probe_bin),
                    "-lm", "-lpthread", "-framework", "Metal", "-framework", "Foundation"], check=True)
    subprocess.run([str(probe_bin), str(ink_512)], capture_output=True, text=True, check=True)
    subprocess.run([str(probe_bin), str(ink_512)], capture_output=True, text=True, check=True,
                   env={**os.environ, "RUNNER_TEST_METAL_NO_MPP": "1"})


def test_dflash2_end_to_end_proposals_and_ineligible_qwen4_decline(runner_bin, tmp_path):
    q4 = tmp_path / "q4_target.gguf"
    env_gen = {
        **os.environ,
        "QWEN4EXP_TEST_EMBD": "256",
        "QWEN4EXP_TEST_FF_EXP": "256",
        "QWEN4EXP_TEST_STATE": "128",
        "QWEN4EXP_TEST_FUSED": "1",
        "QWEN4EXP_TEST_USED": "4",
    }
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(q4)],
                   check=True, env=env_gen)
    vocab = 259

    df_dir = tmp_path / "q4_dflash2"
    _write_dflash2_checkpoint(df_dir, hidden=256, inter=256, layers=2, n_head=2, n_kv=1,
                              vocab=vocab, block_size=8, target_ids=(0, 1), is_causal=True)

    q4_env = {**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}
    solo = subprocess.run([runner_bin, "-m", str(q4), "-c", "256", "-p", "hello world test", "-n", "24", "--temp", "0"],
                          capture_output=True, check=True, env=q4_env)
    spec = subprocess.run([runner_bin, "-m", str(q4), "--draft", str(df_dir), "-c", "256",
                           "-p", "hello world test", "-n", "24", "--temp", "0"],
                          capture_output=True, check=True,
                          env={**q4_env, "RUNNER_SPEC_PROF": "1"})
    assert solo.stdout == spec.stdout
    err_txt = spec.stderr.decode("utf-8", "replace")
    assert "spec-prof:" in err_txt
    drafted = 0
    for ln in err_txt.splitlines():
        if ln.startswith("spec: ") and "drafted" in ln:
            for part in ln.split(","):
                if "drafted" in part:
                    drafted = int(part.strip().split()[0])
    assert drafted > 0, err_txt

    # --draft-conf-min 0.9999 truncates DFlash2 chains after the mandatory first proposal (drafted == rounds)
    # while keeping greedy output byte-for-byte identical to solo.
    conf_spec = subprocess.run([runner_bin, "-m", str(q4), "--draft", str(df_dir), "--draft-conf-min", "0.9999",
                                "-c", "256", "-p", "hello world test", "-n", "24", "--temp", "0"],
                               capture_output=True, check=True,
                               env={**q4_env, "RUNNER_SPEC_ALWAYS": "1"})
    assert solo.stdout == conf_spec.stdout
    conf_err = conf_spec.stderr.decode("utf-8", "replace")
    conf_rounds, conf_drafted = 0, 0
    for ln in conf_err.splitlines():
        if ln.startswith("spec: ") and "drafted" in ln:
            for part in ln.split(","):
                s = part.strip()
                if s.startswith("spec: "):
                    conf_rounds = int(s[len("spec: "):].split()[0])
                elif "drafted" in s:
                    conf_drafted = int(s.split()[0])
    assert 0 < conf_drafted == conf_rounds < drafted, conf_err

    # Explicit --draft-k 15 on a block_size=8 DFlash2 checkpoint clamps reported & effective width to 7
    capped = subprocess.run([runner_bin, "-m", str(q4), "--draft", str(df_dir), "--draft-k", "15",
                             "-c", "256", "-p", "hello world test", "-n", "12", "--temp", "0"],
                            capture_output=True, check=True, env=q4_env)
    assert "(7 tokens per round)" in capped.stderr.decode("utf-8", "replace")
    assert solo.stdout.startswith(capped.stdout[:12])

    # Disqualify q4_fast_eligible via RUNNER_TEST_QWEN4_ATTN_CHECK=1 -> explicit load-time decline
    declined = subprocess.run([runner_bin, "-m", str(q4), "--draft", str(df_dir), "-c", "256",
                               "-p", "hello", "-n", "4", "--temp", "0"],
                              capture_output=True, check=True,
                              env={**q4_env, "RUNNER_TEST_QWEN4_ATTN_CHECK": "1"})
    assert "Qwen4 target fast Metal graph is ineligible" in declined.stderr.decode("utf-8", "replace")


def test_dflash2_wrap_rewind_ring_bounds_and_config_cache_isolation(runner_bin, probe_objects, tmp_path):
    dense = tmp_path / "dense_ring.gguf"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
                    "--layers", "2", "--n-embd", "256", "--n-ff", "512", "--head-dim", "64",
                    "--heads", "4:2", "--ctx", "2304", str(dense)], check=True)
    vocab = 259

    df_dir8 = tmp_path / "df_b8"
    _write_dflash2_checkpoint(df_dir8, hidden=256, inter=256, layers=2, n_head=2, n_kv=1,
                              vocab=vocab, block_size=8, target_ids=(0, 1), is_causal=False)
    df_dir4 = tmp_path / "df_b4"
    df_dir4.mkdir()
    os.link(df_dir8 / "model.safetensors", df_dir4 / "model.safetensors")
    cfg4 = json.loads((df_dir8 / "config.json").read_text(encoding="utf-8"))
    cfg4["dflash_config"]["block_size"] = 3
    (df_dir4 / "config.json").write_text(json.dumps(cfg4), encoding="utf-8")

    probe_c = tmp_path / "dflash_probe.c"
    probe_bin = tmp_path / "dflash_probe"
    probe_c.write_text(r"""
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runner.h"
#include "model.h"
#include "dflash.h"
#include "quants.h"

int main(int argc, char **argv) {
    assert(argc == 4);
    const char *mpath = argv[1];
    const char *d8 = argv[2];
    const char *d4 = argv[3];
    f16_init();

    model_params mp;
    memset(&mp, 0, sizeof mp);
    mp.gpu_mode = GPU_AUTO;
    mp.n_ctx = 2304;
    mp.n_batch = 512;

    model_t A, B;
    memset(&A, 0, sizeof A);
    memset(&B, 0, sizeof B);
    assert(model_load(&A, mpath, &mp));
    assert(model_load(&B, mpath, &mp));

    // 1. Hardlinked safetensors + different config.json must NOT alias config metadata!
    dflash_rt *dfA = dflash_load(d8, &A, &mp);
    dflash_rt *dfB_cfg = dflash_load(d4, &B, &mp);
    assert(dfA && dfB_cfg);
    int k8 = dflash_default_k(dfA);
    int k4 = dflash_default_k(dfB_cfg);
    printf("k8=%d k4=%d\n", k8, k4);
    assert(k8 == 5 && k4 == 2);
    B.dflash = dfB_cfg;
    dflash_model_free(&B);
    model_free(&B);

    // Reload B with d8 as the clean unwrapped [4, 2041) oracle!
    memset(&B, 0, sizeof B);
    assert(model_load(&B, mpath, &mp));
    dflash_rt *dfB = dflash_load(d8, &B, &mp);
    assert(dfB);

    int nv = A.n_vocab;
    int32_t *seq = malloc(sizeof(int32_t) * 2060);
    assert(seq);
    for (int i = 0; i < 2060; i++) seq[i] = 2 + ((i * 17 + 3) % (nv - 4));
    // Put distinct tokens at [0..3] vs abandoned [2048..2051] so reading stale slots 0..3 changes attention!
    for (int i = 0; i < 4; i++) {
        seq[i] = 2 + i;
        seq[2048 + i] = nv - 5 - i;
    }

    int32_t outA[16] = {0}, outB[16] = {0};

    // Instance A: commit [0, 2048), then [2048, 2052) (overwriting slots 0..3!), rewind to 2040, feed 2040, propose at 2041
    for (int off = 0; off < 2048; off += 512)
        assert(model_forward_batch(&A, seq + off, 512, off, true) != NULL);
    assert(dflash_propose(dfA, &A, seq[2047], 2048, 7, 2304, NULL, 0, NULL, 0, true, outA) == 7);

    assert(model_forward_batch(&A, seq + 2048, 4, 2048, true) != NULL);
    assert(dflash_propose(dfA, &A, seq[2051], 2052, 7, 2304, NULL, 0, NULL, 0, true, outA) == 7);

    int kvp = -1, rlo = -1, flo = -1, fhi = -1;
    dflash_get_bounds(dfA, &kvp, &rlo, &flo, &fhi);
    printf("after 2052: kv=%d rlo=%d flo=%d fhi=%d\n", kvp, rlo, flo, fhi);
    assert(kvp == 2052 && rlo == 4 && flo == 4 && fhi == 2052);

    dflash_rewind(dfA, 2040);
    dflash_get_bounds(dfA, &kvp, &rlo, &flo, &fhi);
    printf("after rewind(2040): kv=%d rlo=%d flo=%d fhi=%d\n", kvp, rlo, flo, fhi);
    assert(kvp == 2040 && rlo == 4 && flo == 4 && fhi == 2040);

    int32_t new2040 = 11;
    assert(model_forward_batch(&A, &new2040, 1, 2040, true) != NULL);
    memset(outA, 0, sizeof outA);
    int ndA = dflash_propose(dfA, &A, new2040, 2041, 7, 2304, NULL, 0, NULL, 0, true, outA);
    assert(ndA == 7);
    dflash_get_bounds(dfA, &kvp, &rlo, &flo, &fhi);
    assert(kvp == 2041 && rlo == 4 && flo == 4 && fhi == 2041);

    // Instance B (oracle): run target [0, 2040) + new2040 at 2040, jump draft window cleanly from 4..2041
    // by resetting draft before capturing [4, 2040) + [2040, 2041) so slots 0..3 are NEVER included!
    assert(model_forward_batch(&B, seq, 4, 0, true) != NULL);
    dflash_rewind(dfB, 0); // clear [0..4), next capture starts at pos=4 -> ring_lo=4!
    for (int off = 4; off < 2040; ) {
        int step = 2040 - off;
        if (step > 512) step = 512;
        assert(model_forward_batch(&B, seq + off, step, off, true) != NULL);
        off += step;
    }
    assert(dflash_propose(dfB, &B, seq[2039], 2040, 7, 2304, NULL, 0, NULL, 0, true, outB) == 7);
    assert(model_forward_batch(&B, &new2040, 1, 2040, true) != NULL);
    memset(outB, 0, sizeof outB);
    int ndB = dflash_propose(dfB, &B, new2040, 2041, 7, 2304, NULL, 0, NULL, 0, true, outB);
    assert(ndB == 7);

    printf("drafts A:");
    for (int i = 0; i < 7; i++) printf(" %d", outA[i]);
    printf("\ndrafts B:");
    for (int i = 0; i < 7; i++) printf(" %d", outB[i]);
    printf("\n");
    assert(memcmp(outA, outB, 7 * sizeof(int32_t)) == 0);

    // Also test rewind BEFORE ring_lo (target_pos = 2 < ring_lo = 4) -> restarts empty interval at 2!
    dflash_rewind(dfA, 2);
    dflash_get_bounds(dfA, &kvp, &rlo, &flo, &fhi);
    assert(kvp == 2 && rlo == 2 && flo == 2 && fhi == 2);

    A.dflash = dfA;
    B.dflash = dfB;
    free(seq);
    model_free(&A);
    model_free(&B);
    printf("PASS: wrap-rewind-propose & config cache isolation\n");
    return 0;
}
""", encoding="utf-8")

    subprocess.run(["cc", "-O2", "-std=gnu11", "-DRUNNER_GPU_METAL", "-I", str(ROOT / "src"),
                    str(probe_c), *probe_objects, "-o", str(probe_bin), "-lm", "-lpthread",
                    "-framework", "Metal", "-framework", "Foundation"], check=True)
    rp = subprocess.run([str(probe_bin), str(dense), str(df_dir8), str(df_dir4)],
                        capture_output=True, text=True)
    assert rp.returncode == 0, rp.stdout + rp.stderr
    assert "PASS: wrap-rewind-propose & config cache isolation" in rp.stdout
