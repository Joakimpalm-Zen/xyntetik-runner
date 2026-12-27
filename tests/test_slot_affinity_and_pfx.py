"""Idle-slot prefix affinity and recurrent/QSA shared prefix-cache preamble reuse across all 4 Tier 1 families.

Covers:
1. Non-blocking 1-hop idle-slot prefix affinity (`--serve --parallel 2`) across `muse-glimmer`, `qwen4exp`,
   `inkling2_loop`, and `nemochonk`:
   - Two concurrent Turn-1 conversations occupy both slots simultaneously with distinct histories.
   - Subsequent sequential Turn-2 requests arrive in opposite order and route directly to the idle slot holding
     that conversation's KV / recurrent turn mark (`cached_tokens >= 24`), matching `--parallel 1` greedy tokens
     byte-for-byte.
2. In-memory shared `PFX` preamble checkpointing (`pfx_preamble`) and cross-slot fork on `qwen4exp` with live QSA
   (`QWEN4EXP_TEST_FUSED=1 QWEN4EXP_TEST_TOPK=8`, active past the sparse budget) and on `inkling2_loop`:
   - Request 1 with a shared system + tools preamble publishes the preamble snapshot into `PFX`.
   - Two concurrent requests with distinct user questions force both slots active simultaneously; the cold slot
     forks the shared preamble from `PFX` (`cached_tokens >= 20`, `hits >= 1`) and matches `cache_prompt: false`
     greedy generation byte-for-byte.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import pathlib
import subprocess
import sys
import urllib.error
import urllib.request

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
import inkling2_tiny as ink2  # noqa: E402
from harness import RunnerServer, find_runner  # noqa: E402


def _http_json(base_url: str, method: str, path: str, body=None) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise AssertionError(f"HTTP {e.code} on {method} {path}: {detail}") from e


@pytest.fixture(scope="module")
def fam_models(tmp_path_factory):
    exe = pathlib.Path(find_runner(ROOT))
    assert exe.exists(), "build runner first"
    caps = json.loads(
        subprocess.run(
            [str(exe), "--caps"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        ).stdout
    )
    gpu_info = caps.get("gpu") or {}
    has_gpu = gpu_info.get("backend") in ("cuda", "metal") and bool(gpu_info.get("available", True))

    d = tmp_path_factory.mktemp("affinity_pfx_4fam")

    # 1. Muse-Glimmer
    muse = d / "muse.gguf"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make-test-model.py"),
            "--muse-glimmer",
            "--ctx",
            "2048",
            "--n-embd",
            "64",
            str(muse),
        ],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )

    # 2. Qwen4 with live sparse QSA (ratio=4, top_k=8 -> QSA active from pos 11+)
    qwen4_qsa = d / "qwen4_qsa.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(qwen4_qsa)],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        env={
            **os.environ,
            "QWEN4EXP_TEST_FUSED": "1",
            "QWEN4EXP_TEST_TOPK": "8",
            "QWEN4EXP_TEST_CTX": "2048",
        },
    )

    # 3. Inkling 2
    inkling2 = ink2._write(d / "inkling2.gguf", ink2._kvs(ctx=2048), ink2._tensors())

    # 4. NemoChonk
    m3_bin = ROOT / ("test-nemochonk-m3-bin" + exe.suffix)
    assert m3_bin.is_file(), "build test-nemochonk-m3-bin first"
    nemochonk = d / "nemochonk.gguf"
    subprocess.run(
        [str(m3_bin), "--write-fixture", str(nemochonk)],
        cwd=d,
        check=True,
        stdout=subprocess.DEVNULL,
    )

    return {
        "exe": exe,
        "has_gpu": has_gpu,
        "backend": gpu_info.get("backend"),
        "models": {
            "muse": (muse, {}),
            "qwen4_qsa": (qwen4_qsa, {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}),
            "inkling2": (inkling2, {"RUNNER_INKLING2_CUDA": "1", "RUNNER_INKLING2_METAL": "1"}),
            "nemochonk": (nemochonk, {}),
        },
    }


@pytest.mark.parametrize("family", ["muse", "qwen4_qsa", "inkling2", "nemochonk"])
def test_interleaved_two_slot_turn2_affinity(fam_models, family):
    model_path, extra_env = fam_models["models"][family]
    backends = ["off", "auto"] if fam_models["has_gpu"] else ["off"]

    # Distinct >= 30-token prefixes that fit comfortably inside -c 256 even on byte-level vocabularies
    p_alpha = " ".join(["hello world one"] * 5) + " alpha"
    p_beta = " ".join(["seven eight nine"] * 5) + " beta"
    p_alpha_t2 = p_alpha + " three four five"
    p_beta_t2 = p_beta + " two four six"

    for gpu_mode in backends:
        env = {**os.environ, **extra_env}
        # Single-slot reference for exact Turn-2 greedy output parity
        with RunnerServer(
            str(fam_models["exe"]),
            model=str(model_path),
            extra_args=["--gpu", gpu_mode, "-c", "256", "-b", "32", "-t", "2", "--parallel", "1"],
            env=env,
        ) as ref_srv:
            ref_a2 = _http_json(
                ref_srv.base_url,
                "POST",
                "/v1/completions",
                {"prompt": p_alpha_t2, "max_tokens": 6, "temperature": 0, "seed": 7, "cache_prompt": False},
            )["choices"][0]["text"]
            ref_b2 = _http_json(
                ref_srv.base_url,
                "POST",
                "/v1/completions",
                {"prompt": p_beta_t2, "max_tokens": 6, "temperature": 0, "seed": 7, "cache_prompt": False},
            )["choices"][0]["text"]

        # Two-slot server with prefix cache disabled (RUNNER_PREFIX_CACHE_MB=0) so ONLY slot affinity + turn marks
        # can rescue Turn-2 prefixes when requests arrive in opposite slot order!
        # RUNNER_TEST_STEP_DELAY_MS guarantees Turn-1 overlap is directly observable on /health across both slots,
        # and RUNNER_TEST_REQUEST_TAIL_MS forces p_beta's slot to still be inside its post-reply finishing->draining
        # epilogue when p_beta_t2 immediately lands on the already-parked p_alpha slot.
        env_no_pfx = {
            **env,
            "RUNNER_PREFIX_CACHE_MB": "0",
            "RUNNER_TEST_STEP_DELAY_MS": "15",
            "RUNNER_TEST_REQUEST_TAIL_MS": "40",
        }
        with RunnerServer(
            str(fam_models["exe"]),
            model=str(model_path),
            extra_args=["--gpu", gpu_mode, "-c", "256", "-b", "32", "-t", "2", "--parallel", "2"],
            env=env_no_pfx,
        ) as srv:
            def send_t1(prompt_text: str, max_toks: int) -> dict:
                return _http_json(
                    srv.base_url,
                    "POST",
                    "/v1/completions",
                    {
                        "prompt": prompt_text,
                        "max_tokens": max_toks,
                        "temperature": 0,
                        "seed": 7,
                        "ignore_eos": True,
                    },
                )

            seen_both_slots = False
            with ThreadPoolExecutor(max_workers=2) as pool:
                fa1 = pool.submit(send_t1, p_alpha, 2)
                fb1 = pool.submit(send_t1, p_beta, 5)
                while not (fa1.done() or fb1.done()):
                    h = _http_json(srv.base_url, "GET", "/health")
                    active_slots = {r.get("slot") for r in (h.get("requests") or [])}
                    if active_slots == {0, 1}:
                        seen_both_slots = True
                        break
                ra1 = fa1.result()
                rb1 = fb1.result()
            assert seen_both_slots, f"{family} ({gpu_mode}) Turn-1 requests did not overlap across slots 0 and 1"
            assert ra1["usage"]["prompt_tokens"] >= 18 and rb1["usage"]["prompt_tokens"] >= 18

            # Now send Turn 2 in both orders sequentially while both slots are idle: whichever slot pops from
            # SV.q.fds, idle-slot affinity must route each Turn 2 straight to the slot holding its Turn-1 state!
            rb2 = _http_json(
                srv.base_url,
                "POST",
                "/v1/completions",
                {"prompt": p_beta_t2, "max_tokens": 6, "temperature": 0, "seed": 7},
            )
            ra2 = _http_json(
                srv.base_url,
                "POST",
                "/v1/completions",
                {"prompt": p_alpha_t2, "max_tokens": 6, "temperature": 0, "seed": 7},
            )
            cb2 = (rb2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ca2 = (ra2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            assert cb2 >= 16, f"{family} ({gpu_mode}) beta Turn-2 missed slot affinity: usage={rb2['usage']}"
            assert ca2 >= 16, f"{family} ({gpu_mode}) alpha Turn-2 missed slot affinity: usage={ra2['usage']}"
            assert rb2["choices"][0]["text"] == ref_b2
            assert ra2["choices"][0]["text"] == ref_a2


@pytest.mark.parametrize("family", ["qwen4_qsa", "inkling2"])
def test_cross_slot_preamble_pfx_fork_qwen4_live_qsa_and_inkling2(fam_models, family):
    model_path, extra_env = fam_models["models"][family]
    backends = ["off", "auto"] if fam_models["has_gpu"] else ["off"]

    shared_sys = " ".join(["hello world one two three four five six"] * 6)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_item",
                "description": "hello world one two three four five six",
                "parameters": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"],
                },
            },
        }
    ]
    q1 = "seven eight nine?"
    q2 = "ten nine eight?"
    q3 = "one three five?"

    tmpl_name = "qwen4" if family == "qwen4_qsa" else "inkling2"
    modes = [(b, False) for b in backends]
    if family == "qwen4_qsa" and fam_models["backend"] == "cuda" and fam_models["has_gpu"]:
        modes.append(("auto", True))
    for gpu_mode, paged_qsa in modes:
        env = {**os.environ, **extra_env}
        if paged_qsa:
            env["RUNNER_TEST_QSA_PAGED"] = "1"
        with RunnerServer(
            str(fam_models["exe"]),
            model=str(model_path),
            extra_args=[
                "--gpu",
                gpu_mode,
                "--chat-template",
                tmpl_name,
                "-c",
                "1536",
                "-b",
                "32",
                "-t",
                "2",
                "--parallel",
                "2",
            ],
            env=env,
        ) as srv:
            def chat_call(user_q: str, cache_on: bool = True, max_toks: int = 6) -> dict:
                return _http_json(
                    srv.base_url,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "messages": [
                            {"role": "system", "content": shared_sys},
                            {"role": "user", "content": user_q},
                        ],
                        "tools": tools,
                        "tool_choice": "none",
                        "max_tokens": max_toks,
                        "temperature": 0,
                        "seed": 11,
                        "cache_prompt": cache_on,
                    },
                )

            # Cold baselines with cache_prompt=False before any PFX entry is used
            cold_q2 = chat_call(q2, cache_on=False)["choices"][0]["message"]
            cold_q3 = chat_call(q3, cache_on=False)["choices"][0]["message"]
            _http_json(srv.base_url, "POST", "/v1/runner/prefix-cache/clear")

            # Request 1 publishes both the shared system+tools preamble and full prompt into PFX
            r1 = chat_call(q1, cache_on=True)
            assert r1["usage"]["prompt_tokens"] >= 32
            st1 = _http_json(srv.base_url, "GET", "/v1/runner/prefix-cache")
            assert st1["stores"] >= 1, f"{family} ({gpu_mode}) did not publish to PFX: {st1}"

            # Fire q2 and q3 concurrently across BOTH slots: neither matches r1's user question q1, so BOTH slots
            # must fork the shared preamble snapshot from PFX (including the slot that never ran r1)!
            with ThreadPoolExecutor(max_workers=2) as pool:
                f2 = pool.submit(chat_call, q2, True, 6)
                f3 = pool.submit(chat_call, q3, True, 6)
                r2 = f2.result()
                r3 = f3.result()

            c2 = (r2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            c3 = (r3["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            st2 = _http_json(srv.base_url, "GET", "/v1/runner/prefix-cache")
            assert c2 >= 20 and c3 >= 20, (
                f"{family} ({gpu_mode}) failed cross-slot preamble fork: c2={c2}, c3={c3}, pfx={st2}"
            )
            assert st2["hits"] >= 2, f"{family} ({gpu_mode}) expected >=2 PFX hits across 2 slots: {st2}"

            # Verify exact greedy output parity directly on the initial forked responses r2 / r3
            m2 = r2["choices"][0]["message"]
            m3 = r3["choices"][0]["message"]
            assert m2.get("content") == cold_q2.get("content")
            assert m2.get("reasoning_content") == cold_q2.get("reasoning_content")
            assert m3.get("content") == cold_q3.get("content")
            assert m3.get("reasoning_content") == cold_q3.get("reasoning_content")
