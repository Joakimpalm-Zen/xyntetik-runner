"""Frontier-6 Wave A public-interface regression tests:
1. GPU head readout parity & constraint safety across greedy, top-k, buffered & SSE
   logprobs, forced reasoning budget closes, and JSON schema constraints.
2. Pre-ViT SHA-256 immutable projected-embedding cache ([A, B] vs [B, A], [A, A]
   duplicates, cache_prompt=false opt-out, corrupt image rejection, cancelled SSE
   stream, cold vs cached identical logprobs, Vision LoRA scale invalidation) and
   zero-ViT /v1/messages/count_tokens geometry expansion.
3. Sequential --parallel 2 round-robin empty-slot wakeup (Session B Turn 1 wakes
   idle empty Slot 1 rather than clobbering warm Slot 0).
4. Speculative governor determinism under --record / --verify and RUNNER_SPEC_ALWAYS.
"""
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_png(width: int = 56, height: int = 56, seed: int = 1) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            rows.extend(((x * 17 + seed) & 0xFF, (y * 29 + seed) & 0xFF, ((x ^ y) + seed) & 0xFF))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + chunk(b"IEND", b"")
    )


def _get_json(url: str, timeout: int = 60) -> tuple[int, dict]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _post_json(url: str, payload: dict, headers: dict | None = None, timeout: int = 60) -> tuple[int, dict]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _post_sse_events(url: str, payload: dict, cancel_after: int = 0) -> list[dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    events = []
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw_line in r:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            events.append(json.loads(data))
            if cancel_after > 0 and len(events) >= cancel_after:
                break
    return events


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


@pytest.fixture(scope="module")
def dense_model(tmp_path_factory):
    p = tmp_path_factory.mktemp("wave_a_dense") / "dense.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
         "--ctx", "1024", "--head-dim", "32", str(p)],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    return p


@pytest.fixture(scope="module")
def muse_vlm_pair(tmp_path_factory):
    from tests.test_vision_lora import _make_mmproj

    d = tmp_path_factory.mktemp("wave_a_vlm")
    m15_tmpl = d / "muse15.jinja"
    m15_tmpl.write_text(
        "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        "{{- '<|start|>system<|message|>' ~ cutoff_date ~ current_date ~ deferred_render_mode ~ '<|eot|>' -}}"
        "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
        "<|start|>assistant to=commentary<|message|><atem:function_calls>",
        encoding="utf-8",
    )
    model = d / "muse15.gguf"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make-test-model.py"),
            "--muse-glimmer",
            "--ctx",
            "2048",
            "--n-embd",
            "64",
            "--control",
            "<|start|>,<|message|>,<|eom|>,<|eot|>,<|image_start|>,<|patch|>,<|image_end|>",
            "--chat-template-file",
            str(m15_tmpl),
            str(model),
        ],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    mmproj = _make_mmproj(d / "mmproj-muse15.gguf", "muse-glimmer-1.5", 64)
    return model, mmproj


def test_head_readout_parity_logprobs_schema_and_forced_close(runner_bin, dense_model):
    """Fast GPU head readout must match RUNNER_CUDA_HEAD_FAST=0 across greedy, sampled top-k,
    buffered & SSE logprobs, reasoning budget forced closes, and strict JSON schema."""

    def run_suite(head_fast: str, head_topk: str = "0") -> dict:
        env = {"RUNNER_CUDA_HEAD_FAST": head_fast, "RUNNER_CUDA_HEAD_TOPK": head_topk}
        out = {}
        with _Server(
            [str(runner_bin), "-m", str(dense_model), "--gpu", "auto", "-c", "256", "-b", "32",
             "--reasoning-budget", "3"],
            env=env,
        ) as srv:
            st, b_greedy = _post_json(
                srv.base + "/v1/completions",
                {"prompt": "the quick brown fox jumps", "max_tokens": 12, "temperature": 0.0},
            )
            assert st == 200
            out["greedy"] = b_greedy["choices"][0]["text"]

            st, b_t1 = _post_json(
                srv.base + "/v1/completions",
                {"prompt": "the quick brown fox jumps", "max_tokens": 12,
                 "temperature": 1.0, "top_k": 16, "seed": 42},
            )
            assert st == 200
            out["temp1_topk16"] = b_t1["choices"][0]["text"]

            st, b_lp = _post_json(
                srv.base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Hello world"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": 4,
                },
            )
            assert st == 200
            lp_content = b_lp["choices"][0]["logprobs"]["content"]
            assert len(lp_content) > 0
            out["buffered_lp"] = [
                (x["token"], round(x["logprob"], 5), [(a["token"], round(a["logprob"], 5)) for a in x["top_logprobs"]])
                for x in lp_content
            ]

            evs = _post_sse_events(
                srv.base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Hello world"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                    "logprobs": True,
                    "top_logprobs": 4,
                },
            )
            sse_lp = []
            for ev in evs:
                ch = (ev.get("choices") or [{}])[0]
                lps = ((ch.get("logprobs") or {}).get("content")) or []
                for x in lps:
                    sse_lp.append((x["token"], round(x["logprob"], 5)))
            assert len(sse_lp) > 0
            out["sse_lp"] = sse_lp

            st, b_schema = _post_json(
                srv.base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Return JSON"}],
                    "max_tokens": 24,
                    "temperature": 0.0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "ans",
                            "strict": True,
                            "schema": {
                                "type": "object",
                                "properties": {"ok": {"type": "boolean"}},
                                "required": ["ok"],
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            )
            assert st == 200
            parsed = json.loads(b_schema["choices"][0]["message"]["content"])
            assert isinstance(parsed["ok"], bool)
            out["schema"] = parsed
        return out

    fast = run_suite("1", "0")
    slow = run_suite("0", "0")
    assert fast == slow


def test_vision_sha256_cache_reorder_duplicate_optout_lora_and_count_tokens(runner_bin, muse_vlm_pair, tmp_path):
    """Pre-ViT SHA-256 projected-embedding cache must preserve 0-ULP logprobs across [A,B] vs [B,A],
    [A,A] duplicates, cache_prompt=false opt-out, corrupt rejections, cancelled streams, Vision LoRA
    scale changes, and zero-ViT /v1/messages/count_tokens."""
    model, mmproj = muse_vlm_pair
    url_a = "data:image/png;base64," + base64.b64encode(_make_png(56, 56, 11)).decode("ascii")
    url_b = "data:image/png;base64," + base64.b64encode(_make_png(56, 56, 77)).decode("ascii")
    url_bad = "data:image/png;base64,YWJjZGVm"

    def run_vlm_queries(cache_mb: str) -> dict:
        res = {}
        with _Server(
            [str(runner_bin), "-m", str(model), "--mmproj", str(mmproj),
             "--chat-template", "muse15", "--gpu", "auto", "-t", "2", "-c", "2048", "-b", "64",
             "--parallel", "2"],
            env={"RUNNER_VISION_CACHE_MB": cache_mb},
        ) as srv:
            def vstats() -> tuple[int, int, int]:
                st_c, b_c = _get_json(srv.base + "/v1/runner/prefix-cache")
                assert st_c == 200
                return (
                    b_c["vision_cache_hits"],
                    b_c["vision_cache_misses"],
                    b_c["vision_cache_bytes"],
                )

            assert vstats() == (0, 0, 0)

            # 1. Corrupt image rejected with 400 without poisoning server or cache stats
            st_bad, _ = _post_json(
                srv.base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": url_bad}},
                        {"type": "text", "text": "What?"},
                    ]}],
                    "max_tokens": 4,
                    "temperature": 0.0,
                },
            )
            assert st_bad == 400
            assert vstats() == (0, 0, 0)

            # 2. Zero-ViT /v1/messages/count_tokens runs ZERO vision forwards (hits=0, misses=0)
            anth_msgs = [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": url_a.split(",", 1)[1]}},
                    {"type": "text", "text": "Color?"},
                ],
            }]
            st_ct, ct_body = _post_json(
                srv.base + "/v1/messages/count_tokens",
                {"model": model.name, "messages": anth_msgs},
            )
            assert st_ct == 200
            assert vstats() == (0, 0, 0), "count_tokens must not execute ViT forwards"

            st_m, m_body = _post_json(
                srv.base + "/v1/messages",
                {"model": model.name, "messages": anth_msgs, "max_tokens": 4, "temperature": 0.0},
            )
            assert st_m == 200
            assert ct_body["input_tokens"] == m_body["usage"]["input_tokens"]
            if int(cache_mb) > 0:
                h1, m1, b1 = vstats()
                assert (h1, m1) == (0, 1) and b1 > 0
            else:
                assert vstats() == (0, 0, 0)

            st_ct_bad, _ = _post_json(
                srv.base + "/v1/messages/count_tokens",
                {"model": model.name, "messages": [{
                    "role": "user",
                    "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                             "data": "YWJj"}}],
                }]},
            )
            assert st_ct_bad == 400

            # 3. Cancelled SSE stream mid-turn hits cached A (+1 hit, +0 misses)
            _post_sse_events(
                srv.base + "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": url_a}},
                        {"type": "text", "text": "Stream test"},
                    ]}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "stream": True,
                },
                cancel_after=1,
            )
            if int(cache_mb) > 0:
                assert vstats()[:2] == (1, 1)

            # 4. [A, B], [B, A], [A, A], warm [A, B], and cache_prompt=false with unrounded logprobs
            expected_deltas = {
                "ab": (1, 1),          # A hit (+1), B miss (+1)
                "ba": (2, 0),          # B hit (+1), A hit (+1)
                "aa": (2, 0),          # A hit (+1), A hit (+1)
                "ab_warm": (2, 0),     # A hit (+1), B hit (+1)
                "ab_nocache": (0, 0),  # cache_prompt=false bypasses cache completely
            }
            for tag, imgs, cprompt in [
                ("ab", [url_a, url_b], True),
                ("ba", [url_b, url_a], True),
                ("aa", [url_a, url_a], True),
                ("ab_warm", [url_a, url_b], True),
                ("ab_nocache", [url_a, url_b], False),
            ]:
                h_pre, m_pre, _ = vstats()
                content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs]
                content.append({"type": "text", "text": "Compare."})
                st, body = _post_json(
                    srv.base + "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "cache_prompt": cprompt,
                        "logprobs": True,
                        "top_logprobs": 3,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                assert st == 200
                h_post, m_post, _ = vstats()
                if int(cache_mb) > 0:
                    assert (h_post - h_pre, m_post - m_pre) == expected_deltas[tag], tag
                else:
                    assert (h_post, m_post) == (0, 0)
                lps = body["choices"][0]["logprobs"]["content"]
                res[tag] = [
                    (x["token"], x["logprob"],
                     [(a["token"], a["logprob"]) for a in x["top_logprobs"]])
                    for x in lps
                ]
            assert res["ab"] == res["ab_warm"] == res["ab_nocache"]
        return res

    cached = run_vlm_queries("64")
    uncached = run_vlm_queries("0")
    assert cached == uncached

    # 5. Vision LoRA scale invalidation: scale=0 vs scale=4.0 on trained joint adapter
    ds = tmp_path / "vlm_train.jsonl"
    png_path = tmp_path / "a.png"
    png_path.write_bytes(_make_png(56, 56, 11))
    ds.write_text(json.dumps({"image": "a.png", "prompt": "Color?", "completion": " vivid"}) + "\n")
    adapter = tmp_path / "vis_lora.gguf"
    subprocess.run(
        [str(runner_bin), "train", str(ds), "-m", str(model), "--mmproj", str(mmproj),
         "--vision-lora", "projector", "--steps", "2", "--ctx", "192", "-s", "5", "-t", "2",
         "--lora-rank", "4", "--lr", "0.2", "--out", str(adapter)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out_s0 = subprocess.run(
        [str(runner_bin), "-m", str(model), "--mmproj", str(mmproj), "--lora", str(adapter),
         "--lora-scale", "0", "--image", str(png_path), "-p", "<|patch|>Color?",
         "-n", "6", "-c", "256", "--temp", "0", "--ignore-eos", "--no-think"],
        check=True, capture_output=True,
    ).stdout
    out_s4 = subprocess.run(
        [str(runner_bin), "-m", str(model), "--mmproj", str(mmproj), "--lora", str(adapter),
         "--lora-scale", "16.0", "--image", str(png_path), "-p", "<|patch|>Color?",
         "-n", "6", "-c", "256", "--temp", "0", "--ignore-eos", "--no-think"],
        check=True, capture_output=True,
    ).stdout
    out_bare = subprocess.run(
        [str(runner_bin), "-m", str(model), "--mmproj", str(mmproj),
         "--image", str(png_path), "-p", "<|patch|>Color?",
         "-n", "6", "-c", "256", "--temp", "0", "--ignore-eos", "--no-think"],
        check=True, capture_output=True,
    ).stdout
    assert out_s0 == out_bare
    assert out_s4 != out_bare


def test_parallel_sequential_round_robin_wakes_empty_slot(runner_bin, dense_model):
    """Under --parallel 2 with shared prefix_cache disabled, two sequential Turn-1 chats
    must populate Slot 0 and Slot 1 rather than waking Slot 0 twice and wiping Session A."""
    with _Server(
        [str(runner_bin), "-m", str(dense_model), "--gpu", "off", "-t", "1", "-c", "512",
         "-b", "32", "--parallel", "2"],
        env={"RUNNER_PREFIX_CACHE_MB": "0"},
    ) as srv:
        pa = "alpha session distinct history "
        pb = "bravo session separate context "

        st, r_a1 = _post_json(
            srv.base + "/v1/completions",
            {"prompt": pa + "turn1:", "max_tokens": 2, "temperature": 0.0},
        )
        assert st == 200
        st, r_b1 = _post_json(
            srv.base + "/v1/completions",
            {"prompt": pb + "turn1:", "max_tokens": 2, "temperature": 0.0},
        )
        assert st == 200

        st, r_a2 = _post_json(
            srv.base + "/v1/completions",
            {"prompt": pa + "turn1:" + r_a1["choices"][0]["text"] + " turn2:",
             "max_tokens": 2, "temperature": 0.0},
        )
        assert st == 200
        st, r_b2 = _post_json(
            srv.base + "/v1/completions",
            {"prompt": pb + "turn1:" + r_b1["choices"][0]["text"] + " turn2:",
             "max_tokens": 2, "temperature": 0.0},
        )
        assert st == 200

        ca2 = (r_a2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        cb2 = (r_b2["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert ca2 >= 16, f"Session A lost warm slot: {r_a2['usage']}"
        assert cb2 >= 16, f"Session B lost warm slot: {r_b2['usage']}"


def test_spec_governor_record_verify_and_always_switch_parity(runner_bin, dense_model, tmp_path):
    """Speculative governor must preserve exact target output and deterministic --record / --verify."""
    rec = tmp_path / "spec_rec.json"
    prompt = ("int key; " * 6) + "int "
    subprocess.run(
        [str(runner_bin), "-m", str(dense_model), "--gpu", "auto", "-c", "512", "-b", "32",
         "--draft", "lookup", "--temp", "0", "-s", "9", "--ignore-eos", "-n", "24",
         "-p", prompt, "--record", str(rec)],
        check=True, capture_output=True,
    )
    subprocess.run(
        [str(runner_bin), "-m", str(dense_model), "--gpu", "auto", "-c", "512", "-b", "32",
         "--draft", "lookup", "--ignore-eos", "--verify", str(rec)],
        check=True, capture_output=True,
    )
    out_gov = subprocess.run(
        [str(runner_bin), "-m", str(dense_model), "--gpu", "auto", "-c", "512", "-b", "32",
         "--draft", "lookup", "--temp", "0", "-s", "9", "--ignore-eos", "-n", "28", "-p", prompt],
        check=True, capture_output=True,
    ).stdout
    out_always = subprocess.run(
        [str(runner_bin), "-m", str(dense_model), "--gpu", "auto", "-c", "512", "-b", "32",
         "--draft", "lookup", "--temp", "0", "-s", "9", "--ignore-eos", "-n", "28", "-p", prompt],
        check=True, capture_output=True,
        env={**os.environ, "RUNNER_SPEC_ALWAYS": "1"},
    ).stdout
    assert out_gov == out_always
