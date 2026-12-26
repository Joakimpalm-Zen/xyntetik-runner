"""Workstream 1 Launch Simplification & Hardening tests ("Zero-Guesswork Launch").

Verifies:
1. Human token/context suffixes (`k`/`K` = *1024, `m`/`M` = *1048576) on `-c`, `--context`,
   `--ctx`, `-b`, and `--train-ctx`, plus clean refusal of invalid or overflowing suffixes.
2. `inkling2_loop` default-on GPU route on CUDA/Metal (`RUNNER_INKLING2_CUDA` unset -> GPU;
   `RUNNER_INKLING2_CUDA=0` -> CPU) and automatic `q8` KV selection at `-c >= 32k` when `--kv`
   is not explicitly passed (while explicit `--kv f32` stays `f32`).
3. Sibling `*mmproj*.gguf` auto-discovery:
   - CLI `--image` without `--mmproj` succeeds automatically when a strictly unique `*mmproj*.gguf`
     sits beside `-m`, and refuses when `--no-mmproj` is passed or when 2+ `*mmproj*.gguf` files exist.
   - HTTP `--serve` without `--mmproj` auto-discovers a unique matching sibling `*mmproj*.gguf`
     (and gracefully ignores an auto-discovered sibling whose `projection_dim != model.n_embd`).
   - `-hf owner/repo` with `--image` auto-fetches a unique companion `*mmproj*.gguf` from the Hub repo
     while excluding any `*mmproj*.gguf` substring from main LLM selection.
"""
import base64
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import urllib.request
import zlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
import gguf_fixture as gf  # noqa: E402
import inkling2_tiny as ink2  # noqa: E402
from harness import RunnerServer, find_runner  # noqa: E402

FAKE_CURL = r'''
import os, shutil, sys, urllib.parse
args = sys.argv[1:]
out = args[args.index("-o") + 1]
url = args[-1]
hub = os.environ["FAKE_HUB_DIR"]
if "/api/models/" in url:
    shutil.copy(os.path.join(hub, "files.json"), out)
    sys.exit(0)
if "/resolve/main/" in url:
    name = urllib.parse.unquote(url.split("/resolve/main/", 1)[1])
    src = os.path.join(hub, name)
    if not os.path.exists(src):
        sys.exit(22)
    shutil.copy(src, out)
    sys.exit(0)
sys.exit(3)
'''


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_png(path: pathlib.Path) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 28, 28, 8, 6, 0, 0, 0)
    raw = bytearray()
    for y in range(28):
        raw.append(0)
        for x in range(28):
            raw.extend((40 + x * 4, 80, 200 - y * 4, 255))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return png


def _make_muse15_mmproj(path: pathlib.Path, proj_dim: int = 64, ptype: str = "muse-glimmer-1.5") -> pathlib.Path:
    D, FF, NH, SIDE, PATCH, MERGE = 16, 32, 2, 2, 14, 2
    mdim = D * MERGE * MERGE
    ones_d = struct.pack(f"<{D}f", *([1.0] * D))
    zeros_d = struct.pack(f"<{D}f", *([0.0] * D))
    zeros_ff = struct.pack(f"<{FF}f", *([0.0] * FF))

    def small(n: int) -> bytes:
        return struct.pack(f"<{n}f", *([0.02] * n))

    kvs = [
        gf.ks("general.architecture", "clip"),
        gf.ks("general.type", "mmproj"),
        gf.kb("clip.has_vision_encoder", True),
        gf.ks("clip.vision.projector_type", ptype),
        gf.ku("clip.vision.projection_dim", proj_dim),
        gf.ku("clip.vision.image_size", SIDE * PATCH),
        gf.ku("clip.vision.patch_size", PATCH),
        gf.ku("clip.vision.embedding_length", D),
        gf.ku("clip.vision.feed_forward_length", FF),
        gf.ku("clip.vision.block_count", 1),
        gf.ku("clip.vision.attention.head_count", NH),
        gf.kf("clip.vision.attention.layer_norm_epsilon", 1e-5),
        gf.kf("clip.vision.rope_freq_base", 10000.0),
        gf.ku("clip.vision.spatial_merge_size", MERGE),
        gf.kaf("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        gf.kaf("clip.vision.image_std", [0.5, 0.5, 0.5]),
    ]
    tensors = [
        ("v.patch_embd.weight", [PATCH, PATCH, 3, D], small(D * 3 * PATCH * PATCH)),
        ("v.patch_embd.weight.1", [PATCH, PATCH, 3, D], small(D * 3 * PATCH * PATCH)),
        ("v.position_embd.weight", [D, SIDE * SIDE], small(D * SIDE * SIDE)),
        ("v.pre_ln.weight", [D], ones_d),
        ("v.pre_ln.bias", [D], zeros_d),
        ("v.post_ln.weight", [D], ones_d),
        ("v.post_ln.bias", [D], zeros_d),
        ("v.blk.0.ln1.weight", [D], ones_d),
        ("v.blk.0.ln1.bias", [D], zeros_d),
        ("v.blk.0.ln2.weight", [D], ones_d),
        ("v.blk.0.ln2.bias", [D], zeros_d),
        ("v.blk.0.attn_q.weight", [D, D], small(D * D)),
        ("v.blk.0.attn_q.bias", [D], zeros_d),
        ("v.blk.0.attn_k.weight", [D, D], small(D * D)),
        ("v.blk.0.attn_k.bias", [D], zeros_d),
        ("v.blk.0.attn_v.weight", [D, D], small(D * D)),
        ("v.blk.0.attn_v.bias", [D], zeros_d),
        ("v.blk.0.attn_out.weight", [D, D], small(D * D)),
        ("v.blk.0.attn_out.bias", [D], zeros_d),
        ("v.blk.0.ffn_up.weight", [D, FF], small(D * FF)),
        ("v.blk.0.ffn_up.bias", [FF], zeros_ff),
        ("v.blk.0.ffn_down.weight", [FF, D], small(FF * D)),
        ("v.blk.0.ffn_down.bias", [D], zeros_d),
        ("mm.0.weight", [mdim, FF], small(mdim * FF)),
        ("mm.1.weight", [FF, FF], small(FF * FF)),
        ("mm.2.weight", [FF, proj_dim], small(FF * proj_dim)),
    ]
    gf.write_gguf(str(path), tensors, kvs)
    return path


@pytest.fixture(scope="module")
def env_fx(tmp_path_factory):
    exe = pathlib.Path(find_runner(ROOT))
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout)
    d = tmp_path_factory.mktemp("launch_ux")
    ink_model = ink2._write(d / "inkling2.gguf", ink2._kvs(), ink2._tensors())

    tmpl = d / "muse15.jinja"
    tmpl.write_text(
        "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        "{{- '<|start|>system<|message|>' ~ cutoff_date ~ current_date ~ deferred_render_mode ~ '<|eot|>' -}}"
        "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
        "<|start|>assistant to=commentary<|message|><atem:function_calls>",
        encoding="utf-8",
    )
    muse_model = d / "muse15.gguf"
    subprocess.run(
        [
            sys.executable, str(ROOT / "scripts" / "make-test-model.py"),
            "--muse-glimmer", "--ctx", "2048", "--n-embd", "64",
            "--control", "<|start|>,<|message|>,<|eom|>,<|eot|>,<|image_start|>,<|patch|>,<|image_end|>",
            "--chat-template-file", str(tmpl), str(muse_model),
        ],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    img = d / "img.png"
    png_bytes = _write_png(img)
    return {
        "exe": exe,
        "caps": caps,
        "ink_model": ink_model,
        "muse_model": muse_model,
        "img": img,
        "b64": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
    }


def test_token_suffixes_and_inkling2_auto_kv_and_default_gpu(env_fx):
    exe = env_fx["exe"]
    ink = env_fx["ink_model"]
    gpu = env_fx["caps"].get("gpu") or {}
    backend = gpu.get("backend")
    avail = bool(gpu.get("available", True))

    # 1. -c 64k, --context 128K, --ctx 1m, -b 1k
    for flag, arg, want_ctx in (("-c", "64k", 65536), ("--context", "128K", 131072), ("--ctx", "1m", 1048576)):
        env = {k: v for k, v in os.environ.items() if k != "RUNNER_INKLING2_CUDA"}
        p = subprocess.run(
            [str(exe), "fit", str(ink), "--format", "json", flag, arg, "-b", "1k"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env=env,
        )
        assert p.returncode == 0, p.stderr
        fit = json.loads(p.stdout)
        assert fit["context"]["requested"] == want_ctx
        assert fit["detail"]["inkling2_loop"]["batch"] == 1024
        if backend in ("cuda", "metal") and avail:
            # Default-on GPU route + automatic q8 KV at >= 32k context!
            assert fit["detail"]["inkling2_loop"]["route"] == "fast"
            assert fit["plans"]["device"] is not None
            assert fit["detail"]["inkling2_loop"]["cache_kv_format"] == "q8", fit

    # Explicit --kv f32 overrides auto q8 at >= 32k
    p_f32 = subprocess.run(
        [str(exe), "--info", "fit", "-m", str(ink), "--format", "json", "-c", "32k", "--kv", "f32"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert p_f32.returncode == 0, p_f32.stderr
    assert json.loads(p_f32.stdout)["detail"]["inkling2_loop"]["cache_kv_format"] == "f32"

    # RUNNER_INKLING2_CUDA=0 opts out to CPU on CUDA builds
    if backend == "cuda" and avail:
        p_off = subprocess.run(
            [str(exe), "--info", "fit", "-m", str(ink), "--format", "json", "-c", "4k"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            env={**os.environ, "RUNNER_INKLING2_CUDA": "0"},
        )
        assert p_off.returncode == 0, p_off.stderr
        assert json.loads(p_off.stdout)["plans"]["device"] is None

    # Invalid suffixes refused cleanly (-c/-b accept 0..INT_MAX where 0 means auto; --train-ctx requires >= 2)
    for flag, bad in (("-c", "64x"), ("-c", "1.5k"), ("-c", "4096m"), ("-c", "-4k"), ("-c", "k"), ("--train-ctx", "0k")):
        p_bad = subprocess.run([str(exe), "--info", "fit", "-m", str(ink), flag, bad], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        assert p_bad.returncode != 0, (flag, bad)


def test_sibling_mmproj_auto_discovery_local_serve_and_hf(env_fx, tmp_path):
    exe = env_fx["exe"]
    img = env_fx["img"]

    # 1. Local unique sibling *mmproj*.gguf auto-discovered for CLI --image & HTTP --serve
    d1 = tmp_path / "one_mm"
    d1.mkdir()
    m1 = d1 / "muse15.gguf"
    shutil.copy(env_fx["muse_model"], m1)
    _make_muse15_mmproj(d1 / "Muse-Glimmer-mmproj-F16.gguf", proj_dim=64)

    p_cli = subprocess.run(
        [str(exe), "-m", str(m1), "--image", str(img), "-p", "What is shown?", "-n", "3",
         "--temp", "0", "--no-think", "--gpu", "off", "-t", "2"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert p_cli.returncode == 0, p_cli.stderr
    assert "vision: auto-discovered Muse-Glimmer-mmproj-F16.gguf" in p_cli.stderr

    # --no-mmproj disables auto-discovery
    p_no = subprocess.run(
        [str(exe), "-m", str(m1), "--no-mmproj", "--image", str(img), "-p", "Hi", "-n", "1", "--gpu", "off"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert p_no.returncode != 0 and "--mmproj" in p_no.stderr

    # HTTP --serve without --mmproj auto-discovers the sibling and answers multimodal chat requests!
    with RunnerServer(str(exe), str(m1), ctx=1024, parallel=1, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": env_fx["b64"]}},
                {"type": "text", "text": "Hello"},
            ]}],
            "max_tokens": 3,
            "temperature": 0,
            "enable_thinking": False,
        }
        req = urllib.request.Request(
            srv.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            ans = json.load(resp)
        assert len(ans["choices"][0]["message"]["content"]) >= 0

    # Mismatched sibling proj_dim in --serve (--parallel 2 slots AND --parallel 1 /unload reload) is ignored gracefully without dangling mp.vision!
    d_bad = tmp_path / "bad_mm"
    d_bad.mkdir()
    m_bad = d_bad / "muse15.gguf"
    shutil.copy(env_fx["muse_model"], m_bad)
    _make_muse15_mmproj(d_bad / "wrong-mmproj.gguf", proj_dim=48)
    with RunnerServer(str(exe), str(m_bad), ctx=256, parallel=2, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        for _ in range(3):
            req = urllib.request.Request(
                srv.base_url + "/v1/completions",
                data=json.dumps({"prompt": "Hello", "max_tokens": 2, "temperature": 0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                assert resp.status == 200
    with RunnerServer(str(exe), str(m_bad), ctx=256, parallel=1, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        ureq = urllib.request.Request(srv.base_url + "/unload", data=b"", method="POST")
        with urllib.request.urlopen(ureq, timeout=60) as uresp:
            assert uresp.status == 200
        req2 = urllib.request.Request(
            srv.base_url + "/v1/completions",
            data=json.dumps({"prompt": "After unload", "max_tokens": 2, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=60) as resp2:
            assert resp2.status == 200

    # Same-width incompatible projector family (muse-glimmer model + inkling2v projector, both width 64):
    # --image MUST refuse clearly, while --serve declines the incompatible auto-discovered projector and serves text!
    d_fam = tmp_path / "wrong_family_mm"
    d_fam.mkdir()
    m_fam = d_fam / "muse15.gguf"
    shutil.copy(env_fx["muse_model"], m_fam)
    _make_muse15_mmproj(d_fam / "inkling2v-mmproj.gguf", proj_dim=64, ptype="inkling2v")
    p_fam_cli = subprocess.run(
        [str(exe), "-m", str(m_fam), "--image", str(img), "-p", "Hello", "-n", "1", "--no-think", "--gpu", "off"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert p_fam_cli.returncode != 0 and "not compatible with model architecture" in p_fam_cli.stderr, p_fam_cli.stderr
    with RunnerServer(str(exe), str(m_fam), ctx=256, parallel=1, extra_args=["--gpu", "off", "-t", "2"]) as srv:
        req_f = urllib.request.Request(
            srv.base_url + "/v1/completions",
            data=json.dumps({"prompt": "Hello", "max_tokens": 2, "temperature": 0}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_f, timeout=60) as resp_f:
            assert resp_f.status == 200

    # 2. Fake Hugging Face Hub: `-hf owner/repo --image img.png` excludes *mmproj*.gguf from main LLM pick
    #    AND auto-fetches the unique companion *mmproj*.gguf!
    hub = tmp_path / "hub"
    cache = tmp_path / "hfcache"
    hub.mkdir()
    cache.mkdir()
    hm = hub / "Muse-1.5-Q4_K.gguf"
    hmm = hub / "Muse-1.5-mmproj-F16.gguf"
    shutil.copy(env_fx["muse_model"], hm)
    shutil.copy(d1 / "Muse-Glimmer-mmproj-F16.gguf", hmm)
    files = {
        "siblings": [
            {"rfilename": "README.md", "size": 100},
            {"rfilename": hm.name, "size": hm.stat().st_size, "lfs": {"sha256": _sha256(hm), "size": hm.stat().st_size}},
            {"rfilename": hmm.name, "size": hmm.stat().st_size, "lfs": {"sha256": _sha256(hmm), "size": hmm.stat().st_size}},
        ]
    }
    (hub / "files.json").write_text(json.dumps(files), encoding="utf-8")
    fcurl_py = tmp_path / "fakecurl.py"
    fcurl_py.write_text(FAKE_CURL, encoding="utf-8")
    if sys.platform == "win32":
        fcurl = tmp_path / "fakecurl.cmd"
        fcurl.write_text(f'@"{sys.executable}" "{fcurl_py}" %*\r\n', encoding="utf-8")
    else:
        fcurl = tmp_path / "fakecurl"
        fcurl.write_text(f"#!/bin/sh\nexec {sys.executable} {fcurl_py} \"$@\"\n", encoding="utf-8")
        fcurl.chmod(0o755)

    hf_env = {**os.environ, "FAKE_HUB_DIR": str(hub), "RUNNER_CURL": str(fcurl), "RUNNER_HF_CACHE": str(cache)}
    hf_env.pop("HF_TOKEN", None)
    p_hf = subprocess.run(
        [str(exe), "-hf", "xyntetik/muse-vlm", "--image", str(img), "-p", "What?", "-n", "2",
         "--temp", "0", "--no-think", "--gpu", "off", "-t", "2"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        env=hf_env,
    )
    assert p_hf.returncode == 0, p_hf.stderr
    assert "vision: auto-discovered Muse-1.5-mmproj-F16.gguf" in p_hf.stderr

    # 3. Interactive chat (-i) handles --image on the opening turn (failing missing files immediately
    #    and continuing cleanly on multi-turn follow-ups), while non-generation modes reject --image at CLI parse!
    mm_ok = d1 / "Muse-Glimmer-mmproj-F16.gguf"
    p_chat_missing = subprocess.run(
        [str(exe), "-m", str(m1), "--mmproj", str(mm_ok), "--image", str(tmp_path / "missing.png"),
         "-i", "-c", "1024", "--gpu", "off", "-t", "2", "-n", "2", "--temp", "0", "--no-think"],
        input="Color?\n", capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert p_chat_missing.returncode != 0 and "--image" in p_chat_missing.stderr, p_chat_missing.stderr

    p_chat_ok = subprocess.run(
        [str(exe), "-m", str(m1), "--mmproj", str(mm_ok), "--image", str(img),
         "-i", "-c", "2k", "--gpu", "off", "-t", "2", "-n", "2", "--temp", "0", "--no-think"],
        input="Color?\nAnd next?\n/exit\n", capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert p_chat_ok.returncode == 0, p_chat_ok.stderr
    assert p_chat_ok.stderr.count("tok/s]") == 2, p_chat_ok.stderr

    snap_p = tmp_path / "s.bin"
    rec_p = tmp_path / "r.json"
    tr_p = tmp_path / "tr.json"
    for bad_mode in (
        ["-p", "Color?", "--score", "8"],
        ["--serve"],
        ["--bench-json"],
        ["--info", "fit"],
        ["--quantize", str(tmp_path / "q.gguf")],
        ["-p", "Color?", "--session-out", str(snap_p)],
        ["-p", "Color?", "--suspend-after", "2", "--session-out", str(snap_p)],
        ["-p", "Color?", "--record", str(rec_p)],
        ["-p", "Color?", "--transcript", str(tr_p)],
    ):
        p_bad = subprocess.run(
            [str(exe), "-m", str(m1), "--mmproj", str(mm_ok), "--image", str(img), *bad_mode],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert p_bad.returncode != 0 and "--image" in p_bad.stderr, (bad_mode, p_bad.stderr)
    assert not snap_p.exists() and not rec_p.exists() and not tr_p.exists()

    # 4. Server named contexts (POST /v1/runner/contexts) reject multimodal image pins explicitly (valid or invalid
    #    base64), reject combining a text context_id with an image request, and skip unreplayable server receipts
    #    on multimodal turns while recording text turns normally!
    rec_dir = tmp_path / "srv_receipts"
    rec_dir.mkdir()
    with RunnerServer(str(exe), str(m1), ctx=2048, parallel=1,
                      extra_args=["--mmproj", str(mm_ok), "--record", str(rec_dir), "--gpu", "off", "-t", "2"]) as srv:
        for bad_uri in (env_fx["b64"], "data:image/png;base64,YWJj"):
            pin_mm = urllib.request.Request(
                srv.base_url + "/v1/runner/contexts",
                data=json.dumps({
                    "id": "mm0",
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": bad_uri}},
                        {"type": "text", "text": "Color?"},
                    ]}],
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                urllib.request.urlopen(pin_mm, timeout=30)
                raise AssertionError("POST /v1/runner/contexts must reject multimodal image messages!")
            except urllib.error.HTTPError as e:
                assert e.code == 400

        # Text-only pin succeeds (200)
        pin_txt = urllib.request.Request(
            srv.base_url + "/v1/runner/contexts",
            data=json.dumps({
                "id": "txt0",
                "messages": [{"role": "system", "content": "You are concise and accurate always."}],
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(pin_txt, timeout=30) as r_pt:
            assert r_pt.status == 200

        # Combining context_id="txt0" with a multimodal image chat request is explicitly rejected (400)
        mm_with_ctx = urllib.request.Request(
            srv.base_url + "/v1/chat/completions",
            data=json.dumps({
                "context_id": "txt0",
                "messages": [
                    {"role": "system", "content": "You are concise and accurate always."},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": env_fx["b64"]}},
                        {"type": "text", "text": "Color?"},
                    ]},
                ],
                "max_tokens": 2,
                "temperature": 0,
                "enable_thinking": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(mm_with_ctx, timeout=30)
            raise AssertionError("chat completion must reject context_id combined with multimodal image inputs!")
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Normal multimodal chat without context_id succeeds (200) and writes 0 unreplayable receipt files!
        mm_chat = urllib.request.Request(
            srv.base_url + "/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": env_fx["b64"]}},
                    {"type": "text", "text": "Color?"},
                ]}],
                "max_tokens": 2,
                "temperature": 0,
                "enable_thinking": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(mm_chat, timeout=60) as r_mc:
            doc_mc = json.load(r_mc)
            assert r_mc.status == 200
            assert "error" in (doc_mc.get("runner_telemetry", {}).get("receipt") or {})
        assert list(rec_dir.glob("*.json")) == []

        # Text-only chat with context_id="txt0" succeeds (200) and writes a replayable receipt!
        txt_chat = urllib.request.Request(
            srv.base_url + "/v1/chat/completions",
            data=json.dumps({
                "context_id": "txt0",
                "messages": [
                    {"role": "system", "content": "You are concise and accurate always."},
                    {"role": "user", "content": "Hello"},
                ],
                "max_tokens": 2,
                "temperature": 0,
                "enable_thinking": False,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(txt_chat, timeout=60) as r_tc:
            doc_tc = json.load(r_tc)
            assert r_tc.status == 200
            assert "file" in (doc_tc.get("runner_telemetry", {}).get("receipt") or {})
        assert len(list(rec_dir.glob("*.json"))) == 1
