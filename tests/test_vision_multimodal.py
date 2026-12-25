"""Multimodal vision encoder (--mmproj, CLI --image, HTTP image_url / input_image / image) integration tests.

Constructs a tiny deterministic muse-glimmer text GGUF + companion muse-glimmer-1.5 mmproj GGUF
on the fly (zero external downloads) and verifies:
1. CLI --mmproj + --image across PNG, PPM, BMP, and data:image/png;base64,... URIs (plus --no-think).
2. CLI refusals when --image is used without --mmproj or when mmproj projection_dim != model.n_embd.
3. HTTP --serve --mmproj across /v1/chat/completions (image_url), /v1/responses (input_image),
   and /v1/messages (Anthropic base64 image source).
4. Prefix-cache collision prevention: two distinct images of identical pixel dimensions expand to
   the same placeholder token IDs, yet produce distinct prompt/first-token logprobs without poisoning
   the prefix cache.
5. Outbound http(s):// image URL refusal (400).
"""
import base64
import json
import pathlib
import random
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import zlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
import gguf_fixture as gf  # noqa: E402
from harness import RunnerServer, find_runner  # noqa: E402

M15_TMPL = (
    "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
    "{{- '<|start|>system<|message|>' ~ cutoff_date ~ current_date ~ deferred_render_mode ~ '<|eot|>' -}}"
    "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
    "<|start|>assistant to=commentary<|message|><atem:function_calls>"
)
CONTROL = "<|start|>,<|message|>,<|eom|>,<|eot|>,<|image_start|>,<|patch|>,<|image_end|>"


def _write_png_rgba(path: pathlib.Path, width: int, height: int, rgb_fn) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            r, g, b = rgb_fn(x, y)
            raw.extend((r, g, b, 255))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return png


def _write_ppm(path: pathlib.Path, width: int, height: int, rgb_fn) -> None:
    hdr = f"P6\n{width} {height}\n255\n".encode("ascii")
    body = bytearray()
    for y in range(height):
        for x in range(width):
            body.extend(rgb_fn(x, y))
    path.write_bytes(hdr + bytes(body))


def _write_bmp(path: pathlib.Path, width: int, height: int, rgb_fn) -> None:
    row_stride = (width * 3 + 3) & ~3
    img_bytes = row_stride * height
    fh = struct.pack("<2sIHHI", b"BM", 54 + img_bytes, 0, 0, 54)
    ih = struct.pack("<IIIHHIIIIII", 40, width, height, 1, 24, 0, img_bytes, 2835, 2835, 0, 0)
    rows = bytearray()
    for y in range(height - 1, -1, -1):
        row = bytearray()
        for x in range(width):
            r, g, b = rgb_fn(x, y)
            row.extend((b, g, r))
        while len(row) < row_stride:
            row.append(0)
        rows.extend(row)
    path.write_bytes(fh + ih + bytes(rows))


def _make_muse15_mmproj(path: pathlib.Path, proj_dim: int = 64) -> pathlib.Path:
    rng = random.Random(12345)
    D, FF, NH, SIDE, PATCH, MERGE, DEPTH = 32, 64, 2, 4, 14, 2, 2

    def f32(n: int, scale: float = 0.08) -> bytes:
        return struct.pack(f"<{n}f", *(rng.gauss(0.0, scale) for _ in range(n)))

    def ones(n: int) -> bytes:
        return struct.pack(f"<{n}f", *([1.0] * n))

    def zeros(n: int) -> bytes:
        return struct.pack(f"<{n}f", *([0.0] * n))

    kvs = [
        gf.ks("general.architecture", "clip"),
        gf.ks("general.type", "mmproj"),
        gf.kb("clip.has_vision_encoder", True),
        gf.ks("clip.vision.projector_type", "muse-glimmer-1.5"),
        gf.ku("clip.vision.projection_dim", proj_dim),
        gf.ku("clip.vision.image_size", SIDE * PATCH * MERGE),
        gf.ku("clip.vision.patch_size", PATCH),
        gf.ku("clip.vision.embedding_length", D),
        gf.ku("clip.vision.feed_forward_length", FF),
        gf.ku("clip.vision.block_count", DEPTH),
        gf.ku("clip.vision.attention.head_count", NH),
        gf.kf("clip.vision.attention.layer_norm_epsilon", 1e-5),
        gf.kf("clip.vision.rope_freq_base", 10000.0),
        gf.ku("clip.vision.spatial_merge_size", MERGE),
        gf.kaf("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        gf.kaf("clip.vision.image_std", [0.5, 0.5, 0.5]),
    ]
    tensors = [
        ("v.patch_embd.weight", [PATCH, PATCH, 3, D], f32(D * 3 * PATCH * PATCH)),
        ("v.patch_embd.weight.1", [PATCH, PATCH, 3, D], f32(D * 3 * PATCH * PATCH)),
        ("v.position_embd.weight", [D, SIDE * SIDE], f32(SIDE * SIDE * D)),
        ("v.pre_ln.weight", [D], ones(D)),
        ("v.pre_ln.bias", [D], zeros(D)),
        ("v.post_ln.weight", [D], ones(D)),
        ("v.post_ln.bias", [D], zeros(D)),
    ]
    for b in range(DEPTH):
        p = f"v.blk.{b}."
        tensors.extend([
            (p + "ln1.weight", [D], ones(D)),
            (p + "ln1.bias", [D], zeros(D)),
            (p + "ln2.weight", [D], ones(D)),
            (p + "ln2.bias", [D], zeros(D)),
            (p + "attn_q.weight", [D, D], f32(D * D)),
            (p + "attn_q.bias", [D], zeros(D)),
            (p + "attn_k.weight", [D, D], f32(D * D)),
            (p + "attn_k.bias", [D], zeros(D)),
            (p + "attn_v.weight", [D, D], f32(D * D)),
            (p + "attn_v.bias", [D], zeros(D)),
            (p + "attn_out.weight", [D, D], f32(D * D)),
            (p + "attn_out.bias", [D], zeros(D)),
            (p + "ffn_up.weight", [D, FF], f32(FF * D)),
            (p + "ffn_up.bias", [FF], zeros(FF)),
            (p + "ffn_down.weight", [FF, D], f32(D * FF)),
            (p + "ffn_down.bias", [D], zeros(D)),
        ])
    mdim = D * MERGE * MERGE
    tensors.extend([
        ("mm.0.weight", [mdim, FF], f32(FF * mdim)),
        ("mm.1.weight", [FF, FF], f32(FF * FF)),
        ("mm.2.weight", [FF, proj_dim], f32(proj_dim * FF)),
    ])
    gf.write_gguf(str(path), tensors, kvs)
    return path


@pytest.fixture(scope="module")
def mm_bundle(tmp_path_factory):
    exe = find_runner(ROOT)
    if not pathlib.Path(exe).exists():
        pytest.skip("runner not built")
    tmp = tmp_path_factory.mktemp("vision_mm")
    tmpl_file = tmp / "muse15.jinja"
    tmpl_file.write_text(M15_TMPL, encoding="utf-8")
    model_path = tmp / "muse15.gguf"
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
            CONTROL,
            "--chat-template-file",
            str(tmpl_file),
            str(model_path),
        ],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    mmproj_ok = _make_muse15_mmproj(tmp / "mmproj-ok.gguf", proj_dim=64)
    mmproj_bad = _make_muse15_mmproj(tmp / "mmproj-bad.gguf", proj_dim=48)

    png_red_bytes = _write_png_rgba(tmp / "red.png", 56, 56, lambda x, y: (240, 20, 20))
    png_blue_bytes = _write_png_rgba(tmp / "blue.png", 56, 56, lambda x, y: (20, 30, 240))
    _write_ppm(tmp / "red.ppm", 56, 56, lambda x, y: (240, 20, 20))
    _write_bmp(tmp / "red.bmp", 56, 56, lambda x, y: (240, 20, 20))

    return {
        "exe": exe,
        "tmp": tmp,
        "model": model_path,
        "mmproj_ok": mmproj_ok,
        "mmproj_bad": mmproj_bad,
        "png_red": tmp / "red.png",
        "png_blue": tmp / "blue.png",
        "ppm_red": tmp / "red.ppm",
        "bmp_red": tmp / "red.bmp",
        "b64_red": base64.b64encode(png_red_bytes).decode("ascii"),
        "b64_blue": base64.b64encode(png_blue_bytes).decode("ascii"),
    }


def test_cli_multimodal_formats_and_refusals(mm_bundle):
    exe = mm_bundle["exe"]
    model = str(mm_bundle["model"])
    mmproj = str(mm_bundle["mmproj_ok"])

    # Refusal: --image without --mmproj
    r_no_mm = subprocess.run(
        [exe, "-m", model, "--gpu", "off", "--image", str(mm_bundle["png_red"]), "-n", "1", "-p", "Hi"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_no_mm.returncode != 0 and "--mmproj" in r_no_mm.stderr

    # Refusal: --mmproj projection_dim != model.n_embd
    r_bad_dim = subprocess.run(
        [exe, "-m", model, "--mmproj", str(mm_bundle["mmproj_bad"]), "--gpu", "off", "-n", "1", "-p", "Hi"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_bad_dim.returncode != 0 and "projection_dim" in r_bad_dim.stderr

    # Success across PNG, PPM, BMP, and data:image/png;base64,... with --no-think
    data_uri = "data:image/png;base64," + mm_bundle["b64_red"]
    for img_arg in (str(mm_bundle["png_red"]), str(mm_bundle["ppm_red"]), str(mm_bundle["bmp_red"]), data_uri):
        res = subprocess.run(
            [
                exe,
                "-m",
                model,
                "--mmproj",
                mmproj,
                "--gpu",
                "off",
                "-t",
                "2",
                "--no-think",
                "--temp",
                "0",
                "-n",
                "2",
                "--image",
                img_arg,
                "-p",
                "Describe.",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res.returncode == 0, res.stderr
        assert "vision: mmproj-ok.gguf" in res.stderr


@pytest.fixture(scope="module")
def mm_server(mm_bundle):
    with RunnerServer(
        mm_bundle["exe"],
        mm_bundle["model"],
        ctx=1024,
        parallel=1,
        extra_args=["--mmproj", str(mm_bundle["mmproj_ok"]), "--gpu", "off", "-t", "2"],
    ) as srv:
        with urllib.request.urlopen(srv.base_url + "/v1/models", timeout=30) as r:
            srv.model_id = json.load(r)["data"][0]["id"]
        yield srv


def _post_json(srv, path: str, body: dict):
    req = urllib.request.Request(
        srv.base_url + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_http_all_three_surfaces_and_prefix_cache_isolation(mm_server, mm_bundle):
    uri_red = "data:image/png;base64," + mm_bundle["b64_red"]
    uri_blue = "data:image/png;base64," + mm_bundle["b64_blue"]

    # 1. OpenAI /v1/chat/completions with two distinct same-size (56x56 -> 4 merged tokens) images
    def chat_lp(uri):
        st, doc = _post_json(
            mm_server,
            "/v1/chat/completions",
            {
                "model": mm_server.model_id,
                "max_tokens": 1,
                "temperature": 0,
                "logprobs": True,
                "top_logprobs": 5,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": uri}},
                            {"type": "text", "text": "Color?"},
                        ],
                    }
                ],
            },
        )
        assert st == 200, doc
        return doc["usage"]["prompt_tokens"], doc["choices"][0]["logprobs"]["content"][0]["top_logprobs"]

    pt_red, lp_red = chat_lp(uri_red)
    pt_blue, lp_blue = chat_lp(uri_blue)
    assert pt_red == pt_blue and pt_red > 10
    assert lp_red != lp_blue, "same-dimension distinct images must not collide in prefix cache"

    # 2. Text turn right after multimodal turn succeeds cleanly
    st_txt, doc_txt = _post_json(
        mm_server,
        "/v1/chat/completions",
        {
            "model": mm_server.model_id,
            "max_tokens": 1,
            "temperature": 0,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert st_txt == 200, doc_txt

    # 3. OpenAI /v1/responses with input_image
    st_resp, doc_resp = _post_json(
        mm_server,
        "/v1/responses",
        {
            "model": mm_server.model_id,
            "max_output_tokens": 1,
            "temperature": 0,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_image", "image_url": uri_red},
                        {"type": "input_text", "text": "Color?"},
                    ],
                }
            ],
        },
    )
    assert st_resp == 200, doc_resp

    # 4. Anthropic /v1/messages with base64 image block
    st_anth, doc_anth = _post_json(
        mm_server,
        "/v1/messages",
        {
            "model": mm_server.model_id,
            "max_tokens": 1,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": mm_bundle["b64_red"],
                            },
                        },
                        {"type": "text", "text": "Color?"},
                    ],
                }
            ],
        },
    )
    assert st_anth == 200, doc_anth

    # 5. Outbound http(s):// image URL is refused with 400
    st_url, doc_url = _post_json(
        mm_server,
        "/v1/chat/completions",
        {
            "model": mm_server.model_id,
            "max_tokens": 1,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
                }
            ],
        },
    )
    assert st_url == 400 and "http(s)" in json.dumps(doc_url)
