"""End-to-end multimodal & Vision LoRA training, serving, checkpointing, and merging tests across all 4 Tier 1 families.

Covers:
1. All 4 families end-to-end (`muse-glimmer` + `muse-glimmer-1.5`, `qwen4exp` + `qwen3vl_merger` with 3D M-RoPE,
   `inkling2_loop` + `inkling2v`, `nemochonk` + `pixtral` 2D image rows):
   - `runner train vlm.jsonl -m model.gguf --mmproj mmproj.gguf` adapts both text (`blk.*`) and vision (`v.blk.*`, `mm.*`)
     into a single `adapter.gguf`, with strictly descending cross-entropy loss.
   - Serving `--lora adapter.gguf` with `--lora-scale 0` equals bare base byte-for-byte, while default scale moves scores
     and CPU (`--gpu off`) matches GPU (`--gpu auto` on CUDA or Metal) within tolerance.
2. `--vision-lora projector` (adapts `blk.*` + `mm.*` only) and `--vision-lora off` (adapts `blk.*` only, 4-KV text GGUF).
3. Multi-image JSONL (`"images": [...]`), `data:image/png;base64,...` URIs, relative subdirectory paths,
   `--save-every` + `--resume` byte-exact checkpoint continuation, and `--train-eval` multimodal evaluation.
4. `--train-gpu` multimodal Vision LoRA training on CUDA or Metal vs CPU reference.
5. `--merge-lora` folding a joint `adapter.gguf` into BOTH `-m model.gguf` AND `-m mmproj.gguf`, and verifying
   that serving the merged pair matches serving the unmerged pair + `--lora adapter.gguf`.
"""
import base64
import json
import os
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
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tests" / "conformance"))
import gguf_fixture as gf  # noqa: E402
import inkling2_tiny as ink2  # noqa: E402
from harness import RunnerServer, find_runner  # noqa: E402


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
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)
    return png


def _make_mmproj(path: pathlib.Path, ptype: str, proj_dim: int, extra_kvs=()) -> pathlib.Path:
    rng = random.Random(777 + (zlib.crc32(ptype.encode("utf-8")) % 1000))
    D, FF, NH, SIDE, PATCH, MERGE, DEPTH = 16, 32, 2, 4, 14, 2, 2
    mdim = D * MERGE * MERGE

    def f32(n: int, scale: float = 0.14) -> bytes:
        return struct.pack(f"<{n}f", *(rng.gauss(0.0, scale) for _ in range(n)))

    def ones(n: int, v: float = 1.0) -> bytes:
        return struct.pack(f"<{n}f", *([v] * n))

    def zeros(n: int) -> bytes:
        return struct.pack(f"<{n}f", *([0.0] * n))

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
        gf.ku("clip.vision.block_count", DEPTH),
        gf.ku("clip.vision.attention.head_count", NH),
        gf.kf("clip.vision.attention.layer_norm_epsilon", 1e-5),
        gf.kf("clip.vision.rope_freq_base", 10000.0),
        gf.ku("clip.vision.spatial_merge_size", MERGE),
        gf.kaf("clip.vision.image_mean", [0.5, 0.5, 0.5]),
        gf.kaf("clip.vision.image_std", [0.5, 0.5, 0.5]),
        *extra_kvs,
    ]
    tensors = [("v.patch_embd.weight", [PATCH, PATCH, 3, D], f32(D * 3 * PATCH * PATCH))]
    if ptype in ("qwen3vl_merger", "muse-glimmer-1.5"):
        tensors.append(("v.patch_embd.weight.1", [PATCH, PATCH, 3, D], f32(D * 3 * PATCH * PATCH)))
    if ptype == "qwen3vl_merger":
        tensors.append(("v.patch_embd.bias", [D], zeros(D)))
    if ptype != "pixtral":
        tensors.append(("v.position_embd.weight", [D, SIDE * SIDE], f32(SIDE * SIDE * D)))
    if ptype == "inkling2v":
        tensors.append(("v.class_embd", [D], f32(D)))
        tensors.append(("v.class_position_embd.weight", [D], f32(D)))
    if ptype == "pixtral":
        tensors.append(("v.pre_ln.weight", [D], ones(D)))
        tensors.append(("mm.input_norm.weight", [D], ones(D)))
    elif ptype == "muse-glimmer-1.5":
        tensors.extend([
            ("v.pre_ln.weight", [D], ones(D)),
            ("v.pre_ln.bias", [D], zeros(D)),
            ("v.post_ln.weight", [D], ones(D)),
            ("v.post_ln.bias", [D], zeros(D)),
        ])
    else:
        tensors.extend([("v.post_ln.weight", [D], ones(D)), ("v.post_ln.bias", [D], zeros(D))])

    for b in range(DEPTH):
        p = f"v.blk.{b}."
        tensors.extend([(p + "ln1.weight", [D], ones(D)), (p + "ln2.weight", [D], ones(D))])
        if ptype != "pixtral":
            tensors.extend([(p + "ln1.bias", [D], zeros(D)), (p + "ln2.bias", [D], zeros(D))])
        if ptype == "inkling2v":
            tensors.extend([(p + "ls1.weight", [D], ones(D, 0.8)), (p + "ls2.weight", [D], ones(D, 0.8))])
        if ptype == "qwen3vl_merger":
            tensors.extend([
                (p + "attn_qkv.weight", [D, 3 * D], f32(3 * D * D)),
                (p + "attn_qkv.bias", [3 * D], zeros(3 * D)),
            ])
        else:
            tensors.extend([
                (p + "attn_q.weight", [D, D], f32(D * D)),
                (p + "attn_k.weight", [D, D], f32(D * D)),
                (p + "attn_v.weight", [D, D], f32(D * D)),
            ])
            if ptype != "pixtral":
                tensors.extend([(p + "attn_q.bias", [D], zeros(D)), (p + "attn_k.bias", [D], zeros(D)), (p + "attn_v.bias", [D], zeros(D))])
        tensors.append((p + "attn_out.weight", [D, D], f32(D * D)))
        if ptype != "pixtral":
            tensors.append((p + "attn_out.bias", [D], zeros(D)))
        if ptype == "pixtral":
            tensors.extend([
                (p + "ffn_gate.weight", [D, FF], f32(FF * D)),
                (p + "ffn_up.weight", [D, FF], f32(FF * D)),
                (p + "ffn_down.weight", [FF, D], f32(D * FF)),
            ])
        else:
            tensors.extend([
                (p + "ffn_up.weight", [D, FF], f32(FF * D)),
                (p + "ffn_up.bias", [FF], zeros(FF)),
                (p + "ffn_down.weight", [FF, D], f32(D * FF)),
                (p + "ffn_down.bias", [D], zeros(D)),
            ])

    if ptype == "inkling2v":
        tensors.extend([
            ("mm.1.weight", [mdim, FF], f32(FF * mdim)),
            ("mm.1.bias", [FF], zeros(FF)),
            ("mm.2.weight", [FF, proj_dim], f32(proj_dim * FF)),
            ("mm.2.bias", [proj_dim], zeros(proj_dim)),
        ])
    elif ptype == "qwen3vl_merger":
        tensors.extend([
            ("mm.0.weight", [mdim, FF], f32(FF * mdim)),
            ("mm.0.bias", [FF], zeros(FF)),
            ("mm.2.weight", [FF, proj_dim], f32(proj_dim * FF)),
            ("mm.2.bias", [proj_dim], zeros(proj_dim)),
        ])
    elif ptype == "pixtral":
        tensors.extend([
            ("mm.patch_merger.weight", [mdim, FF], f32(FF * mdim)),
            ("mm.1.weight", [FF, FF], f32(FF * FF)),
            ("mm.1.bias", [FF], zeros(FF)),
            ("mm.2.weight", [FF, proj_dim], f32(proj_dim * FF)),
            ("mm.2.bias", [proj_dim], zeros(proj_dim)),
        ])
    else:
        tensors.extend([
            ("mm.0.weight", [mdim, FF], f32(FF * mdim)),
            ("mm.1.weight", [FF, FF], f32(FF * FF)),
            ("mm.2.weight", [FF, proj_dim], f32(proj_dim * FF)),
        ])
    gf.write_gguf(str(path), tensors, kvs)
    return path


def _gguf_tensor_payloads(path: pathlib.Path) -> dict[str, bytes]:
    raw = path.read_bytes()
    with open(path, "rb") as f:
        kv, tensors, end = gf.read_header(f)
    align = int(kv.get("general.alignment", 32))
    data_off = (end + align - 1) & ~(align - 1)
    out = {}
    for name, dims, ggml_type, off in tensors:
        n_el = 1
        for d in dims:
            n_el *= int(d)
        assert ggml_type == 0, f"expected F32 adapter tensor {name}, got {ggml_type}"
        start = data_off + int(off)
        out[name] = raw[start:start + n_el * 4]
    return out


def _gguf_tensor_names(path: pathlib.Path) -> list[str]:
    buf = path.read_bytes()
    assert buf[:4] == b"GGUF"
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    assert ver == 3
    off = 24

    def skip_val(t: int, p: int) -> int:
        if t in (0, 1, 7):
            return p + 1
        if t in (2, 3):
            return p + 2
        if t in (4, 5, 6):
            return p + 4
        if t in (10, 11, 12):
            return p + 8
        if t == 8:
            (ln,) = struct.unpack_from("<Q", buf, p)
            return p + 8 + ln
        if t == 9:
            et, n = struct.unpack_from("<IQ", buf, p)
            p += 12
            for _ in range(n):
                p = skip_val(et, p)
            return p
        raise AssertionError(f"unknown kv type {t}")

    for _ in range(n_kv):
        (kl,) = struct.unpack_from("<Q", buf, off)
        off += 8 + kl
        (vt,) = struct.unpack_from("<I", buf, off)
        off = skip_val(vt, off + 4)

    names = []
    for _ in range(n_tensors):
        (nl,) = struct.unpack_from("<Q", buf, off)
        off += 8
        names.append(buf[off:off + nl].decode("utf-8"))
        off += nl
        (nd,) = struct.unpack_from("<I", buf, off)
        off += 4 + 8 * nd + 4 + 8
    return names


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    exe = pathlib.Path(find_runner(ROOT))
    if not exe.exists():
        pytest.skip("runner binary not built")
    caps = json.loads(subprocess.run([str(exe), "--caps"], capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout)
    gpu_info = caps.get("gpu") or {}
    has_gpu = gpu_info.get("backend") in ("cuda", "metal") and bool(gpu_info.get("available", True))

    d = tmp_path_factory.mktemp("vis_lora_4fam")
    img_a = d / "red.png"
    img_b = d / "blue.png"
    png_a = _write_png_rgba(img_a, 56, 56, lambda x, y: (230, 25, 30))
    _write_png_rgba(img_b, 56, 56, lambda x, y: (25, 40, 230))
    b64_a = "data:image/png;base64," + base64.b64encode(png_a).decode("ascii")

    # 1. Muse-Glimmer 1.5 (D=64)
    m15_tmpl = d / "muse15.jinja"
    m15_tmpl.write_text(
        "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}"
        "{{- '<|start|>system<|message|>' ~ cutoff_date ~ current_date ~ deferred_render_mode ~ '<|eot|>' -}}"
        "{%- for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor -%}"
        "<|start|>assistant to=commentary<|message|><atem:function_calls>",
        encoding="utf-8",
    )
    muse_model = d / "muse15.gguf"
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
            str(muse_model),
        ],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
    )
    muse_mmproj = _make_mmproj(d / "mmproj-muse15.gguf", "muse-glimmer-1.5", 64)

    # 2. Qwen4 (qwen4exp, D=32)
    qwen_model = d / "qwen4.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make-test-qwen4exp.py"), str(qwen_model)],
        check=True,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "QWEN4EXP_TEST_VISION_TAGS": "1", "QWEN4EXP_TEST_HEAD_DIM": "16"},
    )
    qwen_mmproj = _make_mmproj(d / "mmproj-qwen4.gguf", "qwen3vl_merger", 32)

    # 3. Inkling 2 (inkling2_loop, D=64) with <|unused_200054|> in its padded token slot
    ink_kvs = []
    for k, t, v in ink2._kvs():
        if k == "tokenizer.ggml.tokens":
            et, items = v
            items = list(items)
            items[-1] = "<|unused_200054|>"
            ink_kvs.append((k, t, (et, items)))
        else:
            ink_kvs.append((k, t, v))
    ink_model = ink2._write(d / "inkling2.gguf", ink_kvs, ink2._tensors())
    ink_mmproj = _make_mmproj(d / "mmproj-inkling2.gguf", "inkling2v", 64)

    # 4. NemoChonk (nemochonk, D=64)
    m3_bin = ROOT / ("test-nemochonk-m3-bin" + exe.suffix)
    assert m3_bin.is_file(), "build the fixture writer with make test-nemochonk-m3-bin"
    nc_model = d / "nemochonk.gguf"
    subprocess.run([str(m3_bin), "--write-fixture", str(nc_model)], cwd=d, check=True, stdout=subprocess.DEVNULL)
    nc_mmproj = _make_mmproj(d / "mmproj-pixtral.gguf", "pixtral", 64)

    return {
        "exe": exe,
        "has_gpu": has_gpu,
        "backend": gpu_info.get("backend"),
        "dir": d,
        "img_a": img_a,
        "img_b": img_b,
        "b64_a": b64_a,
        "families": {
            "muse15": (muse_model, muse_mmproj, {}, "3e-3"),
            "qwen4": (qwen_model, qwen_mmproj, {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}, "1e-2"),
            "inkling2": (ink_model, ink_mmproj, {}, "5e-3"),
            "nemochonk": (nc_model, nc_mmproj, {}, "5e-3"),
        },
    }


def _cli_gen(exe, model, mmproj, img, prompt="Describe:", extra=(), env=None, gpu="off"):
    ctx = "1024" if "muse15" in str(model) or "merged" in str(model) else "256"
    cmd = [
        str(exe), "-m", str(model), "--mmproj", str(mmproj), "--image", str(img),
        "-p", prompt, "-n", "4", "--temp", "0", "-c", ctx, "-t", "2", "--gpu", gpu,
        *map(str, extra),
    ]
    if "muse15" in str(model) or "merged" in str(model):
        cmd.append("--no-think")
    p = subprocess.run(cmd, capture_output=True, timeout=300, env={**os.environ, **(env or {})})
    err = p.stderr.decode("utf-8", errors="replace")
    assert p.returncode == 0, err[-1200:]
    return p.stdout, err


@pytest.mark.parametrize("fam", ["muse15", "qwen4", "inkling2", "nemochonk"])
def test_four_families_joint_vision_lora_train_and_serve(suite, tmp_path, fam):
    model, mmproj, fenv, lr = suite["families"][fam]
    exe = suite["exe"]

    rows = tmp_path / "vlm.jsonl"
    rows.write_text(
        json.dumps({"image": str(suite["img_a"]), "prompt": "Color?", "completion": " red box"}) + "\n"
        + json.dumps({"image": str(suite["img_b"]), "prompt": "Color?", "completion": " blue box"}) + "\n",
        encoding="utf-8",
    )
    adapter = tmp_path / f"{fam}-adapter.gguf"
    p = subprocess.run(
        [
            str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
            "--steps", "6", "--lr", lr, "--lora-rank", "4", "--ctx", "128",
            "--eval", f"val={rows}", "--eval-every", "2",
            "-s", "11", "-t", "2", "--out", str(adapter),
        ],
        capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=300,
        env={**os.environ, **fenv},
    )
    assert p.returncode == 0, p.stderr[-1200:]
    assert "vision adapters on" in p.stderr, p.stderr

    json_lines = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    step_lines = [ln for ln in json_lines if "loss" in ln]
    eval_lines = [ln for ln in json_lines if "eval" in ln]
    assert len(step_lines) == 6
    assert len(eval_lines) >= 3 and eval_lines[-1]["eval"]["val"]["loss"] < eval_lines[0]["eval"]["val"]["loss"], eval_lines
    # Compare matched examples (step 5 vs step 1 on example 0; step 6 vs step 2 on example 1) and epoch mean:
    assert step_lines[4]["loss"] < step_lines[0]["loss"], step_lines
    assert step_lines[5]["loss"] < step_lines[1]["loss"], step_lines
    assert (step_lines[4]["loss"] + step_lines[5]["loss"]) < (step_lines[0]["loss"] + step_lines[1]["loss"]), step_lines

    tnames = _gguf_tensor_names(adapter)
    assert any(n.startswith("blk.") for n in tnames), tnames
    assert any(n.startswith("v.blk.") for n in tnames), tnames
    assert any(n.startswith("mm.") for n in tnames), tnames

    rec = json.loads(pathlib.Path(str(adapter) + ".train.json").read_text())
    assert rec["vision_lora"] == "all"
    assert len(rec["mmproj"]["sha256"]) == 64
    assert len(rec["images_sha256"]) == 64

    # Serving: --lora-scale 0 equals bare base byte-for-byte; high scale moves predictions; CPU == GPU across all 4 families
    out_bare, _ = _cli_gen(exe, model, mmproj, suite["img_a"], env=fenv, gpu="off")
    out_zero, _ = _cli_gen(exe, model, mmproj, suite["img_a"], extra=("--lora", adapter, "--lora-scale", "0"), env=fenv, gpu="off")
    assert out_zero == out_bare
    out_lora_cpu, _ = _cli_gen(exe, model, mmproj, suite["img_a"], extra=("--lora", adapter, "--lora-scale", "16"), env=fenv, gpu="off")
    assert out_lora_cpu != out_bare, f"{fam}: adapted Vision+Text LoRA output must move from bare base"

    if suite["has_gpu"]:
        gpu_env = {**fenv, "RUNNER_GPU_FALLBACK": "fail"}
        out_bare_gpu, _ = _cli_gen(exe, model, mmproj, suite["img_a"], env=gpu_env, gpu="auto")
        out_zero_gpu, _ = _cli_gen(exe, model, mmproj, suite["img_a"], extra=("--lora", adapter, "--lora-scale", "0"), env=gpu_env, gpu="auto")
        assert out_zero_gpu == out_bare_gpu
        out_lora_gpu, _ = _cli_gen(exe, model, mmproj, suite["img_a"], extra=("--lora", adapter, "--lora-scale", "16"), env=gpu_env, gpu="auto")
        assert out_lora_gpu != out_bare_gpu
        assert out_lora_gpu == out_lora_cpu

        # Verify --train-gpu offloads vision encoder base linear GEMMs across ALL 4 families!
        ad_gpu = tmp_path / f"{fam}-gpu-train.gguf"
        pg = subprocess.run(
            [
                str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
                "--train-gpu", "--steps", "4", "--lr", lr, "--lora-rank", "4", "--ctx", "128",
                "-s", "11", "-t", "2", "--out", str(ad_gpu),
            ],
            capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=300,
            env={**os.environ, **fenv},
        )
        assert pg.returncode == 0, pg.stderr[-1200:]
        glines = [json.loads(ln) for ln in pg.stdout.splitlines() if ln.strip().startswith("{")]
        assert glines[2]["loss"] < glines[0]["loss"] and glines[3]["loss"] < glines[1]["loss"], glines
        grec = json.loads(pathlib.Path(str(ad_gpu) + ".train.json").read_text())
        assert grec["determinism"] == "gpu-within-tolerance"
        vprod = grec["products"]["vision"]
        assert vprod["forward_device_calls"] > 0 and vprod["transposed_device_calls"] > 0, vprod

        # Verify --train-gpu --vision-lora off + --eval runs frozen vision forward on GPU across ALL 4 families!
        ad_gpu_off = tmp_path / f"{fam}-gpu-train-visoff.gguf"
        pg_off = subprocess.run(
            [
                str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
                "--train-gpu", "--vision-lora", "off", "--steps", "2", "--lr", lr,
                "--eval", f"val={rows}", "--eval-every", "1",
                "--lora-rank", "4", "--ctx", "128", "-s", "11", "-t", "2", "--out", str(ad_gpu_off),
            ],
            capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=300,
            env={**os.environ, **fenv},
        )
        assert pg_off.returncode == 0, pg_off.stderr[-1200:]
        assert "no product was recorded" not in pg_off.stderr, pg_off.stderr
        goff_evals = [json.loads(ln) for ln in pg_off.stdout.splitlines() if ln.strip().startswith("{") and '"eval"' in ln]
        assert len(goff_evals) >= 2, pg_off.stdout
        grec_off = json.loads(pathlib.Path(str(ad_gpu_off) + ".train.json").read_text())
        assert grec_off["determinism"] == "gpu-within-tolerance"
        assert grec_off["vision_lora"] == "off"
        vprod_off = grec_off["products"]["vision"]
        assert (
            vprod_off["forward_device_calls"] > 0
            and vprod_off["forward_host_calls"] == 0
            and vprod_off["transposed_device_calls"] == 0
            and vprod_off["transposed_host_calls"] == 0
        ), vprod_off


def test_vision_lora_scopes_checkpoint_resume_eval_and_merge(suite, tmp_path):
    exe = suite["exe"]
    model, mmproj, _, _ = suite["families"]["muse15"]

    # Relative image path inside a dataset subfolder + base64 data URI + multi-image "images" array
    sub = tmp_path / "ds"
    sub.mkdir()
    (sub / "rel_red.png").write_bytes(suite["img_a"].read_bytes())
    rows = sub / "train.jsonl"
    rows.write_text(
        json.dumps({"image": "rel_red.png", "prompt": "First?", "completion": " crimson"}) + "\n"
        + json.dumps({"images": [suite["b64_a"], str(suite["img_b"])], "prompt": "Both?", "completion": " two boxes"}) + "\n",
        encoding="utf-8",
    )

    # 1. --vision-lora projector: blk.* + mm.*, NO v.blk.*
    ad_proj = tmp_path / "proj.gguf"
    p = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--vision-lora", "projector", "--steps", "3", "--lora-rank", "4", "--ctx", "192",
         "-s", "5", "-t", "2", "--out", str(ad_proj)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert p.returncode == 0, p.stderr[-1000:]
    tn_proj = _gguf_tensor_names(ad_proj)
    assert any(n.startswith("blk.") for n in tn_proj)
    assert any(n.startswith("mm.") for n in tn_proj)
    assert not any(n.startswith("v.blk.") for n in tn_proj)

    # 2. --vision-lora off: blk.* only (no v.blk.* or mm.*)
    ad_off = tmp_path / "off.gguf"
    p = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--vision-lora", "off", "--steps", "3", "--lora-rank", "4", "--ctx", "192",
         "-s", "5", "-t", "2", "--out", str(ad_off)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert p.returncode == 0, p.stderr[-1000:]
    tn_off = _gguf_tensor_names(ad_off)
    assert any(n.startswith("blk.") for n in tn_off)
    assert not any(n.startswith("mm.") or n.startswith("v.blk.") for n in tn_off)

    # 3. --save-every + --resume + --eval byte-exact checkpoint continuation (place full.gguf in sub beside train.jsonl for replay!)
    ad_full = sub / "full.gguf"
    p1 = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--steps", "4", "--save-every", "2", "--eval", f"val={rows}", "--eval-every", "2",
         "--lr", "5e-3", "--lora-rank", "4", "--ctx", "192", "-s", "9", "-t", "2", "--out", str(ad_full)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert p1.returncode == 0, p1.stderr[-1200:]
    ad_res = tmp_path / "resumed.gguf"
    ckpt2 = pathlib.Path(str(ad_full) + ".step-00002")
    assert ckpt2.is_file()
    p2 = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--resume", str(ckpt2), "--steps", "4", "--eval", f"val={rows}", "--eval-every", "2",
         "--lr", "5e-3", "--lora-rank", "4", "--ctx", "192", "-s", "9", "-t", "2", "--out", str(ad_res)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert p2.returncode == 0, p2.stderr[-1200:]
    assert ad_full.read_bytes() == ad_res.read_bytes(), "resumed joint vision+text adapter must match uninterrupted run byte-for-byte"

    # 4. --merge-lora into BOTH model.gguf AND mmproj.gguf, then compare merged vs live --lora!
    merged_model = tmp_path / "model-merged.gguf"
    merged_mmproj = tmp_path / "mmproj-merged.gguf"
    pm1 = subprocess.run(
        [str(exe), "-m", str(model), "--lora", str(ad_full), "--merge-lora", str(merged_model)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pm1.returncode == 0, pm1.stderr[-1000:]
    pm2 = subprocess.run(
        [str(exe), "-m", str(mmproj), "--lora", str(ad_full), "--merge-lora", str(merged_mmproj)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pm2.returncode == 0, pm2.stderr[-1000:]

    # Compare generation logprobs / output between live (--lora ad_full) and merged pair
    live_out, _ = _cli_gen(exe, model, mmproj, suite["img_a"], prompt="<|patch|>First?", extra=("--lora", ad_full))
    mrg_out, _ = _cli_gen(exe, merged_model, merged_mmproj, suite["img_a"], prompt="<|patch|>First?")
    assert mrg_out == live_out

    # 4b. Lineage walk & byte-exact same-binary replay on multimodal .train.json, plus --parallel 2 multimodal server!
    pl = subprocess.run(
        [str(exe), "attest", "lineage", str(ad_full)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert pl.returncode in (0, 1), pl.stdout + pl.stderr
    assert "mmproj" in pl.stdout, pl.stdout

    pr = subprocess.run(
        [str(exe), "attest", "replay", str(ad_full) + ".train.json",
         "-m", str(model), "--mmproj", str(mmproj), "--data", str(rows), "--allow-same-binary"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pr.returncode == 0 and "VERIFIED" in pr.stdout, pr.stdout + pr.stderr

    from concurrent.futures import ThreadPoolExecutor
    import urllib.request
    sys.path.insert(0, str(ROOT / "tests" / "conformance"))
    from harness import RunnerServer
    gpu_flag = "auto" if suite["has_gpu"] else "off"
    with RunnerServer(str(exe), str(model), ctx=1024, parallel=2,
                      extra_args=["--mmproj", str(mmproj), "--lora", str(ad_full), "--gpu", gpu_flag, "-t", "2"]) as srv:
        def _send(img_uri):
            body = {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_uri}},
                    {"type": "text", "text": "First?"},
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
                return resp.status, json.load(resp)["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_send, suite["b64_a"])
            f2 = pool.submit(_send, suite["b64_a"])
            s1, c1 = f1.result()
            s2, c2 = f2.result()
        assert s1 == 200 and s2 == 200 and c1 == c2

    # 5. Edge-case & security/provenance hardening checks:
    # (a) Continuing --lora full.gguf with --vision-lora projector MUST freeze all v.blk.* tensors byte-for-byte
    #     while updating mm.* and recording vision_lora="projector", AND checkpoint/resume with no CLI scope flag
    #     MUST preserve frozen v.blk.* + trainable mm.* byte-for-byte!
    assert json.loads(pathlib.Path(str(ad_res) + ".train.json").read_text())["vision_lora"] == "all"
    ad_cont_proj = tmp_path / "cont_proj.gguf"
    pc1 = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--lora", str(ad_full), "--vision-lora", "projector", "--steps", "4", "--save-every", "2",
         "--lr", "1e-2", "--ctx", "192", "-s", "9", "-t", "2", "--out", str(ad_cont_proj)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pc1.returncode == 0, pc1.stderr[-1000:]
    pay_full = _gguf_tensor_payloads(ad_full)
    pay_cont = _gguf_tensor_payloads(ad_cont_proj)
    vblk_keys = [k for k in pay_full if k.startswith("v.blk.")]
    mm_keys = [k for k in pay_full if k.startswith("mm.")]
    assert vblk_keys and all(pay_cont[k] == pay_full[k] for k in vblk_keys), "v.blk.* must stay frozen under --vision-lora projector"
    assert any(pay_cont[k] != pay_full[k] for k in mm_keys), "mm.* must train under --vision-lora projector"
    assert json.loads(pathlib.Path(str(ad_cont_proj) + ".train.json").read_text())["vision_lora"] == "projector"

    ad_cont_proj_res = tmp_path / "cont_proj_res.gguf"
    pc1_res = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--resume", str(ad_cont_proj) + ".step-00002", "--steps", "4",
         "--lr", "1e-2", "--ctx", "192", "-s", "9", "-t", "2", "--out", str(ad_cont_proj_res)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pc1_res.returncode == 0, pc1_res.stderr[-1000:]
    assert ad_cont_proj_res.read_bytes() == ad_cont_proj.read_bytes(), "mixed frozen/trainable vision .optim resume diverged!"
    assert json.loads(pathlib.Path(str(ad_cont_proj_res) + ".train.json").read_text())["vision_lora"] == "projector"

    # (b) Continuing --lora proj.gguf (projector-only) with --vision-lora all MUST add and update v.blk.* sites!
    ad_cont_all = tmp_path / "cont_all.gguf"
    pc2 = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--lora", str(ad_proj), "--vision-lora", "all", "--steps", "2", "--lr", "1e-2",
         "--ctx", "192", "-s", "9", "-t", "2", "--out", str(ad_cont_all)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pc2.returncode == 0, pc2.stderr[-1000:]
    pay_all = _gguf_tensor_payloads(ad_cont_all)
    vblk_b_keys = [k for k in pay_all if k.startswith("v.blk.") and k.endswith(".lora_b")]
    assert vblk_b_keys and any(any(b != 0 for b in pay_all[k]) for k in vblk_b_keys)
    assert json.loads(pathlib.Path(str(ad_cont_all) + ".train.json").read_text())["vision_lora"] == "all"

    # (c) Conflicting --vision-lora override on --resume is refused cleanly, and obsolete pre-release
    #     0x564953xx / 0x564954xx vision .optim tags are explicitly rejected instead of silently changing scope!
    p_res_bad = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--resume", str(ckpt2), "--vision-lora", "projector", "--steps", "4", "--ctx", "192", "--out", str(tmp_path / "bad.gguf")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert p_res_bad.returncode != 0 and "conflicts with --vision-lora" in p_res_bad.stderr

    obs_ckpt = tmp_path / "obs_ckpt.gguf"
    obs_ckpt.write_bytes(ckpt2.read_bytes())
    obs_opt = pathlib.Path(str(obs_ckpt) + ".optim")
    raw_opt = pathlib.Path(str(ckpt2) + ".optim").read_bytes()
    vis_hdr0 = struct.pack("<4I", 0x56540000, 4, 64, 64)
    obs_hdr0 = struct.pack("<4I", 0x56495300, 4, 64, 64)
    vis_off = raw_opt.rindex(vis_hdr0)
    obs_opt.write_bytes(raw_opt[:vis_off] + obs_hdr0 + raw_opt[vis_off + len(vis_hdr0):])
    p_res_obs = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--resume", str(obs_ckpt), "--steps", "4", "--ctx", "192", "--out", str(tmp_path / "obs_out.gguf")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
    )
    assert p_res_obs.returncode != 0 and "pre-release vision optimizer tag" in p_res_obs.stderr, p_res_obs.stderr

    # (d) Dataset-first relative image resolution (launch cwd decoy must NEVER shadow ds/rel_red.png!)
    cwd_decoy = tmp_path / "cwd_decoy"
    cwd_decoy.mkdir()
    (cwd_decoy / "rel_red.png").write_bytes(suite["img_b"].read_bytes())  # blue decoy in cwd!
    ad_clean = tmp_path / "clean_cwd.gguf"
    ad_decoy = tmp_path / "decoy_cwd.gguf"
    for out_p, run_cwd in ((ad_clean, tmp_path), (ad_decoy, cwd_decoy)):
        prun = subprocess.run(
            [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
             "--steps", "2", "--lora-rank", "4", "--ctx", "192", "-s", "5", "-t", "2", "--out", str(out_p)],
            cwd=run_cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        assert prun.returncode == 0, prun.stderr
    assert ad_clean.read_bytes() == ad_decoy.read_bytes(), "cwd decoy file shadowed dataset-relative image!"

    # (e) Fresh training with --lora-scale 0 ignores scale consistently and verifies on attest replay!
    ad_sc0 = sub / "sc0.gguf"
    psc0 = subprocess.run(
        [str(exe), "train", str(rows), "-m", str(model), "--mmproj", str(mmproj),
         "--lora-scale", "0", "--steps", "2", "--lora-rank", "4", "--ctx", "192", "-s", "5", "-t", "2", "--out", str(ad_sc0)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert psc0.returncode == 0, psc0.stderr
    pr_sc0 = subprocess.run(
        [str(exe), "attest", "replay", str(ad_sc0) + ".train.json",
         "-m", str(model), "--mmproj", str(mmproj), "--data", str(rows), "--allow-same-binary"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pr_sc0.returncode == 0 and "VERIFIED" in pr_sc0.stdout, pr_sc0.stdout + pr_sc0.stderr

    # (f) Mutating external image pixels invalidates images_sha256 on attest replay!
    (sub / "rel_red.png").write_bytes(suite["img_b"].read_bytes())
    pr_tampered = subprocess.run(
        [str(exe), "attest", "replay", str(ad_sc0) + ".train.json",
         "-m", str(model), "--mmproj", str(mmproj), "--data", str(rows), "--allow-same-binary"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert pr_tampered.returncode == 2 and "MISMATCH images_sha256" in pr_tampered.stdout, pr_tampered.stdout + pr_tampered.stderr

    # (g) Deepstack visual-residual projector is refused explicitly at load
    ds_mmproj = _make_mmproj(
        tmp_path / "deepstack-qwen.gguf",
        "qwen3vl_merger",
        32,
        extra_kvs=(gf.kab("clip.vision.is_deepstack_layers", [True, False]),),
    )
    qmodel = suite["families"]["qwen4"][0]
    p_ds = subprocess.run(
        [str(exe), "-m", str(qmodel), "--mmproj", str(ds_mmproj), "--image", str(suite["img_a"]),
         "-p", "Hi", "-n", "1", "--gpu", "off"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        env={**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"},
    )
    assert p_ds.returncode != 0 and "deepstack" in p_ds.stderr


@pytest.mark.parametrize("fam", ["inkling2", "nemochonk"])
def test_text_only_train_eval_dedicated_engines(suite, tmp_path, fam):
    """Public-interface regression: text-only `runner train --eval` on inkling2_loop and nemochonk."""
    exe = suite["exe"]
    model, _mmproj, fenv, lr = suite["families"][fam]
    text_rows = tmp_path / "text.jsonl"
    text_rows.write_text(json.dumps({"prompt": "Color?", "completion": " blue box"}) + "\n", encoding="utf-8")
    out_ad = tmp_path / f"{fam}-text-eval.gguf"
    p = subprocess.run(
        [
            str(exe), "train", str(text_rows), "-m", str(model),
            "--steps", "2", "--ctx", "128", "-s", "11", "-t", "2", "--lora-rank", "4",
            "--lr", lr, "--eval", f"val={text_rows}", "--eval-every", "1", "--out", str(out_ad),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
        env={**os.environ, **fenv},
    )
    assert p.returncode == 0, p.stderr[-1200:]
    ev_lines = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip().startswith("{") and '"eval"' in ln]
    assert len(ev_lines) >= 2 and ev_lines[-1]["eval"]["val"]["positions"] > 0, ev_lines

    # Also verify interactive chat (-i) with --image actually differs between distinct images when adapted!
    trained_vis = tmp_path / f"{fam}-vis-chat.gguf"
    vlm_rows = tmp_path / "vlm_chat.jsonl"
    vlm_rows.write_text(
        json.dumps({"image": str(suite["img_a"]), "prompt": "Color?", "completion": " red box"}) + "\n"
        + json.dumps({"image": str(suite["img_b"]), "prompt": "Color?", "completion": " blue box"}) + "\n",
        encoding="utf-8",
    )
    pt = subprocess.run(
        [str(exe), "train", str(vlm_rows), "-m", str(model), "--mmproj", str(_mmproj),
         "--steps", "4", "--lr", lr, "--lora-rank", "4", "--ctx", "128", "-s", "11", "-t", "2", "--out", str(trained_vis)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, env={**os.environ, **fenv},
    )
    assert pt.returncode == 0, pt.stderr[-800:]
    pc_a = subprocess.run(
        [str(exe), "-m", str(model), "--mmproj", str(_mmproj), "--lora", str(trained_vis), "--lora-scale", "16",
         "--image", str(suite["img_a"]), "-i", "--no-think", "-c", "256", "--gpu", "off", "-t", "2", "-n", "4", "--temp", "0"],
        input=b"Color?\nAgain?\n/exit\n", capture_output=True, timeout=120, env={**os.environ, **fenv},
    )
    pc_b = subprocess.run(
        [str(exe), "-m", str(model), "--mmproj", str(_mmproj), "--lora", str(trained_vis), "--lora-scale", "16",
         "--image", str(suite["img_b"]), "-i", "--no-think", "-c", "256", "--gpu", "off", "-t", "2", "-n", "4", "--temp", "0"],
        input=b"Color?\nAgain?\n/exit\n", capture_output=True, timeout=120, env={**os.environ, **fenv},
    )
    assert pc_a.returncode == 0 and pc_b.returncode == 0, pc_a.stderr.decode("utf-8", errors="replace")
    assert pc_a.stderr.decode("utf-8", errors="replace").count("tok/s]") == 2
    if fam != "nemochonk":
        assert pc_a.stdout != pc_b.stdout, f"{fam}: interactive chat (-i) output must depend on --image pixels!"

    # Verify Qwen4 M-RoPE multimodal --session-out / --suspend-after is refused before writing an incomplete snapshot
    qm, qmm, qenv, _ = suite["families"]["qwen4"]
    qsnap = tmp_path / f"{fam}-qwen4.snap"
    pq_snap = subprocess.run(
        [str(exe), "-m", str(qm), "--mmproj", str(qmm), "--image", str(suite["img_a"]),
         "--gpu", "off", "-t", "2", "-c", "256", "-p", "<|image_pad|>Photo?", "-n", "8",
         "--suspend-after", "2", "--session-out", str(qsnap)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, env={**os.environ, **qenv},
    )
    assert pq_snap.returncode != 0 and "--image" in pq_snap.stderr and not qsnap.exists()


def _http_json(url, body=None, headers=None, timeout=90):
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def test_multimodal_http_boundaries_surfaces_and_schema_budgets(suite, tmp_path):
    """Regressions for request-boundary mm_turn cleanup, Qwen4 /v1/responses + --no-think,
    Anthropic /v1/messages/count_tokens image expansion, strict json_schema short budgets,
    NemoChonk embeddings_unsupported, and Inkling --mtp/--draft-lookup CLI refusals."""
    exe = suite["exe"]
    b64_a = suite["b64_a"]
    raw_b64_a = b64_a.split(",", 1)[1]
    b64_b = "data:image/png;base64," + base64.b64encode(suite["img_b"].read_bytes()).decode("ascii")

    # Build a NemoChonk fixture copy with [IMG] at token 10 (preserving GGUF offsets) so HTTP chat/messages/responses
    # render [IMG] cleanly across all 4 families.
    nc_orig = suite["families"]["nemochonk"][0].read_bytes()
    def _tok_entry(t: bytes) -> bytes:
        return struct.pack("<Q", len(t)) + t
    old_span = _tok_entry(b"<SPECIAL_10>") + _tok_entry(b"<pad>") + _tok_entry(b"<SPECIAL_12>")
    new_span = _tok_entry(b"[IMG]") + _tok_entry(b"<pad>") + _tok_entry(b"<SPECIAL_12_PADDED>")
    assert len(old_span) == len(new_span) and nc_orig.count(old_span) == 1
    nc_img_model = tmp_path / "nemochonk-img.gguf"
    nc_img_model.write_bytes(nc_orig.replace(old_span, new_span))

    # 1. Inkling CLI --gpu off --mtp and --draft-lookup name inkling2_loop instead of suggesting --gpu off
    ink_m, ink_mm, _, _ = suite["families"]["inkling2"]
    for dflag in ("--mtp", "--draft-lookup"):
        pd = subprocess.run(
            [str(exe), "-m", str(ink_m), "--gpu", "off", dflag, "-p", "Hi", "-n", "2"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert pd.returncode != 0 and "inkling2_loop" in pd.stderr and "rerun with --gpu off" not in pd.stderr, pd.stderr

    # 2. Qwen4 CLI --image --no-think pre-seeds closed <think></think> (no [thinking] block emitted)
    q_m, q_mm, q_env, _ = suite["families"]["qwen4"]
    pq_nt = subprocess.run(
        [str(exe), "-m", str(q_m), "--mmproj", str(q_mm), "--image", str(suite["img_a"]),
         "--no-think", "--gpu", "off", "-t", "2", "-c", "256", "-p", "Color?", "-n", "6", "--temp", "0"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
        env={**os.environ, **q_env},
    )
    assert pq_nt.returncode == 0 and "[thinking]" not in pq_nt.stdout, pq_nt.stdout + pq_nt.stderr

    # 3. Cross-request mm_turn isolation -> /v1/embeddings, /v1/rerank, /v1/decide across all 4 families
    #    (plus surface-specific checks on Qwen4, Muse, Inkling, and NemoChonk)
    gpu_modes = ["off", "auto"] if suite["has_gpu"] else ["off"]
    fam_specs = [
        ("inkling2", ink_m, ink_mm, ["--chat-template", "inkling2"], 512, 30, {}),
        ("qwen4", q_m, q_mm, ["--chat-template", "qwen4"], 2048, 52, q_env),
        ("muse15", suite["families"]["muse15"][0], suite["families"]["muse15"][1], [], 4096, 180, {}),
        ("nemochonk", nc_img_model, suite["families"]["nemochonk"][1], ["--chat-template", "mistral-v15"], 2048, 45, {}),
    ]
    for gmode in gpu_modes:
        for fid, f_m, f_mm, tmpl_args, ctx_n, rep_n, f_env in fam_specs:
            saved_env = {k: os.environ.get(k) for k in f_env}
            os.environ.update(f_env)
            try:
                with RunnerServer(
                    str(exe), str(f_m), ctx=ctx_n, parallel=1,
                    extra_args=[*tmpl_args, "--mmproj", str(f_mm), "--gpu", gmode, "-t", "2"],
                ) as srv:
                    _, models_doc = _http_json(srv.base_url + "/v1/models")
                    mid = models_doc["data"][0]["id"]
                    inp = "blue " * rep_n

                    st_emb_x, doc_emb_x = _http_json(srv.base_url + "/v1/embeddings", {"model": mid, "input": "x"})
                    if fid in ("inkling2", "nemochonk"):
                        assert st_emb_x == 400
                        assert (doc_emb_x.get("error") or {}).get("code") == "embeddings_unsupported", (fid, doc_emb_x)
                    else:
                        assert st_emb_x == 200, (fid, doc_emb_x)

                    def _readouts():
                        st_e, d_e = _http_json(srv.base_url + "/v1/embeddings", {"model": mid, "input": inp})
                        st_r, d_r = _http_json(srv.base_url + "/v1/rerank", {"model": mid, "query": inp, "documents": ["red", "blue"]})
                        st_d, d_d = _http_json(srv.base_url + "/v1/decide", {
                            "model": mid, "state": inp,
                            "questions": [{"question": "Color?", "options": ["red", "blue"]}],
                        })
                        assert st_r == 200 and st_d == 200, (fid, st_r, st_d)
                        return (st_e, d_e.get("data"), d_r.get("results"), d_d.get("decisions"))

                    before = _readouts()
                    st_v, doc_v = _http_json(srv.base_url + "/v1/chat/completions", {
                        "model": mid,
                        "messages": [{"role": "user", "content": [
                            {"type": "image_url", "image_url": {"url": b64_a}},
                            {"type": "text", "text": "Color?"},
                        ]}],
                        "max_tokens": 4, "temperature": 0, "enable_thinking": False,
                    })
                    assert st_v == 200, (fid, doc_v)
                    after = _readouts()
                    assert before == after, f"{fid} ({gmode}): multimodal chat contaminated subsequent text readouts!"

                    # Aborted/cancelled streaming multimodal turn also cleans up mm_turn before next readout
                    req_abort = urllib.request.Request(
                        srv.base_url + "/v1/chat/completions",
                        data=json.dumps({
                            "model": mid,
                            "messages": [{"role": "user", "content": [
                                {"type": "image_url", "image_url": {"url": b64_a}},
                                {"type": "text", "text": "Color?"},
                            ]}],
                            "max_tokens": 64, "ignore_eos": True, "temperature": 0,
                            "enable_thinking": False, "stream": True,
                        }).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Request-Id": f"mm-cancel-{fid}-{gmode}"},
                    )
                    with urllib.request.urlopen(req_abort, timeout=60) as rs_ab:
                        _ = rs_ab.readline()
                        _http_json(srv.base_url + f"/v1/runner/requests/mm-cancel-{fid}-{gmode}/cancel", {})
                    after_cancel = _readouts()
                    assert before == after_cancel, f"{fid} ({gmode}): cancelled multimodal stream contaminated subsequent text readouts!"

                    # Qwen4 /v1/responses multimodal + previous_response_id + image-only user turn + tool-role refusal
                    if fid == "qwen4" and gmode == "off":
                        st_qr1, qr1 = _http_json(srv.base_url + "/v1/responses", {
                            "model": mid,
                            "store": True,
                            "input": [{"type": "message", "role": "user", "content": [
                                {"type": "input_image", "image_url": b64_a},
                                {"type": "input_text", "text": "Color?"},
                            ]}],
                            "max_output_tokens": 6, "temperature": 0, "enable_thinking": False,
                        })
                        assert st_qr1 == 200 and qr1.get("id"), qr1
                        st_qr2, qr2 = _http_json(srv.base_url + "/v1/responses", {
                            "model": mid,
                            "previous_response_id": qr1["id"],
                            "input": "Follow up?",
                            "max_output_tokens": 6, "temperature": 0, "enable_thinking": False,
                        })
                        assert st_qr2 == 200, qr2

                        # Anthropic /v1/messages/count_tokens expands image tokens and rejects invalid base64
                        anth_hdr = {"anthropic-version": "2023-06-01"}
                        anth_msgs = [{"role": "user", "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": raw_b64_a}},
                            {"type": "text", "text": "Color?"},
                        ]}]
                        st_ct, doc_ct = _http_json(srv.base_url + "/v1/messages/count_tokens", {"model": mid, "thinking": {"type": "disabled"}, "messages": anth_msgs}, headers=anth_hdr)
                        st_am, doc_am = _http_json(srv.base_url + "/v1/messages", {"model": mid, "max_tokens": 4, "temperature": 0, "thinking": {"type": "disabled"}, "messages": anth_msgs}, headers=anth_hdr)
                        assert st_ct == 200 and st_am == 200, (doc_ct, doc_am)
                        assert doc_ct["input_tokens"] == doc_am["usage"]["input_tokens"] and doc_ct["input_tokens"] > 15, (doc_ct, doc_am)

                        st_bad_ct, _ = _http_json(srv.base_url + "/v1/messages/count_tokens", {
                            "model": mid,
                            "messages": [{"role": "user", "content": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "YWJj"}},
                                {"type": "text", "text": "Color?"},
                            ]}],
                        }, headers=anth_hdr)
                        assert st_bad_ct == 400

                        # Anthropic user turn combining tool_result + image + text renders cleanly (200, never 500)
                        st_tr_img, doc_tr_img = _http_json(srv.base_url + "/v1/messages", {
                            "model": mid,
                            "max_tokens": 4,
                            "temperature": 0,
                            "thinking": {"type": "disabled"},
                            "tools": [{"name": "ping", "description": "ping", "input_schema": {"type": "object", "properties": {}}}],
                            "messages": [
                                {"role": "user", "content": "Run ping"},
                                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {}}]},
                                {"role": "user", "content": [
                                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"},
                                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": raw_b64_a}},
                                    {"type": "text", "text": "Now see image"},
                                ]},
                            ],
                        }, headers=anth_hdr)
                        assert st_tr_img == 200, doc_tr_img

                    # Muse /v1/responses image-only user turn + role:"tool" image refusal
                    if fid == "muse15" and gmode == "off":
                        st_img_only, doc_img_only = _http_json(srv.base_url + "/v1/responses", {
                            "model": mid,
                            "input": [{"type": "message", "role": "user", "content": [
                                {"type": "input_image", "image_url": b64_a},
                            ]}],
                            "max_output_tokens": 4, "temperature": 0, "enable_thinking": False,
                        })
                        assert st_img_only == 200, doc_img_only

                        st_tool_img, _ = _http_json(srv.base_url + "/v1/responses", {
                            "model": mid,
                            "input": [{"type": "message", "role": "tool", "content": [
                                {"type": "input_image", "image_url": b64_a},
                                {"type": "input_text", "text": "ok"},
                            ]}],
                            "max_output_tokens": 4,
                        })
                        assert st_tool_img == 400

                    # Inkling strict json_schema at short budgets (24, 32, 33, 48, 64) in buffered AND SSE modes
                    if fid == "inkling2":
                        strict_rf = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "city_pick",
                                "strict": True,
                                "schema": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                                    "required": ["city"],
                                    "additionalProperties": False,
                                },
                            },
                        }
                        for budget in (24, 32, 33, 48, 64):
                            for stream in (False, True):
                                body_q = {
                                    "model": mid,
                                    "messages": [{"role": "user", "content": [
                                        {"type": "image_url", "image_url": {"url": b64_b}},
                                        {"type": "text", "text": "Color?"},
                                    ]}],
                                    "max_tokens": budget,
                                    "temperature": 0,
                                    "enable_thinking": False,
                                    "cache_prompt": False,
                                    "stream": stream,
                                    "response_format": strict_rf,
                                }
                                if not stream:
                                    st_s, doc_s = _http_json(srv.base_url + "/v1/chat/completions", body_q)
                                    assert st_s == 200, doc_s
                                    ch = doc_s["choices"][0]
                                    if ch["finish_reason"] == "stop":
                                        assert json.loads(ch["message"]["content"]) == {"city": "Paris"}, (budget, stream, ch)
                                else:
                                    req_s = urllib.request.Request(
                                        srv.base_url + "/v1/chat/completions",
                                        data=json.dumps(body_q).encode("utf-8"),
                                        headers={"Content-Type": "application/json"},
                                    )
                                    parts, reasons = [], []
                                    with urllib.request.urlopen(req_s, timeout=90) as rs:
                                        for raw_ln in rs:
                                            ln = raw_ln.decode("utf-8", errors="replace").strip()
                                            if ln.startswith("data: {"):
                                                ev = json.loads(ln[6:])
                                                for c in ev.get("choices", []):
                                                    if c.get("finish_reason"):
                                                        reasons.append(c["finish_reason"])
                                                    dc = (c.get("delta") or {}).get("content")
                                                    if dc:
                                                        parts.append(dc)
                                    joined = "".join(parts)
                                    if "stop" in reasons:
                                        assert json.loads(joined) == {"city": "Paris"}, (budget, stream, joined)
            finally:
                for k, v in saved_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
