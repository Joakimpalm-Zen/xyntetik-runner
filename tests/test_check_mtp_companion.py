"""scripts/check-mtp-companion.py, offline: tiny companions of both head layouts against an in-memory publisher.

The publisher is a safetensors index and one shard of BF16 tensors under the published MTP names, served through the
checker's fetch hook by byte range as the Hub serves it. Each companion is built from those tensors by the
conventions the checker holds: every head norm stored as w + 1 in F32, eh_proj the publisher's [embedding | hidden]
on its input axis. Checked: a faithful companion of each layout passes (eh_proj stored BF16, and Q8_0 within its block
scale); a norm stored without the + 1, an eh_proj with its halves swapped, and a perturbed row each fail by name; a
companion whose bytes stop after the header reports its tensors as not held.
"""
import importlib.util
import json
import pathlib
import random
import struct
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gguf_fixture import kf, ks, ku, write_gguf  # noqa: E402

spec = importlib.util.spec_from_file_location("check_mtp", ROOT / "scripts" / "check-mtp-companion.py")
chk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chk)

H, HC = 64, 4


def _bf16(vals):
    """bf16-representable floats (truncated) and their bytes."""
    out, raw = [], bytearray()
    for v in vals:
        u = struct.unpack("<I", struct.pack("<f", v))[0] >> 16
        out.append(struct.unpack("<f", struct.pack("<I", u << 16))[0])
        raw += struct.pack("<H", u)
    return out, bytes(raw)


def _publisher(arch, seed=7):
    rng = random.Random(seed)
    norms = {"qwen35": {"mtp.pre_fc_norm_embedding.weight": H, "mtp.pre_fc_norm_hidden.weight": H, "mtp.norm.weight": H,
                        "mtp.layers.0.input_layernorm.weight": H, "mtp.layers.0.post_attention_layernorm.weight": H,
                        "mtp.layers.0.self_attn.q_norm.weight": 16, "mtp.layers.0.self_attn.k_norm.weight": 16},
             "qwen4exp": {"mtp.pre_fc_norm_embedding.weight": H, "mtp.pre_fc_norm_hidden.weight": HC * H,
                          "mtp.hyper_connection_mixer.hc_norm.weight": HC * H,
                          "mtp.layers.0.self_attn.q_norm.weight": 16, "mtp.layers.0.self_attn.k_norm.weight": 16,
                          "mtp.layers.0.self_attn.indexer.q_layernorm.weight": 8,
                          "mtp.layers.0.self_attn.indexer.k_layernorm.weight": 8,
                          "mtp.layers.0.attn_hyper_connection.hc_norm.weight": HC * H,
                          "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": HC * H}}[arch]
    mats = {"qwen35": {"mtp.fc.weight": [H, 2 * H]},
            "qwen4exp": {"mtp.fc_embedding.weight": [H, H], "mtp.fc_hidden.weight": [H, H]}}[arch]
    tensors, header, blob = {}, {}, bytearray()
    for name, n in norms.items():
        tensors[name] = ([n], *_bf16([rng.uniform(-0.9, 0.6) for _ in range(n)]))
    for name, shape in mats.items():
        tensors[name] = (shape, *_bf16([rng.uniform(-0.05, 0.05) for _ in range(shape[0] * shape[1])]))
    for name, (shape, _, raw) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hj = json.dumps(header).encode()
    shard = struct.pack("<Q", len(hj)) + hj + bytes(blob)
    files = {"model.safetensors.index.json": json.dumps({"weight_map": {k: "model-1.safetensors" for k in tensors}}).encode(),
             "model-1.safetensors": shard}

    def fetch(name, start=None, end=None):
        b = files[name]
        return b if start is None else b[start:end + 1]
    return {k: (v[0], v[1]) for k, v in tensors.items()}, fetch


def _q8(vals):
    out = bytearray()
    for b in range(0, len(vals), 32):
        blk = vals[b:b + 32]
        d = max(abs(x) for x in blk) / 127 or 1.0
        out += struct.pack("<e", d) + struct.pack("<32b", *[max(-127, min(127, round(x / d))) for x in blk])
    return bytes(out)


def _companion(path, arch, pub, eh_type=chk.T_BF16, fault=None):
    block = 3
    maps = chk.MAPS[arch]
    tensors = []
    for rel, (src, rule) in maps.items():
        name = f"blk.{block}.{rel}"
        if rule == "plus1":
            _, w = pub[src]
            vals = [x if fault == f"no-plus1:{rel}" else x + 1.0 for x in w]
            tensors.append((name, [len(vals)], struct.pack(f"<{len(vals)}f", *vals), chk.T_F32))
        else:
            parts = [pub[s] for s in src]
            if fault == "swapped" and len(parts) == 2:
                parts = parts[::-1]
            out_rows = parts[0][0][0]
            width = sum(p[0][1] for p in parts)
            rows = []
            for r in range(out_rows):
                rows += sum((p[1][r * p[0][1]:(r + 1) * p[0][1]] for p in parts), [])
            if fault == "row-perturbed":
                rows[1] += 0.25
            if eh_type == chk.T_Q8_0:
                tensors.append((name, [width, out_rows], _q8(rows), chk.T_Q8_0))
            else:
                tensors.append((name, [width, out_rows], _bf16(rows)[1], chk.T_BF16))
    kv = [ks("general.architecture", arch), ku(f"{arch}.block_count", block + 1),
          ku(f"{arch}.nextn_predict_layers", 1), ku(f"{arch}.embedding_length", H), kf(f"{arch}.rope.freq_base", 1e7)]
    write_gguf(str(path), tensors, kv)
    return path


@pytest.mark.parametrize("arch", ["qwen35", "qwen4exp"])
@pytest.mark.parametrize("eh_type", [chk.T_BF16, chk.T_Q8_0])
def test_a_faithful_companion_passes(tmp_path, arch, eh_type):
    pub, fetch = _publisher(arch)
    comp = chk.Companion(_companion(tmp_path / "c.gguf", arch, pub, eh_type))
    res = chk.check(comp, chk.Publisher("org/model", "rev", fetch=fetch), rows=4)
    assert res and all(v == "ok" for _, v, _ in res), res


@pytest.mark.parametrize("arch,fault,tensor", [
    ("qwen35", "no-plus1:nextn.shared_head_norm.weight", "nextn.shared_head_norm.weight"),
    ("qwen4exp", "no-plus1:nextn.hnorm.weight", "nextn.hnorm.weight"),
    ("qwen4exp", "swapped", "nextn.eh_proj.weight"),
    ("qwen35", "row-perturbed", "nextn.eh_proj.weight"),
])
def test_each_departure_fails_by_name(tmp_path, arch, fault, tensor):
    pub, fetch = _publisher(arch)
    comp = chk.Companion(_companion(tmp_path / "c.gguf", arch, pub, fault=fault))
    res = {n: v for n, v, _ in chk.check(comp, chk.Publisher("org/model", "rev", fetch=fetch), rows=4)}
    assert res[f"blk.3.{tensor}"] == "DIFF", res
    assert all(v == "ok" for n, v in res.items() if n != f"blk.3.{tensor}"), res


def test_a_header_capture_reports_its_tensors_as_not_held(tmp_path):
    pub, fetch = _publisher("qwen35")
    full = _companion(tmp_path / "c.gguf", "qwen35", pub)
    with open(full, "rb") as f:
        _, _, end = chk.read_header(f)
    cut = tmp_path / "cut.gguf"
    cut.write_bytes(full.read_bytes()[:end])
    res = chk.check(chk.Companion(cut), chk.Publisher("org/model", "rev", fetch=fetch))
    assert all(v == "not held" for _, v, _ in res), res


def test_cli_requires_complete_evidence(tmp_path, monkeypatch):
    weights, fetch = _publisher("qwen35")
    path = _companion(tmp_path / "c.gguf", "qwen35", weights)
    source = chk.Publisher("org/model", "rev", fetch=fetch)
    monkeypatch.setattr(chk, "Publisher", lambda *_: source)
    args = [str(path), "--repo", "org/model", "--revision", "rev"]
    assert chk.main(args) == 0
    path.write_bytes(path.read_bytes()[:chk.Companion(path).data0])
    assert chk.main(args) != 0


@pytest.mark.parametrize("fault", ["short-norm", "short-projection", "nonfinite", "partial-source", "row-count"])
def test_no_matching_prefix_can_mask_a_bad_tensor(tmp_path, fault):
    weights, fetch = _publisher("qwen35")
    path = _companion(tmp_path / "c.gguf", "qwen35", weights)
    comp = chk.Companion(path)
    name = "blk.3.nextn." + ("eh_proj.weight" if fault in ("short-projection", "row-count") else "enorm.weight")
    dims, typ, off = comp.t[name]
    if fault == "nonfinite":
        with path.open("r+b") as f:
            f.seek(comp.data0 + off + 8)
            f.write(struct.pack("<f", float("nan")))
    elif fault.startswith("short-"):
        comp.t[name] = ([*dims[:-1], dims[-1] - 1], typ, off)

    def serve(name, start=None, end=None):
        data = fetch(name, start, end)
        return data[:-2] if fault == "partial-source" and start and start > 8 else data

    source = chk.Publisher("org/model", "rev", fetch=serve)
    if fault in ("partial-source", "row-count"):
        with pytest.raises(ValueError):
            chk.check(comp, source, rows=H + 1 if fault == "row-count" else 4)
    else:
        results = {n: v for n, v, _ in chk.check(comp, source)}
        assert results[name] == "DIFF"


def test_q8_error_bounded_by_its_own_block(tmp_path):
    weights, fetch = _publisher("qwen35")
    source = chk.Publisher("org/model", "rev", fetch=fetch)
    tensor = source.tensor

    def scaled(name, rows=None):
        shape, values = tensor(name, rows)
        if rows is not None:
            values[:32] = [1.0] * 32
        return shape, values

    source.tensor = scaled
    weights["mtp.fc.weight"][1][:32] = [1.0] * 32
    path = _companion(tmp_path / "c.gguf", "qwen35", weights, chk.T_Q8_0)
    comp = chk.Companion(path)
    name = "blk.3.nextn.eh_proj.weight"
    assert all(v == "ok" for _, v, _ in chk.check(comp, source))
    with path.open("r+b") as f:
        pos = comp.data0 + comp.t[name][2] + 34 + 2
        f.seek(pos)
        q = struct.unpack("b", f.read(1))[0]
        f.seek(pos)
        f.write(struct.pack("b", q + (5 if q < 0 else -5)))
    assert dict((n, v) for n, v, _ in chk.check(comp, source))[name] == "DIFF"
