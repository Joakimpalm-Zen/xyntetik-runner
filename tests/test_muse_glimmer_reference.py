"""scripts/muse-glimmer-reference.py against the publisher's own top-level class, on a tiny Muse-Glimmer.

The fixture is Kvist's layout scaled down: the text tensors only, under the published names
(model.language_model.*, lm_head.weight), stored BF16 in two indexed shards, 3 sliding : 1 full layers with the full
layers NoPE (layer_rope_theta 0), qk_scale_factor 3.87, output_multiplier and softcap, the zero-centred sandwich norms
given nonzero weights so their (1 + w) shows, a sequence longer than the sliding window. The oracle is
MuseGlimmerForConditionalGeneration (transformers' built-in class, eager attention, float32) holding the same weights.

Checked: the script's float32 [N][V] rows equal the oracle's logits; the shard manifest check passes on the right
hashes and stops on a wrong one; scripts/gold-logits.py accepts the rows and ids (its span check included) and reads
the rows against themselves as KL 0; and red controls on both sides (a window as wide as the sequence, rope on the
NoPE layers, the softcap dropped or applied before the scale, the window one wider, the attention gate zeroed in the
oracle) each part from it by far more than the bound.
"""
import json
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.muse_glimmer")
safetensors_torch = pytest.importorskip("safetensors.torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "muse-glimmer-reference.py"
L, V, WINDOW = 8, 300, 5
BOUND = 1e-5


def _config():
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    text = dict(vocab_size=V, hidden_size=96, intermediate_size=192, num_hidden_layers=L, num_attention_heads=6,
                num_key_value_heads=1, head_dim=16, sliding_window=WINDOW, max_position_embeddings=256,
                layer_types=["sliding_attention" if (i + 1) % 4 else "full_attention" for i in range(L)],
                layer_rope_theta=[0 if (i + 1) % 4 == 0 else 5e5 for i in range(L)],
                qk_scale_factor=3.87, output_multiplier=0.19611613513818404, final_logit_softcapping=20.0,
                post_norm_eps=1e-8, rms_norm_eps=1e-5, tie_word_embeddings=False, pad_token_id=None,
                bos_token_id=1, eos_token_id=2)
    vision = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                  layer_types=["window_attention", "full_attention"])
    cfg = MuseGlimmerConfig(text_config=text, vision_config=vision, out_hidden_size=96, image_token_id=297,
                            video_token_id=298)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    return cfg


def _tokenizer(snap):
    """A word-level tokenizer over the fixture's vocabulary that prepends <s>, saved as a fast tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{f"w{i}": i for i in range(3, V)}}
    t = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    t.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", unk_token="<unk>").save_pretrained(snap)


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    snap = tmp_path_factory.mktemp("muse-ref")
    cfg = _config()
    torch.manual_seed(0)
    oracle = MuseGlimmerForConditionalGeneration(cfg).eval()
    text = {k: v for k, v in oracle.state_dict().items() if k.startswith(("model.language_model.", "lm_head."))}
    g = torch.Generator().manual_seed(1)
    for k, v in text.items():   # every tensor random, the zero-centred norms included, then stored BF16; the head
        # wide enough that logits x output_multiplier reach the softcap's range, as the published model's do
        scale = (0.3 if "layernorm" in k else 0.5 if k.endswith("norm.weight") else 10.0 if k == "lm_head.weight"
                 else 0.05)
        base = 1.0 if k.endswith("language_model.norm.weight") else 0.0
        text[k] = (base + scale * torch.randn(v.shape, generator=g)).to(torch.bfloat16)
    names = sorted(text)
    half = len(names) // 2
    parts = {"model-00000.safetensors": names[:half], "model-00001.safetensors": names[half:]}
    for fname, keys in parts.items():
        safetensors_torch.save_file({k: text[k].contiguous() for k in keys}, str(snap / fname))
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: f for f, ks in parts.items() for k in ks}}))
    cfg.save_pretrained(snap)
    _tokenizer(snap)
    # the oracle holds exactly the stored values, in float32
    missing, unexpected = oracle.load_state_dict({k: v.to(torch.float32) for k, v in text.items()}, strict=False)
    assert not unexpected and all("vision" in k or "visual" in k for k in missing), (missing, unexpected)
    oracle.float()
    ids = [1] + [int(x) for x in torch.randint(3, 290, (39,), generator=g)]
    (snap / "ids.txt").write_text(" ".join(map(str, ids)))
    with torch.no_grad():
        gold = oracle(torch.tensor([ids])).logits[0].float()
    return {"snap": snap, "ids": ids, "gold": gold, "oracle": oracle, "text": text}


def _run(fx, tmp_path, *extra):
    out = {k: tmp_path / f"{k}" for k in ("rows", "ids", "record")}
    p = subprocess.run([sys.executable, str(SCRIPT), "--snapshot", str(fx["snap"]), "--rows-out", str(out["rows"]),
                        "--ids-out", str(out["ids"]), "--record", str(out["record"]), "--threads", "2", *extra],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    return p, out


def _rows(path, n):
    import numpy as np
    return torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(n, -1))


def test_the_rows_are_the_publishers_logits(fx, tmp_path):
    p, out = _run(fx, tmp_path, "--ids", str(fx["snap"] / "ids.txt"))
    assert p.returncode == 0, p.stderr[-800:]
    rows = _rows(out["rows"], len(fx["ids"]))
    assert rows.shape == (len(fx["ids"]), V)
    assert float((rows - fx["gold"]).abs().max()) < BOUND
    assert out["ids"].read_text().split() == [str(i) for i in fx["ids"]]
    rec = json.loads(out["record"].read_text())
    assert rec["tokens"] == len(fx["ids"]) and rec["vocab"] == V and rec["layers"] == L, rec


def test_the_manifest_check(fx, tmp_path):
    import hashlib
    sha = {f: hashlib.sha256((fx["snap"] / f).read_bytes()).hexdigest()
           for f in ("model-00000.safetensors", "model-00001.safetensors")}
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"artifact_files": {"safetensors": sha}}))
    p, out = _run(fx, tmp_path, "--ids", str(fx["snap"] / "ids.txt"), "--expect-sha", str(good))
    assert p.returncode == 0, p.stderr[-800:]
    assert json.loads(out["record"].read_text())["shard_sha256"] == sha
    for path in out.values():
        path.unlink()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**sha, "model-00001.safetensors": "0" * 64}))
    p, _ = _run(fx, tmp_path, "--ids", str(fx["snap"] / "ids.txt"), "--expect-sha", str(bad))
    assert p.returncode != 0 and "shard hashes differ" in p.stderr, p.stderr[-800:]


def test_gold_logits_takes_the_rows_and_ids(fx, tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{3 + (i * 7) % 280}" for i in range(80)))
    p, out = _run(fx, tmp_path, "--corpus", str(corpus), "--min-prefix", "4", "--max-positions", "10",
                  "--stride", "3")
    assert p.returncode == 0, p.stderr[-800:]
    ids = out["ids"].read_text().split()
    assert ids[0] == "1" and len(ids) == 1 + 4 + 10 * 3 + 1, ids
    report = tmp_path / "report.json"
    g = subprocess.run([sys.executable, str(ROOT / "scripts" / "gold-logits.py"), "--hf", str(fx["snap"]),
                        "--corpus", str(corpus), "--min-prefix", "4", "--max-positions", "10", "--stride", "3",
                        "--gold-ids", str(out["ids"]), "--gold-rows", str(out["rows"]), "--rows-a", str(out["rows"]),
                        "--top-n", "20", "--threads", "2", "--out", str(report)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert g.returncode == 0, (g.stdout[-400:], g.stderr[-1200:])
    rep = json.loads(report.read_text())
    summary = rep["summary"]
    assert summary["positions"] == 10 and summary["reference_logits"].startswith("precomputed rows"), summary
    assert max(r["a"]["kld"] for r in rep["rows"]) < 1e-6 and all(r["a"]["agree"] for r in rep["rows"]), rep["rows"][:2]


@pytest.mark.parametrize("fault", ["full-window", "rope-every-layer", "no-softcap", "cap-before-scale", "window+1"])
def test_red_controls_on_the_script_side(fx, fault, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("muse_ref", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, tcfg = mod.text_config(fx["snap"])
    if fault == "window+1":
        tcfg.sliding_window = WINDOW + 1
    elif fault == "full-window":
        tcfg.sliding_window = len(fx["ids"])
    elif fault == "rope-every-layer":
        tcfg.layer_rope_theta = [5e5] * L
    elif fault == "cap-before-scale":
        # cap' = cap * scale gives tanh(logits / cap) * cap * scale.
        tcfg.final_logit_softcapping *= tcfg.output_multiplier
    elif fault == "no-softcap":
        monkeypatch.setattr(torch, "tanh", lambda x: x)
    got = mod.forward_logits(tcfg, mod.Shards(fx["snap"]), fx["ids"])
    assert float((got - fx["gold"]).abs().max()) > 1e3 * BOUND, fault


def test_red_control_on_the_oracle_side(fx):
    # the comparison sees the attention gate: the oracle with every gate projection zeroed (sigmoid 0.5) parts
    oracle = fx["oracle"]
    saved = {n: p.detach().clone() for n, p in oracle.named_parameters() if n.endswith("self_attn.gate_proj.weight")}
    try:
        with torch.no_grad():
            for n, p in oracle.named_parameters():
                if n in saved:
                    p.zero_()
            gateless = oracle(torch.tensor([fx["ids"]])).logits[0].float()
    finally:
        with torch.no_grad():
            for n, p in oracle.named_parameters():
                if n in saved:
                    p.copy_(saved[n])
    assert float((gateless - fx["gold"]).abs().max()) > 1e3 * BOUND


def test_unexpected_text_tensor_is_not_ignored(fx, tmp_path):
    import shutil
    clone = tmp_path / "snapshot"
    shutil.copytree(fx["snap"], clone)
    index = clone / "model.safetensors.index.json"
    data = json.loads(index.read_text())
    data["weight_map"]["model.language_model.layers.0.unknown.weight"] = "model-00000.safetensors"
    index.write_text(json.dumps(data))
    p, out = _run({**fx, "snap": clone}, tmp_path, "--ids", str(clone / "ids.txt"))
    assert p.returncode and "unused text tensors" in p.stderr, p.stderr[-500:]
    assert not any(path.exists() for path in out.values())


def test_complete_manifest_required(fx, tmp_path):
    import hashlib
    paths = sorted(fx["snap"].glob("*.safetensors"))
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    sha["model-00002.safetensors"] = "a" * 64
    manifest = tmp_path / "hashes.json"
    manifest.write_text(json.dumps(sha))
    p, out = _run(fx, tmp_path, "--ids", str(fx["snap"] / "ids.txt"), "--expect-sha", str(manifest))
    assert p.returncode and "shard hashes differ" in p.stderr, p.stderr[-500:]
    assert not any(path.exists() for path in out.values())


def test_record_must_not_overwrite_logits(fx, tmp_path):
    p, out = _run(fx, tmp_path, "--ids", str(fx["snap"] / "ids.txt"), "--record", str(tmp_path / "rows"))
    assert p.returncode and "distinct" in p.stderr, p.stderr[-500:]
    assert not any(path.exists() for path in out.values())


def _plan(snap):
    p = subprocess.run([sys.executable, str(SCRIPT), "--plan", "--snapshot", str(snap)], cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    return p.returncode, (json.loads(p.stdout) if p.stdout.strip().startswith("{") else None), p.stderr


def _copy_snapshot(fx, tmp_path, weight_map=None, shards=True):
    import shutil
    snap = tmp_path / "snap"
    snap.mkdir()
    for f in ("config.json",):
        shutil.copy(fx["snap"] / f, snap / f)
    idx = json.loads((fx["snap"] / "model.safetensors.index.json").read_text())
    if weight_map is not None:
        idx["weight_map"] = weight_map
    (snap / "model.safetensors.index.json").write_text(json.dumps(idx))
    if shards:
        for f in ("model-00000.safetensors", "model-00001.safetensors"):
            shutil.copy(fx["snap"] / f, snap / f)
    return snap, idx["weight_map"]


def test_plan_binds_every_text_tensor_from_config_and_index_alone(fx, tmp_path):
    # no shards on disk: the binding is the config's modules against the index's names, no weight read
    snap, wm = _copy_snapshot(fx, tmp_path, shards=False)
    rc, p, err = _plan(snap)
    assert rc == 0, err[-800:]
    assert p["text_tensors"] == p["bound"] == len(fx["text"]) and not p["missing"] and not p["unbound"], p
    assert p["shards_present"] == [] and p["shapes_checked"] == 0
    assert p["layers"] == L and p["vocab"] == V and p["sliding_window"] == WINDOW
    assert p["nope_is_full"] and p["nope_layers"] == [i for i in range(L) if (i + 1) % 4 == 0]
    assert p["min_positions_past_window"] == WINDOW + 1 and p["qk_scale_factor"] == 3.87
    assert p["transformers"] == transformers.__version__ and len(p["modeling_sha256"]) == 64


def test_plan_checks_shapes_when_the_shards_are_there(fx, tmp_path):
    snap, _ = _copy_snapshot(fx, tmp_path)
    rc, p, err = _plan(snap)
    assert rc == 0 and p["shapes_checked"] == len(fx["text"]) and not p["shape_mismatch"], (err[-400:], p)


def test_plan_refuses_a_missing_an_unbound_and_a_misshapen_tensor(fx, tmp_path):
    wm = json.loads((fx["snap"] / "model.safetensors.index.json").read_text())["weight_map"]
    gone = sorted(k for k in wm if k.startswith("model.language_model.layers.3."))[0]
    for case, m in (("missing", {k: v for k, v in wm.items() if k != gone}),
                    ("unbound", {**wm, "model.language_model.layers.3.extra.weight": wm[gone]}),
                    ("vision only", {**{k: v for k, v in wm.items()}, "model.vision_tower.x.weight": wm[gone]})):
        d = tmp_path / case.replace(" ", "_")
        d.mkdir()
        snap, _ = _copy_snapshot(fx, d, weight_map=m, shards=False)
        rc, p, _ = _plan(snap)
        if case == "vision only":   # a tensor outside the text stack is excluded, not a failure
            assert rc == 0 and p["excluded"] == {"model.vision_tower": 1}, p
        else:
            assert rc == 1 and p[case] and (gone in p[case] or "extra" in p[case][0]), (case, p)
    # a shard whose header disagrees with the modules' shape
    d = tmp_path / "shape"
    d.mkdir()
    snap, _ = _copy_snapshot(fx, d)
    bad = {k: v for k, v in fx["text"].items() if wm[k] == "model-00000.safetensors"}
    k0 = sorted(bad)[0]
    bad[k0] = torch.zeros(*(s + 1 for s in bad[k0].shape), dtype=torch.bfloat16)
    safetensors_torch.save_file({k: v.contiguous() for k, v in bad.items()}, str(snap / "model-00000.safetensors"))
    rc, p, _ = _plan(snap)
    assert rc == 1 and [m[0] for m in p["shape_mismatch"]] == [k0], p
    # The right shapes in the wrong shards still prevent a real forward.
    d = tmp_path / "misplaced"
    d.mkdir()
    other = next(k for k in fx["text"] if wm[k] != wm[k0])
    moved = dict(wm)
    moved[k0], moved[other] = wm[other], wm[k0]
    snap, _ = _copy_snapshot(fx, d, weight_map=moved)
    rc, p, _ = _plan(snap)
    assert rc == 1 and sorted(p["missing_from_shard"]) == sorted([k0, other]), p
