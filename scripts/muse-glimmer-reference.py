#!/usr/bin/env python3
"""Compute Muse Glimmer text logits on CPU with the publisher's Transformers modules.

Read a local safetensors checkpoint and cast one text module at a time
to float32. Use eager attention, the configured sliding and full masks,
and the publisher's logit scale and softcap. The vision tower stays unloaded.

The resulting little-endian float32 rows and whitespace-separated token IDs
are inputs to scripts/gold-logits.py via --gold-rows and --gold-ids. With
--corpus the token span follows the same prefix and stride rules.

--plan reads config.json and model.safetensors.index.json alone, before any
weight is fetched. It binds every text tensor the index names to the module
parameter that will take it, names what stays unloaded (the vision tower and
its projector), and records the Transformers version and its muse_glimmer
module hash. For each local shard, it checks that the header contains every
assigned text tensor with its expected shape. It reads no tensor data.
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

TEXT_PREFIX = "model.language_model."
# The Transformers releases the reference has been run on (their muse_glimmer modules load the 30B's and
# Muse-Glimmer-1.5's configs); --plan says whether the installed one is among them.
TESTED_TRANSFORMERS = ("5.16.1", "5.27.0")


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


class Shards:
    """The snapshot's safetensors by tensor name (model.safetensors.index.json, or one model.safetensors)."""

    def __init__(self, snapshot):
        from safetensors import safe_open
        self.snapshot = pathlib.Path(snapshot)
        index = self.snapshot / "model.safetensors.index.json"
        if index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            single = self.snapshot / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = {k: single.name for k in f.keys()}
        if any(pathlib.Path(f).name != f or not f.endswith(".safetensors") for f in self.weight_map.values()):
            raise ValueError("the index must name local safetensors shards")
        self.unused = {k for k in self.weight_map if k.startswith((TEXT_PREFIX, "lm_head."))}
        self._open = safe_open
        self._handles = {}

    def get(self, name):
        fname = self.weight_map[name]
        if fname not in self._handles:
            self._handles[fname] = self._open(str(self.snapshot / fname), framework="pt", device="cpu")
        tensor = self._handles[fname].get_tensor(name)
        self.unused.remove(name)
        return tensor

    def files(self):
        return sorted(set(self.weight_map.values()))


def text_config(snapshot, attn="eager"):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(str(snapshot), trust_remote_code=False, local_files_only=True)
    if cfg.model_type != "muse_glimmer":
        sys.exit(f"{snapshot}: model_type {cfg.model_type!r}, not muse_glimmer")
    tcfg = cfg.text_config
    tcfg._attn_implementation = attn
    cfg._attn_implementation = attn
    return cfg, tcfg


def _fill(module, shards, prefix):
    """A meta-device module materialised in float32 from the shards, every parameter and buffer the checkpoint
    holds (strict: a missing or extra tensor stops the run)."""
    import torch
    sd = {name: shards.get(prefix + name).to(torch.float32) for name in module.state_dict()}
    missing, unexpected = module.load_state_dict(sd, strict=True, assign=True)
    assert not missing and not unexpected, (missing, unexpected)
    return module.float().eval()


def forward_logits(tcfg, shards, ids):
    """[N][V] float32 logits for one sequence of token ids."""
    import torch
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm
    with torch.no_grad():
        with torch.device("meta"):
            emb = mm.MuseGlimmerTextNormedEmbedding(tcfg.vocab_size, tcfg.hidden_size, tcfg.pad_token_id,
                                                    tcfg.rms_norm_eps)
        emb = _fill(emb, shards, TEXT_PREFIX + "embed_tokens.")
        input_ids = torch.tensor([ids], dtype=torch.long)
        x = emb(input_ids)
        del emb
        position_ids = torch.arange(x.shape[1]).unsqueeze(0)
        rotary = mm.MuseGlimmerTextRotaryEmbedding(tcfg).float().eval()
        pe = rotary(x, position_ids)
        # The fourth argument is the empty cache, renamed in Transformers 5.27.
        masks = {
            "full_attention": create_causal_mask(tcfg, x, None, None, position_ids=position_ids),
            "sliding_attention": create_sliding_window_causal_mask(tcfg, x, None, None, position_ids=position_ids),
        }
        for i in range(tcfg.num_hidden_layers):
            with torch.device("meta"):
                layer = mm.MuseGlimmerTextDecoderLayer(tcfg, i)
            layer = _fill(layer, shards, f"{TEXT_PREFIX}layers.{i}.")
            ropes = bool(tcfg.layer_rope_theta[i])
            x = layer(x, position_embeddings=pe if ropes else None, attention_mask=masks[tcfg.layer_types[i]],
                      position_ids=position_ids)
            if isinstance(x, tuple):
                x = x[0]
            del layer
        with torch.device("meta"):
            norm = mm.MuseGlimmerRMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps)
        h = _fill(norm, shards, TEXT_PREFIX + "norm.")(x)[0]
        w = shards.get("lm_head.weight").to(torch.float32)
        if shards.unused:
            raise ValueError(f"unused text tensors in the index: {sorted(shards.unused)[:5]}")
        logits = torch.nn.functional.linear(h, w)   # lm_head (nn.Linear, no bias)
        mult, cap = tcfg.output_multiplier, tcfg.final_logit_softcapping
        logits = logits * mult
        logits = logits / cap
        logits = torch.tanh(logits)
        logits = logits * cap
    return logits


def text_modules(tcfg):
    """{tensor name: shape} of every text tensor forward_logits loads, from the modules built on the meta device
    (no memory, no weights): the normed embedding, each decoder layer, the final norm, the untied head."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm
    want = {}
    with torch.device("meta"):
        emb = mm.MuseGlimmerTextNormedEmbedding(tcfg.vocab_size, tcfg.hidden_size, tcfg.pad_token_id,
                                                tcfg.rms_norm_eps)
        want.update({TEXT_PREFIX + "embed_tokens." + k: tuple(v.shape) for k, v in emb.state_dict().items()})
        for i in range(tcfg.num_hidden_layers):
            layer = mm.MuseGlimmerTextDecoderLayer(tcfg, i)
            want.update({f"{TEXT_PREFIX}layers.{i}.{k}": tuple(v.shape) for k, v in layer.state_dict().items()})
            del layer
        norm = mm.MuseGlimmerRMSNorm(tcfg.hidden_size, eps=tcfg.rms_norm_eps)
        want.update({TEXT_PREFIX + "norm." + k: tuple(v.shape) for k, v in norm.state_dict().items()})
    want["lm_head.weight"] = (tcfg.vocab_size, tcfg.hidden_size)
    return want


def plan(snapshot):
    """The binding a reference run of `snapshot` will make, from config.json and the index alone."""
    import transformers
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mm
    snapshot = pathlib.Path(snapshot)
    _, tcfg = text_config(snapshot)
    weight_map = Shards(snapshot).weight_map
    want = text_modules(tcfg)
    text = {k for k in weight_map if k.startswith((TEXT_PREFIX, "lm_head."))}
    excluded = {}
    for k in weight_map:
        if k not in text:
            head = ".".join(k.split(".")[:2])
            excluded[head] = excluded.get(head, 0) + 1
    shapes_checked, shape_mismatch, missing_from_shard = 0, [], []
    present = sorted({weight_map[k] for k in text if (snapshot / weight_map[k]).exists()})
    if present:
        from safetensors import safe_open
        for fname in present:
            with safe_open(str(snapshot / fname), framework="pt", device="cpu") as f:
                assigned = {k for k in text if weight_map[k] == fname}
                present_keys = set(f.keys())
                missing_from_shard.extend(sorted(assigned - present_keys))
                for k in sorted(assigned & present_keys & want.keys()):
                    shapes_checked += 1
                    got = tuple(f.get_slice(k).get_shape())
                    if got != want[k]:
                        shape_mismatch.append([k, list(got), list(want[k])])
    roped = [i for i, theta in enumerate(tcfg.layer_rope_theta) if theta]
    full = [i for i, t in enumerate(tcfg.layer_types) if t == "full_attention"]
    return {
        "transformers": transformers.__version__,
        "transformers_tested": transformers.__version__ in TESTED_TRANSFORMERS,
        "modeling_sha256": sha256_file(mm.__file__),
        "config_sha256": sha256_file(snapshot / "config.json"),
        "index_sha256": sha256_file(snapshot / "model.safetensors.index.json"),
        "config_transformers_version": json.loads((snapshot / "config.json").read_text()).get("transformers_version"),
        "layers": tcfg.num_hidden_layers, "hidden": tcfg.hidden_size, "vocab": tcfg.vocab_size,
        "sliding_window": tcfg.sliding_window, "max_position_embeddings": tcfg.max_position_embeddings,
        "full_layers": full, "nope_layers": [i for i in range(tcfg.num_hidden_layers) if i not in roped],
        "nope_is_full": [i for i in range(tcfg.num_hidden_layers) if i not in roped] == full,
        "qk_scale_factor": getattr(tcfg, "qk_scale_factor", None),
        "output_multiplier": tcfg.output_multiplier, "final_logit_softcapping": tcfg.final_logit_softcapping,
        "text_tensors": len(text), "bound": len(text & set(want)),
        "missing": sorted(set(want) - text), "unbound": sorted(text - set(want)),
        "excluded": dict(sorted(excluded.items())),
        "text_shards": sorted({weight_map[k] for k in text}),
        "missing_from_shard": missing_from_shard,
        "shards_present": present, "shapes_checked": shapes_checked, "shape_mismatch": shape_mismatch,
        # a span past the window, so the sliding mask decides some rows: what a fidelity run needs at the least
        "min_positions_past_window": tcfg.sliding_window + 1,
    }


def corpus_span(snapshot, corpus, min_prefix, max_positions, stride, force_bos):
    """scripts/gold-logits.py's span, by its rule: the corpus tokenized without special tokens and cut to
    min_prefix + max_positions * stride + 1 ids, after the special prefix the tokenizer adds to a real word."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), trust_remote_code=False, local_files_only=True)
    text = pathlib.Path(corpus).read_text(encoding="utf-8")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    body = ids[: min_prefix + max_positions * stride + 1]
    with_ = tok("word", add_special_tokens=True)["input_ids"]
    without = tok("word", add_special_tokens=False)["input_ids"]
    n_special = len(with_) - len(without)
    special = with_[:n_special] if n_special > 0 else []
    if force_bos and not special and tok.bos_token_id is not None:
        special = [tok.bos_token_id]
    return list(special) + list(body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", required=True, help="the checkpoint directory: config.json, the safetensors "
                    "(and their index), the tokenizer files")
    ap.add_argument("--plan", action="store_true", help="print the binding (config and index only, no weights) as "
                    "JSON and exit 0 when every text tensor binds and nothing the modules need is missing")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--corpus", help="text scored as scripts/gold-logits.py would (its span rule)")
    src.add_argument("--ids", help="token ids, whitespace separated, scored as given")
    ap.add_argument("--min-prefix", type=int, default=8)
    ap.add_argument("--max-positions", type=int, default=100)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--force-bos", action="store_true")
    ap.add_argument("--rows-out", help="raw little-endian float32 [N][V] logits (gold-logits' --gold-rows)")
    ap.add_argument("--ids-out", help="the N token ids (gold-logits' --gold-ids)")
    ap.add_argument("--record", help="JSON: the inputs' hashes, versions, shape and outputs' hashes")
    ap.add_argument("--expect-sha", help="JSON {shard file: sha256}; every safetensors file is hashed against it "
                    "before the forward (the publisher's own manifest, e.g. DISTILLATION.json's artifact_files)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args(argv)
    if args.plan:
        p = plan(args.snapshot)
        print(json.dumps(p, indent=1))
        bad = p["missing"] or p["unbound"] or p["shape_mismatch"] or p["missing_from_shard"] or not p["text_tensors"]
        return 1 if bad else 0
    if not (args.corpus or args.ids) or not (args.rows_out and args.ids_out and args.record):
        ap.error("--corpus or --ids, and --rows-out, --ids-out and --record, are required (or --plan)")

    import torch
    import transformers
    outputs = [pathlib.Path(name) for name in (args.rows_out, args.ids_out, args.record)]
    if len({path.resolve() for path in outputs}) != len(outputs):
        ap.error("choose distinct files for logits, token IDs and the record")
    if any(path.exists() or path.is_symlink() for path in outputs):
        ap.error("output files must be new")
    if args.threads < 1 or min(args.stride, args.min_prefix, args.max_positions) < 1:
        ap.error("thread count, prefix, stride and position count must be positive")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    snap = pathlib.Path(args.snapshot)
    shards = Shards(snap)
    shard_sha = None
    if args.expect_sha:
        want = json.loads(pathlib.Path(args.expect_sha).read_text())
        want = want.get("artifact_files", {}).get("safetensors", want)
        shard_sha = {f: sha256_file(snap / f) for f in shards.files()}
        if shard_sha != want:
            sys.exit(f"shard hashes differ from {args.expect_sha}")
    _, tcfg = text_config(snap)
    ids = ([int(x) for x in pathlib.Path(args.ids).read_text().split()] if args.ids else
           corpus_span(snap, args.corpus, args.min_prefix, args.max_positions, args.stride, args.force_bos))
    if not ids or min(ids) < 0 or max(ids) >= tcfg.vocab_size:
        ap.error("expected a nonempty sequence of token IDs in the vocabulary")
    logits = forward_logits(tcfg, shards, ids)
    if logits.dtype != torch.float32 or logits.shape != (len(ids), tcfg.vocab_size):
        sys.exit(f"unexpected logits {logits.dtype} {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all()):
        sys.exit("non-finite logits")
    rows = pathlib.Path(args.rows_out)
    with rows.open("xb") as f:
        logits.contiguous().numpy().astype("<f4", copy=False).tofile(f)
    with outputs[1].open("x", encoding="ascii") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    record = {
        "reference": "transformers muse_glimmer (built in, no remote code), float32 on the CPU, eager attention, "
                     "one decoder layer resident at a time, MuseGlimmerForConditionalGeneration's head order",
        "transformers": transformers.__version__, "torch": torch.__version__,
        "config_sha256": sha256_file(snap / "config.json"),
        "index_sha256": (sha256_file(snap / "model.safetensors.index.json")
                         if (snap / "model.safetensors.index.json").exists() else None),
        "shard_sha256": shard_sha, "shards_checked_against": args.expect_sha and pathlib.Path(args.expect_sha).name,
        "tokens": len(ids), "vocab": tcfg.vocab_size, "layers": tcfg.num_hidden_layers,
        "source": "ids file" if args.ids else "corpus by gold-logits' span rule",
        "span_rule": None if args.ids else {"min_prefix": args.min_prefix, "max_positions": args.max_positions,
                                            "stride": args.stride, "force_bos": args.force_bos},
        "rows_sha256": sha256_file(rows), "ids_sha256": sha256_file(args.ids_out),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with outputs[2].open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("tokens", "vocab", "rows_sha256", "elapsed_s")}))


if __name__ == "__main__":
    sys.exit(main())
