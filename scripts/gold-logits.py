#!/usr/bin/env python3
"""Gold logit check: the model's own reference implementation (transformers,
float32, CPU) against one or two serving endpoints on the same text.

Every cross-engine gate in this repository compares the runner with
llama.cpp, and llama.cpp is a second implementation, not the truth: it has
its own attention precision (its CPU flash-attention kernel accumulates in
f16) and its own quantization of activations. When the two disagree, this
script asks the question the gates cannot: which one is closer to what the
model's authors ship. It scores the reference implementation in float32
against each endpoint, position by position, on a fixed corpus, and reports
the KL divergence and top-1 agreement of each endpoint against the gold
distribution. Run it on an unquantized (bf16/f16) GGUF so weight rounding
is the same on every side and only the arithmetic differs.

Serve both sides at a context the model was TRAINED for. The runner
applies YaRN automatically when `-c` exceeds the training context and says
so on stderr ("requested ctx N > training ctx M"); llama.cpp does not. A
run that crosses that line measures the scaling, not the arithmetic:
measured 2026-09-07 on StableLM 2 1.6B (training context 4096), the same
binary on the same file read mean KL 0.1056 at `-c 8192` and 0.0001 at
`-c 4096`. Cap `--max-positions * --stride` below the training context too,
for the same reason.

    gold-logits.py --hf /path/to/hf-model --corpus tests/fixtures/mixed-corpus.txt \\
        --endpoint-a http://127.0.0.1:58631 --model-name-a X.gguf \\
        --endpoint-b http://127.0.0.1:58632 --model-name-b X.gguf \\
        --max-positions 100 --out gold.json

Endpoints speak /v1/completions with `logprobs` (llama-server and the runner
both do). A server reuses the KV of the prefix it scored one position earlier,
so each position is one decoded token; `--fresh-prompt` sends
`cache_prompt: false`, and every position is then a full prefill of its
prefix. A side can instead be a runner score file (`--score-a FILE`, from
`runner --score --score-top N -f CORPUS`): one pass over the text gives every
position, and with `RUNNER_SCORE_CHUNKED=1` each comes from the batched
prefill route, the arithmetic a prompt takes. The file's token ids must equal
the reference's tokenization of the corpus (BOS included), or the run stops.
The tokenizer is the HF one; the prefix at each position is the decoded
token prefix, so every side sees the same text.

Tokens are matched by id wherever the endpoint gives ids (the runner's
`top_token_ids`, llama-server's `id`), and by spelling otherwise. Spelling
alone cannot match a stop or control token: it decodes to no bytes, so a
server spells it "" while the reference spells it `<|endoftext|>`, and every
such token in a JSON map is the same "" key. Matched by spelling, the gold
mass on it was scored at a floor whatever the engine computed: measured by the
lab on 2026-10-17 on a qwen35 BF16 file, one position read KL 0.112 where the
19 shared tokens agree to 8.2e-9, because the gold top-20 held
`<|endoftext|>` at 2.8%. Where an endpoint gives no ids, a reference special
token it did not list is dropped, the gold renormalised over the rest, and the
dropped mass reported per row, instead of a floor.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.request


def side_file(path, repo):
    """The measured file of a side, for the fidelity index (R7.21): its Hub
    repository, its file name and the sha256 of the bytes scored, so the
    record says which file the numbers are about without a typed join."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return {"repo": repo, "name": os.path.basename(path), "sha256": h.hexdigest()}


def checkpoint_sha256(directory):
    """Bind the local checkpoint, independent of its path and directory order."""
    if not os.path.isdir(directory):
        return None
    names = sorted(n for n in os.listdir(directory)
                   if os.path.isfile(os.path.join(directory, n)) and
                   (n == "config.json" or n.startswith("tokenizer") or
                    n.endswith((".safetensors", ".bin", ".index.json", ".py"))))
    if "config.json" not in names or not any(n.endswith((".safetensors", ".bin")) for n in names):
        return None
    entries = [(n, side_file(os.path.join(directory, n), None)["sha256"]) for n in names]
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def endpoint_engine(endpoint, timeout=30):
    """Which engine served an HTTP side, as the server says itself (R7.21.2):
    Runner answers /v1/capabilities with runner.capabilities and its version,
    llama.cpp's server answers /props with its build_info. Anything else is
    unknown: a Server header names whatever answered (a reverse proxy in front
    of an engine, say), not the engine, so it is kept as a note only. The
    probe runs after the measurement, so any failure of it is unknown, never
    an exception that costs the report; nothing is inferred from a port or a
    model name."""
    def get(path):
        try:
            with urllib.request.urlopen(f"{endpoint}{path}", timeout=timeout) as r:
                server = r.headers.get("Server")
                try:
                    return server, json.loads(r.read())
                except Exception:   # a short or broken body (IncompleteRead), not JSON
                    return server, None
        except urllib.error.HTTPError as e:
            return e.headers.get("Server"), None
        except Exception:           # refused, reset, timed out, malformed: unknown
            return None, None
    hdr, caps = get("/v1/capabilities")
    if isinstance(caps, dict) and caps.get("object") == "runner.capabilities":
        return {"name": "runner", "version": caps.get("version"), "from": "/v1/capabilities"}
    hdr2, props = get("/props")
    if isinstance(props, dict) and props.get("build_info"):
        return {"name": "llama.cpp", "version": props["build_info"], "from": "/props"}
    out = {"name": "unknown", "version": None, "from": None}
    if hdr or hdr2:
        out["server_header"] = hdr or hdr2
    return out

class _Obj(dict):
    """A JSON object that also keeps its members in order, duplicates
    included. The runner spells every control token "" in a top_logprobs
    map, so two of them in one map are two "" keys, and a plain dict keeps
    only the last; the parallel `top_token_ids` array needs every member."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.pairs = list(pairs)


class Top:
    """One endpoint's answer at one position: logprob by spelling, by id
    (None when the endpoint gives no ids), each id's spelling as the
    endpoint wrote it, and its top-1."""

    def __init__(self, by_spell, by_id, spelled, top1_spell, top1_id):
        self.by_spell, self.by_id, self.spelled = by_spell, by_id, spelled
        self.top1_spell, self.top1_id = top1_spell, top1_id


def _runner_top(pairs, ids, chosen=None):
    """The runner's parallel shape: (spelling, logprob) pairs in order, the
    ids in the same order, and the chosen (spelling, id, logprob) if any."""
    by_spell = dict(pairs)
    by_id = spelled = None
    if ids is not None and len(ids) == len(pairs):
        by_id = {i: v for i, (_, v) in zip(ids, pairs)}
        spelled = {i: t for i, (t, _) in zip(ids, pairs)}
    entries = [(v, t, ids[k] if by_id is not None else None)
               for k, (t, v) in enumerate(pairs)]
    if chosen:
        t, i, v = chosen
        by_spell[t] = v
        if by_id is not None and i is not None:
            by_id[i], spelled[i] = v, t
        entries.append((v, t, i if by_id is not None else None))
    v, t, i = max(entries, key=lambda e: e[0]) if entries else (None, None, None)
    return Top(by_spell, by_id, spelled, t, i)


def parse_top(d):
    """The distribution a /v1/completions response gives for its one
    generated position, or None when it gives none."""
    ch = d["choices"][0]
    lp = ch.get("logprobs")
    if lp and "content" in lp:  # llama.cpp's OpenAI-style schema
        if not lp["content"]:
            return None
        step = lp["content"][0]
        alts = step["top_logprobs"]
        by_spell = {e["token"]: e["logprob"] for e in alts}
        by_spell[step["token"]] = step["logprob"]
        by_id = spelled = None
        if "id" in step and all("id" in e for e in alts):
            by_id = {e["id"]: e["logprob"] for e in alts}
            spelled = {e["id"]: e["token"] for e in alts}
            by_id[step["id"]], spelled[step["id"]] = step["logprob"], step["token"]
        # The top-1 is the distribution's argmax, as on the runner's side, not
        # the emitted token: llama-server applies the model file's sampling
        # defaults before a temperature-0 pick (Qwen2.5 ships repeat_penalty
        # 1.1 over 64 tokens), so its pick missed its own argmax on 19 of 100
        # Qwen2.5-0.5B positions, measured 2026-10-22.
        best = max(list(alts) + [step], key=lambda e: e["logprob"])
        return Top(by_spell, by_id, spelled, best["token"], best.get("id"))
    if lp and lp.get("tokens"):  # the runner's schema: parallel arrays
        alts = lp["top_logprobs"][0]
        pairs = alts.pairs if isinstance(alts, _Obj) else list(alts.items())
        ids = (lp.get("top_token_ids") or [None])[0]
        tid = (lp.get("token_ids") or [None])[0]
        return _runner_top(pairs, ids, (lp["tokens"][0], tid, lp["token_logprobs"][0]))
    # The greedy pick was a stop: the runner's logprob arrays align with the
    # emitted text and stay empty, and the decision rides in stop_logprobs.
    # Skipping these positions would drop a one-sided stop from the score.
    sl = ch.get("stop_logprobs")
    if sl:
        alts = sl.get("top_logprobs") or {}
        pairs = alts.pairs if isinstance(alts, _Obj) else list(alts.items())
        return _runner_top(pairs, sl.get("top_token_ids"),
                           ("", ch.get("stop_token_id"), sl["logprob"]))
    # A server may answer a position with no logprobs at all (measured
    # 2026-09-07 on SmolLM2: the request whose next token is the end of
    # text comes back without the block). That is a position this gate
    # cannot score, not a reason to lose the whole family.
    return None


def float32_stragglers(model):
    """Cast to float32, in place, the tensors a float32 load left narrower.

    from_pretrained(dtype=float32) on an FP8 checkpoint of a multimodal
    class without a GPU dequantizes the FP8 weights to float32 exactly
    (weight times scale, both upcast) but leaves every tensor the checkpoint
    stores in BF16 (the embedding, the norms, the head, the vision tower) at
    BF16 when it is held in memory (transformers 5.14 and 5.16, Devstral
    Small 2, 2026-11-02; a causal-LM class or a checkpoint without FP8 loads
    all float32): the forward then refuses at the first float32 Linear
    (bf16 != float), after the whole load. BF16 or F16 to float32 is exact, so casting them keeps the
    reference the float32 model. A narrow tensor on the meta device
    (offloaded, not castable here) or a floating dtype that is not an exact
    subset of float32 is refused, named. Returns the names cast."""
    import torch
    narrow = (torch.bfloat16, torch.float16)
    cast, refused = [], []
    for kind, items in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, t in items:
            if not t.is_floating_point() or t.dtype == torch.float32:
                continue
            if t.dtype not in narrow or t.device.type == "meta":
                refused.append(f"{kind} {name} ({t.dtype} on {t.device.type})")
                continue
            t.data = t.data.float()
            cast.append(name)
    if refused:
        raise SystemExit("float32_stragglers: cannot cast exactly to float32: " + ", ".join(refused))
    return cast


def _init_float_tensors(model):
    """{name: (module, attribute, kind, tensor)} for what a model's __init__ computes rather than loads: its
    non-persistent float buffers and the float tensors held as plain module attributes. Persistent buffers and
    parameters are the checkpoint's, so they are not here."""
    import torch
    out = {}
    for mname, mod in model.named_modules():
        npset = getattr(mod, "_non_persistent_buffers_set", set())
        for bname, b in mod._buffers.items():
            if b is not None and bname in npset and b.is_floating_point() and b.device.type != "meta":
                out[f"{mname}.{bname}".lstrip(".")] = (mod, bname, "buffer", b)
        for aname, v in vars(mod).items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and v.device.type != "meta":
                out[f"{mname}.{aname}".lstrip(".")] = (mod, aname, "attribute", v)
    return out


def _float32_build(model):
    """The same class built again from the model's own config in float32, every parameter moved to the meta device as
    it is registered and every buffer left real: what accelerate's init_on_device(include_buffers=False) does, here
    so the reference path needs no package beyond torch and transformers. A parameter is allocated only for the
    moment between its creation and its registration."""
    import contextlib
    import torch

    @contextlib.contextmanager
    def params_on_meta():
        old = torch.nn.Module.register_parameter

        def register(mod, name, param):
            old(mod, name, param)
            if param is not None:
                p = mod._parameters[name]
                mod._parameters[name] = type(p)(p.to("meta"), requires_grad=p.requires_grad)
        torch.nn.Module.register_parameter = register
        try:
            yield
        finally:
            torch.nn.Module.register_parameter = old

    with params_on_meta():
        return type(model)._from_config(model.config, dtype=torch.float32)


def float32_init_check(model, ref=None):
    """Refuse, naming each, any init-time float tensor (_init_float_tensors) that differs from a float32 build of the
    same class: a reference whose computed constants are not float32's is not the float32 forward."""
    want = _init_float_tensors(ref if ref is not None else _float32_build(model))
    bad = []
    for name, (_, _, kind, v) in _init_float_tensors(model).items():
        w = want.get(name)
        if w is not None and (v.shape != w[3].shape or not bool((v.float() == w[3].float()).all())):
            bad.append(f"{kind} {name} ({v.dtype}{'' if v.numel() > 1 else f' {float(v):.9g}'}, float32 "
                       f"{w[3].dtype}{'' if w[3].numel() > 1 else f' {float(w[3]):.9g}'})")
    if bad:
        raise SystemExit("float32_init_check: these tensors the model's __init__ computes differ from a float32 "
                         "build of the same class, so this is not the float32 forward: " + ", ".join(bad))


def float32_init_tensors(model):
    """Give a model loaded at its stored dtype the float32 values of what its __init__ computes.

    A load at the stored dtype (dtype="auto") builds the model in BF16, so a non-persistent buffer __init__ computes
    from a number is born rounded, and casting it to float32 at use cannot give the digits back: gemma's embedding
    scale, sqrt(hidden_size), was 53.0 where a float32 load gives 53.066 on gemma-4-26B (R6.34, transformers 5.16.1;
    gemma-3 and every gemma-4 size build it the same way). Each such tensor is copied from a float32 build of the same
    class from the same config; then float32_init_check runs against that build. Returns the names copied. A module
    built outside transformers (no config to build it from) was built in the dtype its caller chose: nothing to do."""
    if not hasattr(type(model), "_from_config") or getattr(model, "config", None) is None:
        return []
    ref = _float32_build(model)
    want, copied = _init_float_tensors(ref), []
    for name, (mod, attr, kind, v) in _init_float_tensors(model).items():
        w = want.get(name)
        if w is None or (v.shape == w[3].shape and v.dtype == w[3].dtype and bool((v == w[3]).all())):
            continue
        val = w[3].clone()
        if kind == "buffer":
            mod.register_buffer(attr, val, persistent=False)
        else:
            setattr(mod, attr, val)
        copied.append(name)
    float32_init_check(model, ref)
    return copied


def upcast_at_use(model):
    """Compute in float32 on weights kept at the dtype they are stored in.

    The unit is a decoder block: its whole subtree's parameters, and any of
    its floating buffers narrower than float32, are cast to float32 just
    before the block's forward and put back just after, so a module that
    reads a child's weight directly (LFM2's short convolution hands
    `self.conv.weight` to a functional conv; a MoE block reads its stacked
    expert banks) still sees float32. Modules outside the blocks (the
    embedding, the final norm, the head) are cast the same way one by one.
    BF16 or F16 to float32 is exact, and back to the stored dtype of a value
    that came from it is exact, so the arithmetic is a full float32 load's
    while the resident weights stay at the stored footprint plus one block's
    float32 copy. Trusted only where a full float32 load of a smaller member
    agrees with it bit for bit (tests/test_gold_logits.py, and the record that
    uses it).

    The blocks are the decoder stack, found by name (model.layers, or the
    language model's for a multimodal class) or else as the outermost
    ModuleList, never the longest: a MoE whose experts are a ModuleList (128
    of them against 48 layers in Qwen3-MoE) would otherwise put one layer's
    experts in the blocks' place and leave the real blocks to per-module
    casting. The count must equal the config's num_hidden_layers, or this
    refuses, naming both. Returns (blocks hooked, layers declared, units
    hooked).

    First, the tensors the model's __init__ computes rather than loads are
    given their float32 values (float32_init_tensors): a BF16 load builds them
    rounded (gemma's embedding scale, R6.34), and the cast below cannot undo
    that."""
    import torch
    float32_init_tensors(model)
    narrow = (torch.bfloat16, torch.float16)
    saved = {}

    def cast(unit, recurse):
        held = []
        for mod in (unit.modules() if recurse else (unit,)):
            for _, p in mod.named_parameters(recurse=False):
                if p.dtype in narrow:
                    held.append((p, None, p.data))
                    p.data = p.data.float()
            for name, b in mod.named_buffers(recurse=False):
                if b is not None and b.dtype in narrow:
                    held.append((mod, name, b))
                    setattr(mod, name, b.float())
        return held

    def hooks(recurse):
        def pre(mod, args):
            saved[id(mod)] = cast(mod, recurse)

        def post(mod, args, out):
            for what, name, old in saved.pop(id(mod), []):
                if name is None:
                    what.data = old
                else:
                    setattr(what, name, old)
        return pre, post

    def has_narrow(mod, recurse):
        return any(p.dtype in narrow for p in mod.parameters(recurse=recurse)) or \
            any(b is not None and b.dtype in narrow for b in mod.buffers(recurse=recurse))

    blocks = decoder_blocks(model)
    cfg = getattr(model, "config", None)
    declared = getattr(cfg, "num_hidden_layers", None)
    if declared is None:
        declared = getattr(getattr(cfg, "text_config", None), "num_hidden_layers", None)
    if declared is None or len(blocks) != declared:
        raise SystemExit(f"upcast_at_use: found {len(blocks)} decoder blocks but the config "
                         f"declares num_hidden_layers {declared}; refusing a cast whose unit "
                         "is not the decoder block")
    covered = set()
    n = 0
    for block in blocks:
        covered.update(id(m) for m in block.modules())
        pre, post = hooks(True)
        block.register_forward_pre_hook(pre)
        block.register_forward_hook(post)
        n += 1
    for mod in model.modules():
        if id(mod) in covered or not has_narrow(mod, False):
            continue
        pre, post = hooks(False)
        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)
        n += 1
    return len(blocks), declared, n


def offload_kwargs(offload_dir, max_memory_gib):
    """from_pretrained's arguments for a reference larger than memory.

    accelerate places whole decoder blocks in memory up to the budget and
    the rest on "disk"; a disk block's weights are read and cast to the
    requested dtype just before its forward and dropped after, so the
    arithmetic is a float32 load's (BF16 to float32 is exact) at a resident
    cost of the budget plus one block. Where a checkpoint's tensors load as
    stored, the disk side reads the safetensors themselves and nothing is
    written; a tensor transformers converts on load (separate expert weights
    fused into one bank) is written to `offload_dir` in the requested dtype
    first, which offload_written() reports. Gated bit for bit against an
    in-memory float32 load (tests/test_gold_logits.py)."""
    return dict(device_map="auto", max_memory={"cpu": int(max_memory_gib * 2**30)},
                offload_folder=offload_dir)


def offload_written(offload_dir):
    """Bytes accelerate wrote to the offload directory (0: read in place)."""
    total = 0
    for root, _, names in os.walk(offload_dir):
        total += sum(os.path.getsize(os.path.join(root, n)) for n in names)
    return total


def decoder_blocks(model):
    """The decoder stack: by its usual names first, else the outermost
    ModuleList (one not inside another ModuleList's element)."""
    import torch
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "language_model.layers", "layers"):
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, torch.nn.ModuleList) and len(obj):
            return obj
    lists = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList)]
    inner = set()
    for lst in lists:
        for el in lst:
            inner.update(id(m) for m in el.modules() if m is not el)
    outer = [lst for lst in lists if id(lst) not in inner]
    return outer[0] if outer else []


def reference_logits(model, span, rows):
    """The reference's raw float32 logits at the scored rows only."""
    import torch
    keep = sorted(set(rows))
    ids = torch.tensor([span])
    with torch.no_grad():
        try:
            out = model(ids, logits_to_keep=torch.tensor(keep))
            lg = out.logits[0]
            if lg.shape[0] != len(keep):
                raise TypeError("logits_to_keep ignored")
            index = {r: i for i, r in enumerate(keep)}
            path = "scored rows only"
        except TypeError:
            out = model(ids)
            lg = out.logits[0]
            index = {r: r for r in keep}
            path = "full tensor"
        lg_f32 = lg.float()
    return lg_f32, index, path


def reference_logp(model, span, rows):
    """The reference's log-probabilities at the scored rows only."""
    import torch
    lg_f32, index, path = reference_logits(model, span, rows)
    return torch.log_softmax(lg_f32, dim=-1), index, path


def endpoint_prompt(tok, special, body, pos, ids):
    """What an endpoint is sent for position `pos`: the reference's own
    context as token ids (the special prefix included), or the prefix as
    text, which the server tokenizes itself and may prepend its own BOS to.

    Text is the default and is checked: the decoded prefix must re-tokenize
    to the same ids, or the sides would be scored on different contexts, and
    the position is skipped (None). Text still leaves the BOS to the server:
    measured 2026-11-01 on K2-Horizon-0.9B, whose GGUF declares no
    add_bos_token, so llama-server added none while the reference carried
    the BOS Runner prepends (--force-bos). Ids remove both questions."""
    if ids:
        return [int(t) for t in special] + [int(t) for t in body[:pos]]
    prefix = tok.decode(body[:pos])
    if tok(prefix, add_special_tokens=False)["input_ids"] != body[:pos]:
        return None
    return prefix


def position_prefix(tok, special, body, pos, ids, sides, files):
    """(prefix, why_skipped) for one scored position.

    A prefix is something an endpoint is sent. A side read from a score file
    is compared with the reference row by row on token ids and is sent
    nothing, so with every side a score file (what `runner derive` runs) no
    prefix is built and no position can fail the text path's re-tokenize
    check. Before 2026-11-15 the check ran regardless and dropped such
    positions without a line or a count: 5 of 150 on SmolLM2, four with a
    prefix ending inside a multi-byte character and one ending in a double
    line break. With an endpoint among the sides the check stands, and a
    position that fails it comes back with the reason."""
    if all(name in files for name, _, _ in sides):
        return None, None
    prefix = endpoint_prompt(tok, special, body, pos, ids)
    if prefix is None:
        return None, ("its text prefix does not tokenize back to the same ids (it ends inside a "
                      "multi-byte character or at a boundary the tokenizer reads differently alone); "
                      "--endpoint-ids sends the ids instead")
    return prefix, None


def query(endpoint, model_name, prompt, top_n=20, fresh=False):
    payload = {"model": model_name, "prompt": prompt, "max_tokens": 1,
               "temperature": 0, "logprobs": top_n}
    if fresh:
        payload["cache_prompt"] = False
    req = urllib.request.Request(
        f"{endpoint}/v1/completions", data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read(), object_pairs_hook=_Obj)
    return parse_top(d)


def load_score(path, span, top_n):
    """A runner --score --score-top report as a side: per reference row, the
    Top the endpoint would have answered. Refuses a file whose tokens are not
    the reference's span, or whose head is narrower than --top-n."""
    d = json.load(open(path))
    toks = d.get("tokens") or []
    if "top" not in d:
        sys.exit(f"{path}: no 'top' array; score with --score-top N")
    if toks[:len(span)] != list(span):
        first = next((i for i in range(min(len(toks), len(span)))
                      if toks[i] != span[i]), min(len(toks), len(span)))
        sys.exit(f"{path}: token ids differ from the reference at index {first} "
                 f"(file {toks[first:first + 4]}, reference {list(span)[first:first + 4]}); "
                 "score the same corpus with the same BOS handling (--force-bos)")
    if d["top"] and len(d["top"][0]) < min(top_n, d.get("n_vocab", top_n)):
        sys.exit(f"{path}: --score-top {len(d['top'][0])} is narrower than --top-n {top_n}")
    return d["top"]


def score_side(rows_top, row, spell):
    """Top for one reference row from a score file's head."""
    head = rows_top[row]
    by_id = {int(i): float(v) for i, v in head}
    i0, v0 = head[0]
    return Top({}, by_id, None, spell(int(i0)), int(i0))


def check_gold_ids(gold_ids, span, path):
    """The rows files were computed on gold_ids: they must begin with the reference's own span
    (the corpus's tokenization with the special prefix), or the sides would be scored on another
    text. Stops the run with the first difference."""
    if gold_ids[:len(span)] != list(span):
        first = next((i for i in range(min(len(gold_ids), len(span))) if gold_ids[i] != span[i]),
                     min(len(gold_ids), len(span)))
        sys.exit(f"{path}: token ids differ from the reference's span at index {first} "
                 f"(file {gold_ids[first:first + 4]}, reference {list(span)[first:first + 4]}, "
                 f"file {len(gold_ids)} ids, span {len(span)})")


def _rows_map(path, n_ids):
    """A raw float32 [N][V] rows file as a read-only map, N = n_ids; V from the size."""
    import os
    import numpy as np
    size = os.path.getsize(path)
    if n_ids < 1 or size % (4 * n_ids):
        sys.exit(f"{path}: {size} bytes is not {n_ids} rows of float32")
    return np.memmap(path, dtype="<f4", mode="r", shape=(n_ids, size // (4 * n_ids)))


def rows_logits(path, n_ids, rows):
    """Raw float32 [len(keep), V] logits from precomputed rows."""
    import numpy as np
    import torch
    m = _rows_map(path, n_ids)
    keep = sorted(set(rows))
    if keep and keep[-1] >= m.shape[0]:
        sys.exit(f"{path}: row {keep[-1]} is scored but the file holds {m.shape[0]}")
    lg = torch.from_numpy(np.array(m[keep], dtype=np.float32))
    return lg, {r: i for i, r in enumerate(keep)}, f"precomputed rows ({path})"


def rows_logp(path, n_ids, rows):
    """The gold from precomputed rows: the scored rows' log-softmax in float32, the same
    operation reference_logp applies to the model's logits (torch.log_softmax(lg.float()))."""
    import torch
    lg, idx, desc = rows_logits(path, n_ids, rows)
    return torch.log_softmax(lg.float(), dim=-1), idx, desc


class rows_top:
    """A side given as full float32 rows on the gold ids, read the way a runner score file is:
    rows_top[row] is the row's top --top-n log-probabilities as [id, logprob] pairs."""

    def __init__(self, path, n_ids, top_n):
        self.m, self.top_n, self.cache = _rows_map(path, n_ids), top_n, {}

    def __getitem__(self, row):
        if row not in self.cache:
            import numpy as np
            import torch
            lp = torch.log_softmax(torch.from_numpy(np.array(self.m[row], dtype=np.float32)), dim=-1)
            top = torch.topk(lp, self.top_n)
            self.cache[row] = [[int(i), float(v)] for v, i in zip(top.values, top.indices)]
        return self.cache[row]


def token_speller(tok):
    """How a server spells one token in its logprobs: the text the token adds
    inside a sentence.

    `decode([id])` is not that on the families whose tokenizer prepends a
    space (SentencePiece with add_space_prefix: Mistral v0.3, Phi-3.5, Llama
    2). Their decoder strips the leading space of the first piece of every
    decode, so a lone "\u2581new" reads "new" while both servers report " new".
    KL here matches tokens by spelling, so almost every word token went
    unmatched: measured 2026-09-07, Mistral v0.3 read mean KL 1.6114 on both
    engines to four decimals and Phi-3.5 about 1.9, with top-1 agreeing only on
    punctuation. The prefixes the servers scored were the reference's own ids
    (checked 2026-09-30 against the runner's tokenizer at all 100 positions of
    both families); the spelling was the fault. Decoding each token after an
    anchor token and keeping what it added gives the in-sentence spelling on
    every family, and the same spelling as before on byte-level BPE ones
    (Qwen3, Granite). No cleanup either: a server does not strip the space
    before punctuation.
    """
    anchor = tok("a", add_special_tokens=False)["input_ids"][-1:]
    base = tok.decode(anchor, clean_up_tokenization_spaces=False) if anchor else ""
    cache = {}

    def spell(i):
        if i not in cache:
            s = tok.decode(anchor + [i], clean_up_tokenization_spaces=False)
            cache[i] = (s[len(base):] if anchor and s.startswith(base)
                        else tok.decode([i], clean_up_tokenization_spaces=False))
        return cache[i]
    return spell


def kld(gold, other):
    """KL(gold || other) over gold's top tokens, with `other`'s mass renormalised
    over the same support; tokens missing from `other` get its floor."""
    floor = min(other.values()) - 2.0 if other else -20.0
    keys = list(gold.keys())
    g = [gold[k] for k in keys]
    o = [other.get(k, floor) for k in keys]
    gz = math.log(sum(math.exp(x) for x in g))
    oz = math.log(sum(math.exp(x) for x in o))
    return sum(math.exp(x - gz) * ((x - gz) - (y - oz)) for x, y in zip(g, o))


def compare(gold_rows, top, unlistable=frozenset()):
    """KL(gold || endpoint) over gold's top tokens, matched by id when the
    endpoint gives ids and by spelling otherwise. `gold_rows` is
    [(id, spelling, logprob)]. Matched by spelling, a gold token in
    `unlistable` (the reference's special tokens) that the endpoint did not
    list is dropped, not floored, and its share of the gold top-N mass is
    returned; any other token the endpoint did not list gets the floor, as
    kld() gives it. Returns (kld, dropped_gold_mass, match)."""
    match = "id" if top.by_id is not None else "spelling"
    gz = math.log(sum(math.exp(lp) for _, _, lp in gold_rows))
    kept, dropped = {}, 0.0
    other = {}
    for i, sp, lp in gold_rows:
        v = top.by_id.get(i) if top.by_id is not None else top.by_spell.get(sp)
        if v is None and match == "spelling" and i in unlistable:
            dropped += math.exp(lp - gz)
            continue
        kept[i] = lp
        if v is not None:
            other[i] = v
    listed = list(top.by_id.values()) if top.by_id is not None else list(top.by_spell.values())
    floor = min(listed) - 2.0 if listed else -20.0
    k = kld(kept, {i: other.get(i, floor) for i in kept}) if kept else 0.0
    return k, dropped, match


def id_spelling_mismatches(top, spell):
    """Ids whose spelling at the endpoint differs from the reference's: the
    sign of an endpoint whose vocabulary is numbered differently, where id
    matching would pair the wrong tokens. A token the endpoint spells "" (a
    control token) or with U+FFFD (a partial character) says nothing."""
    if top.spelled is None:
        return 0
    return sum(1 for i, t in top.spelled.items()
               if t and "\ufffd" not in t and t != spell(i))


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs.

    b = positions the first side got right and the second wrong, c the
    reverse. Concordant positions carry no information. Reported because a
    percentage-point gap at 100 positions is one or two tokens: measured
    2026-09-07, every margin-qualified difference in the golden pass except
    stablelm's had p >= 0.25, our own wins included.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / 2.0 ** n)


def sign_test_one_sided(k, n):
    """P(X >= k) for X ~ Binomial(n, 1/2): the chance that one side is the
    worse one at k or more of n positions if neither side were."""
    if n == 0:
        return 1.0
    return min(1.0, sum(math.comb(n, j) for j in range(k, n + 1)) / 2.0 ** n)


# Large disagreement (performance follow-up 6.c, the D1 guard of R3.21.2):
# a position where the two sides' KL against the reference differs by more
# than this many nats. On an MoE family these are mostly routing flips, and
# they decide the mean (on gemma-4-26B-A4B the top 1% of positions carried
# 100-115% of every arm's mean-KL difference), so they are counted apart.
LARGE_DISAGREEMENT_NATS = 1.0


def large_disagreement(rows):
    d = [r["b"]["kld"] - r["a"]["kld"] for r in rows]
    a_worse = sum(1 for x in d if x < -LARGE_DISAGREEMENT_NATS)
    b_worse = sum(1 for x in d if x > LARGE_DISAGREEMENT_NATS)
    n = a_worse + b_worse
    return {"threshold_nats": LARGE_DISAGREEMENT_NATS,
            "positions": n, "a_worse": a_worse, "b_worse": b_worse,
            "p_a_worse": sign_test_one_sided(a_worse, n),
            "p_b_worse": sign_test_one_sided(b_worse, n)}


def wilcoxon_signed_rank(diffs):
    """Two-sided normal-approximation Wilcoxon on paired per-position KL.

    `diffs` are (side b) - (side a), so a positive statistic means side a is
    closer to the reference. This uses every position rather than only the
    ones where the argmax flips, which measured 2026-09-07 gives it roughly
    ten times the power of the top-1 comparison at the same corpus size.
    Returns (z, p, n_nonzero) or None when there is too little to test.
    """
    d = [x for x in diffs if x != 0.0]
    n = len(d)
    if n < 5:
        return None
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    ties = 0.0   # sum of t^3 - t over the groups of equal |difference|
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        ties += t * t * t - t
        i = j + 1
    w = sum(ranks[i] for i in range(n) if d[i] > 0)
    mu = n * (n + 1) / 4.0
    # tied ranks shrink the statistic's variance; without the term a set of
    # equal differences reads less significant than it is
    var = n * (n + 1) * (2 * n + 1) / 24.0 - ties / 48.0
    if var <= 0:
        return None
    sd = math.sqrt(var)
    z = (w - mu) / sd
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p, n


def route_comparison_guard(args):
    """Two runner score files as the two sides. Two equal records
    (score_route aside) cannot tell their sides apart and are refused. When
    both sides scored the same model file, the pair compares two routes of it:
    a score is solo by default (one row a forward, the decode arithmetic), and
    a solo side never reaches a prefill GEMM, so it is refused unless --solo-ok
    names a deliberate decode-route comparison. Two different files (a quant
    against its BF16 parent) compare the files, and solo is their decode
    arithmetic. A record that predates score_route cannot be checked and is
    named as such. Returns what the run records about it."""
    if not (args.score_a and args.score_b):
        return None
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import score_record
    a, b = score_record.load(args.score_a), score_record.load(args.score_b)
    if score_record.same_scores(a, b):
        sys.exit("refused: the two score files hold the same scores, so the routes they are "
                 "meant to compare did not differ in any logit (a prefill route scored solo "
                 "never ran: score it with RUNNER_SCORE_CHUNKED=1)")
    paths = {"a": score_record.path_of(a), "b": score_record.path_of(b)}
    ma, mb = score_record.model_of(a), score_record.model_of(b)
    route = ma is not None and ma == mb
    solo = [s for s, p in paths.items() if p == "solo"] if route else []
    if solo and not args.solo_ok:
        sys.exit(f"refused: side {' and '.join(solo)} was scored solo (one row a forward), "
                 "which never reaches a prefill GEMM. Score a prefill route with "
                 "RUNNER_SCORE_CHUNKED=1 (RUNNER_SPEC_BATCH alone does nothing), or pass "
                 "--solo-ok for a deliberate decode-route comparison")
    if solo:
        print(f"note: --solo-ok: side {' and '.join(solo)} scored solo, a decode-route "
              "comparison by request", file=sys.stderr)
    for s, p in paths.items():
        if p is None:
            print(f"warning: side {s}'s score file predates score_route, so the path its "
                  "forwards took cannot be checked", file=sys.stderr)
    return {"paths": paths, "route_comparison": route, "solo_ok": bool(solo)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True, help="HF model directory")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--endpoint-a")
    ap.add_argument("--model-name-a")
    ap.add_argument("--endpoint-b")
    ap.add_argument("--model-name-b")
    ap.add_argument("--score-a", help="side a from a runner --score --score-top file")
    ap.add_argument("--score-b", help="side b from a runner --score --score-top file")
    ap.add_argument("--gold-ids", help="the token ids (whitespace-separated) that --gold-rows and "
                    "--rows-a/--rows-b were computed on; they must begin with the reference's own "
                    "tokenization of --corpus (BOS rule included), or the run stops")
    ap.add_argument("--gold-rows", help="the reference's full float32 logits rows on --gold-ids "
                    "(raw little-endian [N][V]), computed by the publisher's implementation in "
                    "another process (a reference too large to load here); the gold is taken from "
                    "these rows exactly as from the in-process model's logits (rows_logp)")
    ap.add_argument("--rows-a", help="side a as full float32 logits rows on --gold-ids ([N][V]); "
                    "its top --top-n log-probabilities stand in for a score file (rows_top)")
    ap.add_argument("--rows-b", help="side b as full float32 logits rows on --gold-ids ([N][V])")
    for side in ("a", "b"):
        ap.add_argument(f"--gguf-{side}", help=f"the GGUF file side {side} scored, hashed into "
                        "the record with --repo-" + side + " (the fidelity index reads it)")
        ap.add_argument(f"--repo-{side}", help=f"the Hub repository side {side}'s file came from")
    ap.add_argument("--solo-ok", action="store_true",
                    help="two score files of one model file, one or both scored solo: a "
                         "deliberate decode-route comparison (refused otherwise; a prefill "
                         "route needs RUNNER_SCORE_CHUNKED=1)")
    ap.add_argument("--endpoint-ids", action="store_true",
                    help="send each endpoint the reference's own token ids (the special "
                         "prefix included) instead of the decoded prefix text, so the "
                         "server cannot tokenize or prepend BOS differently "
                         "(endpoint_prompt)")
    ap.add_argument("--fresh-prompt", action="store_true",
                    help="send cache_prompt:false, so every position is a full prefill")
    ap.add_argument("--max-positions", type=int, default=100)
    ap.add_argument("--min-prefix", type=int, default=8)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--kld-mode", choices=("top20-floor2", "full-vocab-f64"),
                    default="top20-floor2",
                    help="KL estimator: top-20 reference support with -2 nat floor (default), "
                         "or exact full-vocabulary float64 KL over --rows-a/--rows-b")
    ap.add_argument("--emit-ref-manifest",
                    help="write a pinned xyntetik.runner.ref-logits.v1 sparse float32 manifest "
                         "and companion .logits.f32 file for the scored window")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="the publisher ships its own modeling code")
    ap.add_argument("--upcast-at-use", action="store_true",
                    help="keep the weights at their stored dtype (BF16) and cast each "
                         "module's to float32 for its own forward: float32 arithmetic "
                         "at the stored footprint, for a parent too large to load in "
                         "float32 (upcast_at_use). What the model's __init__ computes "
                         "(gemma's embedding scale) is rebuilt in float32 first and "
                         "checked against a float32 build")
    ap.add_argument("--offload-dir",
                    help="stream the weights that do not fit --max-memory from disk, "
                         "block by block at use (accelerate's disk offload): float32 "
                         "arithmetic for a parent larger than the machine's memory. "
                         "A checkpoint whose tensors load as stored is read in place "
                         "from its safetensors; one that transformers converts on load "
                         "(per-expert banks fused) is written here first, and the "
                         "bytes written are reported (offload_kwargs)")
    ap.add_argument("--max-memory", type=float, metavar="GIB",
                    help="with --offload-dir: the weights held in memory, in GiB; "
                         "the rest streams from disk")
    ap.add_argument("--force-bos", action="store_true",
                    help="prepend the tokenizer's BOS to the reference even "
                         "when the HF tokenizer does not add one. Needed "
                         "where the SERVED artifact declares add_bos_token "
                         "but the publisher's loaded tokenizer does not add "
                         "it (measured 2026-09-07 on Gemma 4 E2B): the "
                         "endpoints follow the artifact, so the reference "
                         "must see the same prefix or the two are compared "
                         "across a one-token offset.")
    args = ap.parse_args()
    has_side_a = sum(map(bool, (args.endpoint_a, args.score_a, args.rows_a)))
    if args.emit_ref_manifest:
        if has_side_a not in (0, 1):
            ap.error("at most one of --endpoint-a, --score-a or --rows-a may accompany --emit-ref-manifest")
    elif has_side_a != 1:
        ap.error("side a needs exactly one of --endpoint-a/--model-name-a, --score-a or --rows-a")
    if args.kld_mode == "full-vocab-f64":
        if args.endpoint_a or args.score_a or args.endpoint_b or args.score_b:
            ap.error("--kld-mode full-vocab-f64 requires full-row inputs (--rows-a/--rows-b) or --emit-ref-manifest")
    if args.endpoint_a and not args.model_name_a:
        ap.error("--endpoint-a needs --model-name-a")
    if args.endpoint_b and args.score_b:
        ap.error("side b takes --endpoint-b or --score-b, not both")
    if args.endpoint_b and not args.model_name_b:
        ap.error("--endpoint-b needs --model-name-b")
    for side in ("a", "b"):
        if args.emit_ref_manifest and side == "a" and not args.gguf_a:
            continue
        if bool(getattr(args, f"gguf_{side}")) != bool(getattr(args, f"repo_{side}")):
            ap.error(f"--gguf-{side} and --repo-{side} go together: the record names the file by both")
    if bool(args.offload_dir) != bool(args.max_memory):
        ap.error("--offload-dir and --max-memory go together")
    if args.offload_dir and args.upcast_at_use:
        ap.error("--offload-dir loads each block in float32 at use already; "
                 "drop --upcast-at-use")
    for side in ("a", "b"):
        if getattr(args, f"rows_{side}") and (getattr(args, f"endpoint_{side}") or getattr(args, f"score_{side}")):
            ap.error(f"--rows-{side} is side {side}: drop --endpoint-{side} and --score-{side}")
        if getattr(args, f"rows_{side}") and not args.gold_ids:
            ap.error(f"--rows-{side} needs --gold-ids, the ids its rows were computed on")
    if args.gold_rows and not args.gold_ids:
        ap.error("--gold-rows needs --gold-ids, the ids the reference's rows were computed on")
    route_note = route_comparison_guard(args)

    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(args.threads)
    t0 = time.time()

    def resident():
        # this process's resident memory where /proc has it: a BF16 parent
        # held in a memory-capped container (Qwen3.6-35B-A3B, 67 GB stored,
        # under an 80 GiB cap) shows how near the cap each stage runs
        try:
            with open("/proc/self/status") as f:
                kb = {k: int(v.split()[0]) for k, v in
                      (line.split(":", 1) for line in f)
                      if k in ("VmRSS", "RssAnon", "VmHWM")}
            return (f"; RSS {kb['VmRSS'] / 2**20:.1f} GiB, anonymous "
                    f"{kb['RssAnon'] / 2**20:.1f}, peak {kb['VmHWM'] / 2**20:.1f}")
        except (OSError, KeyError, ValueError):
            return ""

    def stage(what):
        # one line per stage with the elapsed time, flushed: a run that
        # stalls shows WHERE (the 2026-10-29 MiMo run went silent at the
        # weight load for 40 minutes with nothing to say so)
        print(f"stage {time.time() - t0:7.0f}s: {what}{resident()}",
              file=sys.stderr, flush=True)
    tok = AutoTokenizer.from_pretrained(args.hf, trust_remote_code=args.trust_remote_code)
    # A publisher whose top-level class is multimodal (Qwen3.5, Gemma 4,
    # Muse Glimmer) still answers text through the same language model;
    # the causal-LM auto class refuses those configs, so fall back to the
    # image-text class and drive it with text only. The config name is
    # printed so the report says which class produced the gold.
    gold_ids = None
    if args.gold_ids:
        gold_ids = [int(x) for x in open(args.gold_ids).read().split()]
    model = None
    reference_class = None
    upcast = None
    if args.gold_rows:
        reference_class = "precomputed rows"
    kw = dict(dtype="auto" if args.upcast_at_use else torch.float32,
              trust_remote_code=args.trust_remote_code)
    if args.offload_dir:
        kw.update(offload_kwargs(args.offload_dir, args.max_memory))
    if not args.gold_rows:
      stage(f"loading {args.hf} " + ("at its stored dtype, float32 at use"
                                     if args.upcast_at_use else
                                   f"in float32, {args.max_memory:g} GiB held and the rest "
                                   f"streamed from disk" if args.offload_dir else "in float32"))
      try:
          model = AutoModelForCausalLM.from_pretrained(args.hf, **kw)
      except (ValueError, KeyError, OSError):
          from transformers import AutoModelForImageTextToText
          model = AutoModelForImageTextToText.from_pretrained(args.hf, **kw)
      print("reference class:", type(model).__name__, file=sys.stderr)
      upcast = None
      if args.upcast_at_use:
          n_blocks, declared, n_units = upcast_at_use(model)
          upcast = (f"float32 arithmetic on weights stored at {next(model.parameters()).dtype}, "
                    f"cast at use per decoder block ({n_blocks} blocks, config num_hidden_layers "
                    f"{declared}; {n_units} units hooked)")
          stage(f"weights loaded; {upcast}")
      else:
          cast = float32_stragglers(model)
          if cast:
              upcast = (f"float32; {len(cast)} tensors the load left at their stored BF16/F16 "
                        f"cast to float32 after it (exact)")
          if args.offload_dir:
              on = sorted(set(getattr(model, "hf_device_map", {}).values()))
              stage(f"weights mapped ({', '.join(map(str, on))}); {offload_written(args.offload_dir)} "
                    f"bytes written to the offload directory; {len(cast)} tensors cast to float32")
          else:
              stage(f"weights loaded; {len(cast)} tensors cast to float32")
      model.eval()

    text = open(args.corpus, encoding="utf-8").read()
    ids = tok(text, add_special_tokens=False)["input_ids"]
    body = ids[: args.min_prefix + args.max_positions * args.stride + 1]
    # The serving endpoints tokenize the prefix TEXT, so a family whose
    # tokenizer prepends BOS gives the model one more token than a reference
    # scored on the bare ids. Measured 2026-09-07: without this the gemma-3,
    # gemma-4 and Phi-3.5 rows read mean KL around 2 to 5 with both engines
    # agreeing with each other and disagreeing with the reference, which is
    # the signature of a broken instrument rather than a broken engine
    # (qwen3 and granite, whose tokenizers add nothing, read 0.0000). The
    # special prefix is taken from the tokenizer itself and prepended once;
    # position `pos` of the body is then row len(special) + pos - 1.
    # Taken by DIFFERENCE on a real word, not from the empty string: some
    # tokenizers add nothing to "" yet prepend BOS to any real input, and
    # measured 2026-09-07 that is exactly what Phi-3.5 and Gemma 4 do, which
    # left them reading mean KL around 2 and 5 after the first version of
    # this fix had already repaired Gemma 3.
    _probe = "word"
    _with = tok(_probe, add_special_tokens=True)["input_ids"]
    _without = tok(_probe, add_special_tokens=False)["input_ids"]
    n_special = len(_with) - len(_without)
    special = _with[:n_special] if n_special > 0 else []
    if args.force_bos and not special and tok.bos_token_id is not None:
        special = [tok.bos_token_id]
    span = list(special) + list(body)
    scored = [len(special) + args.min_prefix + n * args.stride - 1
              for n in range(args.max_positions)]
    if gold_ids is not None:
        check_gold_ids(gold_ids, span, args.gold_ids)
    if args.gold_rows:
        stage(f"gold from {args.gold_rows} on {len(gold_ids)} ids")
        raw_lg, logp_row, logits_path = rows_logits(args.gold_rows, len(gold_ids), scored)
    else:
        stage(f"forward over {len(span)} tokens")
        raw_lg, logp_row, logits_path = reference_logits(model, span, scored)
    logp = (torch.log_softmax(raw_lg.to(torch.float64), dim=-1)
            if args.kld_mode == "full-vocab-f64"
            else torch.log_softmax(raw_lg.float(), dim=-1))
    print("reference logits:", logits_path, file=sys.stderr)

    reference_sha = (side_file(args.gold_rows, None)["sha256"] if args.gold_rows
                     else checkpoint_sha256(args.hf))
    if args.emit_ref_manifest:
        keep_sorted = sorted(set(scored))
        ordered_lg = torch.stack([raw_lg[logp_row[r]].float() for r in keep_sorted], dim=0).cpu().contiguous()
        if not bool(torch.isfinite(ordered_lg).all()):
            sys.exit("reference logits contain non-finite values")
        man_path = os.path.abspath(args.emit_ref_manifest)
        raw_rel = os.path.basename(man_path) + ".logits.f32"
        raw_abs = os.path.join(os.path.dirname(man_path), raw_rel)
        ordered_lg.numpy().astype("<f4").tofile(raw_abs)
        raw_sha = side_file(raw_abs, None)["sha256"]
        if args.gold_rows:
            ref_block = None
        else:
            repo_spec = args.repo_a or os.path.basename(os.path.normpath(args.hf))
            if "@" in repo_spec:
                r_repo, r_rev = repo_spec.split("@", 1)
            else:
                r_repo, r_rev = repo_spec, (reference_sha or "local")
            ref_block = {
                "repo": r_repo,
                "revision": r_rev,
                "class": reference_class or type(model).__name__,
                "dtype": upcast or "float32",
                "device": "cpu",
                "producer": "scripts/gold-logits.py",
                "producer_mode": "upcast-at-use" if args.upcast_at_use else (
                    "disk-offload" if args.offload_dir else "float32"),
                "weights_sha256": reference_sha,
            }
        manifest = {
            "schema_version": "xyntetik.runner.ref-logits.v1",
            "n_vocab": int(ordered_lg.shape[1]),
            "n_special": len(special),
            "tokens": [int(t) for t in span],
            "corpus": {"sha256": side_file(args.corpus, None)["sha256"]},
            "logits": {
                "path": raw_rel,
                "format": "raw-f32",
                "dtype": "float32",
                "shape": [int(ordered_lg.shape[0]), int(ordered_lg.shape[1])],
                "row_indices": [int(r) for r in keep_sorted],
                "sha256": raw_sha,
            },
            "reference": ref_block,
        }
        with open(man_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
            mf.write("\n")
        if not has_side_a:
            return
    stage("forward done; scoring the sides")

    spell = token_speller(tok)
    # the reference's special tokens: what a server spells "" or not at all
    unlistable = set(getattr(tok, "all_special_ids", []) or [])
    for i, t in (getattr(tok, "added_tokens_decoder", None) or {}).items():
        if getattr(t, "special", False):
            unlistable.add(int(i))
    rows = []
    skipped = 0
    skipped_prefix = 0
    files = {}
    for name, path in (("a", args.score_a), ("b", args.score_b)):
        if path:
            files[name] = load_score(path, span, args.top_n)
    for name, path in (("a", args.rows_a), ("b", args.rows_b)):
        if path:
            files[name] = rows_top(path, len(gold_ids), args.top_n)
    sides = [("a", args.endpoint_a or args.score_a or args.rows_a,
              args.model_name_a or ("rows file" if args.rows_a else "score file"))]
    if args.endpoint_b or args.score_b or args.rows_b:
        sides.append(("b", args.endpoint_b or args.score_b or args.rows_b,
                      args.model_name_b or ("rows file" if args.rows_b else "score file")))
    raw_side_maps = {}
    if args.kld_mode == "full-vocab-f64":
        for name, path in (("a", args.rows_a), ("b", args.rows_b)):
            if path:
                raw_side_maps[name] = _rows_map(path, len(gold_ids))
    # Exact ids including special tokens, then the actual scored support, in order.
    window = hashlib.sha256(json.dumps([span, scored]).encode())
    for n in range(args.max_positions):
        pos = args.min_prefix + n * args.stride
        r_idx = len(special) + pos - 1
        if args.kld_mode == "full-vocab-f64":
            import numpy as np
            ref_lp = logp[logp_row[r_idx]]
            top2 = torch.topk(ref_lp, 2)
            gold_top1_id = int(top2.indices[0].item())
            gold_top1 = spell(gold_top1_id)
            window.update(ref_lp.cpu().numpy().astype("<f8").tobytes())
            row = {"pos": pos, "gold_top1": gold_top1,
                   "gold_margin": float((top2.values[0] - top2.values[1]).item())}
            for name, ep, mn in sides:
                cand_raw = torch.from_numpy(np.array(raw_side_maps[name][r_idx], dtype=np.float32))
                cand_lp = torch.log_softmax(cand_raw.to(torch.float64), dim=-1)
                k = float((torch.exp(ref_lp) * (ref_lp - cand_lp)).sum().item())
                cand_top1_id = int(torch.argmax(cand_lp).item())
                cand_top1_sp = spell(cand_top1_id)
                row[name] = {"kld": k, "top1": cand_top1_sp,
                             "agree": cand_top1_id == gold_top1_id,
                             "match": "id", "dropped_gold_mass": 0.0,
                             "id_spelling_mismatches": 0}
            rows.append(row)
            print(f"pos {pos:4d} " + " ".join(
                f"{k}: kld {row[k]['kld']:.4f} {'ok' if row[k]['agree'] else 'DIFF'}"
                for k in row if k in ("a", "b")), file=sys.stderr)
            continue
        prefix, why = position_prefix(tok, special, body, pos, args.endpoint_ids, sides, files)
        if why:
            skipped_prefix += 1
            print(f"pos {pos:4d} skipped: {why}", file=sys.stderr)
            continue
        top = torch.topk(logp[logp_row[len(special) + pos - 1]], args.top_n)
        gold_rows = [(int(i), spell(int(i)), float(v))
                     for v, i in zip(top.values, top.indices)]
        window.update(json.dumps([(i, lp) for i, _, lp in gold_rows], allow_nan=False).encode())
        gold_top1_id = gold_rows[0][0]
        gold_top1 = gold_rows[0][1]
        row = {"pos": pos, "gold_top1": gold_top1, "gold_margin":
               float(top.values[0] - top.values[1])}
        got = {name: (score_side(files[name], len(special) + pos - 1, spell)
                      if name in files else
                      query(ep, mn, prefix, args.top_n, args.fresh_prompt))
               for name, ep, mn in sides}
        if any(v is None for v in got.values()):
            skipped += 1
            continue
        for name, ep, mn in sides:
            other = got[name]
            k, dropped, match = compare(gold_rows, other, unlistable)
            agree = (other.top1_id == gold_top1_id if match == "id"
                     else other.top1_spell == gold_top1)
            row[name] = {"kld": k, "top1": other.top1_spell, "agree": agree,
                         "match": match, "dropped_gold_mass": dropped,
                         "id_spelling_mismatches": id_spelling_mismatches(other, spell)}
        rows.append(row)
        print(f"pos {pos:4d} " + " ".join(
            f"{k}: kld {row[k]['kld']:.4f} {'ok' if row[k]['agree'] else 'DIFF'}"
            for k in row if k in ("a", "b")), file=sys.stderr)

    kl_method_str = ("full-vocab-f64" if args.kld_mode == "full-vocab-f64"
                     else f"reference-top{args.top_n}-floor2")
    summary = {"positions": len(rows), "hf": args.hf, "corpus": args.corpus,
               "reference_sha256": reference_sha, "window_sha256": window.hexdigest(),
               "corpus_sha256": side_file(args.corpus, None)["sha256"],
               "kl_method": kl_method_str, "kl_version": 1,
               "kl_direction": "reference||candidate",
               "bar_eligible": bool(reference_sha and not args.gold_rows
                                    and (args.kld_mode == "full-vocab-f64" or args.top_n == 20)
                                    and rows and not skipped and not skipped_prefix
                                    and any(r["gold_margin"] > 0.5 for r in rows)
                                    and all(r[side]["match"] == "id" and not r[side]["id_spelling_mismatches"]
                                            and not r[side]["dropped_gold_mass"]
                                            for r in rows for side, _, _ in sides)),
               "reference_class": reference_class or type(model).__name__,
               "reference_logits": logits_path,
               "special_prefix_tokens": len(special),
               "endpoint_input": "token ids" if args.endpoint_ids else "prefix text",
               "special_prefix_forced": bool(args.force_bos and special),
               "token_spelling": "in-sentence (anchored decode)",
               "token_match": "by id where the endpoint gives ids, else by "
                              "spelling with unlisted special tokens dropped",
               "positions_skipped_no_logprobs": skipped,
               "positions_skipped_prefix": skipped_prefix,
               "fresh_prompt": bool(args.fresh_prompt),
               "reference_dtype": upcast or "float32",
               "reference_device": "cpu",
               "sides": {}}
    for name, ep, mn in sides:
        ks = [r[name]["kld"] for r in rows]
        summary["sides"][name] = {
            "endpoint": ep, "model": mn,
            "mean_kld_vs_gold": sum(ks) / max(1, len(ks)),
            "max_kld_vs_gold": max(ks, default=0.0),
            "top1_agreement_pct": 100.0 * sum(r[name]["agree"] for r in rows) / max(1, len(rows)),
            "margin_qualified_top1_pct": 100.0 * sum(
                r[name]["agree"] for r in rows if r["gold_margin"] > 0.5)
            / max(1, sum(1 for r in rows if r["gold_margin"] > 0.5)),
            "matched_by_id_positions": sum(r[name]["match"] == "id" for r in rows),
            "positions_with_dropped_mass": sum(r[name]["dropped_gold_mass"] > 0 for r in rows),
            "max_dropped_gold_mass": max((r[name]["dropped_gold_mass"] for r in rows), default=0.0),
            "id_spelling_mismatches": sum(r[name]["id_spelling_mismatches"] for r in rows),
        }
        endpoint = getattr(args, f"endpoint_{name}")
        summary["sides"][name]["engine"] = (endpoint_engine(endpoint) if endpoint else
                                            {"name": None, "version": None, "from": "rows file"}
                                            if getattr(args, f"rows_{name}") else
                                            {"name": "runner", "version": None, "from": "score file"})
        gguf, repo = getattr(args, f"gguf_{name}"), getattr(args, f"repo_{name}")
        if gguf:
            summary["sides"][name]["file"] = side_file(gguf, repo)
        if summary["sides"][name]["id_spelling_mismatches"]:
            print(f"warning: side {name}: token ids whose spelling differs from the "
                  "reference's; the endpoint may number its vocabulary differently, "
                  "and id matching would pair the wrong tokens", file=sys.stderr)
    # Whether any of the above is distinguishable from noise. Both sides
    # see the same positions, so the comparison is paired.
    if len(sides) == 2:
        qual = [r for r in rows if r["gold_margin"] > 0.5]
        a_only = sum(1 for r in qual if r["a"]["agree"] and not r["b"]["agree"])
        b_only = sum(1 for r in qual if r["b"]["agree"] and not r["a"]["agree"])
        w = wilcoxon_signed_rank([r["b"]["kld"] - r["a"]["kld"] for r in rows])
        summary["significance"] = {
            "qualified_positions": len(qual),
            "margin_qualified_hits_a": sum(1 for r in qual if r["a"]["agree"]),
            "margin_qualified_hits_b": sum(1 for r in qual if r["b"]["agree"]),
            "discordant_a_only": a_only,
            "discordant_b_only": b_only,
            "mcnemar_exact_p": mcnemar_exact(a_only, b_only),
            "kld_wilcoxon_z": None if w is None else w[0],
            "kld_wilcoxon_p": None if w is None else w[1],
            "kld_wilcoxon_n": None if w is None else w[2],
            # the guard: at the large-disagreement positions, which side is
            # the worse one, and a one-sided sign test for each direction.
            # A candidate (side b) fails it when p_b_worse < 0.05.
            "large_disagreement": large_disagreement(rows),
            "verdict": (
                "not distinguishable" if w is None or w[1] >= 0.05
                else ("a closer" if w[0] > 0 else "b closer")),
        }
    # v3: tokens are spelled as a server spells them (token_speller); a v2
    # report on an add_space_prefix family compared mismatched spellings.
    # v4: tokens are matched by id where the endpoint gives ids; a v3 report
    # scored a gold stop or control token at a floor (the server spells it
    # ""), and skipped the positions whose greedy pick was a stop.
    if route_note is not None:
        # two score files: the path each side's forwards took, whether they
        # scored one model file (a route comparison), and whether a solo side
        # was accepted by request (route_comparison_guard)
        summary["score_paths"] = route_note
    report = {"schema_version": "xyntetik.runner.gold-logits.v4",
              "summary": summary, "rows": rows}
    print(json.dumps(summary, indent=2, allow_nan=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
