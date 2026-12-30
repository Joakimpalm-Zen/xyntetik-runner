"""The gold harness spells a token the way a server does (R6.7.6).

On a SentencePiece tokenizer that prepends a space (Mistral v0.3, Phi-3.5), a
lone decode strips the leading space of its first piece, so the reference said
"new" where both servers said " new". The harness matches tokens by spelling,
so those families read mean KL around 1.6 to 2.0 with the two engines agreeing
to four decimals. These fakes reproduce both decoder shapes without a model.
"""

import importlib.util
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("gold_logits", ROOT / "scripts" / "gold-logits.py")
gold = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gold)


class _Tok:
    """A vocabulary of pieces; `strip_first` is SentencePiece's decoder, which
    drops the dummy-prefix space at the start of every decode."""

    def __init__(self, pieces, strip_first):
        self.pieces = pieces
        self.ids = {p: i for i, p in enumerate(pieces)}
        self.strip_first = strip_first

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [self.ids["▁a" if self.strip_first else "a"]]}

    def decode(self, ids, clean_up_tokenization_spaces=True):
        s = "".join(self.pieces[i] for i in ids).replace("▁", " ")
        if self.strip_first and s.startswith(" "):
            s = s[1:]
        if clean_up_tokenization_spaces:
            s = s.replace(" ,", ",")
        return s


SPM = _Tok(["▁a", "▁new", ",", "▁", "▁model"], strip_first=True)
BPE = _Tok(["a", " new", ",", " ", " model"], strip_first=False)


def test_the_reference_projects_only_the_scored_rows():
    """reference_logp asks the model for the scored rows' logits only, and
    falls back to the full tensor for a forward that refuses the argument or
    ignores it, with the same values at every scored row either way."""
    torch = __import__("pytest").importorskip("torch")
    vocab, n = 7, 12
    full = torch.randn(1, n, vocab)

    class Out:
        def __init__(self, logits): self.logits = logits

    class Keeps:
        def __call__(self, ids, logits_to_keep=None):
            assert ids.shape == (1, n)
            return Out(full if logits_to_keep is None else full[:, logits_to_keep, :])

    class Refuses:
        def __call__(self, ids):
            return Out(full)

    class Ignores:
        def __call__(self, ids, logits_to_keep=None):
            return Out(full)

    rows = [9, 2, 5, 2]
    want = torch.log_softmax(full[0], dim=-1)
    for model, path in ((Keeps(), "scored rows only"), (Refuses(), "full tensor"),
                        (Ignores(), "full tensor")):
        logp, index, got_path = gold.reference_logp(model, list(range(n)), rows)
        assert got_path == path
        if path == "scored rows only":
            assert logp.shape == (3, vocab)
        for r in rows:
            assert torch.allclose(logp[index[r]], want[r])


def test_a_space_prefixed_token_keeps_its_space():
    spell = gold.token_speller(SPM)
    assert spell(1) == " new"
    assert spell(4) == " model"
    assert spell(3) == " "
    assert spell(2) == ","
    # the lone decode is what went wrong
    assert SPM.decode([1]) == "new"


def test_byte_level_spelling_is_unchanged():
    spell = gold.token_speller(BPE)
    for i in range(len(BPE.pieces)):
        assert spell(i) == BPE.decode([i], clean_up_tokenization_spaces=False)


def test_identical_distributions_read_zero_once_spelled_alike():
    lp = {1: math.log(0.6), 4: math.log(0.3), 2: math.log(0.1)}
    server = {" new": math.log(0.6), " model": math.log(0.3), ",": math.log(0.1)}
    spell = gold.token_speller(SPM)
    assert abs(gold.kld({spell(i): v for i, v in lp.items()}, server)) < 1e-12
    # spelled by lone decode, the same two distributions read far apart
    assert gold.kld({SPM.decode([i]): v for i, v in lp.items()}, server) > 0.5


# The lab's position (2026-10-17, qwen35 BF16, position 122): the float32 gold
# top tokens, with the stop token <|endoftext|> at -3.5751 (2.8% of the mass).
# A server spells a stop token "" (it decodes to no bytes) and gives its id in
# top_token_ids; the reference spells it <|endoftext|>.
STOP = 151643
GOLD = [(16, "1", -1.2223), (17, "2", -1.9458), (20, "5", -1.9494),
        (18, "3", -2.4348), (19, "4", -3.1237), (311, " to", -3.2378),
        (STOP, "<|endoftext|>", -3.5751), (24, "9", -3.8922)]
SPELL = {i: sp for i, sp, _ in GOLD}


def _runner_json(entries, chosen):
    """A runner /v1/completions body: top_logprobs as a JSON map written by
    hand, so repeated "" keys stay repeated as they do on the wire."""
    top = "{" + ",".join(f"{json.dumps(sp)}:{lp!r}" for _, sp, lp in entries) + "}"
    ids = json.dumps([i for i, _, _ in entries])
    ci, csp, clp = chosen
    return ('{"choices":[{"text":"","logprobs":{"tokens":[%s],"token_ids":[%d],'
            '"token_logprobs":[%r],"top_logprobs":[%s],"top_token_ids":[%s]}}]}'
            % (json.dumps(csp), ci, clp, top, ids))


def _parse(body):
    return gold.parse_top(json.loads(body, object_pairs_hook=gold._Obj))


def _served(rows):
    # the server lists the same tokens, the stop spelled "", agreeing to ~1e-6
    return [(i, "" if i == STOP else sp, lp + (1e-6 if k == 3 else 0.0))
            for k, (i, sp, lp) in enumerate(rows)]


def test_a_stop_token_spelled_empty_matches_by_id():
    top = _parse(_runner_json(_served(GOLD), (16, "1", -1.2223)))
    k, dropped, match = gold.compare(GOLD, top)
    assert match == "id" and dropped == 0.0
    assert k < 1e-9, k
    # matched by spelling, the stop's gold mass met the floor: the defect
    # (0.049 on these eight tokens; the lab's full top-20 read 0.112)
    floored = gold.kld({sp: lp for _, sp, lp in GOLD}, top.by_spell)
    assert floored > 0.02, floored


def test_two_control_tokens_both_survive_the_json_map():
    rows = GOLD[:6] + [(STOP, "<|endoftext|>", -3.5751), (151645, "<|im_end|>", -4.0)]
    served = [(i, "" if i in (STOP, 151645) else sp, lp) for i, sp, lp in rows]
    top = _parse(_runner_json(served, (16, "1", -1.2223)))
    assert top.by_id[STOP] == -3.5751 and top.by_id[151645] == -4.0
    assert len(top.by_spell) < len(top.by_id)   # the plain map lost one


def test_without_ids_an_unlisted_special_token_is_dropped_and_reported():
    """An endpoint that gives no ids and does not list the stop: its gold
    mass leaves the comparison and is reported, instead of a floor."""
    listed = [r for r in GOLD if r[0] != STOP]
    body = {"choices": [{"logprobs": {"content": [{
        "token": "1", "logprob": -1.2223,
        "top_logprobs": [{"token": sp, "logprob": lp} for _, sp, lp in listed]}]}}]}
    top = gold.parse_top(body)
    k, dropped, match = gold.compare(GOLD, top, unlistable={STOP})
    assert match == "spelling" and k < 1e-12
    share = math.exp(-3.5751) / sum(math.exp(lp) for _, _, lp in GOLD)
    assert abs(dropped - share) < 1e-12
    k_floor, _, _ = gold.compare(GOLD, top)   # not known to be unlistable
    assert k_floor > 0.02


def test_llama_server_ids_are_used():
    body = {"choices": [{"logprobs": {"content": [{
        "id": 16, "token": "1", "logprob": -1.2223,
        "top_logprobs": [{"id": i, "token": "" if i == STOP else sp, "logprob": lp}
                         for i, sp, lp in GOLD]}]}}]}
    k, _, match = gold.compare(GOLD, gold.parse_top(body))
    assert match == "id" and k < 1e-12


def test_llama_server_top1_is_its_argmax_not_its_pick():
    """llama-server's emitted token comes after the model file's penalties,
    so it can sit below the top of the distribution the server reports; the
    top-1 compared against the reference is that top on both engines."""
    alts = [(16, "1", -1.212), (17, "2", -1.69), (18, "3", -1.919)]
    body = {"choices": [{"logprobs": {"content": [{
        "id": 18, "token": "3", "logprob": -1.919,
        "top_logprobs": [{"id": i, "token": sp, "logprob": lp} for i, sp, lp in alts]}]}}]}
    top = gold.parse_top(body)
    assert (top.top1_spell, top.top1_id) == ("1", 16)
    runner = _parse(_runner_json(alts, (18, "3", -1.919)))
    assert (runner.top1_spell, runner.top1_id) == ("1", 16)


def test_a_stop_as_the_greedy_pick_is_read_from_stop_logprobs():
    """The runner's logprob arrays align with emitted text, so a greedy stop
    leaves them empty and rides in stop_logprobs; the position used to be
    skipped, dropping a one-sided stop from the score."""
    rows = [(STOP, "<|endoftext|>", -0.2)] + GOLD[:4]
    alts = "{" + ",".join(f"{json.dumps('' if i == STOP else sp)}:{lp!r}"
                          for i, sp, lp in rows) + "}"
    body = ('{"choices":[{"text":"","finish_reason":"stop","stop_token_id":%d,'
            '"stop_logprobs":{"logprob":-0.2,"top_logprobs":%s,"top_token_ids":%s},'
            '"logprobs":{"tokens":[],"token_ids":[],"token_logprobs":[],'
            '"top_logprobs":[],"top_token_ids":[]}}]}'
            % (STOP, alts, json.dumps([i for i, _, _ in rows])))
    top = _parse(body)
    assert top is not None and top.top1_id == STOP
    k, _, match = gold.compare(rows, top)
    assert match == "id" and k < 1e-12


def test_an_id_spelled_differently_is_counted():
    top = _parse(_runner_json(_served(GOLD), (16, "1", -1.2223)))
    assert gold.id_spelling_mismatches(top, SPELL.get) == 0
    top.spelled[16] = "one"            # numbered differently at the endpoint
    top.spelled[20] = "�"         # a partial character says nothing
    assert gold.id_spelling_mismatches(top, SPELL.get) == 1


def _tiny_lfm2(torch, transformers, moe):
    """A random LFM2 (dense) or LFM2 MoE small enough to build in a test."""
    common = dict(vocab_size=97, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                  num_hidden_layers=4, layer_types=["conv", "full_attention", "conv", "full_attention"],
                  max_position_embeddings=128, initializer_range=0.3)
    torch.manual_seed(0)
    if moe:
        cfg = transformers.Lfm2MoeConfig(intermediate_size=48, moe_intermediate_size=16, num_experts=4,
                                         num_experts_per_tok=2, num_dense_layers=1, **common)
        model = transformers.Lfm2MoeForCausalLM(cfg)
        with torch.no_grad():   # the selection bias away from zero, so it matters
            for name, b in model.named_buffers():
                if name.endswith("expert_bias"):
                    b.copy_(torch.randn_like(b))
    else:
        cfg = transformers.Lfm2Config(intermediate_size=48, **common)
        model = transformers.Lfm2ForCausalLM(cfg)
    return cfg, model


def test_upcast_at_use_is_float32_bit_for_bit(tmp_path):
    """Weights kept in BF16 and cast to float32 block by block give exactly the
    logits a float32 copy of the same BF16 weights gives, on a dense LFM2 (its
    short convolution hands a child's weight to a functional conv, which a
    per-module cast missed) and on an LFM2 MoE (stacked expert banks and a
    selection-bias buffer). Both sides load the same saved BF16 checkpoint
    the way the reference does (from_pretrained), which keeps the computed
    buffers, rope's inverse frequencies among them, in float32."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Lfm2MoeConfig"):
        pytest.skip("this transformers has no LFM2 MoE")
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(1))
    for moe in (False, True):
        cfg, model = _tiny_lfm2(torch, transformers, moe)
        ckpt = tmp_path / ("moe" if moe else "dense")
        model.to(torch.bfloat16).save_pretrained(ckpt)
        cls = type(model)
        full = cls.from_pretrained(ckpt, dtype=torch.float32).eval()
        stored = cls.from_pretrained(ckpt, dtype="auto").eval()
        assert next(stored.parameters()).dtype == torch.bfloat16
        with torch.no_grad():
            want = full(ids).logits.float()
        blocks, declared, units = gold.upcast_at_use(stored)
        assert blocks == declared == 4 and units >= 5
        with torch.no_grad():
            got = stored(ids).logits.float()
        assert torch.equal(got, want), (moe, (got - want).abs().max().item())
        assert next(stored.parameters()).dtype == torch.bfloat16   # put back after the forward


def _tiny_gemma4(torch, transformers):
    """A random text-only Gemma 4 whose embedding scale, sqrt(80), is not exact in BF16 (8.9375 against 8.9442720):
    the case a hidden-64 model, whose sqrt(64) = 8 is exact, cannot show (R6.34)."""
    cfg = transformers.Gemma4TextConfig(
        vocab_size=97, hidden_size=80, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1,
        layer_types=["sliding_attention", "full_attention"], sliding_window=8, max_position_embeddings=128,
        vocab_size_per_layer_input=97, hidden_size_per_layer_input=0, initializer_range=0.3)
    torch.manual_seed(0)
    return cfg, transformers.Gemma4ForCausalLM(cfg)


def _gemma4_loads(tmp_path):
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    _, model = _tiny_gemma4(torch, transformers)
    ckpt = tmp_path / "g4"
    model.to(torch.bfloat16).save_pretrained(ckpt)
    full = transformers.Gemma4ForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    stored = transformers.Gemma4ForCausalLM.from_pretrained(ckpt, dtype="auto").eval()
    return torch, full, stored


def test_upcast_at_use_rebuilds_in_float32_what_init_computes(tmp_path):
    """A load at the stored dtype builds the model in BF16, so a non-persistent buffer __init__ computes from a number
    is born rounded, and casting it to float32 at use cannot give the digits back. Gemma's embedding scale,
    sqrt(hidden_size), came out 53.0 where a float32 load gives 53.066 on gemma-4-26B, which put every row scored with
    --upcast-at-use on that model against a reference that was not its float32 forward (R6.34). upcast_at_use builds
    those tensors again in float32 from the model's own config, so on a model whose scale is not exact in BF16 its
    logits equal a float32 load's bit for bit."""
    torch, full, stored = _gemma4_loads(tmp_path)
    assert stored.model.embed_tokens.embed_scale.dtype == torch.bfloat16      # the defect's precondition
    assert float(stored.model.embed_tokens.embed_scale) != float(full.model.embed_tokens.embed_scale)
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = full(ids).logits.float()
    gold.upcast_at_use(stored)
    assert float(stored.model.embed_tokens.embed_scale) == float(full.model.embed_tokens.embed_scale)
    with torch.no_grad():
        got = stored(ids).logits.float()
    assert torch.equal(got, want), (got - want).abs().max().item()


def test_an_init_tensor_that_differs_from_a_float32_build_is_refused_by_name(tmp_path):
    """The guard: before scoring, every non-persistent float buffer and float tensor attribute is compared with a
    float32 build of the same class, and one that differs is refused, named, rather than scored around."""
    pytest = __import__("pytest")
    _, _, stored = _gemma4_loads(tmp_path)
    with pytest.raises(SystemExit, match="embed_scale"):
        gold.float32_init_check(stored)


def test_float32_stragglers_upcasts_bf16_left_by_the_loader_exactly():
    """A float32 load can leave the tensors a checkpoint stores in BF16 at
    BF16 (the embedding and norms of an FP8 checkpoint dequantized on the CPU,
    2026-11-02), so the forward fails at the first float32 Linear. The helper
    casts them to float32 in place, which is exact, and names them."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    nn = torch.nn
    torch.manual_seed(0)
    m = nn.Sequential(nn.Embedding(11, 8), nn.Linear(8, 8))
    m[0].to(torch.bfloat16)
    m.register_buffer("scale", torch.ones(8, dtype=torch.float16) / 3)
    before = m[0].weight.detach().clone()
    names = gold.float32_stragglers(m)
    assert names == ["0.weight", "scale"]
    assert m[0].weight.dtype == m.scale.dtype == torch.float32
    assert torch.equal(m[0].weight, before.float())
    m(torch.arange(5))   # one dtype end to end
    assert gold.float32_stragglers(m) == []


def test_float32_stragglers_refuses_what_it_cannot_cast_exactly():
    """A narrow tensor still on the meta device (offloaded, so not castable
    here) or a dtype that is not an exact subset of float32 is refused,
    named, rather than run at the wrong precision."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    nn = torch.nn
    m = nn.Linear(4, 4, device="meta", dtype=torch.bfloat16)
    with pytest.raises(SystemExit, match="weight"):
        gold.float32_stragglers(m)
    m = nn.Linear(4, 4)
    m.register_buffer("odd", torch.zeros(4, dtype=torch.float64))
    with pytest.raises(SystemExit, match="odd"):
        gold.float32_stragglers(m)


def test_an_fp8_checkpoint_on_the_cpu_is_the_exact_float32_dequantization(tmp_path, monkeypatch):
    """An FP8 checkpoint of a multimodal class (E4M3 language-model linears,
    one BF16 scale per tensor, the rest stored in BF16: Devstral Small 2's
    layout) loaded on the CPU in float32 and passed through
    float32_stragglers gives bit for bit the logits of a float32 model
    built from weight times scale computed in float32. Without the helper
    this transformers (5.14, 5.16) leaves every tensor it did not dequantize
    at BF16, so the forward refuses (bf16 != float); a plain causal-LM class
    or a checkpoint without FP8 loads all float32."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")   # transformers loads an FP8 checkpoint only with accelerate installed
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(transformers, "Mistral3ForConditionalGeneration"):
        pytest.skip("this torch or transformers has no FP8 or Mistral3")
    from safetensors.torch import load_file, save_file
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)   # the CPU dequantize path
    text = transformers.MistralConfig(vocab_size=97, hidden_size=32, intermediate_size=48,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      num_hidden_layers=2, max_position_embeddings=128,
                                      tie_word_embeddings=False, initializer_range=0.3)
    vision = transformers.PixtralVisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                              num_attention_heads=2, image_size=32, patch_size=16,
                                              head_dim=8)
    cls = transformers.Mistral3ForConditionalGeneration
    torch.manual_seed(0)
    plain = cls(transformers.Mistral3Config(text_config=text, vision_config=vision)).to(torch.bfloat16)

    def fp8(w):
        scale = (w.float().abs().max() / 448).to(torch.bfloat16)
        return (w.float() / scale.float()).to(torch.float8_e4m3fn), scale

    def quantized(name):
        return "language_model" in name and name.endswith("proj.weight")

    exact = {}
    for k, w in plain.state_dict().items():
        q, scale = fp8(w) if quantized(k) else (w, None)
        exact[k] = q.float() * scale.float() if scale is not None else w.float()
    ckpt = tmp_path / "fp8"
    plain.save_pretrained(ckpt)
    sd = load_file(ckpt / "model.safetensors")
    for k, w in list(sd.items()):
        if quantized(k):
            sd[k], sd[k[:-len("weight")] + "weight_scale_inv"] = fp8(w)
            sd[k[:-len("weight")] + "activation_scale"] = torch.ones((), dtype=torch.bfloat16)
    save_file(sd, ckpt / "model.safetensors", metadata={"format": "pt"})
    c = json.loads((ckpt / "config.json").read_text())
    c["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "static",
                                "weight_block_size": None,
                                "modules_to_not_convert": ["model.vision_tower",
                                                           "model.multi_modal_projector", "lm_head"]}
    (ckpt / "config.json").write_text(json.dumps(c))
    want_model = cls(plain.config).float().eval()
    want_model.load_state_dict(exact)
    ids = torch.arange(1, 30).view(1, 29)
    with torch.no_grad():
        want = want_model(input_ids=ids).logits
    got_model = cls.from_pretrained(ckpt, dtype=torch.float32).eval()
    # transformers 5.14 and 5.16 left the BF16-stored tensors at BF16 here
    # (the helper casts them); a later release loads them as float32 itself,
    # and the helper then finds none. Either way what follows must hold.
    gold.float32_stragglers(got_model)
    for k, v in got_model.state_dict().items():
        assert v.dtype == torch.float32, k
        assert torch.equal(v, exact[k]), k
    with torch.no_grad():
        got = got_model(input_ids=ids).logits
    assert torch.equal(got, want), (got - want).abs().max().item()


def test_upcast_at_use_takes_the_decoder_stack_not_the_longest_list():
    """A MoE whose experts are a ModuleList longer than its layer list: the
    blocks are still the layers (picking the longest list would hook one
    layer's experts and leave the blocks' own parent-reads-child weight in
    BF16), and a count that disagrees with the config is refused."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    nn, F = torch.nn, torch.nn.functional

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mix = nn.Linear(8, 8, bias=False)
            self.experts = nn.ModuleList(nn.Linear(8, 8, bias=False) for _ in range(6))

        def forward(self, x):
            # a parent reading a child's weight, cast to it the way
            # causal_conv1d does
            h = F.linear(x.to(self.mix.weight.dtype), self.mix.weight).to(x.dtype)
            return h + sum(e(h) for e in self.experts)

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(11, 8)
            self.layers = nn.ModuleList(Block() for _ in range(2))

    class Model(nn.Module):
        def __init__(self, layers=2):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=layers)
            self.model = Inner()
            self.head = nn.Linear(8, 11, bias=False)

        def forward(self, ids):
            x = self.model.embed(ids)
            for b in self.model.layers:
                x = b(x)
            return self.head(x)

    torch.manual_seed(0)
    stored = Model().to(torch.bfloat16)
    full = Model()
    full.load_state_dict({k: v.float() for k, v in stored.state_dict().items()})
    ids = torch.arange(11).view(1, 11)
    with torch.no_grad():
        want = full(ids)
        assert gold.upcast_at_use(stored)[:2] == (2, 2)
        got = stored(ids).float()
    assert torch.equal(got, want), (got - want).abs().max().item()
    with pytest.raises(SystemExit):
        gold.upcast_at_use(Model(layers=3).to(torch.bfloat16))


def test_endpoint_ids_send_the_references_own_context():
    """--endpoint-ids sends the reference's ids, its special prefix included,
    so a server cannot drop or add a BOS (K2-Horizon-0.9B, 2026-11-01:
    llama-server adds no BOS to text for that GGUF, and the text path read
    0.091 mean KLD on the Q8_0 where the same file read 0.0064 with ids). The
    text path keeps its re-tokenize check and skips a prefix that fails it."""
    body = [1, 3, 4]
    assert gold.endpoint_prompt(BPE, [0], body, 2, True) == [0, 1, 3]
    assert gold.endpoint_prompt(BPE, [], body, 3, True) == [1, 3, 4]
    # text: the fake re-tokenizes everything to [0], so only that body passes
    assert gold.endpoint_prompt(BPE, [0], [0, 1], 1, False) == "a"
    assert gold.endpoint_prompt(BPE, [0], [1, 2], 1, False) is None


def test_disk_offload_is_float32_bit_for_bit(tmp_path):
    """--offload-dir (R4.26.4: a 336 GB BF16 reference under an 80 GiB
    memory cap): blocks past the --max-memory budget stream from disk at use,
    and the logits equal an in-memory float32 load of the same BF16
    checkpoint exactly. The dense checkpoint's tensors load as stored, so its
    disk blocks are read from the safetensors in place and nothing is
    written; the MoE's per-expert weights are fused on load, so that path
    writes them first, and is held to the same equality."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    if not hasattr(transformers, "Qwen3MoeConfig"):
        pytest.skip("this transformers has no Qwen3 MoE")
    torch.manual_seed(0)
    ids = torch.randint(0, 97, (1, 40), generator=torch.Generator().manual_seed(1))
    common = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    for moe in (False, True):
        if moe:
            model = transformers.Qwen3MoeForCausalLM(transformers.Qwen3MoeConfig(
                **common, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
                decoder_sparse_step=1))
        else:
            model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(**common))
        ckpt = tmp_path / ("moe" if moe else "dense")
        model.to(torch.bfloat16).save_pretrained(ckpt, max_shard_size="100KB")
        cls = type(model)
        full = cls.from_pretrained(ckpt, dtype=torch.float32).eval()
        with torch.no_grad():
            want = full(ids).logits.float()
        # a third of the float32 footprint held, the rest on disk
        budget = sum(p.numel() for p in full.parameters()) * 4 / 3 / 2**30
        off = tmp_path / ("off-moe" if moe else "off-dense")
        streamed = cls.from_pretrained(ckpt, dtype=torch.float32,
                                       **gold.offload_kwargs(str(off), budget)).eval()
        assert "disk" in set(streamed.hf_device_map.values()), streamed.hf_device_map
        with torch.no_grad():
            got = streamed(ids).logits.float()
        assert torch.equal(got, want), (moe, (got - want).abs().max().item())
        if not moe:
            assert gold.offload_written(str(off)) == 0


def test_large_disagreements_are_counted_per_side_with_a_one_sided_sign_test():
    """R3.21.2's guard on an unpinned MoE run: positions whose KL differs by
    more than a nat between the sides (the 6.c definition), who is worse at
    them, and a one-sided sign test each way."""
    def row(a, b):
        return {"a": {"kld": a}, "b": {"kld": b}}
    rows = [row(0.1, 2.0)] * 6 + [row(0.2, 0.3)] * 50 + [row(1.5, 0.4)]
    ld = gold.large_disagreement(rows)
    assert (ld["positions"], ld["a_worse"], ld["b_worse"]) == (7, 1, 6)
    assert math.isclose(ld["p_b_worse"], 8 / 128)       # P(X >= 6 | 7)
    assert math.isclose(ld["p_a_worse"], 1 - 1 / 128)   # P(X >= 1 | 7)
    # the 6.c reading of A1 against A0: six large disagreements, all A1's
    assert math.isclose(gold.sign_test_one_sided(6, 6), 1 / 64)
    assert gold.large_disagreement([row(0.1, 0.2)])["p_b_worse"] == 1.0


def test_a_position_is_not_dropped_for_a_text_prefix_nobody_is_sent():
    """Every side a score file (what runner derive runs): the reference and
    the files are compared row by row on token ids, and no prefix is sent to
    anyone. The text path's re-tokenize check still ran, and a position whose
    decoded prefix does not tokenize back to the same ids was dropped without
    a line and without being counted (measured 2026-11-15 on SmolLM2: 5 of
    150 positions, four with a prefix ending inside a multi-byte character,
    one ending in a double line break; the summary said 145 positions and 0
    skipped). With no endpoint side the prefix is not asked for."""
    body = [1, 2]                       # the fake re-tokenizes every text to [0]: this prefix fails the check
    assert gold.endpoint_prompt(BPE, [0], body, 1, False) is None          # the control: the check does fail
    sides_files = [("a", "a.score.json", "score file"), ("b", "b.score.json", "score file")]
    files = {"a": object(), "b": object()}
    prefix, why = gold.position_prefix(BPE, [0], body, 1, False, sides_files, files)
    assert prefix is None and why is None                                   # kept: nothing to send, nothing to check
    # one endpoint among the sides: the prefix is needed, and its failure has a reason
    sides_mixed = [("a", "a.score.json", "score file"), ("b", "http://127.0.0.1:1", "model")]
    prefix, why = gold.position_prefix(BPE, [0], body, 1, False, sides_mixed, {"a": object()})
    assert prefix is None and "does not tokenize back" in why
    # and a prefix that passes is returned as before
    prefix, why = gold.position_prefix(BPE, [0], [0, 1], 1, False, sides_mixed, {"a": object()})
    assert prefix == "a" and why is None
    # ids never fail the check
    prefix, why = gold.position_prefix(BPE, [0], body, 1, True, sides_mixed, {"a": object()})
    assert prefix == [0, 1] and why is None


def test_the_summary_counts_positions_dropped_for_their_prefix():
    """A dropped position is counted and named, never silent: the summary's
    positions_skipped_prefix, beside positions_skipped_no_logprobs."""
    src = (ROOT / "scripts" / "gold-logits.py").read_text(encoding="utf-8")
    assert '"positions_skipped_prefix": skipped_prefix' in src
    assert 'print(f"pos {pos:4d} skipped: {why}", file=sys.stderr)' in src


def _tiny_with_tokenizer(tmp_path, torch, transformers):
    """A random tiny LFM2 saved in float32 with a word-level tokenizer beside it, so
    the script's own main can load it as the reference (--hf)."""
    tokenizers = __import__("pytest").importorskip("tokenizers")
    words = [f"w{i}" for i in range(90)]
    vocab = {"<unk>": 0, **{w: i + 1 for i, w in enumerate(words)}}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tk.decoder = tokenizers.decoders.WordPiece(prefix="##")
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>")
    _, model = _tiny_lfm2(torch, transformers, moe=False)
    ckpt = tmp_path / "ref"
    model.save_pretrained(ckpt)
    fast.save_pretrained(ckpt)
    corpus = tmp_path / "corpus.txt"
    g = torch.Generator().manual_seed(2)
    corpus.write_text(" ".join(words[int(i)] for i in torch.randint(0, 90, (60,), generator=g)), encoding="utf-8")
    return ckpt, corpus, fast


def _run_main(argv, monkeypatch, capsys):
    monkeypatch.setattr(gold.sys, "argv", ["gold-logits.py"] + [str(a) for a in argv])
    gold.main()
    capsys.readouterr()


def test_precomputed_gold_rows_and_rows_sides_score_as_the_in_process_reference(tmp_path, monkeypatch, capsys):
    """--gold-rows/--gold-ids (the reference's rows computed elsewhere) and --rows-a/--rows-b
    (a side as full rows) go through the same metric code as the in-process reference and a
    score file: on a tiny model the two runs' records are byte-identical apart from the fields
    that name the gold's source, and a control (one scored gold row perturbed) changes them."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    ckpt, corpus, tok = _tiny_with_tokenizer(tmp_path, torch, transformers)
    model = transformers.Lfm2ForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    ids = tok(corpus.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
    npos, stride, minp = 20, 2, 8
    span = ids[: minp + npos * stride + 1]
    scored = [minp + n * stride - 1 for n in range(npos)]
    torch.set_num_threads(1)   # the threads the runs below use (--threads 1): the same matmul bits
    with torch.no_grad():
        full = model(torch.tensor([span])).logits[0].float()
        kept = model(torch.tensor([span]), logits_to_keep=torch.tensor(sorted(scored))).logits[0].float()
    gold_rows = full.clone()
    gold_rows[sorted(scored)] = kept           # the scored rows exactly as the in-process path computes them
    torch.manual_seed(3)
    side = full + 0.05 * torch.randn_like(full)   # a side that is not the reference
    paths = {}
    for name, t in (("gold", gold_rows), ("side", side)):
        paths[name] = tmp_path / f"{name}.f32"
        t.numpy().astype("<f4").tofile(paths[name])
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(" ".join(map(str, span)), encoding="utf-8")
    score = tmp_path / "score.json"
    heads = []
    for r in range(len(span)):   # one row at a time, as a server reports each position
        top = torch.topk(torch.log_softmax(side[r].clone(), dim=-1), 20)
        heads.append([[int(i), float(v)] for v, i in zip(top.values, top.indices)])
    score.write_text(json.dumps({"tokens": span, "n_vocab": side.shape[1], "top": heads}), encoding="utf-8")
    common = ["--hf", ckpt, "--corpus", corpus, "--max-positions", npos, "--stride", stride,
              "--min-prefix", minp, "--top-n", 20, "--threads", 1]
    out_a, out_b, out_c = (tmp_path / f"{k}.json" for k in "abc")
    _run_main(common + ["--score-a", score, "--rows-b", paths["side"], "--gold-ids", ids_file, "--out", out_a],
              monkeypatch, capsys)
    _run_main(common + ["--gold-rows", paths["gold"], "--gold-ids", ids_file, "--rows-a", paths["side"],
                        "--rows-b", paths["side"], "--out", out_b], monkeypatch, capsys)
    a, b = json.loads(out_a.read_text()), json.loads(out_b.read_text())
    for report in (a, b):
        s = report["summary"]
        assert s["kl_method"] == "reference-top20-floor2"
        assert s["kl_direction"] == "reference||candidate" and s["kl_version"] == 1
        assert len(s["reference_sha256"]) == len(s["window_sha256"]) == 64
    assert a["summary"]["bar_eligible"] and not b["summary"]["bar_eligible"]
    assert a["summary"]["reference_sha256"] != b["summary"]["reference_sha256"]
    source = ("reference_class", "reference_logits", "hf", "reference_sha256", "bar_eligible")
    for d in (a, b):
        for k in source:
            d["summary"].pop(k, None)
        for sd in d["summary"]["sides"].values():
            sd.pop("endpoint", None); sd.pop("model", None); sd.pop("engine", None)
    diffs = [(k, r, a["rows"][r][k], b["rows"][r][k]) for r in range(len(a["rows"])) for k in a["rows"][r]
             if a["rows"][r][k] != b["rows"][r][k]]
    assert not diffs, [(k, r, x["kld"], y["kld"]) for k, r, x, y in diffs][:8]
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), [
        (k, a["summary"].get(k), b["summary"].get(k)) for k in a["summary"] if a["summary"].get(k) != b["summary"].get(k)]
    assert a["summary"]["positions"] == npos and a["summary"]["sides"]["a"]["mean_kld_vs_gold"] > 0
    # the control: one scored gold row moved, the record must move with it
    bad = gold_rows.clone()
    bad[scored[3]] = bad[scored[3]].flip(0)
    bad.numpy().astype("<f4").tofile(paths["gold"])
    _run_main(common + ["--gold-rows", paths["gold"], "--gold-ids", ids_file, "--rows-a", paths["side"],
                        "--out", out_c], monkeypatch, capsys)
    c = json.loads(out_c.read_text())
    assert c["rows"][3]["a"]["kld"] != b["rows"][3]["a"]["kld"]
    # ids that are not the corpus's are refused
    ids_file.write_text(" ".join(map(str, [span[0] + 1] + span[1:])), encoding="utf-8")
    with pytest.raises(SystemExit):
        _run_main(common + ["--gold-rows", paths["gold"], "--gold-ids", ids_file, "--rows-a", paths["side"],
                            "--out", out_c], monkeypatch, capsys)


def test_gold_logits_pinned_environment_and_release_checklist_step():
    """R6.152.7: tests/test_gold_logits.py carries a pinned requirements file
    with exact == pins for its runtime dependencies and a CPU release-checklist
    step so the reference-loader tests cannot stay silently skipped everywhere."""
    req = ROOT / "tests" / "compatibility" / "gold-logits-requirements.txt"
    assert req.is_file(), f"missing pinned environment file: {req}"
    pkgs = set()
    for raw in req.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("--"):
            continue
        spec = line.split(";", 1)[0].strip()
        assert "==" in spec, f"unpinned requirement in {req.name}: {line!r}"
        name, ver = spec.split("==", 1)
        assert name.strip() and ver.strip(), f"malformed pin in {req.name}: {line!r}"
        pkgs.add(name.strip().lower().replace("-", "_"))
    for needed in ("torch", "transformers", "accelerate", "safetensors",
                   "tokenizers", "kernels", "numpy", "pytest"):
        assert needed in pkgs, f"{needed} missing from {req.name}"
    checklist = (ROOT / "docs" / "release-checklist.md").read_text(encoding="utf-8")
    assert "tests/compatibility/gold-logits-requirements.txt" in checklist
    assert "tests/test_gold_logits.py" in checklist


def test_full_vocab_f64_detects_tail_reallocation_invisible_to_top20_floor2(tmp_path, monkeypatch, capsys):
    """Two distributions with identical top-20 logits and identical total tail
    mass (so reference-top20-floor2 reads 0.0) but different tail allocation
    across ids 20..V-1 must read exact positive analytical KL under
    --kld-mode full-vocab-f64."""
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    ckpt, corpus, tok = _tiny_with_tokenizer(tmp_path, torch, transformers)
    m = transformers.Lfm2ForCausalLM.from_pretrained(ckpt, dtype=torch.float32).eval()
    ids = tok(corpus.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
    npos, stride, minp = 10, 2, 4
    span = ids[: minp + npos * stride + 1]
    scored = [minp + n * stride - 1 for n in range(npos)]
    with torch.no_grad():
        V = int(m(torch.tensor([span])).logits.shape[-1])
    assert V >= 32

    n_rows = len(span)
    gold_mat = torch.zeros((n_rows, V), dtype=torch.float32)
    cand_mat = torch.zeros((n_rows, V), dtype=torch.float32)
    # Ids 0..19: strictly decreasing top-20 logits [8.0, 7.9, ..., 6.1], identical on both sides!
    # Ids 20..V-1 (tail): gold has uniform 0.0 across all tail tokens;
    # cand pairs tail tokens as (+0.5, log(2 - exp(0.5)) ~= -1.046), keeping every tail logit < 6.1
    # (so cand's top-20 is identical to gold's) AND keeping total tail exp-sum identical!
    top20 = torch.tensor([8.0 - 0.1 * j for j in range(20)], dtype=torch.float64)
    n_tail = V - 20
    n_pairs = n_tail // 2
    hi_t, lo_t = 0.5, math.log(2.0 - math.exp(0.5))
    cand_tail = [hi_t if (k < 2 * n_pairs and k % 2 == 0)
                 else (lo_t if k < 2 * n_pairs else 0.0)
                 for k in range(n_tail)]
    gold_one = torch.cat([top20, torch.zeros(n_tail, dtype=torch.float64)]).to(torch.float32)
    cand_one = torch.cat([top20, torch.tensor(cand_tail, dtype=torch.float64)]).to(torch.float32)
    for r in range(n_rows):
        gold_mat[r] = gold_one
        cand_mat[r] = cand_one

    gold_p = tmp_path / "gold_tail.f32"
    cand_p = tmp_path / "cand_tail.f32"
    ids_p = tmp_path / "ids_tail.txt"
    gold_mat.numpy().astype("<f4").tofile(gold_p)
    cand_mat.numpy().astype("<f4").tofile(cand_p)
    ids_p.write_text(" ".join(map(str, span)), encoding="utf-8")

    out_top20 = tmp_path / "top20.json"
    out_full = tmp_path / "full.json"
    base_args = [
        "--hf", str(ckpt), "--corpus", str(corpus),
        "--min-prefix", "4", "--stride", "2", "--max-positions", str(len(scored)),
        "--gold-rows", str(gold_p), "--gold-ids", str(ids_p), "--rows-a", str(cand_p),
        "--threads", "1",
    ]
    _run_main(base_args + ["--kld-mode", "top20-floor2", "--out", str(out_top20)], monkeypatch, capsys)
    _run_main(base_args + ["--kld-mode", "full-vocab-f64", "--out", str(out_full)], monkeypatch, capsys)

    d20 = json.loads(out_top20.read_text())
    dfull = json.loads(out_full.read_text())
    assert d20["summary"]["kl_method"] == "reference-top20-floor2"
    assert dfull["summary"]["kl_method"] == "full-vocab-f64"
    assert d20["summary"]["sides"]["a"]["mean_kld_vs_gold"] == pytest.approx(0.0, abs=1e-12)

    # Closed-form analytical full-vocab float64 KL on the float32-stored rows:
    lp_g = torch.log_softmax(gold_one.to(torch.float64), dim=-1)
    lp_c = torch.log_softmax(cand_one.to(torch.float64), dim=-1)
    want_kl = float((torch.exp(lp_g) * (lp_g - lp_c)).sum().item())
    assert want_kl > 5e-4
    assert dfull["summary"]["sides"]["a"]["mean_kld_vs_gold"] == pytest.approx(want_kl, rel=1e-12, abs=1e-14)

    # Precomputed --gold-rows + --emit-ref-manifest must omit reference provenance (no weights_sha256 eligibility).
    emitted_from_rows = tmp_path / "from_rows_manifest.json"
    _run_main([
        "--hf", str(ckpt), "--corpus", str(corpus),
        "--min-prefix", "4", "--stride", "2", "--max-positions", str(len(scored)),
        "--gold-rows", str(gold_p), "--gold-ids", str(ids_p),
        "--emit-ref-manifest", str(emitted_from_rows),
        "--threads", "1",
    ], monkeypatch, capsys)
    man_rows = json.loads(emitted_from_rows.read_text())
    assert man_rows["reference"] is None
    assert man_rows["logits"]["shape"] == [len(scored), V]
