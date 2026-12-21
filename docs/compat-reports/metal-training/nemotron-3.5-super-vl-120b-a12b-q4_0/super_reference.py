"""Generate Nemotron Super text logits one decoder block at a time on CPU.

Use a local snapshot of NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16.
The only model code is Transformers' NemotronHForCausalLM. A small
control compares both time step settings with an in-memory model.
"""
import argparse
import contextlib
import hashlib
import json
import re
import tempfile
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

REVISION = "fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe"
HASHES = {
    "config.json": "be121eafe4c174c8bc7204da2cd063baa0392c0adfd41dd82fc9e0bba5b0f9a0",
    "model.safetensors.index.json": "ce355e06784fc7e06d47e9c55d9a28125171fa18d1d1a9027ae50a5ea39dba2b",
    "tokenizer.json": "d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299",
}


def pinned(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} differs from revision {REVISION}")
    return data


def build(settings, device="meta"):
    settings = transformers.PreTrainedConfig._decode_special_floats(settings.copy())
    kind = settings.pop("model_type")
    config = transformers.AutoConfig.for_model(kind, **settings)
    with torch.device(device):
        model = transformers.AutoModelForCausalLM.from_config(
            config, dtype=torch.float32, attn_implementation="eager", experts_implementation="eager")
    assert type(model).__name__ == "NemotronHForCausalLM"
    return model.eval()


def modules(model):
    yield "model.embeddings", model.model.embeddings
    for i, block in enumerate(model.model.layers):
        yield f"model.layers.{i}", block
    yield "model.norm_f", model.model.norm_f
    yield "lm_head", model.lm_head


def entries(prefix, module):
    """Match the text namespace and pack experts in numeric order."""
    for key, tensor in module.state_dict().items():
        name = "language_model." + prefix.replace("model.", "backbone.", 1) + "." + key
        if key in ("mixer.experts.up_proj", "mixer.experts.down_proj"):
            base, proj = name.rsplit(".", 1)
            for expert in range(tensor.shape[0]):
                yield key, expert, f"{base}.{expert}.{proj}.weight"
        else:
            yield key, None, name


def destinations(prefix, module):
    state = module.state_dict()
    for key, expert, name in entries(prefix, module):
        yield name, state[key] if expert is None else state[key][expert]


def file_reader(root, index):
    @contextlib.contextmanager
    def read(names):
        files = sorted({index[name] for name in names})
        with contextlib.ExitStack() as stack:
            handles = {}
            for file in files:
                if Path(file).name != file:
                    raise ValueError(f"Expected a local shard filename, got {file}")
                handles[file] = stack.enter_context(safe_open(root / file, framework="pt", device="cpu"))
            yield lambda name: handles[index[name]].get_tensor(name)
    return read


@torch.no_grad()
def evaluate(model, ids, read):
    """Run the stock forward and the declared-limit forward on the same weights."""
    declared = tuple(model.config.time_step_limit)
    assert declared == (0.0, float("inf")) and model.config.time_step_min == 0.001
    alternate = None
    changed = 0

    def install(prefix, module):
        def load(layer, inputs):
            layer.to_empty(device="cpu")
            target = dict(destinations(prefix, layer))
            with read(target) as get:
                for name, dst in target.items():
                    src = get(name)
                    assert src.shape == dst.shape and dst.dtype == torch.float32
                    dst.copy_(src)

        def finish(layer, inputs, kwargs, out):
            nonlocal alternate, changed
            assert not kwargs.get("use_cache") and kwargs.get("past_key_values") is None
            if prefix == "model.embeddings":
                alternate = out
            else:
                assert alternate.shape == inputs[0].shape
                mixer = getattr(layer, "mixer", None)
                previous = getattr(mixer, "time_step_limit", None)
                if previous is not None:
                    assert tuple(previous) == (0.001, float("inf"))
                    mixer.time_step_limit = declared
                    changed += 1
                try:
                    # Direct forward avoids re-entering these hooks.
                    alternate = layer.forward(alternate, *inputs[1:], **kwargs)
                finally:
                    if previous is not None:
                        mixer.time_step_limit = previous
            assert torch.isfinite(out).all() and torch.isfinite(alternate).all()
            layer.to_empty(device="meta")

        module.register_forward_pre_hook(load)
        module.register_forward_hook(finish, with_kwargs=True)

    for prefix, module in modules(model):
        install(prefix, module)
    stock = model(ids, use_cache=False, logits_to_keep=0).logits
    assert changed == sum(hasattr(layer.mixer, "time_step_limit") for layer in model.model.layers) > 0
    return stock, alternate


@torch.no_grad()
def control(config):
    torch.manual_seed(377)
    settings = dict(config, hidden_size=64, mamba_num_heads=4, mamba_head_dim=16, n_groups=2,
                    ssm_state_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                    vocab_size=259, intermediate_size=128, moe_intermediate_size=48, moe_latent_size=32,
                    moe_shared_expert_intermediate_size=96, n_routed_experts=8, num_experts_per_tok=3,
                    layers_block_type=["mamba", "moe", "attention", "mamba", "moe"], chunk_size=16)
    full = build(settings, "cpu")
    values = {}
    for prefix, module in modules(full):
        for name, tensor in destinations(prefix, module):
            if name.endswith("mixer.dt_bias"):
                tensor.fill_(-10)
            if name.endswith("mixer.gate.weight"):
                tensor.normal_(0, 0.3)
            if "experts." in name or "latent_proj." in name:
                tensor.normal_(0, 0.04)
            if name.endswith("correction_bias"):
                tensor.normal_(0, 0.01)
            values[name] = tensor.bfloat16()
            tensor.copy_(values[name])
    ids = torch.randint(0, 259, (1, 91))
    # Interleave blocks across files to exercise the exact indexed reader.
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        index = {name: f"part-{i % 3}.safetensors" for i, name in enumerate(values)}
        for part in set(index.values()):
            save_file({name: t.contiguous() for name, t in values.items() if index[name] == part}, root / part)
        stock, alt = evaluate(build(settings), ids, file_reader(root, index))
    for expected in (stock, alt):
        got = full(ids, use_cache=False, logits_to_keep=0).logits
        assert got.contiguous().view(torch.int32).equal(expected.contiguous().view(torch.int32))
        for layer in full.model.layers:
            if hasattr(layer.mixer, "time_step_limit"):
                layer.mixer.time_step_limit = (0.0, float("inf"))
    assert not torch.equal(stock, alt)
    print("Both control forwards match every in-memory logit.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("tests/fixtures/gold-corpus-2k.txt"))
    parser.add_argument("--out", type=Path, help="new directory for IDs and raw float32 logits")
    args = parser.parse_args()
    if not __debug__ or transformers.__version__ != "5.16.1":
        parser.error("use Transformers 5.16.1 with Python assertions enabled")
    torch.set_num_threads(5)
    torch.set_float32_matmul_precision("highest")
    config = json.loads(pinned(args.snapshot, "config.json"))["llm_config"]
    control(config)
    model = build(config)
    index = json.loads(pinned(args.snapshot, "model.safetensors.index.json"))["weight_map"]
    keys = [name for prefix, module in modules(model) for _, _, name in entries(prefix, module)]
    text = {key for key in index if key.startswith(("language_model.backbone.", "language_model.lm_head."))}
    assert set(keys) == text and len(keys) == len(text) == 41643
    tokenizer = Tokenizer.from_str(pinned(args.snapshot, "tokenizer.json").decode())
    ids = tokenizer.encode(args.corpus.read_text(encoding="utf-8"), add_special_tokens=False).ids[:4510]
    assert len(ids) == 4510 and len(model.model.layers) == 88
    print(len(keys), "text tensors and", len(ids), "input IDs")
    if args.out:
        expected = json.loads(Path(__file__).with_name("text-shards.json").read_text())
        assert set(expected) == {index[name] for name in keys}
        for shard, digest in sorted(expected.items()):
            assert re.fullmatch(r"model-\d{5}-of-00063\.safetensors", shard)
            with (args.snapshot / shard).open("rb") as src:
                actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"{shard} differs from revision {REVISION}")
        args.out.mkdir()
        (args.out / "gold.ids").write_text(" ".join(map(str, ids)))
        rows = evaluate(model, torch.tensor([ids]), file_reader(args.snapshot, index))
        for name, logits in zip(("stock", "declared"), rows):
            assert logits.shape == (1, len(ids), 131072) and logits.dtype == torch.float32
            logits[0].numpy().astype("<f4", copy=False).tofile(args.out / f"{name}.f32")


if __name__ == "__main__":
    main()
