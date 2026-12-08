#!/usr/bin/env python3
"""Memory-bounded CPU float32 reference for the pinned Qwen4 MoE model."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import resource
import sys
import tempfile
import time

import safetensors
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
import transformers
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen


TRANSFORMERS_VERSION = "5.27.0"
TRANSFORMERS_COMMIT = "dbe0f7546e32e2dc3fdc19123b303289908d2e90"
TRANSFORMERS_WHEEL_SHA256 = "ce1887eb0c67d2d2a9fb7638c3f979a4b0619845ac9343a88a0c3bf7068d3b84"


class ShardedEmbedding(nn.Embedding):
    """Keep Engram's checkpoint rows on disk until the publisher selects them."""

    def __init__(self, source, shards, original):
        super().__init__(original.num_embeddings, original.embedding_dim, device="meta", dtype=torch.float32)
        self.source = source
        self.shards = shards
        self.starts = [0]
        for shard in shards:
            rows, width = source.slice(shard).get_shape()
            if width != original.embedding_dim:
                raise ValueError(f"{shard}: expected width {original.embedding_dim}, got {width}")
            self.starts.append(self.starts[-1] + rows)
        if self.starts[-1] != original.num_embeddings:
            raise ValueError(f"Engram: expected {original.num_embeddings} rows, got {self.starts[-1]}")

    def forward(self, indices):
        unique, inverse = torch.unique(indices.flatten(), sorted=True, return_inverse=True)
        ids = unique.tolist()
        if ids and (ids[0] < 0 or ids[-1] >= self.starts[-1]):
            raise IndexError("Engram row outside its checkpoint table")
        # Sorted IDs give one contiguous compact buffer per backing shard.
        rows = torch.empty((len(ids), self.embedding_dim), dtype=torch.float32)
        begin = 0
        while begin < len(ids):
            shard = bisect_right(self.starts, ids[begin]) - 1
            end = bisect_right(ids, self.starts[shard + 1] - 1, lo=begin)
            weight = self.source.tensor(self.shards[shard])
            if weight.dtype != torch.bfloat16:
                raise ValueError(f"{self.shards[shard]}: expected BF16 Engram")
            rows[begin:end] = weight.index_select(0, unique[begin:end] - self.starts[shard])
            del weight
            begin = end
        # The same embedding operation, on the exact selected rows, in the original order.
        return nn.functional.embedding(inverse.reshape(indices.shape), rows)


class Checkpoint:
    def __init__(self, directory, stack):
        self.directory = directory
        self.index = directory / "model.safetensors.index.json"
        self.keys = json.loads(self.index.read_text())["weight_map"]
        self.stack = stack
        self.files = {}

    def store(self, name):
        path = self.keys[name]
        if path not in self.files:
            self.files[path] = self.stack.enter_context(
                safe_open(self.directory / path, framework="pt", device="cpu")
            )
        return self.files[path]

    def tensor(self, name):
        return self.store(name).get_tensor(name)

    def slice(self, name):
        return self.store(name).get_slice(name)

    def stored_name(self, name):
        if name in self.keys:
            return name
        return name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name

    def embedding(self, name, original):
        stored = self.stored_name(name + ".weight")
        if stored in self.keys:
            shards = [stored]
        else:
            stem = stored.removesuffix(".weight")
            shards = sorted(
                (key for key in self.keys if key.startswith(stem + ".shard_") and key.endswith(".weight")),
                key=lambda key: int(key.removeprefix(stem + ".shard_").removesuffix(".weight")),
            )
            expected = [f"{stem}.shard_{i}.weight" for i in range(len(shards))]
            if not shards or shards != expected:
                raise ValueError(f"{stem}: missing or non-contiguous Engram shards")
        return ShardedEmbedding(self, shards, original)


def build_streamed(config, checkpoint):
    """Attach weight-residency hooks to the publisher's CPU/eager model."""
    with torch.device("meta"):
        model = qwen.Qwen4MoeForCausalLM(config).eval()
    # RoPE owns non-persistent, initialized constants, so build it on the CPU.
    model.model.rotary_emb = qwen.Qwen4MoeTextRotaryEmbedding(config)
    for path, module in list(model.named_modules()):
        if isinstance(module, qwen.Qwen4MoeTextNGramEmbedding):
            module.ngram_embedding = checkpoint.embedding(path + ".ngram_embedding", module.ngram_embedding)

    def attach(module, parameters):
        def load(_module, _input):
            for owner, name, _, stored in parameters:
                value = checkpoint.tensor(stored)
                if value.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError(f"{stored}: expected BF16 or float32 weights")
                owner._parameters[name] = nn.Parameter(value.float(), requires_grad=False)

        def unload(_module, _input, _output):
            for owner, name, meta, _ in parameters:
                owner._parameters[name] = meta

        module.register_forward_pre_hook(load)
        module.register_forward_hook(unload, always_call=True)

    # The publisher reads these child weights directly inside the parent forward.
    # The corresponding upstream methods use force_accelerate_hooks("conv1d").
    direct_readers = {
        module.conv1d: module
        for module in model.modules()
        if isinstance(module, (qwen.Qwen4MoeTextPLELayer, qwen.Qwen4MoeTextGatedDeltaNet))
    }
    parameters_by_scope = {}
    for path, module in model.named_modules():
        if isinstance(module, ShardedEmbedding):
            continue
        for name, value in module.named_parameters(recurse=False):
            key = f"{path}.{name}" if path else name
            stored = checkpoint.stored_name(key)
            if stored not in checkpoint.keys or tuple(checkpoint.slice(stored).get_shape()) != tuple(value.shape):
                raise ValueError(f"{stored}: missing parameter or mismatched shape")
            scope = direct_readers.get(module, module)
            parameters_by_scope.setdefault(scope, []).append((module, name, value, stored))
        for name, value in module.named_buffers(recurse=False):
            if not value.is_meta:
                continue
            stored = checkpoint.stored_name(f"{path}.{name}")
            if stored not in checkpoint.keys:
                raise ValueError(f"{stored}: missing initialized buffer")
            source = checkpoint.tensor(stored)
            module._buffers[name] = source.float() if source.is_floating_point() else source
    for module, parameters in parameters_by_scope.items():
        attach(module, parameters)
    return model


def eager_config(config):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


class Traces:
    def __init__(self, model, directory, stack):
        self.layers = {"selected-groups": [], "routed-experts": []}
        config = model.config

        def write(dtype, handle, values):
            handle.write(values.contiguous().numpy().astype(dtype, copy=False).tobytes())

        def indexer_hook(handle):
            def record(_module, _inputs, physical):
                # This reader uses one unpadded sequence. The tail follows the budgeted groups.
                positions = physical[..., :config.indexer_budget:config.indexer_compress_ratio]
                groups = torch.where(positions < 0, -1, positions // config.indexer_compress_ratio)
                write("<i4", handle, groups)
            return record

        def router_hook(handle):
            def record(_module, _inputs, output):
                write("<i4", handle, output[2])
            return record

        for layer_id, layer in enumerate(model.model.layers):
            router = stack.enter_context((directory / f"experts-{layer_id:02}.i32").open("xb"))
            stack.callback(layer.mlp.gate.register_forward_hook(router_hook(router)).remove)
            self.layers["routed-experts"].append(layer_id)
            if config.layer_types[layer_id] == "indexed_attention":
                indexer = stack.enter_context((directory / f"groups-{layer_id:02}.i32").open("xb"))
                stack.callback(layer.self_attn.indexer.register_forward_hook(indexer_hook(indexer)).remove)
                self.layers["selected-groups"].append(layer_id)


@torch.inference_mode()
def logits_chunks(model, ids, chunk_length):
    """Let the publisher carry the cache across bounded input chunks."""
    cache = None
    for chunk in ids.split(chunk_length, dim=1):
        result = model(input_ids=chunk, cache=cache, use_cache=True)
        cache = result.cache
        logits = result.logits[0].float()
        if not logits.isfinite().all():
            raise ValueError("publisher forward returned non-finite logits")
        yield logits


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def linux_measurements():
    if sys.platform != "linux":
        return {}
    measurements = {}
    try:
        rows = (line.split() for line in Path("/proc/self/io").read_text().splitlines())
        measurements["io_bytes"] = {key.rstrip(":"): int(value) for key, value in rows}
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                cgroup = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                measurements["cgroup_peak_bytes"] = int((cgroup / "memory.peak").read_text())
                measurements["cgroup_limit_bytes"] = (cgroup / "memory.max").read_text().strip()
                break
    except (OSError, ValueError):
        pass
    return measurements


def run_reference(args):
    config_path = args.checkpoint / "config.json"
    config = eager_config(qwen.Qwen4MoeTextConfig.from_dict(json.loads(config_path.read_text())["text_config"]))
    data = json.loads(args.tokens.read_text())
    if not isinstance(data, list) or not data or any(type(i) is not int or not 0 <= i < config.vocab_size for i in data):
        raise ValueError("tokens must be a non-empty JSON list of in-vocabulary token IDs")
    if len(data) > config.max_position_embeddings:
        raise ValueError("input exceeds the publisher's configured context length")
    if not 0 < args.top_k < config.vocab_size:
        raise ValueError("top-k must be between zero and the vocabulary size")
    args.out.mkdir()
    start = time.monotonic()
    with ExitStack() as stack:
        checkpoint = Checkpoint(args.checkpoint, stack)
        model = build_streamed(config, checkpoint)
        traces = Traces(model, args.out, stack)
        full = stack.enter_context((args.out / "logits.f32").open("xb")) if args.full_rows else None
        top_ids = stack.enter_context((args.out / "top-ids.i32").open("xb"))
        top_logprobs = stack.enter_context((args.out / "top-logprobs.f32").open("xb"))
        tail_logmass = stack.enter_context((args.out / "tail-logmass.f32").open("xb"))
        for logits in logits_chunks(model, torch.tensor([data]), args.chunk_length):
            if full:
                full.write(logits.contiguous().numpy().astype("<f4", copy=False).tobytes())
            logprobs = logits.log_softmax(-1)
            order = logprobs.argsort(dim=-1, descending=True, stable=True)[:, :args.top_k]
            top = logprobs.gather(-1, order)
            tail = logprobs.scatter_(-1, order, -torch.inf).logsumexp(-1)
            top_ids.write(order.numpy().astype("<i4", copy=False).tobytes())
            top_logprobs.write(top.numpy().astype("<f4", copy=False).tobytes())
            tail_logmass.write(tail.numpy().astype("<f4", copy=False).tobytes())
    sidecar = {
        "schema": "xyntetik.qwen4-reference.v1",
        "checkpoint_revision": args.revision,
        "checkpoint_manifest_sha256": args.weight_manifest_sha256,
        "checkpoint_index_sha256": sha256(checkpoint.index),
        "config_sha256": sha256(config_path),
        "input_sha256": sha256(args.tokens),
        "tokenizer_revision": args.tokenizer_revision or args.revision,
        "template_revision": args.template_revision or args.revision,
        "script_sha256": sha256(Path(__file__)),
        "torch_version": torch.__version__,
        "safetensors_version": safetensors.__version__,
        "transformers_version": transformers.__version__,
        "transformers_commit": TRANSFORMERS_COMMIT,
        "transformers_wheel_sha256": TRANSFORMERS_WHEEL_SHA256,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "argv": sys.argv,
        "threads": args.threads,
        "chunk_length": args.chunk_length,
        "positions": len(data),
        "vocab_size": config.vocab_size,
        "top_k": args.top_k,
        "selected_groups_per_row": config.indexer_budget // config.indexer_compress_ratio,
        "experts_per_row": config.num_experts_per_tok,
        "trace_layers": traces.layers,
        "byte_order": "little",
        "engine": "publisher CPU float32 eager",
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        **linux_measurements(),
        "elapsed_seconds": time.monotonic() - start,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(args.out.iterdir())},
    }
    (args.out / "reference.json").write_text(json.dumps(sidecar, indent=2) + "\n")


def tiny_config():
    return eager_config(qwen.Qwen4MoeTextConfig(
        vocab_size=64, hidden_size=32, num_hidden_layers=2,
        layer_types=["linear_attention", "indexed_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 0]},
        hc_count=2, hc_lowrank=8, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8,
        indexer_budget=8, indexer_compress_ratio=4,
        bos_token_id=1, eos_token_id=2, ple_layer_ids=[1], ple_embed_dim=32,
        ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=8, split_ngram_parts=2,
    ))


@torch.inference_mode()
def self_test():
    config = tiny_config()
    torch.manual_seed(20261208)
    source = qwen.Qwen4MoeForCausalLM(config).eval().to(torch.bfloat16)
    state = source.state_dict()
    # Exercise numbered, uneven shards in the real publisher's namespace.
    table_key = next(k for k in state if k.endswith("ngram_embedding.weight"))
    table = state.pop(table_key)
    table_key = table_key.replace("model.", "model.language_model.", 1)
    state = {
        key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value
        for key, value in state.items()
    }
    weight_map = {}
    with tempfile.TemporaryDirectory(prefix="qwen4-reference-") as tmp, ExitStack() as stack:
        root = Path(tmp)
        for shard, rows in enumerate((table[:27], table[27:])):
            key = table_key.removesuffix(".weight") + f".shard_{shard}.weight"
            file = f"engram-{shard}.safetensors"
            save_file({key: rows.contiguous()}, root / file)
            weight_map[key] = file
        save_file({key: value.contiguous().clone() for key, value in state.items()}, root / "trunk.safetensors")
        weight_map.update({key: "trunk.safetensors" for key in state})
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        direct = qwen.Qwen4MoeForCausalLM(config).eval()
        direct.load_state_dict(source.state_dict())
        streamed = build_streamed(config, Checkpoint(root, stack))
        ids = torch.tensor([[1, 8, 16, 11, 9, 6, 8, 12, 14, 17, 26, 34, 3, 29, 2, 9, 14]])
        for size in (ids.size(1), 5):
            direct_traces = root / f"direct-{size}"
            streamed_traces = root / f"streamed-{size}"
            direct_traces.mkdir()
            streamed_traces.mkdir()
            with ExitStack() as trace_stack:
                Traces(direct, direct_traces, trace_stack)
                Traces(streamed, streamed_traces, trace_stack)
                expected = torch.cat(list(logits_chunks(direct, ids, size)))
                actual = torch.cat(list(logits_chunks(streamed, ids, size)))
            if not torch.equal(expected.view(torch.int32), actual.view(torch.int32)):
                raise RuntimeError(f"float32 row bytes differ at chunk length {size}")
            for path in direct_traces.iterdir():
                if path.read_bytes() != (streamed_traces / path.name).read_bytes():
                    raise RuntimeError(f"{path.name} differs at chunk length {size}")
            groups = config.indexer_budget // config.indexer_compress_ratio
            reached = ids.size(1) // config.indexer_compress_ratio
            observed = torch.from_file(str(streamed_traces / "groups-01.i32"),
                                       size=ids.size(1) * groups, dtype=torch.int32)
            if reached <= groups or not (observed[-groups:] >= 0).all():
                raise RuntimeError("tiny fixture did not exercise selection beyond the sparse budget")
    print("tiny Qwen4: publisher and mapped reference logits are bit-identical past the sparse budget")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--revision", help="pinned checkpoint revision")
    parser.add_argument("--weight-manifest-sha256", help="SHA-256 of the checkpoint's verified weight manifest")
    parser.add_argument("--tokenizer-revision", help="tokenizer revision if different from the checkpoint")
    parser.add_argument("--template-revision", help="rendering revision if different from the checkpoint")
    parser.add_argument("--tokens", type=Path, help="JSON token IDs from the pinned publisher tokenizer")
    parser.add_argument("--out", type=Path, help="new directory for rows, traces and sidecar")
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--chunk-length", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--full-rows", action="store_true", help="also export dense logits for a comparison")
    args = parser.parse_args()
    if transformers.__version__ != TRANSFORMERS_VERSION:
        parser.error(f"requires Transformers {TRANSFORMERS_VERSION}, got {transformers.__version__}")
    if not 1 <= args.threads <= 16 or args.chunk_length <= 0:
        parser.error("threads must be 1–16 and chunk-length must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.self_test:
        self_test()
    else:
        if not all((args.checkpoint, args.revision, args.weight_manifest_sha256, args.tokens, args.out)):
            parser.error("a reference run requires checkpoint, revision, weight manifest, tokens and out")
        if not re.fullmatch(r"[a-f0-9]{64}", args.weight_manifest_sha256):
            parser.error("weight-manifest-sha256 must be a lowercase SHA-256 digest")
        run_reference(args)


if __name__ == "__main__":
    main()
