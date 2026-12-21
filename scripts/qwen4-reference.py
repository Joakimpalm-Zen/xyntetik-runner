#!/usr/bin/env python3
"""Stream a CPU float32 reference for Qwen4-35B-A3B and Qwen3.8-Flash-Next.

The checkpoint's model_type selects the pinned Transformers module, qwen4_moe
for Qwen4-35B-A3B or qwen4_exp for Flash Next. The self-test compares the
module definitions and checks each streamed forward against its stock model."""

import argparse
from bisect import bisect_right
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
import hashlib
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from unittest.mock import patch

import safetensors
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
import transformers
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
from transformers.models.qwen4_exp import modeling_qwen4_exp
from transformers.models.qwen4_moe import modeling_qwen4_moe


TRANSFORMERS_VERSION = "5.27.0"
TRANSFORMERS_COMMIT = "dbe0f7546e32e2dc3fdc19123b303289908d2e90"
TRANSFORMERS_WHEEL_SHA256 = "ce1887eb0c67d2d2a9fb7638c3f979a4b0619845ac9343a88a0c3bf7068d3b84"


class Family:
    """A publisher model family of the pinned library: its generated module and class-name prefix, so qwen.TextConfig
    is Qwen4MoeTextConfig or Qwen4ExpTextConfig; module-level names (select_topk_indices) resolve on the module."""

    def __init__(self, model_type, module, prefix):
        self.model_type = model_type
        self.module = module
        self.prefix = prefix

    def __getattr__(self, name):
        module, prefix = self.__dict__["module"], self.__dict__["prefix"]
        return getattr(module, prefix + name) if hasattr(module, prefix + name) else getattr(module, name)


FAMILIES = {
    "qwen4_moe": Family("qwen4_moe", modeling_qwen4_moe, "Qwen4Moe"),
    "qwen4_exp": Family("qwen4_exp", modeling_qwen4_exp, "Qwen4Exp"),
}
qwen = FAMILIES["qwen4_moe"]   # the family in use: select_family


def select_family(model_type):
    global qwen
    if model_type not in FAMILIES:
        raise ValueError(f"model_type {model_type!r} is none of the pinned Qwen4 families {sorted(FAMILIES)}")
    qwen = FAMILIES[model_type]
    return qwen


def checked_families():
    """The two generated modules' top-level definitions, docstrings aside and the class prefix normalised, are the
    same but for PreTrainedModel (qwen4_moe also ignores the mtp.* keys on load, which this driver never loads): a
    later pin where they part needs its own review before either family's rows are compared."""
    import ast

    def definitions(family):
        source = Path(family.module.__file__).read_text()
        source = source.replace(family.prefix, "Qwen4X").replace(family.model_type, "qwen4_x")
        out = {}
        for node in ast.parse(source).body:
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and inner.body
                        and isinstance(inner.body[0], ast.Expr) and isinstance(inner.body[0].value, ast.Constant)
                        and isinstance(inner.body[0].value.value, str)):
                    inner.body = inner.body[1:] or [ast.Pass()]
            out[node.name] = ast.dump(node)
        return out
    a, b = (definitions(FAMILIES[name]) for name in ("qwen4_exp", "qwen4_moe"))
    differing = sorted(name for name in a.keys() | b.keys() if a.get(name) != b.get(name))
    if differing != ["Qwen4XPreTrainedModel"]:
        raise RuntimeError(f"the pinned Qwen4 family modules part beyond PreTrainedModel: {differing}")
    print(f"qwen4_exp and qwen4_moe modules: {len(a)} definitions, the same but for PreTrainedModel")


class TensorHashes:
    """Audit the bytes handed to the publisher, using the original checkpoint keys."""

    def __init__(self):
        self.bindings = {}
        self.records = {}

    def bind(self, stored, target, role):
        if stored in self.bindings:
            raise ValueError(f"{stored}: mapped to more than one target")
        self.bindings[stored] = (target, role)

    def record(self, stored, tensor):
        if stored not in self.records:
            target, role = self.bindings[stored]
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            self.records[stored] = {
                "target": target,
                "role": role,
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "shape": list(tensor.shape),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

    def finish(self, checkpoint, out):
        missing = self.bindings.keys() - self.records.keys()
        if missing:
            raise ValueError(f"mapped checkpoint keys were never materialized: {sorted(missing)}")
        outside = {"vision": [], "mtp": [], "other": []}
        for key in sorted(checkpoint.keys.keys() - self.bindings.keys()):
            group = "vision" if key.startswith("model.visual.") else "mtp" if key.startswith("mtp.") else "other"
            outside[group].append(key)
        (out / "tensor-hashes.json").write_text(json.dumps({
            "byte_order": "little",
            "description": "First materialization per checkpoint key. Engram records represent its full backing shards.",
            "tensors": self.records,
            "outside_text_forward": outside,
        }, indent=2, sort_keys=True) + "\n")
        if outside["other"]:
            raise ValueError(f"unexpected keys in the text checkpoint: {outside['other']}")


class ShardedEmbedding(nn.Embedding):
    """Keep Engram's checkpoint rows on disk until the publisher selects them."""

    def __init__(self, source, shards, original, dtype):
        if (original.padding_idx is not None or original.max_norm is not None
                or original.scale_grad_by_freq or original.sparse):
            raise ValueError("Engram embedding must be a plain lookup")
        super().__init__(original.num_embeddings, original.embedding_dim, device="meta", dtype=dtype)
        self.source = source
        self.shards = shards
        self.starts = [0]
        for shard in shards:
            rows, width = source.shape(shard)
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
        rows = torch.empty((len(ids), self.embedding_dim), dtype=self.weight.dtype)
        begin = 0
        while begin < len(ids):
            shard = bisect_right(self.starts, ids[begin]) - 1
            end = bisect_right(ids, self.starts[shard + 1] - 1, lo=begin)
            with self.source.mapped_tensor(self.shards[shard]) as weight:
                if weight.dtype != torch.bfloat16:
                    raise ValueError(f"{self.shards[shard]}: expected BF16 Engram")
                rows[begin:end] = weight.index_select(0, unique[begin:end] - self.starts[shard])
                del weight
            begin = end
        # The same embedding operation, on the exact selected rows, in the original order.
        return nn.functional.embedding(inverse.reshape(indices.shape), rows)


class Checkpoint:
    def __init__(self, directory):
        self.directory = directory
        self.index = directory / "model.safetensors.index.json"
        self.keys = json.loads(self.index.read_text())["weight_map"]

    @contextmanager
    def mapped_tensor(self, name):
        """Copy what is needed and release the mapped tensor before leaving."""
        path = self.directory / self.keys[name]
        with path.open("rb") as file:
            try:
                with safe_open(path, framework="pt", device="cpu") as store:
                    yield store.get_tensor(name)
            finally:
                # Close the mapping first. DONTNEED can then drop the clean
                # pages read for this tensor, including the kernel's read-ahead.
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def shape(self, name):
        with safe_open(self.directory / self.keys[name], framework="pt", device="cpu") as store:
            return store.get_slice(name).get_shape()

    def stored_name(self, name):
        if name in self.keys:
            return name
        return name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name

    def embedding(self, name, original, dtype, audit):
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
        table = ShardedEmbedding(self, shards, original, dtype)
        if audit is not None:
            for shard in shards:
                audit.bind(shard, name + ".weight", "engram_backing_shard")
                with self.mapped_tensor(shard) as source:
                    value = source.to(dtype, copy=True)
                    del source
                audit.record(shard, value)
                del value
        return table


def build_streamed(config, checkpoint, dtype=torch.float32, audit=None):
    """Attach weight-residency hooks to the publisher's CPU/eager model."""
    with torch.device("meta"):
        model = qwen.ForCausalLM(config).eval()
    # RoPE owns non-persistent, initialized constants, so build it on the CPU.
    model.model.rotary_emb = qwen.TextRotaryEmbedding(config)
    for path, module in list(model.named_modules()):
        if isinstance(module, qwen.TextNGramEmbedding):
            module.ngram_embedding = checkpoint.embedding(
                path + ".ngram_embedding", module.ngram_embedding, dtype, audit
            )

    def attach(module, parameters):
        def load(_module, _input):
            for owner, name, _, stored in parameters:
                with checkpoint.mapped_tensor(stored) as source:
                    if source.dtype not in (torch.float32, torch.bfloat16):
                        raise ValueError(f"{stored}: expected BF16 or float32 weights")
                    value = source.to(dtype, copy=True)
                    del source
                owner._parameters[name] = nn.Parameter(value, requires_grad=False)
                if audit is not None:
                    audit.record(stored, owner._parameters[name])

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
        if isinstance(module, (qwen.TextPLELayer, qwen.TextGatedDeltaNet))
    }
    parameters_by_scope = {}
    for path, module in model.named_modules():
        if isinstance(module, ShardedEmbedding):
            continue
        for name, value in module.named_parameters(recurse=False):
            key = f"{path}.{name}" if path else name
            stored = checkpoint.stored_name(key)
            if stored not in checkpoint.keys or tuple(checkpoint.shape(stored)) != tuple(value.shape):
                raise ValueError(f"{stored}: missing parameter or mismatched shape")
            scope = direct_readers.get(module, module)
            parameters_by_scope.setdefault(scope, []).append((module, name, value, stored))
            if audit is not None:
                audit.bind(stored, key, "parameter")
        for name, value in module.named_buffers(recurse=False):
            if not value.is_meta:
                continue
            key = f"{path}.{name}"
            stored = checkpoint.stored_name(key)
            if stored not in checkpoint.keys:
                raise ValueError(f"{stored}: missing initialized buffer")
            with checkpoint.mapped_tensor(stored) as source:
                module._buffers[name] = source.to(dtype if source.is_floating_point() else source.dtype, copy=True)
                del source
            if audit is not None:
                audit.bind(stored, key, "buffer")
                audit.record(stored, module._buffers[name])
    for module, parameters in parameters_by_scope.items():
        attach(module, parameters)
    return model


def plan(directory):
    """From config.json and model.safetensors.index.json alone (no weights): every parameter, buffer and Engram table
    of the family's text forward bound to a stored key, every key it leaves out vision's or the MTP head's, and the
    files each module streams from -- the active shard set per layer, for a targeted fetch. The index carries no
    shapes; the run checks those against the shards."""
    stored = json.loads((directory / "config.json").read_text())
    select_family(stored.get("model_type"))
    if stored["text_config"].get("model_type") != qwen.model_type + "_text":
        raise ValueError(f"text_config is not {qwen.model_type}_text")
    config = eager_config(qwen.TextConfig.from_dict(stored["text_config"]))
    checkpoint = Checkpoint(directory)
    with torch.device("meta"):
        model = qwen.ForCausalLM(config).eval()
    model.model.rotary_emb = qwen.TextRotaryEmbedding(config)
    tables = {}
    for path, module in model.named_modules():
        if isinstance(module, qwen.TextNGramEmbedding):
            stem = checkpoint.stored_name(path + ".ngram_embedding.weight").removesuffix(".weight")
            shards = sorted((key for key in checkpoint.keys if key.startswith(stem + ".shard_")),
                            key=lambda key: int(key.removeprefix(stem + ".shard_").removesuffix(".weight")))
            if not shards or shards != [f"{stem}.shard_{i}.weight" for i in range(len(shards))]:
                raise ValueError(f"{stem}: missing or non-contiguous Engram shards")
            tables[path + ".ngram_embedding"] = shards

    def scope(path):
        parts = path.split(".")
        return ".".join(parts[:3]) if parts[:2] == ["model", "layers"] else ".".join(parts[:2]) if parts[0] == "model" else parts[0]
    bound, files = set(), {}
    for path, module in model.named_modules():
        if path in tables:
            bound.update(tables[path])
            files.setdefault(scope(path) + " (Engram)", set()).update(checkpoint.keys[key] for key in tables[path])
            continue
        named = [(name, value) for name, value in module.named_parameters(recurse=False)]
        named += [(name, value) for name, value in module.named_buffers(recurse=False) if value.is_meta]
        for name, _ in named:
            key = checkpoint.stored_name(f"{path}.{name}" if path else name)
            if key not in checkpoint.keys:
                raise ValueError(f"{key}: the text forward reads it and the index has no such key")
            bound.add(key)
            files.setdefault(scope(path), set()).add(checkpoint.keys[key])
    outside = {"vision": [], "mtp": [], "other": []}
    for key in sorted(checkpoint.keys.keys() - bound):
        outside["vision" if key.startswith("model.visual.") else "mtp" if key.startswith("mtp.") else "other"].append(key)
    if outside["other"]:
        raise ValueError(f"index keys outside the text forward, the vision tower and the MTP head: {outside['other']}")
    return {
        "family": qwen.model_type,
        "model_class": type(model).__name__,
        "text_keys": len(bound),
        "engram_tables": {path: len(shards) for path, shards in tables.items()},
        "outside_text_forward": {group: len(keys) for group, keys in outside.items()},
        "files_per_module": {name: sorted(names) for name, names in files.items()},
        "text_files": sorted({file for names in files.values() for file in names}),
    }


def eager_config(config):
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return config


def checked_dispatch(model):
    # Transformers v5.27.0, modeling_qwen4_moe.py:1472/1860 (modeling_qwen4_exp.py: the same definitions) and
    # integrations/moe.py:780.
    # Query the same registries with the same per-module settings as the publisher.
    if getattr(model, "_use_kernels", False):
        raise ValueError("the reference uses the publisher's PyTorch fallbacks without Hub kernels")
    attention = set()
    experts = set()
    for module in model.modules():
        if isinstance(module, (qwen.TextAttention, qwen.VisionAttention)):
            name = module.config._attn_implementation
            selected = qwen.ALL_ATTENTION_FUNCTIONS.get_interface(name, qwen.eager_attention_forward)
            if name != "eager" or selected is not qwen.eager_attention_forward:
                raise ValueError(f"attention dispatcher selected {name!r}, expected eager")
            attention.add(name)
        if isinstance(module, qwen.TextExperts):
            name = module.config._experts_implementation
            original = module.forward.__wrapped__
            if name != "eager" or ALL_EXPERTS_FUNCTIONS.get_interface(name, original) is not original:
                raise ValueError(f"expert dispatcher selected {name!r}, expected eager")
            experts.add(name)
    if attention != {"eager"} or experts != {"eager"}:
        raise ValueError(f"expected both eager attention and eager experts in the {qwen.model_type} model")
    return {"attention": "eager", "experts": "eager"}


def checked_pytorch_fallbacks():
    # These are the original-package candidates of the pinned upstream fallback wrappers.
    for package, module in (("causal-conv1d", "causal_conv1d"), ("flash-linear-attention", "fla")):
        try:
            distribution(package)
        except PackageNotFoundError:
            if find_spec(module) is None:
                continue
        raise ValueError(f"{package} must be absent for the reference PyTorch arithmetic")
    return {
        "causal_conv1d": "publisher reference PyTorch",
        "chunk_gated_delta_rule": "publisher reference PyTorch",
        "recurrent_gated_delta_rule": "publisher reference PyTorch",
    }


def compared_environment(lock):
    if lock is None:
        return {"purpose": "smoke", "lock_sha256": None}
    prefix = Path(sys.prefix).resolve()
    transient = (Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve())
    if any(prefix.is_relative_to(path) for path in transient):
        raise ValueError("compared rows require a durable environment built from the reference lock")
    for module in (torch, transformers, safetensors):
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            raise ValueError(f"{module.__name__} is outside the locked environment {prefix}")
    if torch.backends.cpu.get_cpu_capability() != "AVX2" or torch.get_num_threads() != 8:
        raise ValueError("compared rows require the AVX2 path and 8 threads")
    return {"purpose": "compared", "prefix": str(prefix), "lock_sha256": sha256(lock)}


def text_trunk(model):
    if isinstance(model, qwen.ForConditionalGeneration):
        return model.model.language_model
    return model.model


def cutoff_gap_and_kept(scores, kept):
    """Gap and last kept score, NaN where no eligible candidate was dropped."""
    if scores.size(-1) <= kept:
        missing = torch.full(scores.shape[:-1], torch.nan, dtype=torch.float32)
        return missing, missing
    boundary = scores.topk(kept + 1, dim=-1).values[..., -2:].float()
    last_kept, first_dropped = boundary.unbind(-1)
    missing = ~first_dropped.isfinite()
    return (last_kept - first_dropped).masked_fill(missing, torch.nan), last_kept.masked_fill(missing, torch.nan)


class Traces:
    def __init__(self, model, directory, stack):
        self.layers = {"selected-groups": [], "routed-experts": []}
        trunk = text_trunk(model)
        config = trunk.config

        def write(dtype, handle, values):
            handle.write(values.contiguous().numpy().astype(dtype, copy=False).tobytes())

        def indexer_hook(handle):
            def record(_module, _inputs, physical):
                # This reader uses one unpadded sequence. The tail follows the budgeted groups.
                ratio = config.indexer_compress_ratio
                budget = config.indexer_budget
                if (physical.dtype not in (torch.int32, torch.int64) or physical.ndim != 3
                        or physical.shape[0] != 1 or physical.shape[-1] != budget + ratio - 1):
                    raise ValueError("indexer returned an unexpected selection layout")
                members = physical[..., :budget].unflatten(-1, (budget // ratio, ratio))
                starts = members[..., 0]
                valid = starts >= 0
                successors = starts.unsqueeze(-1) + torch.arange(ratio)
                expected = torch.where(valid.unsqueeze(-1), successors, -1)
                if (starts[valid].remainder(ratio) != 0).any() or not torch.equal(members, expected):
                    raise ValueError("indexer returned an unaligned group or non-consecutive members")
                groups = torch.where(valid, starts // ratio, -1)
                write("<i4", handle, groups)
            return record

        def capture_group_gap(forward, gap_handle, kept_handle):
            @wraps(forward)
            def record(*args, **kwargs):
                select = qwen.module.select_topk_indices
                calls = 0

                def capture(scores, budget, *select_args, **select_kwargs):
                    nonlocal calls
                    chosen = select(scores, budget, *select_args, **select_kwargs)
                    # The pinned caller already masks incomplete and future groups.
                    gap, kept = cutoff_gap_and_kept(scores, budget)
                    write("<f4", gap_handle, gap)
                    write("<f4", kept_handle, kept)
                    calls += 1
                    return chosen

                with patch.object(qwen.module, "select_topk_indices", capture):
                    result = forward(*args, **kwargs)
                if calls != 1:
                    raise ValueError(f"indexer called the group selector {calls} times")
                return result
            return record

        def router_hook(handle, gap_handle):
            def record(_module, inputs, output):
                logits = output[0]
                ids = output[2]
                if (logits.shape != (inputs[0].shape[0], config.num_experts)
                        or ids.dtype not in (torch.int32, torch.int64)
                        or ids.shape != (inputs[0].shape[0], config.num_experts_per_tok)
                        or (ids < 0).any() or (ids >= config.num_experts).any()):
                    raise ValueError("router returned an invalid logit or expert ID layout")
                write("<i4", handle, ids)
                gap, _ = cutoff_gap_and_kept(logits, config.num_experts_per_tok)
                write("<f4", gap_handle, gap)
            return record

        for layer_id, layer in enumerate(trunk.layers):
            router = stack.enter_context((directory / f"experts-{layer_id:02}.i32").open("xb"))
            router_gap = stack.enter_context((directory / f"expert-gap-{layer_id:02}.f32").open("xb"))
            stack.callback(layer.mlp.gate.register_forward_hook(router_hook(router, router_gap)).remove)
            self.layers["routed-experts"].append(layer_id)
            if config.layer_types[layer_id] == "indexed_attention":
                groups = stack.enter_context((directory / f"groups-{layer_id:02}.i32").open("xb"))
                group_gap = stack.enter_context((directory / f"group-gap-{layer_id:02}.f32").open("xb"))
                group_kept = stack.enter_context((directory / f"group-kept-{layer_id:02}.f32").open("xb"))
                indexer = layer.self_attn.indexer
                stack.callback(indexer.register_forward_hook(indexer_hook(groups)).remove)
                stack.enter_context(patch.object(indexer, "forward",
                                                 capture_group_gap(indexer.forward, group_gap, group_kept)))
                self.layers["selected-groups"].append(layer_id)


@torch.inference_mode()
def logits_chunks(model, ids, chunk_length):
    """Let the publisher carry the cache across bounded input chunks."""
    cache = None
    for chunk in ids.split(chunk_length, dim=1):
        result = model(input_ids=chunk, cache=cache, use_cache=True)
        cache = result.cache
        logits = result.logits[0]
        if not logits.isfinite().all():
            raise ValueError("publisher forward returned non-finite logits")
        yield logits


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def top_rows(logits, count):
    # Bound export scratch independently of the publisher's forward chunk.
    for batch in logits.split(16):
        logprobs = batch.double().log_softmax(-1)
        order = logprobs.argsort(dim=-1, descending=True, stable=True)[:, :count]
        top = logprobs.gather(-1, order)
        tail = logprobs.scatter_(-1, order, -torch.inf).logsumexp(-1)
        total = torch.logaddexp(top.logsumexp(-1), tail)
        yield order, top - total[:, None], tail - total


def peak_rss_bytes():
    try:
        import resource
    except ImportError:  # Windows has no getrusage.
        return None
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale


def load_average():
    try:
        return os.getloadavg()
    except (AttributeError, OSError):
        return None


def linux_measurements():
    if sys.platform != "linux":
        return {}
    measurements = {}
    try:
        rows = (line.split() for line in Path("/proc/self/io").read_text().splitlines())
        measurements["io_bytes"] = {key.rstrip(":"): int(value) for key, value in rows}
    except (OSError, ValueError):
        pass
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return measurements
    current = next((line[3:] for line in lines if line.startswith("0::")), None)
    if current is None:
        return measurements
    cgroup = Path("/sys/fs/cgroup") / current.lstrip("/")
    measurements["cgroup_path"] = current

    def read(name):
        try:
            return (cgroup / name).read_text().strip()
        except OSError:
            return None

    limits = {name: read(name) for name in ("memory.max", "memory.high", "memory.swap.max")}
    measurements["cgroup_memory_limits"] = limits
    measurements["cgroup_limit_bytes"] = limits["memory.max"]
    for key, name in (("cgroup_peak_bytes", "memory.peak"), ("cgroup_swap_peak_bytes", "memory.swap.peak")):
        value = read(name)
        measurements[key] = int(value) if value is not None else None
    return measurements


def run_reference(args, fallbacks):
    environment = compared_environment(args.environment_lock)
    config_path = args.checkpoint / "config.json"
    stored = json.loads(config_path.read_text())
    select_family(stored.get("model_type"))
    if stored["text_config"].get("model_type") != qwen.model_type + "_text":
        raise ValueError(f"text_config is not {qwen.model_type}_text")
    config = eager_config(qwen.TextConfig.from_dict(stored["text_config"]))
    data = json.loads(args.tokens.read_text())
    if not isinstance(data, list) or not data or any(type(i) is not int or not 0 <= i < config.vocab_size for i in data):
        raise ValueError("tokens must be a non-empty JSON list of in-vocabulary token IDs")
    if len(data) > config.max_position_embeddings:
        raise ValueError("input exceeds the publisher's configured context length")
    if not 0 < args.top_k < config.vocab_size:
        raise ValueError("top-k must be between zero and the vocabulary size")
    args.out.mkdir()
    start = time.monotonic()
    load_start = load_average()
    dtype = torch.bfloat16 if args.no_upcast else torch.float32
    logits_type = "bf16" if args.no_upcast else "f32"
    audit = TensorHashes() if args.tensor_hashes else None
    with ExitStack() as stack:
        checkpoint = Checkpoint(args.checkpoint)
        model = build_streamed(config, checkpoint, dtype, audit)
        dispatch = checked_dispatch(model)
        rotary = {
            name: str(getattr(model.model.rotary_emb, name).dtype).removeprefix("torch.")
            for name in ("inv_freq", "original_inv_freq")
        }
        shard_lists = [
            [{"key": key, "file": checkpoint.keys[key]} for key in module.shards]
            for module in model.modules()
            if isinstance(module, ShardedEmbedding)
        ]
        traces = Traces(model, args.out, stack)
        full = stack.enter_context((args.out / f"logits.{logits_type}").open("xb")) if args.full_rows else None
        top_ids = stack.enter_context((args.out / "top-ids.i32").open("xb"))
        top_logprobs = stack.enter_context((args.out / "top-logprobs.f32").open("xb"))
        tail_logmass = stack.enter_context((args.out / "tail-logmass.f32").open("xb"))
        for logits in logits_chunks(model, torch.tensor([data]), args.chunk_length):
            if full:
                full.write(logits.contiguous().view(torch.uint8).numpy().tobytes())
            for order, top, tail in top_rows(logits, args.top_k):
                top_ids.write(order.numpy().astype("<i4", copy=False).tobytes())
                top_logprobs.write(top.numpy().astype("<f4", copy=False).tobytes())
                tail_logmass.write(tail.numpy().astype("<f4", copy=False).tobytes())
        if audit is not None:
            audit.finish(checkpoint, args.out)
    sidecar = {
        "schema": "xyntetik.qwen4-reference.v1",
        "checkpoint_repository": args.checkpoint_repo,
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
        "dispatch_environment": {key: os.environ.get(key) for key in (
            "ATEN_CPU_CAPABILITY", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA",
            "MKL_ENABLE_INSTRUCTIONS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "USE_HUB_KERNELS",
        )},
        "dispatch": dispatch,
        "fallbacks": fallbacks,
        "environment": environment,
        "family": qwen.model_type,
        "model_class": type(model).__name__,
        "rotary_buffer_dtypes": rotary,
        "engram_shards": shard_lists,
        "engram_shard_list_sha256": hashlib.sha256(
            json.dumps(shard_lists, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "argv": sys.argv,
        "threads": args.threads,
        "chunk_length": args.chunk_length,
        "positions": len(data),
        "vocab_size": config.vocab_size,
        "top_k": args.top_k,
        "top_row_normalisation": "FP64 log-probabilities and tail divided by their joint row mass before float32 storage.",
        "selected_groups_per_row": config.indexer_budget // config.indexer_compress_ratio,
        "selected_group_order": "Order within a position carries no meaning. Compare group membership.",
        "experts_per_row": config.num_experts_per_tok,
        "trace_layers": traces.layers,
        "gap_trace_format": {
            "expert-gap-NN.f32": "One float32 per position: kth minus (k+1)th router logit.",
            "expert_selection_domain": "The gap uses raw logits. The publisher selects on their float32 softmax and breaks ties in that probability domain.",
            "group-gap-NN.f32": "One float32 per position: last kept minus first dropped eligible group score.",
            "group-kept-NN.f32": "One float32 per position: last kept eligible group score when the gap is defined.",
            "missing": "NaN when no eligible candidate was dropped.",
        },
        "byte_order": "little",
        "logits_dtype": str(dtype).removeprefix("torch."),
        "dtype_mode": "bf16_no_upcast" if args.no_upcast else "float32_from_checkpoint",
        "engine": f"publisher CPU {dtype} eager",
        "peak_rss_bytes": peak_rss_bytes(),
        "load_average": {"start": load_start, "end": load_average()},
        **linux_measurements(),
        "elapsed_seconds": time.monotonic() - start,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(args.out.iterdir())},
    }
    (args.out / "reference.json").write_text(json.dumps(sidecar, indent=2) + "\n")


def tiny_config():
    return eager_config(qwen.TextConfig(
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


def compare_tiny(config, stock_dir, root, checkpoint, dtype):
    direct, loading = qwen.ForConditionalGeneration.from_pretrained(
        stock_dir, dtype=dtype, local_files_only=True, attn_implementation="eager",
        experts_implementation="eager", use_kernels=False, output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"tiny stock load did not match its stored weights: {loading}")
    audit = TensorHashes()
    streamed = build_streamed(deepcopy(config), checkpoint, dtype, audit)
    checked_dispatch(direct)
    checked_dispatch(streamed)
    stock_rotary = text_trunk(direct).rotary_emb
    for name in ("inv_freq", "original_inv_freq"):
        plain_buffer = getattr(stock_rotary, name)
        mapped_buffer = getattr(streamed.model.rotary_emb, name)
        if plain_buffer.dtype != mapped_buffer.dtype or not torch.equal(plain_buffer, mapped_buffer):
            raise RuntimeError(f"mapped {name} differs from the untouched stock {dtype} load")
    ids = torch.tensor([[1, 8, 16, 11, 9, 6, 8, 12, 14, 17, 26, 34, 3, 29, 2, 9, 14]])
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    plain_dir = root / "plain"
    plain_dir.mkdir()
    with ExitStack() as trace_stack:
        Traces(direct, plain_dir, trace_stack)
        plain = direct(input_ids=ids, use_cache=False).logits[0]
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
        if expected.dtype != dtype or actual.dtype != dtype:
            raise RuntimeError(f"expected native {dtype} logits")
        if not torch.equal(expected.view(bits), actual.view(bits)):
            raise RuntimeError(f"{dtype} row bytes differ at chunk length {size}")
        groups = config.indexer_budget // config.indexer_compress_ratio
        for path in direct_traces.iterdir():
            cached_trace = path.read_bytes()
            if cached_trace != (streamed_traces / path.name).read_bytes():
                raise RuntimeError(f"{dtype} {path.name} differs at chunk length {size}")
            if path.suffix == ".f32":
                gaps = torch.frombuffer(bytearray(cached_trace), dtype=torch.float32)
                expected_gap = torch.ones(ids.size(1), dtype=torch.bool)
                if path.name.startswith("group-"):
                    positions = torch.arange(1, ids.size(1) + 1)
                    expected_gap = positions // config.indexer_compress_ratio > groups
                if (gaps.numel() != ids.size(1) or not torch.equal(gaps.isfinite(), expected_gap)
                        or not (gaps[~expected_gap].isnan()).all() or (gaps[expected_gap] < 0).any()):
                    raise RuntimeError(f"{dtype} invalid gap coverage in {path.name}")
                continue
            plain_trace = (plain_dir / path.name).read_bytes()
            if cached_trace != plain_trace:
                # QSA feeds a mask, so stock may rank the same selected group set differently.
                if path.name.startswith("groups-"):
                    a = torch.frombuffer(bytearray(cached_trace), dtype=torch.int32).reshape(-1, groups)
                    b = torch.frombuffer(bytearray(plain_trace), dtype=torch.int32).reshape(-1, groups)
                    if torch.equal(a.sort().values, b.sort().values):
                        continue
                raise RuntimeError(f"{dtype} stock {path.name} membership changed at chunk length {size}")
        if dtype == torch.float32:
            torch.testing.assert_close(expected, plain, rtol=1e-5, atol=1e-7)
        else:
            # A BF16-rounded value has about 0.8% relative spacing.
            torch.testing.assert_close(expected, plain, rtol=0.008, atol=0.001)
        reached = ids.size(1) // config.indexer_compress_ratio
        observed = torch.from_file(str(streamed_traces / "groups-01.i32"),
                                   size=ids.size(1) * groups, dtype=torch.int32)
        if reached <= groups or not (observed[-groups:] >= 0).all():
            raise RuntimeError("tiny fixture did not exercise selection beyond the sparse budget")
    audit.finish(checkpoint, root)
    text_keys = {key for key in checkpoint.keys if not key.startswith("model.visual.")}
    if audit.records.keys() != text_keys:
        raise RuntimeError("tiny fixture did not hash every index entry")
    print(f"tiny sharded {qwen.model_type} {dtype}: stock rotary {stock_rotary.inv_freq.dtype}, "
          "bit-identical logits and traces past the sparse budget")


@torch.inference_mode()
def self_test():
    masked = torch.tensor([[5., 3., 1., -torch.inf],
                           [5., 3., 3., -torch.inf],
                           [5., 3., -torch.inf, -torch.inf]])
    gap, kept = cutoff_gap_and_kept(masked, 2)
    torch.testing.assert_close(gap, torch.tensor([2., 0., torch.nan]), equal_nan=True)
    torch.testing.assert_close(kept, torch.tensor([3., 3., torch.nan]), equal_nan=True)
    order, top, tail = next(top_rows(torch.zeros((1, 4)), 2))
    torch.testing.assert_close(order, torch.tensor([[0, 1]]))
    torch.testing.assert_close(top.exp(), torch.full((1, 2), 0.25, dtype=torch.float64))
    torch.testing.assert_close(tail.exp(), torch.tensor([0.5], dtype=torch.float64))
    checked_families()
    for model_type in FAMILIES:
        select_family(model_type)
        tiny_family()


@torch.inference_mode()
def tiny_family():
    """The tiny sharded control for the family in use: its stock forward of the store against the streamed one."""
    config = tiny_config()
    torch.manual_seed(20261208)
    vision = qwen.VisionConfig(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
        out_hidden_size=32, num_position_embeddings=16,
    )
    stock_config = eager_config(qwen.Config(text_config=deepcopy(config), vision_config=vision))
    source = qwen.ForConditionalGeneration(stock_config).eval().to(torch.bfloat16)
    state = source.state_dict()
    # Exercise numbered, uneven shards in the real publisher's namespace.
    table_key = next(k for k in state if k.endswith("ngram_embedding.weight"))
    table = state.pop(table_key)
    weight_map = {}
    with tempfile.TemporaryDirectory(prefix=f"{qwen.model_type}-reference-") as tmp:
        root = Path(tmp)
        stock_config.save_pretrained(root)
        for shard, rows in enumerate((table[:27], table[27:])):
            key = table_key.removesuffix(".weight") + f".shard_{shard}.weight"
            file = f"engram-{shard}.safetensors"
            save_file({key: rows.contiguous()}, root / file)
            weight_map[key] = file
        save_file({key: value.contiguous().clone() for key, value in state.items()}, root / "trunk.safetensors")
        weight_map.update({key: "trunk.safetensors" for key in state})
        total_size = table.nbytes + sum(value.nbytes for value in state.values())
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": total_size}, "weight_map": weight_map,
        }))
        checkpoint = Checkpoint(root)
        layout = plan(root)
        if (layout["family"] != qwen.model_type or layout["outside_text_forward"]["vision"] == 0
                or layout["engram_tables"] != {"model.layers.0.ple.ple_embedding.ngram_embedding": 2}
                or layout["files_per_module"]["model.layers.0 (Engram)"] != ["engram-0.safetensors", "engram-1.safetensors"]):
            raise RuntimeError(f"the metadata plan of the tiny store is wrong: {layout}")
        # a key the text forward reads missing, or a key no part claims, is refused
        index = json.loads(checkpoint.index.read_text())
        for change in ("drop", "stray"):
            altered = root / f"plan-{change}"
            altered.mkdir()
            (altered / "config.json").write_text((root / "config.json").read_text())
            weight_map = dict(index["weight_map"])
            if change == "drop":
                del weight_map["lm_head.weight"]
            else:
                weight_map["model.language_model.extra.weight"] = "trunk.safetensors"
            (altered / "model.safetensors.index.json").write_text(json.dumps({**index, "weight_map": weight_map}))
            try:
                plan(altered)
            except ValueError:
                continue
            raise RuntimeError(f"the metadata plan accepted an index with a {change}ped key")
        for dtype in (torch.float32, torch.bfloat16):
            output = root / str(dtype).removeprefix("torch.")
            output.mkdir()
            compare_tiny(config, root, output, checkpoint, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--plan", type=Path, metavar="DIR",
                        help="bind the text forward to DIR's config.json and model.safetensors.index.json, no weights")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-repo", help="published checkpoint repository")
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
    parser.add_argument("--no-upcast", action="store_true", help="run the publisher's BF16 forward for the B3 check")
    parser.add_argument("--tensor-hashes", action="store_true", help="record first materialization per checkpoint key")
    parser.add_argument("--environment-lock", type=Path, help="reference dependency lock for a compared run")
    args = parser.parse_args()
    if transformers.__version__ != TRANSFORMERS_VERSION:
        parser.error(f"requires Transformers {TRANSFORMERS_VERSION}, got {transformers.__version__}")
    if sys.byteorder != "little":
        parser.error("the reference file layouts require a little-endian host")
    if not 1 <= args.threads <= 16 or args.chunk_length <= 0:
        parser.error("threads must be 1 to 16 and chunk-length must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fallbacks = checked_pytorch_fallbacks()
    if args.plan:
        print(json.dumps(plan(args.plan), indent=2))
    elif args.self_test:
        compared_environment(args.environment_lock)
        self_test()
    else:
        if not all((args.checkpoint, args.checkpoint_repo, args.revision,
                    args.weight_manifest_sha256, args.tokens, args.out)):
            parser.error("a reference run requires checkpoint, checkpoint repo, revision, weight manifest, tokens and out")
        if not re.fullmatch(r"[a-f0-9]{64}", args.weight_manifest_sha256):
            parser.error("weight-manifest-sha256 must be a lowercase SHA-256 digest")
        run_reference(args, fallbacks)


if __name__ == "__main__":
    main()
