"""--prune-experts: stacked-layout MoE expert pruning in the quantize path.

Gate (b), oracle equivalence, built the way the goal asked — "a fixture
whose router provably never selects the pruned experts" — literally, not
just empirically: make-test-moe.py's `pruneprobe` fixture (see its comment)
uses a ZERO router (every expert's raw logit is 0 for any input, since
dot(0, x) == 0) plus an exp_probs_b bias of [1000, 500, 0, -1000] on 4
experts, top-2. Selection is decided entirely by that fixed bias, for every
token at every position, regardless of the model's actual activations:
experts 0 and 1 always win, 2 and 3 never do. That is a proof, not a
measurement from one probe run — verified once below as a sanity check on
the fixture itself, then relied on directly.

Gate (a), fixture round-trip: prune -> load -> generate must simply work
end to end (both halves of gate (b) already exercise this).

Gate (c) (make test green + a dedicated target) is the Makefile's
test-prune-experts target, not this file.
"""
import hashlib
import json
import os
import pathlib
import re
import struct
import subprocess
import sys
from collections import defaultdict

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
PROMPT, N_GEN = "hello world", 8


@pytest.fixture(scope="module")
def pruneprobe_model(tmp_path_factory):
    base = tmp_path_factory.mktemp("prune") / "m"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(base)],
                   check=True, cwd=ROOT)
    return pathlib.Path(f"{base}.pruneprobe.gguf")


@pytest.fixture(scope="module")
def pruneprobe_bias_model(tmp_path_factory):
    """The same pruneprobe fixture with the OTHER on-disk spelling of the
    selection bias: `blk.N.exp_probs_b.bias`, which is what the shipped
    `nemotron_h_moe` GGUFs use. model.c accepts either name, so the pruner
    has to slice either name."""
    base = tmp_path_factory.mktemp("prune-bias") / "m"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-moe.py", str(base)],
                   check=True, cwd=ROOT)
    return pathlib.Path(f"{base}.pruneprobe-bias.gguf")


@pytest.fixture(scope="module")
def nemotron_prune_model(tmp_path_factory):
    """Generated Nemotron-H-MoE with two independently prunable MoE layers."""
    base = tmp_path_factory.mktemp("prune-nemotron") / "m"
    subprocess.run(
        [sys.executable, ROOT / "scripts/make-test-hybrid.py", str(base),
         "--arch", "nemotron_h_moe", "--prune-fixture"],
        check=True, cwd=ROOT)
    return pathlib.Path(f"{base}.gguf")


def _generate(runner_bin, model):
    proc = subprocess.run(
        [runner_bin, "-m", str(model), "-p", PROMPT, "-n", str(N_GEN),
         "--temp", "0", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    return proc.stdout, proc.stderr


def _write_plan(path, layer_kept):
    path.write_text(json.dumps({f"layer_{l}": ids for l, ids in layer_kept.items()}))


def _prune(runner_bin, src, out, plan_path, extra=()):
    return subprocess.run(
        [runner_bin, "-m", str(src), "--quantize", str(out),
         "--prune-experts", str(plan_path), *extra],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)


def _router_ne1(path, target_layer):
    """ne[1] of blk.{target_layer}.ffn_gate_inp.weight, read directly from
    the GGUF header — independent proof that a layer's declared expert
    count actually changed on disk, not just that the runner behaved as
    if it had."""
    with open(path, "rb") as f:
        f.read(4)
        struct.unpack("<I", f.read(4))
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rd_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode()

        type_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    skip(et)
            elif t == 8:
                rd_str()
            else:
                f.read(type_sizes[t])

        for _ in range(n_kv):
            rd_str()
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                rd_str()
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    skip(et)
            else:
                skip(t)
        for _ in range(n_tensors):
            name = rd_str()
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            struct.unpack("<I", f.read(4))
            struct.unpack("<Q", f.read(8))
            if name == f"blk.{target_layer}.ffn_gate_inp.weight":
                return ne[1]
    return None


def _tensor_ne0(path, tensor_name):
    """ne[0] of a named tensor, read straight from the GGUF header."""
    with open(path, "rb") as f:
        f.read(4)
        struct.unpack("<I", f.read(4))
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]

        def rd_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode()

        type_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n):
                    skip(et)
            elif t == 8:
                rd_str()
            else:
                f.read(type_sizes[t])

        for _ in range(n_kv):
            rd_str()
            skip(struct.unpack("<I", f.read(4))[0])
        for _ in range(n_tensors):
            name = rd_str()
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            struct.unpack("<I", f.read(4))
            struct.unpack("<Q", f.read(8))
            if name == tensor_name:
                return ne[0]
    return None


def _patch_tensor_dim(src, dst, tensor_name, dim, value):
    """Patch one descriptor dimension without touching its backing bytes."""
    data = bytearray(pathlib.Path(src).read_bytes())
    pos = 8
    n_tensors, n_kv = struct.unpack_from("<QQ", data, pos)
    pos += 16
    type_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4,
                  7: 1, 10: 8, 11: 8, 12: 8}

    def rd_str():
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        out = bytes(data[pos:pos + n]).decode()
        pos += n
        return out

    def skip(t):
        nonlocal pos
        if t == 9:
            et = struct.unpack_from("<I", data, pos)[0]
            n = struct.unpack_from("<Q", data, pos + 4)[0]
            pos += 12
            for _ in range(n):
                skip(et)
        elif t == 8:
            rd_str()
        else:
            pos += type_sizes[t]

    for _ in range(n_kv):
        rd_str()
        t = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        skip(t)
    found = False
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims_pos = pos
        pos += 8 * nd + 12  # dimensions, type, data offset
        if name == tensor_name:
            assert 0 <= dim < nd
            struct.pack_into("<Q", data, dims_pos + 8 * dim, value)
            found = True
    assert found, tensor_name
    dst.write_bytes(data)


def test_prune_slices_exp_probs_b_bias_spelling(runner_bin, pruneprobe_bias_model, tmp_path):
    """A pruned file whose selection bias still lists every original expert is
    not loadable: model.c reads `exp_probs_b` with the layer's post-prune
    expert count. Nemotron-3.5-Lightning ships the `.bias` spelling, so the
    pruner must slice that name as well as `.weight`."""
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1], 1: [0, 1]})  # drop the two never-selected experts
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_bias_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _router_ne1(pruned, 0) == 2

    assert _tensor_ne0(pruned, "blk.0.exp_probs_b.bias") == 2, (
        "the selection bias kept all 4 entries beside a 2-expert router")

    # and the file the pruner produced has to load and run
    base_out, _ = _generate(runner_bin, pruneprobe_bias_model)
    pruned_out, pruned_err = _generate(runner_bin, pruned)
    assert pruned_out == base_out, (
        "pruning the two never-selected experts changed output\nstderr: "
        + pruned_err.decode(errors="replace"))


def test_nemotron_prune_loads_nonuniform_layers_deterministically(
        runner_bin, nemotron_prune_model, tmp_path):
    """The Nemotron loader must take each layer's count from its own router.

    The two layers also cover both exp_probs_b spellings. Their zero routers
    make those biases solely responsible for selecting the retained experts,
    so base/pruned byte identity proves the biases were sliced and consumed.
    """
    plan = tmp_path / "plan.json"
    _write_plan(plan, {2: [2, 3], 3: [1, 2, 3]})
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, nemotron_prune_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _router_ne1(pruned, 2) == 2
    assert _router_ne1(pruned, 3) == 3
    assert _tensor_ne0(pruned, "blk.2.exp_probs_b.weight") == 2
    assert _tensor_ne0(pruned, "blk.3.exp_probs_b.bias") == 3

    base_out, _ = _generate(runner_bin, nemotron_prune_model)
    first, first_err = _generate(runner_bin, pruned)
    second, second_err = _generate(runner_bin, pruned)
    assert first == base_out, (
        "coverage-pruning provably selected Nemotron experts changed output\n" +
        first_err.decode(errors="replace"))
    assert second == first, (
        "the non-uniform pruned Nemotron decode was not deterministic\n" +
        second_err.decode(errors="replace"))


def test_pruneprobe_fixture_never_selects_2_or_3(runner_bin, pruneprobe_model, tmp_path):
    # Sanity check on the fixture's own claim, not the pruning tool: confirms
    # the zero-router + exp_probs_b construction actually behaves as the
    # module docstring says before any test relies on it as ground truth.
    trace = tmp_path / "sanity.jsonl"
    env = {**os.environ, "RUNNER_MOE_TRACE": str(trace)}
    proc = subprocess.run(
        [runner_bin, "-m", str(pruneprobe_model), "-p", PROMPT, "-n", str(N_GEN),
         "--temp", "0", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, env=env)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    used = defaultdict(set)
    for line in trace.read_text().splitlines():
        rec = json.loads(line)
        used[rec["layer"]].update(rec["experts"])
    for layer, ids in used.items():
        assert ids == {0, 1}, f"blk.{layer} used {ids}, expected exactly {{0, 1}}"


def test_prune_unused_experts_are_byte_identical(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1], 1: [0, 1]})  # drop 2 and 3 from both layers
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _router_ne1(pruned, 0) == 2 and _router_ne1(pruned, 1) == 2

    base_out, _ = _generate(runner_bin, pruneprobe_model)
    pruned_out, pruned_err = _generate(runner_bin, pruned)
    assert pruned_out == base_out, (
        "pruning experts 2 and 3 (never selected — the fixture's whole "
        "point) changed output\nstderr: " + pruned_err.decode(errors="replace"))


def test_prune_used_expert_changes_output(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [1, 2, 3], 1: [0, 1, 2, 3]})  # drop USED expert 0, only layer 0
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _router_ne1(pruned, 0) == 3
    assert _router_ne1(pruned, 1) == 4  # untouched layer keeps all 4

    base_out, _ = _generate(runner_bin, pruneprobe_model)
    pruned_out, _ = _generate(runner_bin, pruned)
    assert pruned_out != base_out, (
        "pruning expert 0 (always selected, always half the weighted sum) "
        "from blk.0 left output unchanged")


def test_prune_missing_layer_keeps_all_experts(runner_bin, pruneprobe_model, tmp_path):
    # A plan naming only layer 0 must leave layer 1 with every expert.
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1]})
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _router_ne1(pruned, 0) == 2, "blk.0 was in the plan, should be pruned to 2"
    assert _router_ne1(pruned, 1) == 4, "blk.1 was absent from the plan, should keep all 4"
    # And the model must still load and run (exercises the mixed-geometry
    # load path: one MoE layer with 2 experts, the sibling with 4).
    _generate(runner_bin, pruned)


def test_prune_uniform_updates_expert_count_metadata(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1], 1: [0, 1]})  # uniform: every MoE layer -> 2
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert b"llama.expert_count 4 -> 2" in proc.stderr, (
        "uniform prune across every MoE layer should rewrite expert_count "
        "metadata (see quantize.c's uniform_prune)\nstderr: " +
        proc.stderr.decode(errors="replace"))


def test_prune_nonuniform_leaves_expert_count_metadata_alone(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1]})  # only layer 0 -> non-uniform vs layer 1's untouched 4
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert b"llama.expert_count 4 ->" not in proc.stderr, (
        "non-uniform prune must NOT rewrite the single global expert_count "
        "metadata (it can't honestly describe two different per-layer "
        "counts)\nstderr: " + proc.stderr.decode(errors="replace"))
    # ...it declares the per-layer counts instead (see the tests below)
    assert _scan_kv(pruned, "llama.expert_count")[0] == 4


def test_prune_out_of_range_expert_id_is_rejected(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1, 4]})  # only 4 experts exist: ids 0..3
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode != 0
    assert not pruned.exists()


@pytest.mark.parametrize("bad_id", [1.5, 2147483648])
def test_prune_expert_id_must_fit_a_nonnegative_int(runner_bin,
                                                     pruneprobe_model,
                                                     tmp_path, bad_id):
    """Fractional and wider-than-int JSON numbers must not reach tensor math."""
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, bad_id]})
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode != 0
    assert b"is not a non-negative integer" in proc.stderr
    assert not pruned.exists()


@pytest.mark.parametrize("bad_key", ["layer_0junk", "layer_2147483648"])
def test_prune_layer_key_is_parsed_strictly(runner_bin, pruneprobe_model,
                                             tmp_path, bad_key):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({bad_key: [0, 1]}))
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode != 0
    assert b'is not "layer_N"' in proc.stderr
    assert not pruned.exists()


def test_prune_layer_named_twice_is_refused(runner_bin, pruneprobe_model, tmp_path):
    """R6.68.83: "layer_1" and "layer_01" are one layer under two spellings
    (the JSON parser refuses a key written twice, not these). The plan kept
    both entries and every lookup took the first, so the second list was
    dropped without a word and the file pruned by half its plan."""
    plan = tmp_path / "plan.json"
    plan.write_text('{"layer_1": [0, 1], "layer_01": [2, 3]}')
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode != 0, proc.stderr[-300:]
    assert b"names layer 1 twice" in proc.stderr, proc.stderr[-300:]
    assert not pruned.exists()
    # a plan that is not a regular file is refused by name, not read
    proc = _prune(runner_bin, pruneprobe_model, pruned, tmp_path)
    assert proc.returncode != 0 and b"cannot read --prune-experts" in proc.stderr, proc.stderr[-300:]


def test_prune_rejects_expert_tensor_that_disagrees_with_router(
        runner_bin, pruneprobe_model, tmp_path):
    malformed = tmp_path / "mismatched.gguf"
    _patch_tensor_dim(pruneprobe_model, malformed,
                      "blk.0.exp_probs_b.weight", 0, 2)
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 3]})  # 3 exists in the router, not in the bias
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, malformed, pruned, plan)
    assert proc.returncode != 0
    assert b"expert axis" in proc.stderr
    assert not pruned.exists()


def test_prune_plan_for_missing_model_layer_is_rejected(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {99: [0, 1]})  # this fixture only has layers 0 and 1
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode != 0
    assert not pruned.exists()


def test_prune_with_quant_also_requantizes_survivors(runner_bin, pruneprobe_model, tmp_path):
    # --prune-experts composes with --quant: survivors get requantized too,
    # not just kept at their original (here F32) type.
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1], 1: [0, 1]})
    pruned = tmp_path / "pruned_q8.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan, extra=("--quant", "q8_0"))
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert pruned.stat().st_size < pathlib.Path(pruneprobe_model).stat().st_size
    _generate(runner_bin, pruned)  # must still load and run


# ---------------------------------------------------------- per-layer counts
#
# GGUF carries ONE <arch>.expert_count. A non-uniform prune leaves tensors with
# different expert counts per layer while that key stays at the parent's value,
# so the file did not describe itself: Runner read each layer's real count off
# its router tensor, and any engine trusting the header mis-sized the model.
# The pruner now writes <arch>.expert_count_per_layer (a u32 array, one entry
# per block, 0 for a non-MoE block) whenever a prune plan applied, and the
# loader validates it against the tensors so the header can never lie quietly.

def _scan_kv(path, key):
    """Return (value, value_offset) for one header KV. For an array the value
    is a list and the offset points at its first element."""
    with open(path, "rb") as f:
        f.read(4); struct.unpack("<I", f.read(4))
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rd_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode()

        def rd_val(t):
            if t == 8:
                return rd_str()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                return [rd_val(et) for _ in range(n)]
            fmt = sizes[t]
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        for _ in range(n_kv):
            k = rd_str()
            t = struct.unpack("<I", f.read(4))[0]
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                off = f.tell()
                vals = [rd_val(et) for _ in range(n)]
                if k == key:
                    return vals, off
            else:
                off = f.tell()
                v = rd_val(t)
                if k == key:
                    return v, off
    return None, None


def test_nonuniform_prune_declares_per_layer_expert_counts(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1]})           # blk.0 -> 2 experts, blk.1 keeps 4
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    per_layer, _ = _scan_kv(pruned, "llama.expert_count_per_layer")
    n_layer, _ = _scan_kv(pruned, "llama.block_count")
    assert per_layer is not None, "non-uniform prune must declare per-layer counts"
    assert len(per_layer) == n_layer
    # every MoE block's declared count is exactly its router's expert axis
    for l in range(n_layer):
        r = _router_ne1(pruned, l)
        assert per_layer[l] == (r if r is not None else 0), (l, per_layer, r)
    assert per_layer[0] == 2 and per_layer[1] == 4
    # the global key stays the true ceiling (the parent's count), not a lie
    glob, _ = _scan_kv(pruned, "llama.expert_count")
    assert glob == 4
    assert b"expert_count_per_layer" in proc.stderr
    _generate(runner_bin, pruned)


def test_uniform_prune_declares_per_layer_counts_too(runner_bin, pruneprobe_model, tmp_path):
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1], 1: [0, 1]})
    pruned = tmp_path / "pruned.gguf"
    proc = _prune(runner_bin, pruneprobe_model, pruned, plan)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    per_layer, _ = _scan_kv(pruned, "llama.expert_count_per_layer")
    glob, _ = _scan_kv(pruned, "llama.expert_count")
    assert per_layer[:2] == [2, 2] and glob == 2


def test_tampered_per_layer_count_is_refused(runner_bin, pruneprobe_model, tmp_path):
    """A declaration that disagrees with the tensors is the one thing this
    key exists to make impossible to ignore: refused, by name."""
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1]})
    pruned = tmp_path / "pruned.gguf"
    assert _prune(runner_bin, pruneprobe_model, pruned, plan).returncode == 0
    _, off = _scan_kv(pruned, "llama.expert_count_per_layer")
    tampered = tmp_path / "tampered.gguf"
    data = bytearray(pruned.read_bytes())
    struct.pack_into("<I", data, off + 4 * 1, 3)   # blk.1 declares 3, tensors say 4
    tampered.write_bytes(data)
    proc = subprocess.run(
        [runner_bin, "-m", str(tampered), "-p", PROMPT, "-n", "2",
         "--temp", "0", "--gpu", "off"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert proc.returncode != 0
    assert b"expert_count_per_layer" in proc.stderr, proc.stderr.decode(errors="replace")


def test_plain_requant_of_a_pruned_file_keeps_the_declaration(runner_bin, pruneprobe_model, tmp_path):
    """The declaration must survive a later --quantize with no plan (it is
    carried through like every other KV), and a second prune must re-author
    it rather than duplicate it."""
    plan = tmp_path / "plan.json"
    _write_plan(plan, {0: [0, 1]})
    pruned = tmp_path / "pruned.gguf"
    assert _prune(runner_bin, pruneprobe_model, pruned, plan).returncode == 0
    requant = tmp_path / "requant.gguf"
    proc = subprocess.run(
        [runner_bin, "-m", str(pruned), "--quantize", str(requant), "--quant", "keep"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert _scan_kv(requant, "llama.expert_count_per_layer")[0][:2] == [2, 4]
    plan2 = tmp_path / "plan2.json"
    _write_plan(plan2, {1: [0, 1, 2]})
    twice = tmp_path / "twice.gguf"
    assert _prune(runner_bin, pruned, twice, plan2).returncode == 0
    assert _scan_kv(twice, "llama.expert_count_per_layer")[0][:2] == [2, 3]
    with open(twice, "rb") as f:
        head = f.read(200000)
    assert head.count(b"llama.expert_count_per_layer") == 1


# The Qwen4 fixture declares four trunk blocks plus its optional predictor.
# Read and compact the fixture independently of Runner's rewrite implementation.
@pytest.fixture(scope="module")
def qwen4_mtp_model(tmp_path_factory):
    from test_qwen4_qsa import make
    return make(tmp_path_factory.mktemp("qwen4-prune") / "q4.gguf",
                QWEN4EXP_TEST_MTP="1", QWEN4EXP_TEST_HC_BF16="1")


def _q4_file(path):
    import io
    import math
    from gguf_fixture import read_header
    raw = path.read_bytes()
    kv, ts, end = read_header(io.BytesIO(raw))
    meta_end = end - sum(8 + len(n.encode()) + 4 + 8 * len(d) + 4 + 8
                         for n, d, t, o in ts)
    data = (end + 31) // 32 * 32
    tensors = {}
    sizes = {0: (1, 4), 30: (1, 2), 8: (32, 34), 11: (256, 110), 12: (256, 144),
             14: (256, 210), 18: (256, 98), 20: (32, 18)}
    for name, dims, typ, off in ts:
        block, nbytes = sizes[typ]
        size = math.prod(dims) // block * nbytes
        tensors[name] = (dims, raw[data + off:data + off + size], typ)
    return kv, raw[24:meta_end], tensors


def _q4_write(path, meta, count, tensors):
    from gguf_fixture import write_gguf
    write_gguf(path, [(name, *tensor) for name, tensor in tensors.items()],
               [meta], announce=False)
    # The existing metadata entries were preserved as one opaque byte span.
    with path.open("r+b") as f:
        f.seek(16)
        f.write(struct.pack("<Q", count))


def _compact_q4(tensors, plan):
    out = {}
    for name, (dims, data, typ) in tensors.items():
        ids = plan.get(int(name.split(".")[1])) if name.startswith("blk.") else None
        if ids is not None and (name.endswith(".ffn_gate_inp.weight") or
                                name.endswith((".ffn_gate_exps.weight", ".ffn_up_exps.weight",
                                               ".ffn_down_exps.weight"))):
            width = len(data) // dims[-1]
            data = b"".join(data[i * width:(i + 1) * width] for i in ids)
            dims = [*dims[:-1], len(ids)]
        out[name] = (dims, data, typ)
    return out


@pytest.fixture(scope="module")
def qwen4_wide_prune_model(tmp_path_factory):
    from test_qwen4_qsa import make
    root = tmp_path_factory.mktemp("wide-qwen4-prune")
    raw = make(root / "raw.gguf", QWEN4EXP_TEST_MTP="1", QWEN4EXP_TEST_EMBD="256",
               QWEN4EXP_TEST_FF_EXP="256")
    kv, meta, tensors = _q4_file(raw)
    name = "blk.0.ffn_gate_exps.weight"
    dims, data, typ = tensors[name]
    zero = bytes(256 * 4)
    extremes = struct.pack("<256f", *([-1.0, 1.0] * 128))
    tensors[name] = (dims, zero + extremes + data[len(zero) + len(extremes):], typ)
    parent = root / "wide.gguf"
    _q4_write(parent, meta, len(kv), tensors)
    return parent


@pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "varying"])
@pytest.mark.parametrize("weighted", [False, True], ids=["plain", "imatrix"])
def test_qwen4_pruned_quantize_thread_determinism(
        runner_bin, qwen4_wide_prune_model, tmp_path, uniform, weighted):
    from gguf_fixture import write_gguf

    parent = qwen4_wide_prune_model
    kv, meta, tensors = _q4_file(parent)
    ids = {i: [0, 2, 4, 7] for i in range(5)}
    if not uniform:
        ids[1] = [1, 3, 5]
        del ids[4]
    prune = tmp_path / "prune.json"
    _write_plan(prune, ids)
    selected = _compact_q4(tensors, ids)
    oracle = tmp_path / "compacted.gguf"
    _q4_write(oracle, meta, len(kv), selected)

    formats = [("iq3_xxs", 18), ("q3_k", 11), ("q4_k", 12), ("q6_k", 14),
               ("iq4_nl", 20), ("q8_0", 8)]
    banks = [name for name in tensors if name.endswith("_exps.weight")]
    tensor_types = {name: formats[i % len(formats)] for i, name in enumerate(banks)}
    plan = tmp_path / "types.json"
    plan.write_text(json.dumps({"default": "keep", "rules": [
        {"name": name, "type": quant} for name, (quant, _) in tensor_types.items()]}))
    flags = ["--gpu", "off", "--type-plan", str(plan), "--type-plan-strict"]

    imx_flags, oracle_imx_flags = [], []
    if weighted:
        entries, oracle_entries = [], []
        for name in banks:
            cols, _, experts = tensors[name][0]
            kept = ids.get(int(name.split(".")[1]), range(experts))
            weights = [struct.pack(f"<{cols}f", *[
                0.0 if expert == 2 else 100.0 if (col + 7 * expert) % 29 < 6 else 1.0
                for col in range(cols)]) for expert in range(experts)]
            for dest, keep in ((entries, range(experts)), (oracle_entries, kept)):
                dest.append((name + ".in_sum2", [cols, len(keep)], b"".join(weights[e] for e in keep)))
                dest.append((name + ".counts", [1, len(keep)], struct.pack(f"<{len(keep)}f", *([1.0] * len(keep)))))
        imx, oracle_imx = tmp_path / "imatrix.gguf", tmp_path / "compacted-imatrix.gguf"
        write_gguf(imx, entries, [], announce=False)
        write_gguf(oracle_imx, oracle_entries, [], announce=False)
        imx_flags = ["--imatrix", str(imx)]
        oracle_imx_flags = ["--imatrix", str(oracle_imx)]

    digests = []
    for threads in ("1", "4"):
        out = tmp_path / f"pruned-t{threads}.gguf"
        result = _prune(runner_bin, parent, out, prune, [*flags, *imx_flags, "-t", threads])
        assert result.returncode == 0, result.stderr.decode()
        if weighted:
            assert re.search(rb"\b[1-9]\d* rows without calibration data", result.stderr)
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert digests[0] == digests[1]

    # Quantize an independently compacted source with correspondingly
    # compacted importance weights. This checks kept row order and weighting.
    ref = tmp_path / "oracle.gguf"
    result = subprocess.run([runner_bin, "-m", oracle, "--rewrite", ref, "-t", "1",
                             *flags, *oracle_imx_flags], capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr.decode()
    _, _, actual = _q4_file(out)
    assert actual == _q4_file(ref)[2]
    for name in banks:
        assert actual[name][0] == selected[name][0]
        assert actual[name][2] == tensor_types[name][1]
    assert actual["blk.0.ffn_gate_exps.weight"][1][:2] == b"\0\0"  # zero IQ3_XXS block scale


def _q4_run(runner_bin, model, *args, allow=True, trace=None):
    env = {**os.environ, "RUNNER_TEST_QWEN4_CHECKED_TOY": "1",
           "RUNNER_ALLOW_UNVERIFIED_QWEN4": str(int(allow))}
    if trace is not None:
        env["RUNNER_QSA_TRACE"] = str(trace)
    return subprocess.run([runner_bin, "-m", str(model), "--gpu", "off", "-c", "160",
                           "-t", "2", *args], env=env, cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)


def _q4_fit(runner_bin, model, *args, allow=True):
    p = _q4_run(runner_bin, model, "--info", "fit", "--format", "json", *args, allow=allow)
    return p, json.loads(p.stdout)


def _q4_greedy(runner_bin, model, *args, allow=True, trace=None):
    return _q4_run(runner_bin, model, "-p", "hello world one two three four five six seven",
                   "-n", "24", "--temp", "0", *args, allow=allow, trace=trace)


@pytest.mark.parametrize("uniform", [False, True])
def test_qwen4_prune_nextn_contract_and_independent_oracle(runner_bin, qwen4_mtp_model,
                                                        tmp_path, uniform):
    ids = [0, 2, 4, 7]
    plan = {i: ids for i in range(5 if uniform else 4)}
    pp, out = tmp_path / "plan.json", tmp_path / "pruned.gguf"
    _write_plan(pp, plan)
    p = _prune(runner_bin, qwen4_mtp_model, out, pp)
    assert p.returncode == 0, p.stderr.decode()
    kv, meta, src = _q4_file(qwen4_mtp_model)
    expected = _compact_q4(src, plan)
    dst_kv, _, dst = _q4_file(out)
    assert src.keys() == dst.keys()
    # Bytes, tensor type and shape must all agree, including untouched PLE,
    # shared expert, HC, indexer, SSM and (trunk-only case) entire NextN.
    assert dst == expected
    assert dst_kv["qwen4exp.expert_count_per_layer"] == [4] * 4 + [4 if uniform else 8]
    assert dst_kv["qwen4exp.expert_count"] == (4 if uniform else 8)

    # Independent compacted file has no count array (legacy layout); its
    # geometry must still be unverified even when the global ceiling is 8.
    from gguf_fixture import ku
    oracle = tmp_path / "oracle.gguf"
    if uniform:
        meta = meta.replace(ku("qwen4exp.expert_count", 8), ku("qwen4exp.expert_count", 4))
    _q4_write(oracle, meta, len(kv), expected)
    for model in (out, oracle):
        for mtp in ((), ("--mtp",)):
            p, report = _q4_fit(runner_bin, model, *mtp, allow=False)
            assert p.returncode == 0 and report["verdict"]["code"] == "fits", report
            assert any(g["code"] == "qwen4_unverified" for g in report["gates"])
            denied = _q4_greedy(runner_bin, model, *mtp, allow=False)
            assert denied.returncode != 0 and b"geometry is not one checked" in denied.stderr

    # Prompt exceeds top_k=8. Compare the independent compacted file and
    # the rewrite, including speculative decoding at depth 1 and 2.
    greedy = _q4_greedy(runner_bin, oracle)
    assert greedy.returncode == 0, greedy.stderr.decode()
    for model in (out, oracle):
        for mtp in ((), ("--mtp", "--draft-k", "1"), ("--mtp", "--draft-k", "2")):
            p, report = _q4_fit(runner_bin, model, *mtp)
            assert p.returncode == 0 and report["verdict"]["code"] == "fits"
            trace = tmp_path / f"{model.stem}-depth{mtp[-1]}" if mtp else None
            r = _q4_greedy(runner_bin, model, *mtp, trace=trace)
            assert r.returncode == 0, r.stderr.decode()
            assert r.stdout == greedy.stdout
            if trace:
                from test_qwen4_qsa import rows
                assert sum(1 for row in rows(trace, 4) if -1 not in row) > 10


def test_qwen4_all_keep_and_metadata_only_split(runner_bin, qwen4_mtp_model, tmp_path):
    from test_qwen4_qsa import make
    prefix = make(tmp_path / "split", QWEN4EXP_TEST_MTP="1",
                  QWEN4EXP_TEST_HC_BF16="1", QWEN4EXP_TEST_METADATA_SPLIT="1")
    first = pathlib.Path(f"{prefix}-00001-of-00003.gguf")
    assert not _q4_file(first)[2]  # metadata-only first shard
    _, _, src = _q4_file(qwen4_mtp_model)
    assert any(t[2] == 30 for t in src.values())
    pp, out = tmp_path / "keep.json", tmp_path / "keep.gguf"
    _write_plan(pp, {i: list(range(8)) for i in range(5)})
    p = _prune(runner_bin, first, out, pp)
    assert p.returncode == 0, p.stderr.decode()
    kv, _, dst = _q4_file(out)
    assert src == dst
    assert kv["qwen4exp.expert_count_per_layer"] == [8] * 5
    for mtp in ((), ("--mtp",)):
        p, report = _q4_fit(runner_bin, out, *mtp, allow=False)
        assert p.returncode == 0 and report["verdict"]["code"] == "fits" and not report["gates"]
        a, b = [_q4_greedy(runner_bin, model, *mtp, allow=False)
                for model in (qwen4_mtp_model, out)]
        assert a.returncode == b.returncode == 0 and a.stdout == b.stdout


@pytest.mark.parametrize("damage,reason", [
    ("length", "one entry per block"),
    ("head_count", "declares 4 experts for blk.4"),
    ("head_below_used", "n_expert_used=2"),
    ("head_above_ceiling", "expert_count=8"),
    ("head_bank", "expected [32,16,8]"),
    ("trunk_bank", "expected [16,32,8]"),
    ("head_router_rank", "ffn_gate_inp must have shape"),
])
def test_qwen4_malformed_experts_refused_even_with_inactive_nextn(
        runner_bin, qwen4_mtp_model, tmp_path, damage, reason):
    from gguf_fixture import kau
    kv, meta, tensors = _q4_file(qwen4_mtp_model)
    counts = [8] * 5
    if damage == "length":
        counts.pop()
    elif damage == "head_count":
        counts[4] = 4
    elif damage in ("head_below_used", "head_above_ceiling"):
        ids = [0] if damage == "head_below_used" else [*range(8), 0]
        counts[4] = len(ids)
        tensors = _compact_q4(tensors, {4: ids})
    elif damage in ("head_bank", "trunk_bank"):
        name = "blk.4.ffn_gate_exps.weight" if damage == "head_bank" else "blk.0.ffn_down_exps.weight"
        dims, data, typ = tensors[name]
        tensors[name] = ([*dims[:-1], 7], data[:len(data) * 7 // 8], typ)
    elif damage == "head_router_rank":
        name = "blk.4.ffn_gate_inp.weight"
        dims, data, typ = tensors[name]
        tensors[name] = ([*dims, 1], data, typ)
    bad = tmp_path / "bad.gguf"
    _q4_write(bad, meta + kau("qwen4exp.expert_count_per_layer", counts), len(kv) + 1, tensors)
    for mtp in ((), ("--mtp",)):
        p, report = _q4_fit(runner_bin, bad, *mtp)
        assert p.returncode != 0 and report["verdict"]["code"] == "will_not_load", report
        assert reason in json.dumps(report), report
        r = _q4_greedy(runner_bin, bad, *mtp)
        assert r.returncode != 0 and reason in r.stderr.decode(), r.stderr.decode()


@pytest.mark.parametrize("ids,reason", [([0], "fewer than expert_used_count"),
                                         ([0, 8], "only has 8 experts")])
def test_qwen4_prune_invalid_ids_refused_before_write(runner_bin, qwen4_mtp_model,
                                                        tmp_path, ids, reason):
    pp, out = tmp_path / "plan.json", tmp_path / "bad.gguf"
    _write_plan(pp, {4: ids})
    r = _prune(runner_bin, qwen4_mtp_model, out, pp)
    assert r.returncode != 0 and reason in r.stderr.decode()
    assert not out.exists()


def test_qwen4_strict_derive_protects_trunk_and_preserves_nextn(runner_bin, tmp_path):
    from test_qwen4_qsa import make
    # Both axes of the routed banks are whole Q4_K blocks, unlike the small
    # byte-copy fixture. Keep the input's BF16 HC mixers and F32 routers.
    parent = make(tmp_path / "wide.gguf", QWEN4EXP_TEST_MTP="1", QWEN4EXP_TEST_EMBD="256",
                  QWEN4EXP_TEST_FF_EXP="256", QWEN4EXP_TEST_HC_BF16="1")
    plan, prune, out = (tmp_path / "types.json", tmp_path / "prune.json",
                        tmp_path / "derived.gguf")
    plan.write_text(json.dumps({"default": "q8_0", "rules": [
        {"name": "per_layer_token_embd.weight", "type": "keep"},
        {"match": "blk.4.", "type": "keep"},
        {"match": "ffn_gate_inp", "type": "keep"},
        {"match": "_exps.weight", "type": "q4_k"},
    ]}))
    _write_plan(prune, {i: [0, 2, 4, 7] for i in range(4)})
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("hello world one two three four five six seven eight nine ten")
    proc = subprocess.run(
        [runner_bin, "derive", "-m", str(parent), "-o", str(out),
         "--type-plan", str(plan), "--type-plan-strict", "--prune-experts", str(prune),
         "--license", "apache-2.0", "--corpus", str(corpus), "--window", "8:2:8",
         "--gpu", "off", "-c", "128", "-t", "2"], cwd=ROOT,
        env={**os.environ, "RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    assert proc.returncode == 0, proc.stderr.decode()
    _, _, src = _q4_file(parent)
    kv, _, dst = _q4_file(out)
    assert kv["qwen4exp.expert_count_per_layer"] == [4, 4, 4, 4, 8]
    assert set(src) == set(dst)
    for name, tensor in dst.items():
        if name.startswith("blk.4.") or name == "per_layer_token_embd.weight":
            assert tensor == src[name], name
        elif name.endswith(".ffn_gate_inp.weight"):
            old = src[name]
            width = len(old[1]) // 8
            assert tensor == ([256, 4], b"".join(old[1][i * width:(i + 1) * width]
                                                   for i in [0, 2, 4, 7]), 0)
        elif name.endswith("_exps.weight"):
            assert tensor[0][-1] == 4 and tensor[2] == 12, name
    assert dst["output.weight"][2] == 8
    assert dst["blk.0.attn_qkv_gate.weight"][2] == 8
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    types = {0: "f32", 30: "bf16", 8: "q8_0", 12: "q4_k"}
    assert {n: t.lower() for n, t in rec["file"]["tensor_types"].items()} == {
        n: types[t[2]] for n, t in dst.items()}
    p, fit = _q4_fit(runner_bin, out, "--mtp")
    assert p.returncode == 0 and fit["verdict"]["code"] == "fits"
    greedy = _q4_greedy(runner_bin, out)
    spec = _q4_greedy(runner_bin, out, "--mtp", "--draft-k", "2")
    assert greedy.returncode == spec.returncode == 0
    assert greedy.stdout == spec.stdout


def test_qwen4_external_nextn_uses_each_files_count_declaration(
        runner_bin, qwen4_mtp_model, tmp_path):
    from test_qwen4_qsa import make
    from gguf_fixture import kau
    parent = make(tmp_path / "trunk-src.gguf", QWEN4EXP_TEST_HC_BF16="1")
    kv, meta, tensors = _q4_file(parent)
    trunk = tmp_path / "trunk.gguf"
    _q4_write(trunk, meta + kau("qwen4exp.expert_count_per_layer", [4] * 4),
              len(kv) + 1, _compact_q4(tensors, {i: [0, 2, 4, 7] for i in range(4)}))
    kv, meta, tensors = _q4_file(qwen4_mtp_model)
    tensors = {n: t for n, t in tensors.items() if n.startswith("blk.4.")}
    head, bad = tmp_path / "head.gguf", tmp_path / "bad-head.gguf"
    _q4_write(head, meta + kau("qwen4exp.expert_count_per_layer", [8] * 5),
              len(kv) + 1, tensors)
    _q4_write(bad, meta + kau("qwen4exp.expert_count_per_layer", [8] * 4 + [4]),
              len(kv) + 1, tensors)
    p, report = _q4_fit(runner_bin, trunk, "--mtp-file", str(head))
    assert p.returncode == 0 and report["verdict"]["code"] == "fits", report
    assert any(g["code"] == "qwen4_unverified" for g in report["gates"])
    a = _q4_greedy(runner_bin, trunk)
    b = _q4_greedy(runner_bin, trunk, "--mtp-file", str(head))
    assert a.returncode == b.returncode == 0 and a.stdout == b.stdout
    p, report = _q4_fit(runner_bin, trunk, "--mtp-file", str(bad))
    assert p.returncode != 0 and "companion expert_count_per_layer" in json.dumps(report)
    r = _q4_greedy(runner_bin, trunk, "--mtp-file", str(bad))
    assert r.returncode != 0 and b"companion expert_count_per_layer" in r.stderr


# ---- non-uniform pruned layers on the Apple GPU: each layer routes over ITS OWN expert count (the layer's router
# rows, selection bias, expert biases and scales), the model's count only sizing the scratch, as on CUDA. The
# selection-bias fixture's zero router leaves the bias alone to pick the experts; a plan that keeps only the
# low-bias experts of a layer is where a device reading the model's count would route to experts past the layer's
# end (measured 0.35 to 0.39 in log-probability before the layer's count was used). Scored twice: one token a
# forward (plain --score: the decode route, rows_max 1) and chunked (RUNNER_SCORE_CHUNKED=1: the prefill route,
# rows_max above 1, where RUNNER_METAL_MOE_MM picks the grouped-MMA experts or the per-token expert path; the
# grouped kernels announce themselves, so the log shows which ran). The dense prefill product is pinned to its
# identity route (RUNNER_METAL_MM=0: the default MMA tiles reassociate, 9.35e-5 on this fixture unpruned), so the
# bound measures the experts. Greedy text covers the prompt and decode. The fixture has 4 experts a layer.
@pytest.mark.parametrize("plan", [{0: [1, 2, 3], 1: [2, 3]}, {0: [0, 2, 3], 1: [1, 3]}, {1: [2, 3]}],
                         ids=["low-bias-kept", "interleaved", "one-layer"])
@pytest.mark.parametrize("moe_mm", ["1", "0"], ids=["grouped", "per-token"])
def test_metal_routes_each_pruned_layer_over_its_own_experts(runner_bin, pruneprobe_bias_model, tmp_path,
                                                              plan, moe_mm):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE,
                                     timeout=60).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("no Metal backend on this machine")
    plan_path, pruned = tmp_path / "plan.json", tmp_path / "pruned.gguf"
    _write_plan(plan_path, plan)
    proc = _prune(runner_bin, pruneprobe_bias_model, pruned, plan_path)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert [_router_ne1(pruned, l) for l in (0, 1)] == [len(plan.get(l, range(4))) for l in (0, 1)]
    text = "the quick brown fox jumps over the lazy dog and then the dog sleeps under the tree"
    env = {**os.environ, "RUNNER_METAL_MOE_MM": moe_mm, "RUNNER_METAL_MM": "0"}
    env.pop("RUNNER_SCORE_CHUNKED", None)
    outs = {}
    for mode, extra in (("solo", {}), ("chunked", {"RUNNER_SCORE_CHUNKED": "1"})):
        scores = {}
        for gpu in ("off", "99"):
            out = tmp_path / f"{mode}-{gpu}.json"
            trace = tmp_path / f"trace-{mode}-{gpu}.jsonl"
            p = subprocess.run([str(runner_bin), "-m", str(pruned), "--gpu", gpu, "-t", "2", "-c", "256",
                                "--score", "-p", text, "--score-out", str(out)], cwd=ROOT,
                               env={**env, **extra, "RUNNER_MOE_TRACE": str(trace)}, capture_output=True, timeout=120)
            err = p.stderr.decode(errors="replace")
            assert p.returncode == 0, err[-800:]
            if gpu == "99":
                route = next(json.loads(l[len("score: route "):]) for l in err.splitlines()
                             if l.startswith("score: route "))
                assert route["backend"] == "metal" and route["gpu_layers"] == route["layers"], route
                assert route["experts_on_host"] == 0 and not route["fallback"]
                rows = [json.loads(line) for line in trace.read_text().splitlines()]
                assert {r["layer"] for r in rows} == {0, 1}
                for row in rows:
                    size = len(plan.get(row["layer"], range(4)))
                    assert len(row["logits"]) == size
                    assert len(set(row["experts"])) == 2 and all(0 <= i < size for i in row["experts"])
                if mode == "solo":
                    assert set(route["paths"]) == {"solo"} and route["paths"]["solo"]["rows_max"] == 1, route
                else:
                    assert route["paths"]["keep"]["rows_max"] > 1, route
                assert ("MoE grouped-MMA prefill kernels on" in err) == (mode == "chunked" and moe_mm == "1"), err
            scores[gpu] = json.loads(out.read_text())
        a, b = scores["off"], scores["99"]
        assert a["tokens"] == b["tokens"]
        gap = max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))
        assert gap < 1e-4, (mode, gap)
    for gpu in ("off", "99"):
        g = subprocess.run([str(runner_bin), "-m", str(pruned), "--gpu", gpu, "-p", PROMPT, "-n", str(N_GEN),
                            "--temp", "0"], cwd=ROOT, env=env, capture_output=True, timeout=120)
        assert g.returncode == 0, g.stderr.decode(errors="replace")[-800:]
        outs[gpu] = g.stdout
    assert outs["99"] == outs["off"]
