"""Qwen4's sparse attention (QSA) on the CPU route (R22.11), on the toy fixture.

make-test-qwen4exp.py with QWEN4EXP_TEST_FUSED=1 writes a Qwen4 text export (compress ratio 4 on the attention
block); QWEN4EXP_TEST_TOPK=8 makes its budget 2 groups, so from position 11 on a row ranks more complete groups than
it may keep and attends a selection. The test reads the selection through RUNNER_QSA_TRACE and pins it through
RUNNER_QSA_REPLAY:
  - rows with no more complete groups than the budget attend every group; later rows keep exactly the budget;
  - a cut with equal scores keeps the lower group index (the fixture has one, gap 0);
  - a run's own selection replayed gives the same bytes and counts every imposed selection, none differing;
  - one changed group changes that row's output only, is counted, and is written by RUNNER_REPLAY_DIFFS;
  - the chunked score and the wide route select what the solo score selects;
  - the context past top_k stays held on CUDA unless RUNNER_ALLOW_UNVERIFIED_QWEN4=1 is set; a Metal build declines qwen4exp and runs on CPU;
  - the toy's geometry is not a checked one, so every route needs the developer switch, and says why;
  - counted as checked (RUNNER_TEST_QWEN4_CHECKED_TOY=1), it loads on the CPU route unasked, through the load path;
  - session images refuse a model whose index lives beside its KV rows;
  - speculative decoding (an MTP head, which rewinds across group boundaries) gives the greedy output.
R22.15, the MTP head's block (layer 4 on the toy, after the trunk's four) on the CPU route:
  - past the budget it selects as the trunk's layers do: each row's kept groups are the canonical score's top
    budget, a tie at the cut kept by the lower group index, recomputed here from the trace's own query and keys;
  - the byte gate holds past the budget at draft depth 1 and 2;
  - below the budget nothing moves: the head's logits there do not depend on whether its index is live.
The publisher ships no MTP forward (transformers 5.27.0 drops the head's weights on load), so the head is gated by
the byte gate, not by a reference.
The model's arithmetic against the publisher's is the fixture-scale anchor's (the R22.11 receipt), not this test's.
"""
import json
import math
import os
import platform
import pathlib
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from _no_device import NO_DEVICE  # noqa: E402

# whether this build's device backend takes qwen4exp: CUDA does; Metal declines it in its admission (metal.m) and
# runs it on the CPU, so a Metal build has no device route to hold (R22.11 PR 3a)
BACKEND_TAKES_QWEN4 = sys.platform != "darwin"
MACOS_HAS_QWEN4_METAL = sys.platform == "darwin" and int(platform.mac_ver()[0].split(".")[0] or 0) >= 15
TEXT = ("hello world one two three four five six seven eight nine ten hello world one two "
        "three four five six seven eight nine ten hello world")
GB = 2   # the budget in groups: top_k 8 / ratio 4


def make(path, **env):
    e = {**os.environ, "QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_TOPK": "8", **env}   # env may override either
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL, env=e)
    return path


@pytest.fixture(scope="module")
def sparse(tmp_path_factory):
    return make(tmp_path_factory.mktemp("qsa") / "q4.gguf")


def run(runner_bin, model, *args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("RUNNER_QSA", "RUNNER_MOE", "RUNNER_SCORE",
                                                                   "RUNNER_REPLAY", "RUNNER_TEST_SCORE_EXACT"))}
    e["RUNNER_ALLOW_UNVERIFIED_QWEN4"] = "1"   # the toy's geometry is not a checked one (R22.11)
    e.update({k: str(v) for k, v in env.items()})
    p = subprocess.run([str(runner_bin), "-m", str(model), *args], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=180, env=e)
    return p.returncode, p.stdout, p.stderr.decode(errors="replace")


def score(runner_bin, model, *extra, **env):
    rc, out, err = run(runner_bin, model, "--score", "-p", TEXT, "--gpu", "off", "-c", "256", "-t", "2",
                       *extra, **env)
    assert rc == 0, err[-600:]
    return json.loads(out), err


@pytest.mark.parametrize("kv", ["f16", "f32"])
def test_cpu_adapter_training_past_the_qsa_budget(runner_bin, sparse, tmp_path, kv):
    env = dict(NO_DEVICE, RUNNER_ALLOW_UNVERIFIED_QWEN4=0, RUNNER_TEST_QWEN4_CHECKED_TOY=1)
    args = ("--gpu", "off", "--kv", kv, "-c", "32", "-t", "2")
    rc, out, err = run(runner_bin, sparse, *args, "--info", "adapter", **env)
    assert rc == 0, err
    assert json.loads(out)["training"] == {"supported": True, "reason": None, "host": "cpu"}

    data = tmp_path / "train.txt"
    data.write_text(TEXT, encoding="utf-8")
    adapter = tmp_path / "adapter.gguf"
    rc, out, err = run(runner_bin, sparse, *args, "--train", str(data), "--train-ctx", "20",
                       "--train-steps", "2", "--train-out", str(adapter), **env)
    assert rc == 0, err
    losses = [json.loads(line)["loss"] for line in out.splitlines()]
    assert len(losses) == 2 and all(math.isfinite(loss) and loss > 0 for loss in losses)
    assert adapter.exists()
    train_report = err

    rc, out, err = run(runner_bin, sparse, *args, "--info", "fit", "--format", "json",
                       "--train-ctx", "20", **env)
    assert rc == 0, err
    training = json.loads(out)["estimate"]["training"]
    assert training["window"] == 20
    assert training["activation_tape_bytes"] == 5 * 20 * 4 * 32 * 4
    assert training["ple4_tape_bytes"] == 20 * (4 * 4 * 32 + 32 + 4) * 4
    assert training["qsa_tape_bytes"] == 20
    assert training["workspace_bytes"] == sum(value for key, value in training.items()
                                              if key.endswith("_bytes") and key != "workspace_bytes")
    assert f"workspace {training['workspace_bytes']} bytes" in train_report
    rc, out, err = run(runner_bin, sparse, *args, "--info", "fit", "--format", "json",
                       "--train-ctx", "8", **env)
    assert rc == 0, err
    dense = json.loads(out)["estimate"]["training"]
    assert dense["qsa_tape_bytes"] == 0 and dense["activation_tape_bytes"] == 5 * 8 * 4 * 32 * 4
    assert dense["workspace_bytes"] < training["workspace_bytes"]


@pytest.mark.parametrize("extra,reason", [
    (("--train-gpu",), "CPU-only"),
    (("--gpu", "auto"), "CPU-only"),
    (("--train-full",), "full-weight"),
    (("--train-teacher", "unused"), "cross-entropy only"),
    (("--mtp",), "does not use MTP"),
    ((), "CPU-only"),  # the transposed-product CUDA assist
])
def test_cpu_training_refuses_unsupported_modes(runner_bin, sparse, tmp_path, extra, reason):
    env = dict(NO_DEVICE)
    if not extra:
        env["RUNNER_TRAIN_GPU"] = "1"
    model = make(tmp_path / "mtp.gguf", QWEN4EXP_TEST_MTP="1") if extra == ("--mtp",) else sparse
    rc, _, err = run(runner_bin, model, "--gpu", "off", "-c", "32", "-t", "2",
                     "--train", str(tmp_path / "unused.txt"), *extra, **env)
    assert rc == 1 and "Qwen4 LoRA training" in err and reason in err, err
    if extra == ("--mtp",):
        rc, out, err = run(runner_bin, model, "--gpu", "off", "-c", "32", "-t", "2",
                           "--info", "adapter", "--mtp", **env)
        assert rc == 0, err
        training = json.loads(out)["training"]
        assert training["supported"] is False and reason in training["reason"]


def test_cpu_training_refuses_dpo(runner_bin, sparse, tmp_path):
    rc, _, err = run(runner_bin, sparse, "--gpu", "off", "-c", "32", "-t", "2",
                     "--train-dpo", str(tmp_path / "unused.jsonl"), **NO_DEVICE)
    assert rc == 1 and "Qwen4 LoRA training supports cross-entropy only" in err, err


@pytest.mark.parametrize("kv,head_dim", [("q8", 32), ("k8v4", 32), ("fp4", 32), ("q8", 8)])
def test_cpu_training_and_adapter_info_refuse_compressed_kv(runner_bin, tmp_path, kv, head_dim):
    # A narrow head would fall back to f16 for inference.
    model = make(tmp_path / "kv.gguf", QWEN4EXP_TEST_HEAD_DIM=str(head_dim))
    args = ("--gpu", "off", "--kv", kv, "-c", "32", "-t", "2")
    rc, out, err = run(runner_bin, model, *args, "--info", "adapter", **NO_DEVICE)
    assert rc == 0, err
    assert json.loads(out)["training"] == {
        "supported": False, "reason": "Qwen4 LoRA training requires f16 or f32 KV", "host": "cpu"
    }
    rc, _, err = run(runner_bin, model, *args, "--train", str(tmp_path / "unused.txt"), **NO_DEVICE)
    assert rc == 1 and "Qwen4 LoRA training requires f16 or f32 KV" in err, err


def test_cpu_training_refuses_an_adapter_on_a_frozen_hc_projection(runner_bin, sparse, tmp_path):
    adapter = tmp_path / "hc.gguf"
    subprocess.run([sys.executable, "-c", """
import sys
from gguf_fixture import kf, ks, write_gguf
name = "blk.0.hc_attn_down.weight"
weights = [(name + ".lora_a", [128, 4], bytes(128 * 4 * 4)),
           (name + ".lora_b", [4, 16], bytes(16 * 4 * 4))]
write_gguf(sys.argv[1], weights, [ks("general.type", "adapter"), ks("general.architecture", "qwen4exp"),
           ks("adapter.type", "lora"), kf("adapter.lora.alpha", 8)])
""", str(adapter)], cwd=ROOT / "scripts", check=True, stdout=subprocess.DEVNULL)
    rc, _, err = run(runner_bin, sparse, "--gpu", "off", "-c", "32", "-t", "2", "--lora", str(adapter),
                     "--train", str(tmp_path / "unused.txt"), **NO_DEVICE)
    assert rc == 1 and "hc_attn_down.weight.lora_a" in err and "does not carry" in err, err


def test_fused_and_split_mixers_share_a_trained_adapter(runner_bin, tmp_path):
    # Same fixture weights and no sparse rows. The saved projection names
    # must address the same logical slots when the base stores fused tensors.
    split = make(tmp_path / "split.gguf", QWEN4EXP_TEST_FUSED="0", QWEN4EXP_TEST_TOPK="24")
    fused = make(tmp_path / "fused.gguf", QWEN4EXP_TEST_TOPK="24")
    data = tmp_path / "train.jsonl"
    tokens = list(range(3, 23))
    data.write_text(json.dumps({"prompt_tokens": tokens[:4], "completion_tokens": tokens[4:]}) + "\n",
                    encoding="utf-8")
    args = ("--gpu", "off", "--kv", "f32", "-c", "24", "-t", "2")
    adapters = [tmp_path / "split-adapter.gguf", tmp_path / "fused-adapter.gguf"]
    for model, adapter in zip((split, fused), adapters):
        rc, _, err = run(runner_bin, model, *args, "--train", str(data), "--train-ctx", "20",
                         "--train-steps", "2", "--train-out", str(adapter), **NO_DEVICE)
        assert rc == 0, err
    scores = []
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(tokens), encoding="utf-8")
    for model in (split, fused):
        for adapter in adapters:
            rc, out, err = run(runner_bin, model, *args, "--lora", str(adapter),
                               "--score", "--score-ids", str(ids), **NO_DEVICE)
            assert rc == 0 and "19 adapted projections" in err, err
            scores.append(json.loads(out)["logprobs"])
    rc, out, err = run(runner_bin, fused, *args, "--score", "--score-ids", str(ids), **NO_DEVICE)
    assert rc == 0, err
    assert len(scores[0]) == len(tokens) - 1 and scores[0] != json.loads(out)["logprobs"]
    assert all(lp == scores[0] for lp in scores)


def test_released_layout_cpu_training_smoke(runner_bin, tmp_path):
    # Same block count, top-8 of 256 expert routing and fused projections
    # as the release, at toy width with a separate PLE table part.
    prefix = tmp_path / "q4"
    make(prefix, QWEN4EXP_TEST_LAYERS="40", QWEN4EXP_TEST_EXPERTS="256",
         QWEN4EXP_TEST_USED="8", QWEN4EXP_TEST_METADATA_SPLIT="1",
         QWEN4EXP_TEST_HC_BF16="1", QWEN4EXP_TEST_PLE_BF16="1", QWEN4EXP_TEST_CTX="8192")
    model = tmp_path / "q4-00001-of-00003.gguf"
    data = tmp_path / "train.txt"
    data.write_text(TEXT, encoding="utf-8")
    adapter = tmp_path / "layout.gguf"
    args = ("--gpu", "off", "-c", "32", "-t", "2")
    rc, out, err = run(runner_bin, model, *args, "--train", str(data), "--train-ctx", "20",
                       "--train-steps", "2", "--train-out", str(adapter), **NO_DEVICE)
    assert rc == 0 and "40 layers" in err and "split set of 3 parts" in err, err
    losses = [json.loads(line)["loss"] for line in out.splitlines()]
    assert len(losses) == 2 and all(math.isfinite(loss) and loss > 0 for loss in losses)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(list(range(3, 23))), encoding="utf-8")
    rc, out, err = run(runner_bin, model, *args, "--score", "--score-ids", str(ids), "--lora", str(adapter),
                       **NO_DEVICE)
    assert rc == 0 and "190 adapted projections" in err, err
    assert json.loads(out)["logprobs"]
    rc, out, err = run(runner_bin, model, "--gpu", "off", "-c", "8192", "--train-ctx", "8192",
                       "--info", "fit", "--format", "json", **NO_DEVICE)
    assert rc == 0, err
    training = json.loads(out)["estimate"]["training"]
    assert training["window"] == 8192
    assert training["activation_tape_bytes"] == 41 * 8192 * 4 * 32 * 4
    assert training["qsa_tape_bytes"] == 10 * 8192 * (8192 // 4 // 8)


def test_cpu_training_resumes_and_replays_sparse_qsa_on_the_same_binary(runner_bin, tmp_path):
    sparse = make(tmp_path / "q4.gguf")
    env = dict(NO_DEVICE, RUNNER_ALLOW_UNVERIFIED_QWEN4="0", RUNNER_TEST_QWEN4_CHECKED_TOY="1")
    data = tmp_path / "train.txt"
    data.write_text(TEXT, encoding="utf-8")
    args = ("--gpu", "off", "--train-kv-f32", "-c", "32", "--train-ctx", "20", "--train", str(data),
            "--train-steps", "4", "--save-every", "1", "--lr", "3e-3")
    whole, resumed = tmp_path / "whole.gguf", tmp_path / "resumed.gguf"
    rc, _, err = run(runner_bin, sparse, *args, "-t", "2", "--train-out", str(whole), **env)
    assert rc == 0, err
    c2 = str(whole) + ".step-00002"
    rc, _, err = run(runner_bin, sparse, *args, "-t", "3", "--train-resume", c2,
                     "--train-out", str(resumed), **env)
    assert rc == 0, err
    for suffix in ("", ".optim", ".step-00003", ".step-00003.optim", ".step-00004", ".step-00004.optim"):
        assert pathlib.Path(str(whole) + suffix).read_bytes() == pathlib.Path(str(resumed) + suffix).read_bytes()
    assert pathlib.Path(c2).read_bytes() != whole.read_bytes()
    record = str(whole) + ".train.json"
    assert json.loads(pathlib.Path(record).read_text())["determinism"] == "cpu-same-binary"
    cp = subprocess.run([str(runner_bin), "attest", "replay", record, "--segment", "2..4",
                         "--allow-same-binary", "-t", "3"], cwd=ROOT, capture_output=True, text=True,
                        timeout=180, env={**os.environ, **env})
    assert cp.returncode == 0 and "VERIFIED segment 2..4" in cp.stdout, cp.stdout + cp.stderr


def rows(trace_dir, layer=3):
    b = (trace_dir / f"groups-{layer:02}.i32").read_bytes()
    return [struct.unpack_from(f"<{GB}i", b, i * 4 * GB) for i in range(len(b) // (4 * GB))]


def gaps(trace_dir, layer=3):
    b = (trace_dir / f"group-gap-{layer:02}.f32").read_bytes()
    return struct.unpack(f"<{len(b) // 4}f", b)


def cuts(trace_dir, layer=3):
    b = (trace_dir / f"group-cut-{layer:02}.f32").read_bytes()
    return struct.unpack(f"<{len(b) // 4}f", b)


def test_selection_keeps_the_budget_and_ties_to_the_lower_group(runner_bin, sparse, tmp_path):
    plain, err = score(runner_bin, sparse)
    assert "qsa-replay" not in err
    traced, _ = score(runner_bin, sparse, RUNNER_QSA_TRACE=tmp_path / "t")
    assert traced["logprobs"] == plain["logprobs"]   # tracing changes nothing
    sel, gap, cut = rows(tmp_path / "t"), gaps(tmp_path / "t"), cuts(tmp_path / "t")
    assert len(sel) == plain["n_tokens"] - 1 and len(cut) == len(gap)
    # the scores' own inputs (R22.11 PR 3c): a query a position (2 heads of 8 on the toy) and a key a complete group
    q = (tmp_path / "t" / "q-03.f32").read_bytes()
    keys = (tmp_path / "t" / "group-keys-03.f32").read_bytes()
    assert len(q) == len(gap) * 2 * 8 * 4 and len(keys) == (len(gap) // 4) * 8 * 4
    assert all(v == v for v in struct.unpack(f"<{len(q) // 4}f", q))
    for p, r in enumerate(sel):
        complete = (p + 1) // 4
        if complete <= GB:   # every complete group, -1 after them; no cut, so no gap
            assert list(r) == list(range(complete)) + [-1] * (GB - complete)
            assert gap[p] != gap[p] and cut[p] != cut[p]
        else:                # exactly the budget, ascending, all complete groups
            assert len(set(r)) == GB and list(r) == sorted(r) and all(0 <= g < complete for g in r)
            # the cut is a score (relu sums: never negative) and the gap is it less a score no larger
            assert 0 <= gap[p] <= cut[p] < float("inf")
    ties = [p for p in range(len(gap)) if gap[p] == 0]
    assert ties, "the fixture holds a tie at a cut"
    # at the first tie, impose each dropped group in place of a kept one: the swap whose scores are equal is the
    # tie, and Runner must have kept the lower index of the two
    p = ties[0]
    kept = list(sel[p])
    found = False
    for drop in [g for g in range((p + 1) // 4) if g not in kept]:
        for i in range(GB):
            alt = sorted(kept[:i] + kept[i + 1:] + [drop])
            rep = tmp_path / f"r{drop}-{i}"
            rep.mkdir()
            b = bytearray((tmp_path / "t" / "groups-03.i32").read_bytes())
            struct.pack_into(f"<{GB}i", b, p * 4 * GB, *alt)
            (rep / "groups-03.i32").write_bytes(bytes(b))
            score(runner_bin, sparse, RUNNER_QSA_REPLAY=rep, RUNNER_REPLAY_DIFFS=rep / "d.jsonl")
            d = json.loads((rep / "d.jsonl").read_text().splitlines()[0])
            sc = {int(k): v for k, v in d["own_score"].items()}
            if sc[d["own_only"][0]] == sc[d["imposed_only"][0]]:
                assert d["own_only"][0] < d["imposed_only"][0]   # equal scores: the lower group was kept
                found = True
    assert found, "no swap at the tied cut had equal scores"


def test_replay_of_its_own_selection_is_byte_identical(runner_bin, sparse, tmp_path):
    plain, _ = score(runner_bin, sparse, RUNNER_QSA_TRACE=tmp_path / "t")
    same, err = score(runner_bin, sparse, RUNNER_QSA_REPLAY=tmp_path / "t")
    assert same["logprobs"] == plain["logprobs"]
    sparse_rows = sum(1 for p in range(plain["n_tokens"] - 1) if (p + 1) // 4 > GB)
    assert (f"qsa-replay: layer 3: {sparse_rows} selections imposed, 0 of them differed from this run's own "
            "(0 groups swapped); 0 sparse rows had no recorded row") in err


def test_one_changed_group_moves_its_row_and_is_counted(runner_bin, sparse, tmp_path):
    plain, _ = score(runner_bin, sparse, RUNNER_QSA_TRACE=tmp_path / "t")
    rep = tmp_path / "r"
    rep.mkdir()
    b = bytearray((tmp_path / "t" / "groups-03.i32").read_bytes())
    p = 40
    a, c = struct.unpack_from(f"<{GB}i", b, p * 4 * GB)
    other = next(g for g in range((p + 1) // 4) if g not in (a, c))
    struct.pack_into(f"<{GB}i", b, p * 4 * GB, *sorted((a, other)))
    (rep / "groups-03.i32").write_bytes(bytes(b))
    diffs = tmp_path / "diffs.jsonl"
    moved, err = score(runner_bin, sparse, RUNNER_QSA_REPLAY=rep, RUNNER_REPLAY_DIFFS=diffs)
    changed = [i for i, (x, y) in enumerate(zip(plain["logprobs"], moved["logprobs"])) if x != y]
    assert changed == [p]   # one attention layer: only that row's prediction moves
    assert "1 of them differed from this run's own (1 groups swapped)" in err
    line = json.loads(diffs.read_text().splitlines()[0])
    assert (line["kind"], line["pos"], line["layer"]) == ("groups", p, 3)
    assert line["imposed_only"] == [other] and line["own_only"] == [c]


def test_replay_refuses_a_group_the_row_cannot_see(runner_bin, sparse, tmp_path):
    score(runner_bin, sparse, RUNNER_QSA_TRACE=tmp_path / "t")
    b = bytearray((tmp_path / "t" / "groups-03.i32").read_bytes())
    struct.pack_into("<i", b, 20 * 4 * GB, 999)
    (tmp_path / "t" / "groups-03.i32").write_bytes(bytes(b))
    rc, _, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "off", "-c", "256",
                     RUNNER_QSA_REPLAY=tmp_path / "t")
    assert rc != 0 and "outside this row's" in err


def test_chunked_and_wide_routes_select_what_solo_selects(runner_bin, sparse, tmp_path):
    score(runner_bin, sparse, RUNNER_QSA_TRACE=tmp_path / "solo")
    score(runner_bin, sparse, "-b", "16", RUNNER_SCORE_CHUNKED=1, RUNNER_QSA_TRACE=tmp_path / "keep")
    wide, _ = score(runner_bin, sparse, "-b", "64", RUNNER_SCORE_CHUNKED=1, RUNNER_SCORE_ROWS=64,
                    RUNNER_QSA_TRACE=tmp_path / "wide")
    keep64, _ = score(runner_bin, sparse, "-b", "64", RUNNER_SCORE_CHUNKED=1, RUNNER_SPEC_BATCH=64)
    assert rows(tmp_path / "keep") == rows(tmp_path / "solo") == rows(tmp_path / "wide")
    assert wide["logprobs"] == keep64["logprobs"]   # the wide route and the keep route at one width
    assert "batch" in wide["score_route"]["paths"]


def test_wide_route_needs_the_chunked_host_score(runner_bin, sparse):
    rc, _, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "off", "-c", "256",
                     RUNNER_SCORE_ROWS=64)
    assert rc != 0 and "RUNNER_SCORE_ROWS" in err


@pytest.mark.skipif(
    not MACOS_HAS_QWEN4_METAL,
    reason="the Qwen4 Metal library requires macOS 15 or later",
)
@pytest.mark.parametrize("kv", ["f16", "f32"])
def test_metal_qwen4_projections_keep_sparse_score_and_draft(runner_bin, tmp_path, kv):
    model = make(tmp_path / "metal-qwen4.gguf", QWEN4EXP_TEST_MTP="1")
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2", "--kv", kv)
    rc, cpu, err = run(runner_bin, model, *args, "--gpu", "off")
    assert rc == 0, err
    metal_env = dict(RUNNER_QWEN4_METAL=1, RUNNER_DEBUG_ROUTE=1)
    rc, gpu, err = run(runner_bin, model, *args, **metal_env)
    assert rc == 0 and "Qwen4 Metal projections active" in err, err
    c, g = json.loads(cpu), json.loads(gpu)
    assert c["tokens"] == g["tokens"] and len(g["tokens"]) > 8
    prefix = "score: route "
    route = json.loads(next(line[len(prefix):] for line in err.splitlines() if line.startswith(prefix)))
    assert route["backend"] == "metal" and route["kernels"]["metal_projections"] > len(g["tokens"])
    assert route["kv"] == kv
    assert route["kernels"]["metal_qwen4_attention"] > 0
    assert route["kernels"]["metal_qwen4_deltanet"] > 0
    assert g["logprobs"] == pytest.approx(c["logprobs"], abs=1e-4, rel=0)
    args = ("-p", TEXT[:46], "-n", "12", "--temp", "0", "-c", "128", "-b", "8", "-t", "2", "--kv", kv)
    rc, greedy, err = run(runner_bin, model, *args, **metal_env)
    assert rc == 0, err
    rc, draft, err = run(runner_bin, model, *args, "--mtp", "--draft-k", "2", **metal_env)
    assert rc == 0 and draft == greedy, err


@pytest.mark.skipif(not MACOS_HAS_QWEN4_METAL, reason="the Qwen4 Metal library requires macOS 15 or later")
def test_metal_qwen4_server_reports_its_expert_route(runner_bin, sparse, tmp_path):
    sys.path.insert(0, str(ROOT / "tests" / "conformance"))
    from harness import RunnerServer

    cpu_note = "its experts are running on the CPU"
    env = dict(os.environ, RUNNER_ALLOW_UNVERIFIED_QWEN4="1", RUNNER_QWEN4_METAL="1")
    for gpu in ("off", "auto"):
        log = tmp_path / f"server-{gpu}.log"
        with RunnerServer(runner_bin, str(sparse), ctx=64,
                          extra_args=["--gpu", gpu], env=env, log_path=str(log)):
            pass
        banner = log.read_text(encoding="utf-8")
        if gpu == "auto":
            assert "Qwen4 Metal projections active" in banner
            assert cpu_note not in banner
        else:
            assert cpu_note in banner


def test_context_past_top_k_is_admitted_on_cuda_and_on_cpu(runner_bin, sparse):
    # R22.13: CUDA admits QSA up to the checked cap (33,215, same as CPU), with no top_k hold
    # in --info fit or at load; a Metal build declines qwen4exp and runs on CPU at its cap.
    rc, out, err = run(runner_bin, sparse, "--info", "fit", "-c", "64", **NO_DEVICE,
                       RUNNER_TEST_QWEN4_DEVICE_ROUTE=1, RUNNER_ALLOW_UNVERIFIED_QWEN4=0)
    fit_out = out.decode("utf-8", "replace")
    assert rc == 0 and "--gpu off admits more" not in fit_out, (fit_out[-400:], err[-400:])
    rc, _, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "64", **NO_DEVICE,
                     RUNNER_TEST_QWEN4_DEVICE_ROUTE=1, RUNNER_ALLOW_UNVERIFIED_QWEN4=1)
    assert rc == 0 and "--gpu off admits more" not in err, err[-400:]
    rc, _, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "64", "--gpu", "off")
    assert rc == 0, err[-400:]


def test_a_backend_that_declines_the_model_leaves_the_cpu_cap(runner_bin, sparse):
    """R22.11 PR 3a: the route is decided after the backend has said whether it takes the model, by the same
    admission its device start makes (gpu_takes). A backend that declines it (by the decline seam on a CUDA build;
    for real on a Metal build) runs it on the CPU at the CPU's cap with no --gpu off and no hold, and says why
    once."""
    seams = dict(RUNNER_TEST_QWEN4_DEVICE_ROUTE=1, RUNNER_ALLOW_UNVERIFIED_QWEN4=1)
    if BACKEND_TAKES_QWEN4:
        seams["RUNNER_TEST_GPU_DECLINE"] = 1
    rc, out, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "64", **seams)
    assert rc == 0 and out and "--gpu off admits more" not in err, err[-400:]
    # the reason prints EXACTLY once (the route's ask is quiet, the start's is aloud: a flag left set would
    # silence it, one never set would print it twice), and a declined model opens no device: no backend or
    # driver line beside it
    gpu_lines = [l for l in err.splitlines() if l.startswith("gpu:")]
    reason = "declined by RUNNER_TEST_GPU_DECLINE" if BACKEND_TAKES_QWEN4 else "is not on the metal backend yet"
    assert len(gpu_lines) == 1 and reason in gpu_lines[0], gpu_lines


@pytest.mark.skipif(not BACKEND_TAKES_QWEN4, reason="a Metal build declines qwen4exp: no device start to fail")
def test_a_device_start_that_fails_leaves_the_cpu_cap(runner_bin, sparse):
    """When the device does not start (the seam stands in for a device, and none is visible), the CPU fallback
    still runs a prompt longer than top_k (8 tokens on this toy)."""
    rc, out, err = run(runner_bin, sparse, "-p", TEXT, "-n", "2", **NO_DEVICE,
                       RUNNER_TEST_QWEN4_DEVICE_ROUTE=1, RUNNER_ALLOW_UNVERIFIED_QWEN4=1)
    assert rc == 0 and out, err[-600:]


def test_a_checked_geometry_loads_on_the_cpu_and_cuda_routes_unasked(runner_bin, sparse):
    # the LOAD path with a geometry counted as checked (RUNNER_TEST_QWEN4_CHECKED_TOY=1 counts the toy's):
    # both CPU (--gpu off) and CUDA (device route) run unasked without RUNNER_ALLOW_UNVERIFIED_QWEN4=1
    rc, out, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "16", "--gpu", "off",
                       RUNNER_ALLOW_UNVERIFIED_QWEN4=0, RUNNER_TEST_QWEN4_CHECKED_TOY=1)
    assert rc == 0 and out and "RUNNER_ALLOW_UNVERIFIED_QWEN4" not in err, err[-400:]
    rc, out, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "16",
                       RUNNER_ALLOW_UNVERIFIED_QWEN4=0, RUNNER_TEST_QWEN4_CHECKED_TOY=1, RUNNER_TEST_QWEN4_DEVICE_ROUTE=1)
    assert rc == 0 and out and "the device route not yet" not in err and "RUNNER_ALLOW_UNVERIFIED_QWEN4" not in err, err[-400:]


def test_a_geometry_not_checked_needs_the_switch_on_every_route(runner_bin, sparse):
    # the toy is not the checked geometry: refused without the switch on the CPU route too, and it says why
    rc, out, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "16", "--gpu", "off",
                       RUNNER_ALLOW_UNVERIFIED_QWEN4=0)
    assert rc != 0 and not out and "this file's geometry is not one checked" in err, err[-400:]
    assert "33215 tokens on CPU and CUDA" in err, err[-400:]
    rc, _, err = run(runner_bin, sparse, "-p", "hi", "-n", "1", "-c", "16", "--gpu", "off")
    assert rc == 0 and "geometry is not checked" in err, err[-400:]


def test_session_image_refuses_a_live_index(runner_bin, sparse, tmp_path):
    rc, _, err = run(runner_bin, sparse, "-p", "hello world one two three", "-n", "2", "--temp", "0",
                     "--gpu", "off", "-c", "64", "--session-out", str(tmp_path / "s.bin"))
    assert rc != 0 and "sparse-attention index" in err


def test_score_ids_scores_the_files_ids(runner_bin, sparse, tmp_path):
    plain, _ = score(runner_bin, sparse)
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(plain["tokens"]))
    rc, out, err = run(runner_bin, sparse, "--score", "--score-ids", str(ids), "--gpu", "off", "-c", "256")
    assert rc == 0, err[-400:]
    got = json.loads(out)
    assert got["tokens"] == plain["tokens"] and got["logprobs"] == plain["logprobs"] and got["n_special"] == 0
    # --score-tokens N scores the file's first N ids, however long the file
    ids.write_text(json.dumps(plain["tokens"] * 20))
    rc, out, err = run(runner_bin, sparse, "--score", "--score-ids", str(ids), "--score-tokens", "40",
                       "--gpu", "off", "-c", "64")
    assert rc == 0, err[-400:]
    assert json.loads(out)["tokens"] == (plain["tokens"] * 20)[:40]
    ids.write_text(json.dumps([1, 2, 10 ** 6]))
    rc, _, err = run(runner_bin, sparse, "--score", "--score-ids", str(ids), "--gpu", "off", "-c", "256")
    assert rc != 0 and "not a token id of this vocabulary" in err
    rc, _, err = run(runner_bin, sparse, "--score", "--score-ids", str(ids), "-p", "x", "--gpu", "off")
    assert rc != 0 and "drop -p/-f" in err


def test_speculative_decoding_keeps_the_greedy_output(runner_bin, tmp_path):
    model = make(tmp_path / "q4mtp.gguf", QWEN4EXP_TEST_MTP="1")
    args = ("-p", TEXT[:60], "-n", "48", "--temp", "0", "--gpu", "off", "-c", "160", "-t", "2")
    rc, greedy, err = run(runner_bin, model, *args)
    assert rc == 0, err[-400:]
    rc, spec, err = run(runner_bin, model, *args, "--mtp")
    assert rc == 0, err[-400:]
    assert spec == greedy


# R22.15: the MTP head's block on the toy is layer LAYERS (4), traced as its own layer
HEAD = 4
MTP_ARGS = ("--temp", "0", "--gpu", "off", "-c", "160", "-t", "2")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def canonical_scores(q, keys, cg, heads=2, dim=8):
    """src/qsa_score.h's scores at the toy's dim (8: no 32-wide step, the tail only), in float32 steps."""
    root = f32(dim ** 0.5)
    out = []
    for g in range(cg):
        k = keys[g * dim:(g + 1) * dim]
        s = 0.0
        for h in range(heads):
            qh = q[h * dim:(h + 1) * dim]
            d = 0.0
            for i in range(dim):
                d = f32(d + f32(qh[i] * k[i]))
            s = f32(s + (d if d > 0 else 0.0))
        out.append(f32(s / root))
    return out


def head_trace(runner_bin, model, tmp_path, *args, **env):
    t = tmp_path / "t"
    rc, out, err = run(runner_bin, model, "-p", TEXT[:60], "-n", "48", *MTP_ARGS, "--mtp", *args,
                       RUNNER_QSA_TRACE=t, **env)
    assert rc == 0, err[-400:]
    return t, out


def test_the_mtp_heads_block_selects_past_the_budget_as_the_trunk_does(runner_bin, tmp_path):
    model = make(tmp_path / "q4mtp.gguf", QWEN4EXP_TEST_MTP="1")
    t, _ = head_trace(runner_bin, model, tmp_path)
    assert (t / f"groups-{HEAD:02}.i32").exists(), "the head's block selected nothing (it ran dense)"
    sel, gap = rows(t, HEAD), gaps(t, HEAD)
    q = struct.unpack_from(f"<{len(sel) * 16}f", (t / f"q-{HEAD:02}.f32").read_bytes())
    kb = (t / f"group-keys-{HEAD:02}.f32").read_bytes()
    keys = struct.unpack(f"<{len(kb) // 4}f", kb)
    sparse = ties = 0
    for p, r in enumerate(sel):
        complete = (p + 1) // 4
        if complete <= GB:
            assert list(r) == list(range(complete)) + [-1] * (GB - complete)
            continue
        sparse += 1
        sc = canonical_scores(q[p * 16:(p + 1) * 16], keys, complete)
        want = sorted(sorted(range(complete), key=lambda g: (-sc[g], g))[:GB])
        assert list(r) == want, (p, r, want, sc)
        kept_min = min(sc[g] for g in want)
        if any(sc[g] == kept_min for g in range(complete) if g not in want):
            ties += 1   # a tie at the cut: the lower group was kept (want orders equal scores by index)
            assert gap[p] == 0
    assert sparse > 10, "the head's rows never passed the budget"
    assert ties, "the head's rows hold no tie at a cut"


@pytest.mark.parametrize("depth", [1, 2])
def test_speculative_decoding_past_the_budget_keeps_the_greedy_output(runner_bin, tmp_path, depth):
    model = make(tmp_path / "q4mtp.gguf", QWEN4EXP_TEST_MTP="1")
    rc, greedy, err = run(runner_bin, model, "-p", TEXT[:60], "-n", "48", *MTP_ARGS)
    assert rc == 0, err[-400:]
    t, spec = head_trace(runner_bin, model, tmp_path, "--draft-k", str(depth))
    assert spec == greedy
    assert (t / f"groups-{HEAD:02}.i32").exists(), "the head's block selected nothing (it ran dense)"
    assert sum(1 for r in rows(t, HEAD) if -1 not in r) > 10   # the head's rows did select


def test_below_the_budget_the_heads_logits_do_not_move(runner_bin, tmp_path):
    # the same weights with a budget no row reaches (top_k 2048): the head never selects. Its drafts for positions
    # whose row has no more complete groups than the toy's budget (pos <= 11) are the same bytes either way.
    live = make(tmp_path / "live.gguf", QWEN4EXP_TEST_MTP="1")
    dense = make(tmp_path / "dense.gguf", QWEN4EXP_TEST_MTP="1", QWEN4EXP_TEST_TOPK="2048")
    dumps = []
    for m in (live, dense):
        d = tmp_path / f"{m.stem}.dump"
        rc, _, err = run(runner_bin, m, "-p", "hi", "-n", "24", *MTP_ARGS, "--mtp",
                         RUNNER_MTP_DUMP=d)
        assert rc == 0, err[-400:]
        dumps.append([ln for ln in d.read_text().splitlines() if int(ln.split()[2]) <= 11])
    assert dumps[0] and dumps[0] == dumps[1]


def _cuda_visible(runner_bin):
    p = subprocess.run([str(runner_bin), "--caps"], capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        return False
    try:
        gpu = json.loads(p.stdout).get("gpu") or {}
    except json.JSONDecodeError:
        return False
    return gpu.get("backend") == "cuda"


@pytest.mark.parametrize("gpu_args", [("--gpu", "auto"), ("--gpu-layers", "2")],
                         ids=["full-offload", "partial-split"])
def test_cuda_fallback_pos0_restores_ple4_conv_history(runner_bin, tmp_path, gpu_args):
    """R6.161.20: CUDA fallback at pos 0 (RUNNER_CUDA_INJECT_FAILURE=1) must restore host ple4_conv_hist."""
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    model = make(tmp_path / "q4ple.gguf", QWEN4EXP_TEST_TOPK="2048")
    rc, cpu_s, err = run(runner_bin, model, "--score", "-p", TEXT, "--gpu", "off", "--kv", "f32", "-c", "256")
    assert rc == 0, err[-400:]
    cpu_sc = json.loads(cpu_s)
    rc, fb1_s, err = run(runner_bin, model, "--score", "-p", TEXT, *gpu_args, "--kv", "f32", "-c", "256",
                         RUNNER_CUDA_INJECT_FAILURE="1")
    assert rc == 0 and "continuing on CPU" in err, err[-600:]
    fb1_sc = json.loads(fb1_s)
    assert fb1_sc["tokens"] == cpu_sc["tokens"]
    assert fb1_sc["logprobs"] == cpu_sc["logprobs"], (
        f"pos-0 fallback diverged: max |dlp|="
        f"{max(abs(a - b) for a, b in zip(fb1_sc['logprobs'], cpu_sc['logprobs'])):.3e}"
    )


@pytest.mark.parametrize("gpu_args", [("--gpu", "auto"), ("--gpu-layers", "2")],
                         ids=["full-offload", "partial-split"])
def test_cuda_fallback_decode_restores_nonzero_ple4_conv_history(runner_bin, tmp_path, gpu_args):
    """R6.161.20: CUDA fallback at first decode step (RUNNER_CUDA_INJECT_FAILURE=2, non-zero PLE4 history)."""
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    model = make(tmp_path / "q4ple2.gguf", QWEN4EXP_TEST_TOPK="2048")
    gargs = ("-p", TEXT[:60], "-n", "8", "--temp", "0", "--kv", "f32", "-c", "256")
    rc, cpu_g, err = run(runner_bin, model, *gargs, "--gpu", "off")
    assert rc == 0, err[-400:]
    rc, fb2_g, err = run(runner_bin, model, *gargs, *gpu_args, RUNNER_CUDA_INJECT_FAILURE="2")
    assert rc == 0 and "continuing on CPU" in err, err[-600:]
    assert fb2_g == cpu_g, f"decode-step fallback diverged:\n  fb2={fb2_g!r}\n  cpu={cpu_g!r}"


def test_cuda_qsa_matches_cpu_with_replay_and_trace(runner_bin, sparse, tmp_path):
    """R22.13 PR 3d: on a CUDA host, QSA runs past top_k on the device with trace, replay, diffs and MTP."""
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    cpu_tr = tmp_path / "cpu-tr"
    gpu_tr = tmp_path / "gpu-tr"
    cpu_out, _ = score(runner_bin, sparse, "--kv", "f32", RUNNER_QSA_TRACE=cpu_tr)
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", RUNNER_QSA_TRACE=gpu_tr)
    assert rc == 0 and "gpu: CUDA" in err, err[-600:]
    gpu_own = json.loads(out)
    # replay CPU's selections onto CUDA and compare logprobs
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", RUNNER_QSA_REPLAY=cpu_tr)
    assert rc == 0 and "gpu: CUDA" in err and "qsa-replay:" in err, err[-600:]
    gpu_rep = json.loads(out)
    assert gpu_rep["tokens"] == cpu_out["tokens"]
    max_dlp = max(abs(a - b) for a, b in zip(gpu_rep["logprobs"], cpu_out["logprobs"]))
    assert max_dlp < 1e-4, f"CUDA QSA under CPU replay diverged: max |dlp| = {max_dlp}"
    # flip one group on the last scored sparse row and check RUNNER_REPLAY_DIFFS + single-row impact
    n = len(gpu_own["tokens"])
    pos = n - 2
    assert (pos + 1) // 4 > GB
    alt = tmp_path / "alt"
    alt.mkdir()
    buf = bytearray((gpu_tr / "groups-03.i32").read_bytes())
    old = list(struct.unpack_from(f"<{GB}i", buf, pos * GB * 4))
    other = next(g for g in range((pos + 1) // 4) if g not in old)
    struct.pack_into(f"<{GB}i", buf, pos * GB * 4, old[0], other)
    (alt / "groups-03.i32").write_bytes(buf)
    diffs = tmp_path / "diffs.jsonl"
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", RUNNER_QSA_REPLAY=alt, RUNNER_REPLAY_DIFFS=diffs)
    assert rc == 0 and "1 of them differed from this run's own (1 groups swapped)" in err, err[-600:]
    changed = json.loads(out)
    assert changed["logprobs"][:pos] == gpu_own["logprobs"][:pos]
    assert changed["logprobs"][pos] != gpu_own["logprobs"][pos]
    lines = [json.loads(l) for l in diffs.read_text().splitlines() if l.strip()]
    assert len(lines) == 1 and lines[0]["kind"] == "groups" and lines[0]["pos"] == pos and lines[0]["layer"] == 3
    # chunked 64-wide CUDA score under replay matches solo CUDA score
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", "-b", "64", RUNNER_SCORE_CHUNKED=1, RUNNER_SPEC_BATCH=64,
                       RUNNER_QSA_REPLAY=cpu_tr)
    assert rc == 0 and "gpu: CUDA" in err, err[-600:]
    gpu_chunked = json.loads(out)
    max_chunk_dlp = max(abs(a - b) for a, b in zip(gpu_chunked["logprobs"], cpu_out["logprobs"]))
    assert max_chunk_dlp < 1e-4, f"CUDA chunked-64 QSA under CPU replay diverged: max |dlp| = {max_chunk_dlp}"
    # greedy generation + MTP on CUDA match each other past top_k
    mtp_model = make(tmp_path / "q4mtp-cuda.gguf", QWEN4EXP_TEST_MTP="1")
    gargs = ("-p", TEXT[:60], "-n", "24", "--temp", "0", "--gpu", "auto", "--kv", "f32", "-c", "160")
    rc, greedy, err = run(runner_bin, mtp_model, *gargs)
    assert rc == 0 and "gpu: CUDA" in err, err[-600:]
    rc, spec, err = run(runner_bin, mtp_model, *gargs, "--mtp")
    assert rc == 0 and "gpu: CUDA" in err, err[-600:]
    assert spec == greedy
    # Runtime device failure fallback from full-offload CUDA restores host PLE4
    # conv history, allocates CPU QSA scratch at gpu_release_to_cpu, and matches
    # pure CPU sparse logprobs and selected groups bit for bit.
    fb_tr = tmp_path / "fb-tr"
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", RUNNER_CUDA_INJECT_FAILURE="1", RUNNER_QSA_TRACE=fb_tr)
    assert rc == 0 and "continuing on CPU" in err, err[-600:]
    fb = json.loads(out)
    assert fb["tokens"] == cpu_out["tokens"] and fb["logprobs"] == cpu_out["logprobs"]
    assert (fb_tr / "groups-03.i32").read_bytes() == (cpu_tr / "groups-03.i32").read_bytes()
    # Runtime failure on the first decode step (RUNNER_CUDA_INJECT_FAILURE=2)
    # with non-zero PLE4 history and live sparse QSA state past top_k: greedy
    # -n 8 must match the CPU route byte for byte under both resident and paged QSA.
    fb2_args = ("-p", TEXT[:60], "-n", "8", "--temp", "0", "--kv", "f32", "-c", "256")
    rc, cpu_fb2, err = run(runner_bin, sparse, *fb2_args, "--gpu", "off")
    assert rc == 0, err[-400:]
    for paged_flag in ("0", "1"):
        rc, gpu_fb2, err = run(runner_bin, sparse, *fb2_args, "--gpu", "auto",
                               RUNNER_TEST_QSA_PAGED=paged_flag, RUNNER_CUDA_INJECT_FAILURE="2")
        assert rc == 0 and "continuing on CPU" in err, (paged_flag, err[-600:])
        assert gpu_fb2 == cpu_fb2, (
            f"decode-step fallback (paged={paged_flag}) diverged:\n"
            f"  fb2={gpu_fb2!r}\n  cpu={cpu_fb2!r}"
        )


def test_qsa_kraw_ring_wrap_cpu(runner_bin, sparse, tmp_path):
    """R22.16 PR 4: bounded qsa_kraw ring wraps cleanly past 576 rows on CPU."""
    base, _ = score(runner_bin, sparse)
    toks = (base["tokens"] * 20)[:640]
    ids = tmp_path / "ring-ids.json"
    ids.write_text(json.dumps(toks))
    rc, out_solo, err_solo = run(runner_bin, sparse, "--score", "--score-ids", str(ids),
                                 "--gpu", "off", "-c", "700", "-t", "2")
    assert rc == 0, err_solo[-400:]
    solo = json.loads(out_solo)
    assert len(solo["logprobs"]) == len(toks) - 1 and all(math.isfinite(x) for x in solo["logprobs"])
    rc, out_ch, err_ch = run(runner_bin, sparse, "--score", "--score-ids", str(ids),
                             "--gpu", "off", "-c", "700", "-b", "64", "-t", "2",
                             RUNNER_SCORE_CHUNKED=1, RUNNER_SPEC_BATCH=64)
    assert rc == 0, err_ch[-400:]
    chunked = json.loads(out_ch)
    max_dlp = max(abs(a - b) for a, b in zip(solo["logprobs"], chunked["logprobs"]))
    assert max_dlp < 1e-4, f"CPU QSA ring wrap solo vs chunked-64 diverged: max |dlp| = {max_dlp}"


def test_cuda_qsa_paged_matches_resident(runner_bin, sparse, tmp_path):
    """R22.16 PR 4: paged QSA K/V matches resident QSA bit for bit across all offered KV formats."""
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    for kv in ("f32", "f16", "q8", "k8v4", "fp4"):
        rc_r, out_r, err_r = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto",
                                 "--kv", kv, "-c", "256", RUNNER_TEST_QSA_PAGED="0")
        assert rc_r == 0 and "QSA K/V resident" in err_r, (kv, err_r[-600:])
        rc_p, out_p, err_p = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto",
                                 "--kv", kv, "-c", "256", RUNNER_TEST_QSA_PAGED="1")
        assert rc_p == 0 and "QSA K/V paged" in err_p, (kv, err_p[-600:])
        res = json.loads(out_r)
        pag = json.loads(out_p)
        assert pag["tokens"] == res["tokens"], kv
        assert pag["logprobs"] == res["logprobs"], (
            f"paged vs resident QSA differed under --kv {kv}: "
            f"max |dlp|={max(abs(a - b) for a, b in zip(pag['logprobs'], res['logprobs']))}"
        )
    # chunked-64 prefill + replay + trace under paged mode
    cpu_tr = tmp_path / "cpu-tr-p"
    cpu_out, _ = score(runner_bin, sparse, "--kv", "f32", RUNNER_QSA_TRACE=cpu_tr)
    rc, out, err = run(runner_bin, sparse, "--score", "-p", TEXT, "--gpu", "auto", "--kv", "f32",
                       "-c", "256", "-b", "64", RUNNER_SCORE_CHUNKED=1, RUNNER_SPEC_BATCH=64,
                       RUNNER_TEST_QSA_PAGED="1", RUNNER_QSA_REPLAY=cpu_tr)
    assert rc == 0 and "QSA K/V paged" in err and "qsa-replay:" in err, err[-600:]
    pag_ch = json.loads(out)
    max_dlp = max(abs(a - b) for a, b in zip(pag_ch["logprobs"], cpu_out["logprobs"]))
    assert max_dlp < 1e-4, f"paged chunked-64 QSA under CPU replay diverged: max |dlp| = {max_dlp}"
    # MTP speculative decode under paged QSA matches resident greedy byte for byte
    mtp_model = make(tmp_path / "q4mtp-paged.gguf", QWEN4EXP_TEST_MTP="1")
    gargs = ("-p", TEXT[:60], "-n", "24", "--temp", "0", "--gpu", "auto", "--kv", "f16", "-c", "160")
    rc, res_g, err = run(runner_bin, mtp_model, *gargs, RUNNER_TEST_QSA_PAGED="0")
    assert rc == 0 and "QSA K/V resident" in err, err[-600:]
    rc, pag_g, err = run(runner_bin, mtp_model, *gargs, RUNNER_TEST_QSA_PAGED="1")
    assert rc == 0 and "QSA K/V paged" in err, err[-600:]
    rc, pag_s, err = run(runner_bin, mtp_model, *gargs, "--mtp", RUNNER_TEST_QSA_PAGED="1")
    assert rc == 0 and "QSA K/V paged" in err, err[-600:]
    assert pag_g == res_g and pag_s == pag_g
    # Real head width (256) with dense spans past 128 positions (0..163) and sparse rows
    # (164..199): catches any 128-vs-256 thread softmax bucket or V nchunk (1 vs 2) mismatch.
    wide = make(tmp_path / "q4wide.gguf", QWEN4EXP_TEST_HEAD_DIM="256", QWEN4EXP_TEST_TOPK="160")
    base_w, _ = score(runner_bin, wide, "-c", "256")
    toks_w = (base_w["tokens"] * 10)[:200]
    ids_w = tmp_path / "wide-ids.json"
    ids_w.write_text(json.dumps(toks_w))
    for kv in ("f32", "q8"):
        rc_r, out_r, err_r = run(runner_bin, wide, "--score", "--score-ids", str(ids_w),
                                 "--gpu", "auto", "--kv", kv, "-c", "256", RUNNER_TEST_QSA_PAGED="0")
        assert rc_r == 0 and "QSA K/V resident" in err_r, (kv, err_r[-600:])
        rc_p, out_p, err_p = run(runner_bin, wide, "--score", "--score-ids", str(ids_w),
                                 "--gpu", "auto", "--kv", kv, "-c", "256", RUNNER_TEST_QSA_PAGED="1")
        assert rc_p == 0 and "QSA K/V paged" in err_p, (kv, err_p[-600:])
        res_w = json.loads(out_r)
        pag_w = json.loads(out_p)
        assert pag_w["tokens"] == res_w["tokens"], kv
        assert pag_w["logprobs"] == res_w["logprobs"], (
            f"head_dim=256 dense(>128)+sparse paged vs resident differed under --kv {kv}: "
            f"max |dlp|={max(abs(a - b) for a, b in zip(pag_w['logprobs'], res_w['logprobs']))}"
        )


def test_exact_prefill_then_solo_score_matches_solo_byte_for_byte(runner_bin, sparse):
    """R22 G4 Gate 2 (Tier A): chunked exact prefill (RUNNER_TEST_SCORE_EXACT_PREFILL=1)
    to N=64 and N=67 (past top_k=8) followed by solo decode matches plain --score 8
    byte for byte across all scored fields, with anti-vacuity path counts and a live
    negative control proving plain tiled prefill differs on the same fixture.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    import score_record  # noqa: E402

    long_text = (
        "hello world one two three four five six seven eight nine ten "
        "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "hello world one two three four five six seven eight"
    )
    common = ("--score", "8", "-p", long_text, "--gpu", "off", "-c", "256", "-t", "2")

    # Arm 0 (anchor): plain solo --score 8
    rc0, out0, err0 = run(runner_bin, sparse, *common)
    assert rc0 == 0, err0[-600:]
    arm0 = json.loads(out0)
    n_tokens = arm0["n_tokens"]
    n_scored = n_tokens - 1
    assert n_tokens >= 186, f"expected >= 186 tokens, got {n_tokens}"
    assert arm0["score_route"]["paths"] == {"solo": {"forwards": n_scored, "rows_max": 1}}

    # Arm 1a (N=64, complete QSA group boundary) and Arm 1b (N=67, mid-group 3-token tail)
    for split, want_keep_fwd in ((64, 4), (67, 5)):
        rc, out, err = run(
            runner_bin, sparse, *common,
            RUNNER_SCORE_CHUNKED=1,
            RUNNER_TEST_SCORE_EXACT_PREFILL=1,
            RUNNER_SCORE_SOLO_FROM=split,
        )
        assert rc == 0, f"split={split}: {err[-600:]}"
        rec = json.loads(out)
        assert rec["score_route"]["paths"] == {
            "keep": {"forwards": want_keep_fwd, "rows_max": 16},
            "solo": {"forwards": n_scored - split, "rows_max": 1},
        }, f"split={split}: unexpected paths {rec['score_route']['paths']}"
        assert score_record.body_bytes(out) == score_record.body_bytes(out0), (
            f"split={split}: exact prefill -> solo score differed from plain solo"
        )

    # Arm 2 (live negative control): without RUNNER_TEST_SCORE_EXACT_PREFILL=1,
    # CPU tiled prefill separates from the reference route on this fixture.
    rc2, out2, err2 = run(
        runner_bin, sparse, *common,
        RUNNER_SCORE_CHUNKED=1,
        RUNNER_SCORE_SOLO_FROM=64,
    )
    assert rc2 == 0, err2[-600:]
    arm2 = json.loads(out2)
    assert arm2["logprobs"] != arm0["logprobs"], (
        "negative control failed: plain tiled prefill did not separate from solo reference"
    )


def test_exact_prefill_refuses_misconfigured_switches(runner_bin, sparse):
    """RUNNER_TEST_SCORE_EXACT_PREFILL must refuse loudly without RUNNER_SCORE_CHUNKED=1
    or when combined with RUNNER_SCORE_ROWS.
    """
    common = ("--score", "8", "-p", TEXT, "--gpu", "off", "-c", "256", "-t", "2")
    rc1, _, err1 = run(runner_bin, sparse, *common, RUNNER_TEST_SCORE_EXACT_PREFILL=1)
    assert rc1 != 0 and "RUNNER_TEST_SCORE_EXACT_PREFILL" in err1, err1[-400:]
    rc2, _, err2 = run(
        runner_bin, sparse, *common,
        RUNNER_SCORE_CHUNKED=1, RUNNER_SCORE_ROWS=64, RUNNER_TEST_SCORE_EXACT_PREFILL=1,
    )
    assert rc2 != 0 and "RUNNER_TEST_SCORE_EXACT_PREFILL" in err2, err2[-400:]


def test_cuda_mtp_head_runs_sparse_qsa_and_matches_cpu(runner_bin, tmp_path):
    """R22.13 MTP CUDA QSA: on an MTP-enabled Qwen4 toy past the sparse budget
    (top_k=8), the MTP head (layer HEAD=4) on CUDA runs sparse indexed attention
    (not dense) and matches R22.15's CPU MTP head draft selections, logits, and
    greedy output under both resident and paged QSA, with --draft-k 1 and 2
    (exercising draft chains and speculative rewind across group boundaries).
    """
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    mtp_model = make(tmp_path / "q4mtp-cuda-qsa.gguf", QWEN4EXP_TEST_MTP="1")
    prompt = TEXT[:60]

    # CPU greedy anchor
    rc_cg, cpu_greedy, err_cg = run(
        runner_bin, mtp_model, "-p", prompt, "-n", "48", "--temp", "0",
        "--gpu", "off", "--kv", "f32", "-c", "160", "-t", "2",
    )
    assert rc_cg == 0, err_cg[-600:]

    for draft_k in (1, 2):
        cpu_tr = tmp_path / f"cpu-tr-k{draft_k}"
        cpu_dump = tmp_path / f"cpu-mtp-k{draft_k}.dump"
        rc_c, cpu_spec, err_c = run(
            runner_bin, mtp_model, "-p", prompt, "-n", "48", "--temp", "0",
            "--gpu", "off", "--kv", "f32", "-c", "160", "-t", "2",
            "--mtp", "--draft-k", str(draft_k),
            RUNNER_QSA_TRACE=cpu_tr, RUNNER_MTP_DUMP=cpu_dump,
        )
        assert rc_c == 0 and cpu_spec == cpu_greedy, err_c[-600:]
        assert (cpu_tr / f"groups-{HEAD:02}.i32").exists(), "CPU MTP head did not trace sparse selection"
        cpu_sel = rows(cpu_tr, HEAD)
        cpu_steps = [l.split() for l in cpu_dump.read_text().splitlines() if l.strip()]
        assert len(cpu_steps) > 10

        for paged in ("0", "1"):
            tag = f"k{draft_k}-p{paged}"
            gpu_tr = tmp_path / f"gpu-tr-{tag}"
            gpu_dump = tmp_path / f"gpu-mtp-{tag}.dump"
            rc_g, gpu_spec, err_g = run(
                runner_bin, mtp_model, "-p", prompt, "-n", "48", "--temp", "0",
                "--gpu", "auto", "--kv", "f32", "-c", "160", "-t", "2",
                "--mtp", "--draft-k", str(draft_k),
                RUNNER_TEST_QSA_PAGED=paged,
                RUNNER_QSA_TRACE=gpu_tr, RUNNER_MTP_DUMP=gpu_dump,
            )
            want_mode = "QSA K/V paged" if paged == "1" else "QSA K/V resident"
            assert rc_g == 0 and "gpu: CUDA" in err_g and want_mode in err_g, (tag, err_g[-600:])
            assert gpu_spec == cpu_greedy, f"{tag}: CUDA MTP text differed from CPU greedy"
            assert (gpu_tr / f"groups-{HEAD:02}.i32").exists(), (
                f"{tag}: CUDA MTP head (layer {HEAD}) did not trace sparse QSA selection (ran dense)"
            )
            gpu_sel = rows(gpu_tr, HEAD)
            assert gpu_sel == cpu_sel, f"{tag}: CUDA MTP head group selections differed from CPU"
            assert sum(1 for p in range(len(gpu_sel)) if (p + 1) // 4 > GB) > 20, tag

            gpu_steps = [l.split() for l in gpu_dump.read_text().splitlines() if l.strip()]
            assert len(gpu_steps) == len(cpu_steps), (tag, len(gpu_steps), len(cpu_steps))
            bad = [
                (x, y) for x, y in zip(cpu_steps, gpu_steps)
                if x[:3] != y[:3] or x[4] != y[4]
                or abs(float(x[5]) - float(y[5])) > 1e-4
                or abs(float(x[7]) - float(y[7])) > 1e-4
            ]
            assert not bad, f"{tag}: CUDA MTP head draft logits differed from sparse CPU: {bad[:3]}"


# Valid rotary geometry: head_dim64, index_dim128. The smaller HD32 fixture
# would have index_dim8 and is not a valid Qwen4 rotary layout.
def _wrap_mtp_models(tmp_path):
    import io
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    random_model = make(tmp_path / "wrap-mtp.gguf", QWEN4EXP_TEST_MTP="1",
                        QWEN4EXP_TEST_HEAD_DIM="64", QWEN4EXP_TEST_CTX="1024",
                        QWEN4EXP_TEST_SEED="1")
    # Absolute full-accept and tie anchor: both heads share a zero output
    # matrix, so argmax is token 0. The head's all-zero index Q projection
    # scores every group equally, hence selected IDs must be 0 and 1.
    raw = bytearray(random_model.read_bytes())
    kv, tensors, end = read_header(io.BytesIO(raw))
    data = (end + 31) // 32 * 32
    names = {"output.weight", f"blk.{HEAD}.indexer.q_proj.weight"}
    found = set()
    for name, dims, typ, off in tensors:
        if name in names:
            assert typ == 0
            size = 4 * math.prod(dims)
            raw[data + off:data + off + size] = b"\0" * size
            found.add(name)
    assert found == names
    full_model = tmp_path / "wrap-ties.gguf"
    full_model.write_bytes(raw)
    return random_model, full_model


def _mtp_round_outcomes(transcript, dump):
    """Actual accepted prefix of each proposed chain, from token IDs rather
    than a ratio that could hide an unexercised partial acceptance."""
    hist = transcript["prompt"]["tokens"] + transcript["output"]["tokens"]
    lines = [line.split() for line in dump.read_text().splitlines()]
    counts = {"reject": 0, "partial": 0, "full": 0}
    for i, line in enumerate(lines):
        if line[0] != "draft":
            continue
        p = int(line[2])
        chain = [line]
        if i + 1 < len(lines) and lines[i + 1][0] == "step":
            chain.append(lines[i + 1])
        if p + len(chain) > len(hist):
            continue  # last round may be truncated by the generation limit
        acc = 0
        for j, row in enumerate(chain):
            assert int(row[2]) == p + j
            if int(row[4]) != hist[p + j]:
                break
            acc += 1
        counts["full" if acc == len(chain) else "partial" if acc else "reject"] += 1
    return counts


def _wrap_mtp_parity(runner_bin, tmp_path, gpu, kv, depth):
    models = _wrap_mtp_models(tmp_path)
    # This byte-token prompt is 804 tokens including the template/BOS,
    # beyond the raw index ring cap (max(b64,512)+4*16 = 576).
    prompt = "hello world " * 50
    for model, full_accept in zip(models, (False, True)):
        tag = f"{model.stem}-{kv}-k{depth}"
        common = ("-p", prompt, "-n", "24" if full_accept else "96", "--ignore-eos",
                  "--temp", "0", "--gpu", gpu, "--kv", kv,
                  "-c", "1024", "-b", "64", "-t", "2")
        greedy_file = tmp_path / f"{tag}-greedy.json"
        rc, greedy, err = run(runner_bin, model, *common, "--transcript", str(greedy_file),
                              RUNNER_TEST_QSA_PAGED="0", RUNNER_GPU_FALLBACK="fail")
        assert rc == 0, err[-1000:]
        greedy_ids = json.loads(greedy_file.read_text())["output"]["tokens"]
        if full_accept:
            assert greedy_ids == [0] * 24
        resident = None
        for mode in ("0", "1", "small"):
            base = tmp_path / f"{tag}-{mode}"
            tape = base.with_suffix(".json")
            dump = base.with_suffix(".dump")
            trace = base.with_suffix(".trace")
            rc, spec, err = run(
                runner_bin, model, *common, "--mtp", "--draft-k", str(depth),
                "--transcript", str(tape), RUNNER_TEST_QSA_PAGED=mode,
                RUNNER_QSA_TRACE=trace, RUNNER_MTP_DUMP=dump,
                RUNNER_GPU_FALLBACK="fail", RUNNER_DEBUG_VRAM="1",
            )
            assert rc == 0, (tag, mode, err[-1200:])
            transcript = json.loads(tape.read_text())
            assert spec == greedy and transcript["output"]["tokens"] == greedy_ids
            assert transcript["profile"]["kv"] == kv and len(transcript["prompt"]["tokens"]) > 576
            assert transcript["speculation"]["source"] == "mtp" and transcript["speculation"]["drafted"] > 0
            if gpu != "off":
                assert "gpu: CUDA" in err and transcript["profile"]["gpu_layers"] == 4
                if mode != "0":
                    # All actual indexed attention is paged, including the
                    # head. The 256-byte device KV sentinels are not cache rows.
                    stage = 12 if mode == "small" else 1024
                    assert (f"gpu-init: (qsa allocation: slots=2 kb=0 vb=0 att=3072 "
                            f"stage={stage} all=1)") in err, err[-2500:]
                else:
                    assert "QSA K/V resident" in err
            counts = _mtp_round_outcomes(transcript, dump)
            if full_accept:
                assert counts["full"] > 0 and counts["reject"] == counts["partial"] == 0, counts
            else:
                assert counts["reject"] > 0, counts
                if depth == 2:
                    assert counts["partial"] > 0, counts

            selections = rows(trace, HEAD)
            assert len(selections) > 576
            assert sum(-1 not in row for row in selections[576:]) > 10
            if full_accept:
                assert all(list(row) == [0, 1] for row in selections[576:])
            # The dump contains a hash of every float32 head logits row.
            # Compare both the full bit hash and the published summary, as
            # well as the actual index group selection in each attention block.
            evidence = (dump.read_bytes(), (trace / f"groups-{HEAD:02}.i32").read_bytes(),
                        (trace / "groups-03.i32").read_bytes(), counts)
            assert b" hash " in evidence[0]
            if resident is None:
                resident = evidence
            else:
                assert evidence == resident, (tag, mode, "resident/paged MTP trace differs")


@pytest.mark.parametrize("kv", ["q8", "fp4"])
@pytest.mark.parametrize("depth", [1, 2])
def test_mtp_wrap_modes_preserve_cpu_greedy_and_acceptance(runner_bin, tmp_path, kv, depth):
    # CPU oracle only: the placement seam must not change CPU arithmetic.
    _wrap_mtp_parity(runner_bin, tmp_path, "off", kv, depth)


def test_cuda_paged_mtp_wrap_accept_reject(runner_bin, tmp_path):
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    for kv in ("q8", "fp4"):
        for depth in (1, 2):
            case = tmp_path / f"{kv}-k{depth}"
            case.mkdir()
            _wrap_mtp_parity(runner_bin, case, "auto", kv, depth)


def test_cuda_mtp_drafting_matches_plain_greedy_depth_1_and_2(runner_bin, tmp_path):
    """R22 PR 5 (Stage A4): on CUDA, Qwen4 MTP drafting at depths 1 and 2 produces
    byte-identical greedy output to plain decoding (--mtp off) across full offload
    and --cpu-moe, resident and paged QSA, f16/f32/q8 KV caches, crossing the
    sparse budget (top_k=8) mid-generation and past the budget at all four group
    tail lengths (0..3).
    """
    if not _cuda_visible(runner_bin):
        pytest.skip("needs a CUDA device")
    mtp_model = make(
        tmp_path / "q4mtp-pr5-hd32.gguf",
        QWEN4EXP_TEST_MTP="1",
        QWEN4EXP_TEST_HEAD_DIM="32",
    )
    prompts = [
        ("cross-budget", "hi there"),
        ("tail0", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"),
        ("tail1", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu x"),
        ("tail2", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu xy"),
        ("tail3", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu xyz"),
    ]
    configs = [
        ("full-res-f16",   ["--gpu", "auto"], {}),
        ("full-res-f32",   ["--gpu", "auto", "--kv", "f32"], {}),
        ("full-pag-f16",   ["--gpu", "auto"], {"RUNNER_TEST_QSA_PAGED": "1"}),
        ("full-pag-q8",    ["--gpu", "auto", "--kv", "q8"], {"RUNNER_TEST_QSA_PAGED": "1"}),
        ("cpumoe-res-f16", ["--gpu", "auto", "--cpu-moe"], {}),
        ("cpumoe-pag-f16", ["--gpu", "auto", "--cpu-moe"], {"RUNNER_TEST_QSA_PAGED": "1"}),
    ]
    for cname, cargs, cenv in configs:
        for pname, prompt in prompts:
            rc0, base, err0 = run(
                runner_bin, mtp_model, "-p", prompt, "-n", "24", "--temp", "0",
                "-c", "256", *cargs, RUNNER_GPU_FALLBACK="fail", **cenv,
            )
            assert rc0 == 0 and "gpu: CUDA" in err0, (cname, pname, err0[-500:])
            for dk in (1, 2):
                rc1, out1, err1 = run(
                    runner_bin, mtp_model, "-p", prompt, "-n", "24", "--temp", "0",
                    "-c", "256", *cargs, "--mtp", "--draft-k", str(dk),
                    RUNNER_GPU_FALLBACK="fail", **cenv,
                )
                assert rc1 == 0 and "gpu: CUDA" in err1, (cname, pname, dk, err1[-500:])
                assert f"mtp: drafting from the model's NextN head ({dk} tokens per round)" in err1, (
                    cname, pname, dk, err1[-500:]
                )
                assert "spec:" in err1 and "drafted" in err1, (cname, pname, dk, err1[-500:])
                assert out1 == base, f"{cname} {pname} dk={dk}: --mtp output differed from plain greedy"


def test_qwen4_rope_dim_exceeding_indexer_dim_is_refused(runner_bin, tmp_path):
    """bind_meta_qwen4exp refuses a GGUF whose rope.dimension_count exceeds
    attention.indexer.key_length so neither CPU rope_head nor CUDA k_rope can
    rotate past the indexer head width in qsa_q / qsa_kgrp.
    """
    src = make(tmp_path / "q4-rope-ok.gguf", QWEN4EXP_TEST_HEAD_DIM="32")
    raw = bytearray(src.read_bytes())
    # Patch qwen4exp.attention.indexer.key_length (uint32 = 32) down to 8 while
    # qwen4exp.rope.dimension_count remains 32.
    needle = b"qwen4exp.attention.indexer.key_length" + struct.pack("<II", 4, 32)
    idx = raw.find(needle)
    assert idx >= 0, "expected indexer.key_length uint32=32 key in fixture header"
    bad = tmp_path / "q4-rope-gt-idx.gguf"
    raw[idx + len(needle) - 4 : idx + len(needle)] = struct.pack("<I", 8)
    bad.write_bytes(raw)
    want = "exceeds attention.indexer.key_length"
    rc_fit, out_fit, err_fit = run(runner_bin, bad, "--info", "fit", "--gpu", "off", "-c", "64")
    assert rc_fit != 0 and want in (out_fit.decode("utf-8", "replace") + err_fit), (out_fit, err_fit)
    rc_ld, _, err_ld = run(runner_bin, bad, "-p", "hi", "-n", "1", "--gpu", "off", "-c", "64")
    assert rc_ld != 0 and want in err_ld, err_ld
