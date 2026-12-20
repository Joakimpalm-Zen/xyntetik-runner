"""scripts/qwen4-metal-check.py, the per-file gate for the Qwen4 products route, on independent generated fixtures.

The gate a campaign runs on a published Qwen4 or Flash Next file, run here on make-test-qwen4exp.py's toys: the
text-export layout (QWEN4EXP_TEST_FUSED=1, Qwen4's) with its own head, a trained adapter, a reference and the training
arm; the plain layout (no text-export marker, as Flash Next's files carry none) with a companion head; and a split set.
Every Metal arm asks for the route explicitly (RUNNER_QWEN4_METAL=1), so the plain layout runs there as Flash Next does.

Checked: every arm passes on both layouts and on the split set (every part hashed); the gate's provenance follows the
build's own clean flag; each rule fails where it is broken (a solo arm run chunked, offload that left the device, an
adapter's deltas on the host, a draft head's products on the host, training weights on the CPU, the top-1 bound, a
row's digests); and the record carries no path, including those given by --env, --prompt-file and --mtp-file, and no
device name. The gate's own reading of records (coverage, paths, comparison, scrubbing) is its --self-test, which needs
no runner. The gate measures agreement with the CPU and, given one, with a reference: the reference here is made from
the toy's own CPU rows, so the arm's plumbing is what this test anchors, not a model's fidelity.
"""
import json
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT / "scripts/qwen4-metal-check.py"
metal = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the Qwen4 Metal library requires macOS 15 or later",
)
PROMPT = "hello world one two three four five six seven eight nine ten hello world"
ALLOW = "RUNNER_ALLOW_UNVERIFIED_QWEN4=1"   # the text-export toy's geometry is not a checked one
STRICT = ("--max-delta", "1e-3", "--mean-delta", "1e-4", "--min-argmax-agreement", "1", "--allow-dirty-build")
ALWAYS = {"binding", "provenance", "route", "score", "fit"}


def _make(path, **env):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(path)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env=dict(os.environ, **env))
    return path


@pytest.fixture(scope="module")
def fx(tmp_path_factory, runner_bin):
    # a folder whose name a scrubbed record must never carry
    d = tmp_path_factory.mktemp("gate-private-folder")
    fused = {"QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_TOPK": "8"}
    f = {"dir": d,
         "fused": _make(d / "fused.gguf", **fused),
         "fused-mtp": _make(d / "fused-mtp.gguf", QWEN4EXP_TEST_MTP="1", **fused),
         "plain": _make(d / "plain.gguf"),
         "plain-mtp": _make(d / "plain-mtp.gguf", QWEN4EXP_TEST_MTP="1"),
         # BF16 hyper-connection mixers (the head's too) beside F32 weights: hiding BF16's kernel sends only those
         # products to the host
         "bf16": _make(d / "bf16.gguf", QWEN4EXP_TEST_HC_BF16="1", **fused),
         "bf16-mtp": _make(d / "bf16-mtp.gguf", QWEN4EXP_TEST_HC_BF16="1", QWEN4EXP_TEST_MTP="1", **fused)}
    _make(d / "split", QWEN4EXP_TEST_METADATA_SPLIT="1", **fused)
    f["split"] = d / "split-00001-of-00003.gguf"
    (d / "prompt.txt").write_text(PROMPT)
    env = dict(os.environ, RUNNER_ALLOW_UNVERIFIED_QWEN4="1")
    rows = d / "rows.jsonl"
    rows.write_text('{"prompt": "the run", "completion": "ner trains"}\n')
    f["lora"] = d / "lora.gguf"
    subprocess.run([str(runner_bin), "-m", str(f["fused"]), "--train", str(rows), "--train-steps", "3",
                    "--lora-rank", "4", "--lr", "3e-2", "-t", "2", "--gpu", "off", "--train-out", str(f["lora"])],
                   check=True, cwd=ROOT, capture_output=True, env=env, timeout=600)
    # a reference whose rows favour the CPU's own argmax: both backends are measured against the same rows
    p = subprocess.run([str(runner_bin), "-m", str(f["fused"]), "--score", "-p", PROMPT, "-c", "256", "-t", "2",
                        "--gpu", "off"], check=True, cwd=ROOT, capture_output=True, env=env, timeout=600)
    doc = json.loads(p.stdout)
    vocab, rowsf = doc["n_vocab"], d / "ref.logits.f32"
    with rowsf.open("wb") as out:
        for i in range(len(doc["tokens"])):
            row = [0.0] * vocab
            if i < len(doc["argmax"]):
                row[doc["argmax"][i]] = 4.0
            out.write(struct.pack(f"<{vocab}f", *row))
    (d / "ref-tokens.json").write_text(json.dumps({"tokens": doc["tokens"], "n_special": doc["n_special"],
                                                   "n_vocab": vocab}))
    f["ref"] = d / "ref.ref.json"
    subprocess.run([sys.executable, ROOT / "scripts/make-ref-logits.py", "wrap", "--logits", str(rowsf),
                    "--tokens-json", str(d / "ref-tokens.json"), "--out", str(f["ref"])], check=True, cwd=ROOT,
                   capture_output=True)
    return f


def _gate(runner_bin, fx, name, model, *args, prompt=True):
    out = fx["dir"] / f"{name}.json"
    out.unlink(missing_ok=True)
    text = ("--prompt", PROMPT) if prompt else ()
    p = subprocess.run([sys.executable, GATE, "--runner", str(runner_bin), "--model", str(model), "--out", str(out),
                        "--context", "256", "--batch", "8", "--threads", "2", *text, *map(str, args)],
                       cwd=ROOT, capture_output=True, timeout=1800)
    assert out.exists(), p.stderr.decode(errors="replace")[-800:]
    return p.returncode, json.loads(out.read_text()), out.read_text()


def _private(runner_bin, text, fx):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], capture_output=True, check=True).stdout)
    name = ((caps.get("gpu") or {}).get("name")) or ""
    return [s for s in (name, str(fx["dir"]), fx["dir"].name, str(Path.home())) if s and s in text]


def _failed(record):
    return {k for k, v in record["checks"].items() if not v["pass"]}


def test_the_gate_reads_records_as_it_says():
    p = subprocess.run([sys.executable, GATE, "--self-test"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "self-test: passed" in p.stdout, p.stderr[-800:]


@metal
def test_cpu_order_records_host_gates_separately(runner_bin, fx):
    rc, record, _ = _gate(runner_bin, fx, "ordered", fx["fused"], "--env", ALLOW, *STRICT,
                          "--env", "RUNNER_QWEN4_METAL_CPU_ORDER=1")
    assert rc == 0, _failed(record)
    checks = record["checks"]
    for arm in [*checks["route"]["arms"], checks["offload"]]:
        k = arm["kernels"]
        assert k["metal_qwen4_deltanet"] > 0 and k["host_qwen4_dn_gates"] > 0
        assert k["metal_qwen4_attention_exact"] == k["metal_qwen4_attention"] > 0
        assert 0 < k["host_qwen4_attn_softmax_qsa"] <= k["host_qwen4_attn_softmax"]
        assert k["host_qwen4_attention"] == 0


@metal
def test_every_arm_passes_on_the_text_export_layout(runner_bin, fx):
    rc, record, text = _gate(runner_bin, fx, "fused-all", fx["fused-mtp"], "--env", ALLOW, *STRICT, "--mtp",
                             "--lora", fx["lora"], "--score-ref", fx["ref"], "--train", "--train-corpus-tokens")
    checks = record["checks"]
    assert rc == 0 and record["status"] == "pass", json.dumps(checks)[:2000]
    assert set(checks) == ALWAYS | {"reference", "offload", "draft", "adapter", "training"}
    for a in checks["route"]["arms"]:
        k = a["kernels"]
        assert k["host_qwen4_dn_gates"] == 0
        assert k["host_projections"] == 0 and k["host_qwen4_attention"] == 0 and k["metal_projections"] > 0, a
    paths = {a["label"]: a["paths"] for a in checks["score"]["arms"]}
    assert set(paths["metal-solo"]) == set(paths["cpu-solo"]) == {"solo"}
    assert "solo" not in paths["metal-chunked"] and max(p["rows_max"] for p in paths["cpu-chunked"].values()) > 1
    assert all(m["argmax_agreement"] == 1.0 for m in checks["score"]["modes"].values())
    assert checks["offload"]["kernels"]["metal_projections"] > 0 and checks["offload"]["kernels"]["host_projections"] > 0
    assert checks["reference"]["kernels"]["host_projections"] == 0
    assert checks["draft"]["head"]["metal_projections"] > 0 and checks["draft"]["head"]["metal_attention"] > 0
    assert checks["adapter"]["deltas"]["dev"] > 0 and checks["adapter"]["deltas"]["host"] == 0
    training = checks["training"]["report"]
    assert training["tensors_on_cpu"] == 0 and training["loss_cpu"] == training["loss_metal"]
    assert checks["binding"]["files"] == [{"name": "fused-mtp.gguf", "bytes": fx["fused-mtp"].stat().st_size,
                                           "sha256": checks["binding"]["files"][0]["sha256"]}]
    build = checks["provenance"]["build"]
    assert build["commit"] and checks["provenance"]["binary_sha256"] == build["binary_sha256"]
    assert not _private(runner_bin, text, fx)


@metal
def test_the_flash_layout_passes_with_its_companion_and_paths_are_scrubbed(runner_bin, fx):
    """Every path the gate is given (--prompt-file, --mtp-file, an --env value, the model, the runner) reaches the
    record as a file name."""
    rc, record, text = _gate(runner_bin, fx, "plain", fx["plain"], *STRICT, "--mtp-file", fx["plain-mtp"],
                             "--prompt-file", fx["dir"] / "prompt.txt", "--env", f"GATE_PROBE={fx['dir'] / 'probe.bin'}",
                             prompt=False)
    assert rc == 0 and record["status"] == "pass", json.dumps(record["checks"])[:2000]
    assert set(record["checks"]) == ALWAYS | {"offload", "draft"}
    assert not _private(runner_bin, text, fx), _private(runner_bin, text, fx)
    for name in ("prompt.txt", "plain-mtp.gguf", "GATE_PROBE=probe.bin", "plain.gguf"):
        assert name in record["invocation"] or any(name in a for a in record["invocation"]), name
    assert "mtp:plain-mtp.gguf" in record["checks"]["draft"]["command"]


@metal
def test_a_split_set_binds_every_part(runner_bin, fx):
    rc, record, _ = _gate(runner_bin, fx, "split", fx["split"], "--env", ALLOW, *STRICT, "--no-offload")
    assert rc == 0 and record["status"] == "pass", json.dumps(record["checks"])[:2000]
    files = record["checks"]["binding"]["files"]
    assert [f["name"] for f in files] == [f"split-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    assert len({f["sha256"] for f in files}) == 3


@metal
def test_provenance_follows_the_builds_own_clean_flag(runner_bin, fx):
    rc, record, _ = _gate(runner_bin, fx, "prov", fx["fused"], "--env", ALLOW, "--no-offload",
                          "--max-delta", "1e-3", "--mean-delta", "1e-4")
    prov = record["checks"]["provenance"]
    clean = prov["build"]["dirty"] is False
    assert prov["pass"] == clean and (rc == 0) == clean, prov
    assert clean or prov["problems"] == ["the build's tree was not clean"]


@metal
@pytest.mark.parametrize("case,model,args,failing,problem", [
    ("a solo arm run chunked", "fused", ("--no-offload", "--env", "RUNNER_SCORE_CHUNKED=1"), {"score"},
     "the solo run took the paths"),
    ("offload that left the device", "fused", ("--env", "RUNNER_METAL_INIT_INJECT_FAILURE=no-kernel:F32"),
     {"route", "offload"}, "no metal_projections"),
    ("some products on the host", "bf16", ("--no-offload", "--env", "RUNNER_METAL_INIT_INJECT_FAILURE=no-kernel:BF16"),
     {"route"}, "host_projections"),
    ("adapter deltas on the host", "fused", ("--no-offload", "--lora", "LORA", "--env", "RUNNER_TEST_QWEN4_HOST_DELTA=1"),
     {"adapter"}, "adapter host"),
    ("a draft head's products on the host", "bf16-mtp",
     ("--no-offload", "--mtp", "--env", "RUNNER_METAL_INIT_INJECT_FAILURE=no-kernel:BF16"), {"route", "draft"},
     "head host_projections"),
    ("training weights on the CPU", "fused",
     ("--no-offload", "--train", "--train-corpus-tokens", "--env", "RUNNER_METAL_INIT_INJECT_FAILURE=no-kernel:F32"),
     {"route", "training"}, "weights on the CPU"),
    ("the top-1 bound", "fused", ("--no-offload", "--min-argmax-agreement", "1.5"), {"score"}, "outside its bounds"),
    ("a row's digests", "fused", ("--no-offload", "--row", "qwen4-35b-a3b-ud-q8_k_xl"), {"binding"},
     "names or digests"),
])
def test_each_rule_fails_where_it_is_broken(runner_bin, fx, case, model, args, failing, problem):
    args = [fx["lora"] if a == "LORA" else a for a in args]
    rc, record, _ = _gate(runner_bin, fx, "neg", fx[model], "--env", ALLOW, "--max-delta", "1e-3", "--mean-delta",
                          "1e-4", "--allow-dirty-build", *args)
    assert rc == 1 and record["status"] == "fail"
    assert _failed(record) == failing, (case, {k: v["problems"] for k, v in record["checks"].items() if v["problems"]})
    assert any(problem in p for k in failing for p in record["checks"][k]["problems"]), (case, record["checks"])


@metal
def test_the_gate_holds_the_reference_bars(runner_bin, fx):
    rc, record, _ = _gate(runner_bin, fx, "bars", fx["fused"], "--env", ALLOW, *STRICT, "--no-offload",
                          "--score-ref", fx["ref"], "--ref-mean-kld", "0.01")
    assert rc == 1 and _failed(record) == {"reference"}, record["checks"]
    assert record["checks"]["reference"]["metal"]["rows"] == record["checks"]["reference"]["cpu"]["rows"] > 0


def test_the_record_is_a_new_file(tmp_path):
    out = tmp_path / "kept.json"
    out.write_text("{}")
    p = subprocess.run([sys.executable, GATE, "--model", str(tmp_path / "m.gguf"), "--out", str(out)],
                       cwd=ROOT, capture_output=True)
    assert p.returncode == 2 and b"exists" in p.stderr and out.read_text() == "{}"


# ---- binding, on small stand-in files (no runner, no model): what runner opens is the numbered sibling of the first
# part, and a publisher may ship a later part under another name. Qwen4-35B-A3B GSQ-RCO's second part is published as
# ngram/Qwen4-35B-A3B-ngram-BF16.gguf; runner opens ...-00002-of-00002.gguf, locally a link to it. The gate binds that
# part by position, bytes and digest (the bytes runner reads), records both names, and still holds the first part's
# name, the count, the order and every digest to the row.
def _gate_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("qwen4_metal_check", GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _digest(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _numbered_part(link, target):
    # Windows runners may lack permission to create symlinks. A local copy has the same binding.
    if sys.platform == "win32":
        link.write_bytes(target.read_bytes())
    else:
        link.symlink_to(target.relative_to(link.parent))


@pytest.fixture()
def alias_set(tmp_path):
    first = tmp_path / "Q-00001-of-00002.gguf"
    first.write_bytes(b"GGUF first part " * 64)
    (tmp_path / "ngram").mkdir()
    second = tmp_path / "ngram" / "Q-ngram-BF16.gguf"
    second.write_bytes(b"GGUF the publisher's second part " * 32)
    _numbered_part(tmp_path / "Q-00002-of-00002.gguf", second)
    row = {"id": "fx", "files": [
        {"name": first.name, "sha256": _digest(first), "bytes": first.stat().st_size},
        {"name": second.name, "path": "ngram/" + second.name, "sha256": _digest(second),
         "bytes": second.stat().st_size}]}
    return {"dir": tmp_path, "first": first, "second": second, "row": row}


def test_a_numbered_alias_binds_the_publishers_second_part(alias_set):
    gate = _gate_module()
    problems, files = gate.binding(alias_set["first"], alias_set["row"])
    assert problems == [], problems
    assert [f["name"] for f in files] == ["Q-00001-of-00002.gguf", "Q-00002-of-00002.gguf"]
    assert files[1]["row_name"] == "Q-ngram-BF16.gguf" and "row_name" not in files[0]
    assert [f["sha256"] for f in files] == [f["sha256"] for f in alias_set["row"]["files"]]
    # the same bytes as a copy rather than a link bind the same way: the gate reads what runner reads
    link = alias_set["dir"] / "Q-00002-of-00002.gguf"
    link.unlink()
    link.write_bytes(alias_set["second"].read_bytes())
    assert gate.binding(alias_set["first"], alias_set["row"])[0] == []
    # and no row: every part hashed, nothing to hold them to
    assert gate.binding(alias_set["first"], None)[0] == []


def _break_part(s):
    # the numbered name links to a file that is not the publisher's second part
    other = s["dir"] / "ngram" / "other.gguf"
    other.write_bytes(b"GGUF not the second part " * 32)
    link = s["dir"] / "Q-00002-of-00002.gguf"
    link.unlink()
    _numbered_part(link, other)


def _break_first_digest(s):
    s["row"]["files"][0]["sha256"] = "0" * 64


def _break_count_row(s):
    s["row"]["files"].append(dict(s["row"]["files"][1], name="Q-extra.gguf"))


def _break_count_set(s):
    # a three-part set named, as the row lists two
    for i in (1, 2, 3):
        src = s["first"] if i == 1 else s["second"]
        (s["dir"] / f"Q-0000{i}-of-00003.gguf").write_bytes(src.read_bytes())
    s["first"] = s["dir"] / "Q-00001-of-00003.gguf"


def _break_first_name(s):
    # the right bytes under another first name: the first part is the one file the caller names, so it goes by its
    # name as well as its digest
    s["row"]["files"][0]["name"] = "R-00001-of-00002.gguf"


def _break_order(s):
    s["row"]["files"].reverse()


def _break_bytes(s):
    s["row"]["files"][1]["bytes"] += 1


def _break_missing(s):
    if sys.platform == "win32":
        (s["dir"] / "Q-00002-of-00002.gguf").unlink()
    else:
        s["second"].rename(s["second"].with_name("moved.gguf"))  # the link dangles


@pytest.mark.parametrize("case,breaks,words", [
    ("the actual second part", _break_part, "part 2"),
    ("a digest", _break_first_digest, "part 1"),
    ("the row's count", _break_count_row, "the row lists 3 parts"),
    ("the set's count", _break_count_set, "the set has 3"),
    ("the first name", _break_first_name, "the first part"),
    ("the order", _break_order, "another order"),
    ("a size", _break_bytes, "bytes"),
    ("a missing part", _break_missing, "missing"),
])
def test_the_binding_refuses_what_runner_would_not_open_as_the_row(alias_set, case, breaks, words):
    gate = _gate_module()
    breaks(alias_set)
    problems, _ = gate.binding(alias_set["first"], alias_set["row"])
    assert problems and any(words in p for p in problems), (case, problems)


def test_a_zero_part_count_cannot_bypass_binding(tmp_path):
    part = tmp_path / "Q-00001-of-00000.gguf"
    part.write_bytes(b"GGUF")
    gate = _gate_module()
    for row in (None, {"files": []}):
        problems, _ = gate.binding(part, row)
        assert problems and "count" in problems[0]
