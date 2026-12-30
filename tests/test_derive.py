"""`runner derive` (R17.6.1): make a file from a parent, measure it, write its card.

The toy parent is make-test-model.py's F32 model; the recipe rewrites it to
q4_0. The default reference is the parent file in Runner's own arithmetic:
both files are scored with `--score --score-top 20` and compared as
scripts/gold-logits.py compares a reference with a score file (KL over the
reference's top 20, renormalised, the other side floored where it lists
nothing; margin-qualified = the reference's top-1 to top-2 gap above 0.5
nats). The test recomputes that from the two score files on its own, so the
record's numbers are checked against an independent reading, not against
themselves.

The publisher reference (--reference hf:DIR) runs gold-logits.py; the test
points RUNNER_GOLD_LOGITS at a stand-in that writes a canned result, so the
card's pass and fail wording is checked without torch.
"""
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = (ROOT / "tests/fixtures/gold-corpus-2k.txt").read_text(encoding="utf-8")[:900]
WINDOW = "8:4:40"


def make_parent(tmp, name="parent", license_id="apache-2.0"):
    out = tmp / f"{name}.gguf"
    extra = ["--license", license_id] if license_id else []
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(out), *extra],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return out


def derive(runner_bin, parent, out, *extra, env=None):
    corpus = out.parent / "corpus.txt"
    corpus.write_text(CORPUS, encoding="utf-8")
    p = subprocess.run([str(runner_bin), "derive", "-m", str(parent), "-o", str(out),
                        "--corpus", str(corpus), "--window", WINDOW, "-c", "256", "-t", "2",
                        "--gpu", "off", *extra],
                       cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300,
                       env={**os.environ, **(env or {})})
    return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")


def gold_kld(gold, other):
    """scripts/gold-logits.py's kld(): KL(gold || other) over gold's tokens."""
    floor = min(other.values()) - 2.0 if other else -20.0
    keys = list(gold)
    g = [gold[k] for k in keys]
    o = [other.get(k, floor) for k in keys]
    gz = math.log(sum(math.exp(x) for x in g))
    oz = math.log(sum(math.exp(x) for x in o))
    return sum(math.exp(x - gz) * ((x - gz) - (y - oz)) for x, y in zip(g, o))


def tops(score):
    return [{i: lp for i, lp in row} for row in score["top"]]


@pytest.fixture(scope="module")
def made(runner_bin, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("derive")
    parent = make_parent(tmp)
    out = tmp / "child-q4_0.gguf"
    rc, so, se = derive(runner_bin, parent, out, "--quant", "q4_0")
    assert rc == 0, se[-1500:]
    return tmp, parent, out, so, se


def test_derive_writes_the_file_its_record_and_its_card(made):
    tmp, parent, out, so, se = made
    for suffix in ("", ".quant.json", ".derive.json", ".README.md"):
        assert pathlib.Path(str(out) + suffix).exists(), suffix
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["schema_version"] == "xyntetik.runner.derive.v1"
    assert rec["reference_kind"] == "parent-file"
    assert rec["reference"]["backend"] == "cpu"
    assert rec["reference"]["kl_method"] == "reference-top20-floor2"
    assert rec["reference"]["kl_direction"] == "reference||candidate"
    assert rec["reference"]["sha256"] == rec["parent"]["sha256"]
    assert rec["reference"]["bar_eligible"] is False
    assert rec["recipe"]["quant"] == "q4_0"
    assert rec["parent"]["sha256"] and rec["file"]["sha256"]
    assert rec["parent"]["sha256"] != rec["file"]["sha256"]
    assert rec["file"]["bytes"] < rec["parent"]["bytes"]
    m = rec["measurement"]
    assert m["positions"] == 40 and m["window"] == {"start": 8, "stride": 4, "count": 40}
    assert m["mean_kld"] >= 0 and 0 <= m["top1_agreement_pct"] <= 100
    assert "bar" not in rec["measurement"] or rec["measurement"]["bar"] is None


def test_the_records_name_files_by_base_name_never_by_host_path(made):
    """derive ran on absolute paths; its record and the rewrite's record are
    published beside the file, so they name every file by base name (with
    its sha256 where the record identifies it), never by where it sat."""
    tmp, parent, out, so, se = made
    from test_lineage import host_paths
    for suffix in (".derive.json", ".quant.json"):
        rec = json.loads(pathlib.Path(str(out) + suffix).read_text(encoding="utf-8"))
        assert host_paths(rec, [tmp]) == [], suffix
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text(encoding="utf-8"))
    assert rec["parent"]["path"] == parent.name and len(rec["parent"]["sha256"]) == 64
    assert rec["file"]["path"] == out.name and len(rec["file"]["sha256"]) == 64
    assert rec["measurement"]["corpus"] == "corpus.txt"
    assert len(rec["measurement"]["corpus_sha256"]) == 64


def test_the_record_matches_an_independent_reading_of_the_two_score_files(made):
    tmp, parent, out, so, se = made
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    ref = json.loads((out.parent / rec["measurement"]["reference_score"]).read_text())
    run = json.loads((out.parent / rec["measurement"]["file_score"]).read_text())
    assert ref["tokens"] == run["tokens"]
    k = ref.get("n_special", 0)
    rt, ft = tops(ref), tops(run)
    kl, agree, qual, qual_hit = [], 0, 0, 0
    for n in range(40):
        e = k + 8 + n * 4 - 1
        g, o = rt[e], ft[e]
        kl.append(gold_kld(g, o))
        gs = sorted(g.values(), reverse=True)
        a = max(g, key=g.get) == max(o, key=o.get)
        agree += a
        if gs[0] - gs[1] > 0.5:
            qual += 1
            qual_hit += a
    m = rec["measurement"]
    assert m["mean_kld"] == pytest.approx(sum(kl) / len(kl), rel=1e-6, abs=1e-9)
    assert m["max_kld"] == pytest.approx(max(kl), rel=1e-6, abs=1e-9)
    assert m["top1_agreement_pct"] == pytest.approx(100.0 * agree / 40)
    assert m["margin_qualified_positions"] == qual
    if qual:
        assert m["margin_qualified_top1_pct"] == pytest.approx(100.0 * qual_hit / qual)


def test_a_parent_file_card_names_its_reference_and_claims_no_bar(made):
    tmp, parent, out, so, se = made
    card = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8")
    assert card.startswith("---\n")
    front, body = card.split("\n---\n", 1)
    assert "license: apache-2.0" in front
    head = "\n".join(l for l in body.strip().splitlines()[:6])
    assert "measured against the parent file in Runner's arithmetic, not the publisher's float32 model" in head
    low = card.lower()
    assert "passes the bar" not in low and "faithful" not in low
    assert "—" not in card
    assert str(tmp) not in card            # no host paths
    assert "runner derive" in card         # the recipe, reproducible


def test_derive_refuses_what_it_cannot_stand_behind(runner_bin, tmp_path):
    parent = make_parent(tmp_path)
    # no change from the parent
    rc, _, se = derive(runner_bin, parent, tmp_path / "same.gguf")
    assert rc != 0 and "recipe" in se
    # a parent without a licence: nothing to copy onto the card
    unlicensed = make_parent(tmp_path, "nolicense", license_id=None)
    rc, _, se = derive(runner_bin, unlicensed, tmp_path / "x.gguf", "--quant", "q4_0")
    assert rc != 0 and "license" in se
    assert not (tmp_path / "x.gguf").exists()
    # a window past the corpus
    rc, _, se = derive(runner_bin, parent, tmp_path / "y.gguf", "--quant", "q4_0", "--window", "8:4:4000")
    assert rc != 0 and "window" in se


GOLD_PIN = {"kl_method": "reference-top20-floor2", "kl_direction": "reference||candidate",
            "kl_version": 1, "bar_eligible": True, "reference_sha256": "a" * 64,
            "window_sha256": "b" * 64, "reference_dtype": "float32"}


def _fake_gold(tmp, mean, mq):
    script = tmp / "fake_gold.py"
    script.write_text(f'''import json, sys
a = sys.argv
out = a[a.index("--out") + 1]
json.dump({{"summary": {{**{GOLD_PIN!r}, "positions": 40, "sides": {{"a": {{
    "mean_kld_vs_gold": {mean}, "max_kld_vs_gold": {mean * 4}, "top1_agreement_pct": 96.0,
    "margin_qualified_top1_pct": {mq}}}}}, "reference_class": "FakeForCausalLM"}}, "rows": []}}, open(out, "w"))
''')
    return script


@pytest.mark.parametrize("mean,mq,passes", [(0.012, 99.0, True), (0.21, 90.0, False)])
def test_a_publisher_reference_card_says_pass_or_fail_first(runner_bin, tmp_path, mean, mq, passes):
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    fake = _fake_gold(tmp_path, mean, mq)
    out = tmp_path / "pub.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       env={"RUNNER_GOLD_LOGITS": str(fake)})
    assert rc == 0, se[-1500:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["reference_kind"] == "publisher-float32"
    assert rec["measurement"]["bar"]["passes"] is passes
    # the score file covers the span gold-logits.py reads: its special prefix,
    # then ids[:min_prefix + max_positions * stride + 1] (gold-logits.py's
    # `body`); one token short and the real script refuses the file after its
    # whole float32 forward (found on Qwen3-30B-A3B, 2026-11-01)
    sc = json.loads((out.parent / rec["measurement"]["file_score"]).read_text())
    assert len(sc["tokens"]) >= sc.get("n_special", 0) + 8 + 40 * 4 + 1
    body = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8").split("\n---\n", 1)[1]
    paras = [p for p in body.strip().split("\n\n")]
    # what the file is and is not for comes first, then the weakest number,
    # then the bar line (the card rules: limits first, the unflattering
    # metric before the flattering one)
    assert "not the publisher's model" in paras[0] and "measured on one text only" in paras[0]
    assert paras[1].startswith("Weakest number first:") and "top-1 agreement" in paras[1]
    assert ("passes the bar" in paras[2]) if passes else ("fails the bar" in paras[2])


def test_the_publisher_reference_is_refused_without_its_python(runner_bin, tmp_path):
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    rc, _, se = derive(runner_bin, parent, tmp_path / "p.gguf", "--quant", "q4_0",
                       "--reference", f"hf:{hf}", env={"RUNNER_GOLD_PYTHON": "/nonexistent/python3"})
    assert rc != 0 and "torch" in se and "transformers" in se


def test_quant_error_uses_its_threads_and_the_report_does_not_change(runner_bin, tmp_path):
    """--quant-error costed every tensor on one thread whatever -t said: on a
    27B parent derive's costing step ran about 85 minutes on a 40-thread host
    (2026-11-13). It now costs a tensor's rows on the pool and sums them in row
    order, so the report is byte for byte the one-thread report, and it says
    how far it is while it runs."""
    parent = make_parent(tmp_path)
    reports = {}
    for n in (1, 4):
        rep = tmp_path / f"t{n}.jsonl"
        p = subprocess.run([str(runner_bin), "-m", str(parent), "--quant-error", str(rep),
                            "--quant", "q8_0,q4_0,q3_k", "-t", str(n)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert f"({n} thread" in p.stderr, p.stderr[-400:]
        reports[n] = rep.read_bytes()
    assert reports[1] == reports[4]
    assert reports[1].count(b"\n") >= 2


def test_rewrite_uses_its_threads_and_the_file_does_not_change(runner_bin, tmp_path):
    """--rewrite quantized every row on one thread whatever -t said: writing a
    16 GB file from a 27B parent took about 75 minutes on a 40-thread host
    (2026-11-14). A plain rewrite now quantizes a tensor's rows on the pool in
    batches written in row order, so the file is byte for byte the one-thread
    file, with and without an importance-weighted type."""
    parent = make_parent(tmp_path)
    for quant in ("q4_0", "q4_k"):
        files = {}
        for n in (1, 4):
            out = tmp_path / f"{quant}-t{n}.gguf"
            p = subprocess.run([str(runner_bin), "-m", str(parent), "--rewrite", str(out),
                                "--quant", quant, "-t", str(n)], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            assert f"({n} thread" in p.stderr, p.stderr[-300:]
            files[n] = out.read_bytes()
        assert files[1] == files[4], quant


def test_the_recorded_command_carries_the_scoring_settings_and_the_credits(runner_bin, tmp_path):
    """A card's command has to make the file and score it the same way (the
    owner's rule, 2026-11-13). It left out -c, which changes the scoring,
    --gpu, --credit and --compare; a reader of a real card could not reproduce
    the measurement from it (R4.44, Qwen3.8). -t stays out: it changes neither."""
    import shlex
    parent = make_parent(tmp_path)
    out = tmp_path / "q.gguf"
    credit = "imatrix: someone (their/repo@abc123, file's name.gguf)"
    rc, so, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--credit", credit)
    assert rc == 0, se[-400:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    argv = shlex.split(rec["command"])
    assert argv[:2] == ["runner", "derive"]
    assert argv[argv.index("-c") + 1] == "256"
    assert argv[argv.index("--gpu") + 1] == "off"
    assert argv[argv.index("--credit") + 1] == credit
    assert "-t" not in argv
    card = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8")
    assert rec["command"] in card


def test_an_unreachable_target_is_refused_before_anything_is_costed(runner_bin, tmp_path):
    """--target-size under what the lowest rung can give: derive costed every
    tensor first and said so afterwards (80 minutes on a 27B parent,
    2026-11-13). The size at the lowest rung is known from the header, so the
    refusal comes first, names that size, and says what to change."""
    parent = make_parent(tmp_path)
    out = tmp_path / "small.gguf"
    rc, so, se = derive(runner_bin, parent, out, "--target-size", "1000", "--high", "q8_0", "--low", "q4_0")
    assert rc != 0
    assert "out of reach" in se and "q4_0" in se, se[-400:]
    assert "error report of" not in se, "the costing ran before the refusal"
    assert not pathlib.Path(str(out) + ".quant-error.jsonl").exists()
    assert not out.exists()
    # the size it names is reachable: asking for exactly that passes the check and makes the file
    import re
    least = int(re.search(r"is about (\d+) bytes", se).group(1))
    rc, so, se2 = derive(runner_bin, parent, out, "--target-size", str(least), "--high", "q8_0", "--low", "q4_0")
    assert rc == 0, se2[-600:]
    # the named size counts the tensors' bytes; alignment padding and the rewritten metadata move the
    # file by a few bytes a tensor (59,744 against 59,692 on this fixture)
    assert abs(out.stat().st_size - least) < 4096


def test_target_size_takes_a_split_parent(runner_bin, tmp_path):
    """A parent in several shards (<prefix>-00001-of-0000N.gguf): the costing
    step read every shard, and the planner then opened the first one alone and
    refused the first tensor that lives in a later shard ("the report names X
    and the parent has no such tensor", a 55 GB BF16 parent, 2026-11-14). The
    planner sees the whole set, the parent's size is every shard's, and the
    record names each shard with its hash."""
    whole = make_parent(tmp_path)
    prefix = tmp_path / "shards"
    subprocess.run([sys.executable, ROOT / "scripts/gguf-split.py", str(whole), str(prefix), "2"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    parts = sorted(tmp_path.glob("shards-0000?-of-00002.gguf"))
    assert len(parts) == 2
    report = tmp_path / "pre.jsonl"
    subprocess.run([str(runner_bin), "-m", str(parts[0]), "--quant-error", str(report),
                    "--quant", "q8_0,q4_0"], check=True, capture_output=True)
    rows = [json.loads(l) for l in report.read_text().splitlines() if l.strip()]
    hi = sum(r["types"]["q8_0"]["bytes"] for r in rows)
    lo = sum(r["types"]["q4_0"]["bytes"] for r in rows)
    total = sum(p.stat().st_size for p in parts)
    target = total - (hi - lo) // 2 - sum(r["rows"] * r["cols"] * 4 for r in rows) + hi
    out = tmp_path / "sized.gguf"
    rc, so, se = derive(runner_bin, parts[0], out, "--target-size", str(target),
                        "--high", "q8_0", "--low", "q4_0")
    assert rc == 0, se[-600:]
    assert out.stat().st_size <= target
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["parent"]["bytes"] == total
    assert [p["path"] for p in rec["parent"]["parts"]] == [p.name for p in parts]
    assert [p["bytes"] for p in rec["parent"]["parts"]] == [p.stat().st_size for p in parts]
    import hashlib
    assert [p["sha256"] for p in rec["parent"]["parts"]] == [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in parts]
    # the card names every shard with its hash, since the command names only the first
    card = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8")
    for part in rec["parent"]["parts"]:
        assert part["path"] in card and part["sha256"] in card
    # a single-file parent's record has no parts list
    out1 = tmp_path / "one.gguf"
    rc, so, se = derive(runner_bin, whole, out1, "--quant", "q4_0")
    assert rc == 0, se[-400:]
    assert "parts" not in json.loads(pathlib.Path(str(out1) + ".derive.json").read_text())["parent"]


def test_target_size_plans_as_type_plan_by_sensitivity_does(runner_bin, tmp_path):
    """--target-size BYTES --high T --low T: derive costs every tensor with
    --quant-error, demotes the cheapest groups (added error per saved byte)
    until the file fits, and rewrites with that plan. The plan must equal
    scripts/type-plan-by-sensitivity.py's on the same report and the same
    byte target (the reference implementation of the ranking), and the file
    must come in at or under the target."""
    parent = make_parent(tmp_path)
    report = tmp_path / "pre.jsonl"
    subprocess.run([str(runner_bin), "-m", str(parent), "--quant-error", str(report),
                    "--quant", "q8_0,q4_0"], check=True, capture_output=True)
    rows = [json.loads(l) for l in report.read_text().splitlines() if l.strip()]
    hi = sum(r["types"]["q8_0"]["bytes"] for r in rows)
    lo = sum(r["types"]["q4_0"]["bytes"] for r in rows)
    # halfway between all-high and all-low: some groups demoted, not all
    target = parent.stat().st_size - (hi - lo) // 2 - sum(
        r["rows"] * r["cols"] * 4 for r in rows) + hi
    out = tmp_path / "sized.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", str(target),
                       "--high", "q8_0", "--low", "q4_0")
    assert rc == 0, se[-1500:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    r = rec["recipe"]
    assert r["target_size"] == target and r["high"] == "q8_0" and r["low"] == "q4_0"
    assert 0 < len(r["demoted"]) < len({x["tensor"].split(".")[1] if x["tensor"].startswith("blk.")
                                        else x["tensor"] for x in rows})
    ours = json.loads((out.parent / r["type_plan"]).read_text())
    p = subprocess.run([sys.executable, ROOT / "scripts/type-plan-by-sensitivity.py",
                        out.parent / r["quant_error"], "--high", "q8_0", "--low", "q4_0",
                        "--save-bytes", str(r["save_bytes"])],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert ours == json.loads(p.stdout)
    assert rec["file"]["bytes"] <= target
    # the target-size recipe writes its own plan and its own quant types
    rc, _, se = derive(runner_bin, parent, tmp_path / "z.gguf", "--target-size", str(target),
                       "--high", "q8_0", "--low", "q4_0", "--quant", "q4_0")
    assert rc != 0 and "--target-size" in se
    rc, _, se = derive(runner_bin, parent, tmp_path / "z.gguf", "--target-size", str(target))
    assert rc != 0 and "--high" in se


def write_imatrix_dat(path, entries):
    """llama.cpp's legacy imatrix .dat: int32 n_entries, then per entry int32
    name length, the name, int32 ncall, int32 nval, nval float32 values."""
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(entries)))
        for name, vals in entries.items():
            b = name.encode()
            f.write(struct.pack("<i", len(b)) + b + struct.pack("<ii", 1, len(vals)))
            f.write(struct.pack(f"<{len(vals)}f", *vals))


def sized_target(runner_bin, parent, tmp_path):
    """The report's rows and a byte target halfway between all-q8_0 and all-q4_0."""
    report = tmp_path / "pre.jsonl"
    subprocess.run([str(runner_bin), "-m", str(parent), "--quant-error", str(report),
                    "--quant", "q8_0,q4_0"], check=True, capture_output=True)
    rows = [json.loads(l) for l in report.read_text().splitlines() if l.strip()]
    hi = sum(r["types"]["q8_0"]["bytes"] for r in rows)
    lo = sum(r["types"]["q4_0"]["bytes"] for r in rows)
    return rows, parent.stat().st_size - (hi - lo) // 2 - sum(r["rows"] * r["cols"] * 4 for r in rows) + hi


def test_an_imatrix_changes_the_target_size_plan(runner_bin, tmp_path):
    """R4.34.2 T2a: --target-size ranks by the imatrix-weighted errors. An
    imatrix that covers every candidate, flat except for heavy columns on the
    tensor the plain plan demotes first, must keep that tensor up and change
    the demoted set."""
    parent = make_parent(tmp_path)
    rows, target = sized_target(runner_bin, parent, tmp_path)
    plain = tmp_path / "plain.gguf"
    rc, _, se = derive(runner_bin, parent, plain, "--target-size", str(target),
                       "--high", "q8_0", "--low", "q4_0", "--group", "tensor")
    assert rc == 0, se[-1500:]
    demoted = json.loads(pathlib.Path(str(plain) + ".derive.json").read_text())["recipe"]["demoted"]
    first = demoted[0]
    imx = tmp_path / "skew.dat"
    write_imatrix_dat(imx, {r["tensor"]: [1e4 if r["tensor"] == first else 1.0] * r["cols"] for r in rows})
    out = tmp_path / "weighted.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", str(target), "--high", "q8_0",
                       "--low", "q4_0", "--group", "tensor", "--imatrix", str(imx))
    assert rc == 0, se[-1500:]
    r = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())["recipe"]
    assert first not in r["demoted"], (first, r["demoted"])
    assert set(r["demoted"]) != set(demoted)
    assert r["held"] == [] and r["held_at"] == "q8_0"
    rep = [json.loads(l) for l in (out.parent / r["quant_error"]).read_text().splitlines() if l.strip()]
    assert all(x["weighted"] for x in rep)


def test_tensors_without_imatrix_data_are_held_not_refused(runner_bin, tmp_path):
    """R4.34.2 T2b: an imatrix with no entry for a candidate (llama.cpp's
    leaves out output and token_embd by default) used to make --target-size
    refuse, because weighted and unweighted errors do not compare. The tensor
    is now held at the top rung, left out of the ranking, and named in the
    stderr, the record and the card; the reference planner agrees."""
    parent = make_parent(tmp_path)
    rows, target = sized_target(runner_bin, parent, tmp_path)
    names = [r["tensor"] for r in rows]
    left_out = "output.weight" if "output.weight" in names else names[0]
    imx = tmp_path / "partial.dat"
    write_imatrix_dat(imx, {r["tensor"]: [1.0] * r["cols"] for r in rows if r["tensor"] != left_out})
    out = tmp_path / "held.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", str(target), "--high", "q8_0",
                       "--low", "q4_0", "--group", "tensor", "--imatrix", str(imx))
    assert rc == 0, se[-1500:]
    assert f"held at q8_0 and not ranked: {left_out}" in se
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    r = rec["recipe"]
    assert r["held"] == [left_out] and r["held_at"] == "q8_0" and left_out not in r["demoted"]
    # what the held tensor takes at the top rung is in the record and on the card (R4.45)
    held_row = next(x for x in rows if x["tensor"] == left_out)
    assert r["held_bytes"] == held_row["types"]["q8_0"]["bytes"]
    assert f"Together they take {r['held_bytes']} bytes" in pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8")
    ours = json.loads((out.parent / r["type_plan"]).read_text())
    assert left_out not in {x["match"] for x in ours["rules"]} and ours["default"] == "q8_0"
    p = subprocess.run([sys.executable, ROOT / "scripts/type-plan-by-sensitivity.py",
                        out.parent / r["quant_error"], "--high", "q8_0", "--low", "q4_0",
                        "--group", "tensor", "--save-bytes", str(r["save_bytes"])],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert ours == json.loads(p.stdout) and f"held at q8_0 and not ranked: {left_out}" in p.stderr
    assert rec["file"]["bytes"] <= target
    card = pathlib.Path(str(out) + ".README.md").read_text()
    assert "had no entry in the importance matrix" in card and f"`{left_out}`" in card
    assert "not evidence that they matter most" in card


def test_a_ladder_plans_as_type_plan_by_sensitivity_does(runner_bin, tmp_path):
    """--target-size with a ladder (R4.34.1): --ladder T1,...,Tn (or --mid)
    demotes one rung at a time down each group's lower convex hull, and the
    plan must equal scripts/type-plan-by-sensitivity.py's with the same
    ladder on the same report and byte target. The record names the ladder
    and the rung each demoted group ended on."""
    parent = make_parent(tmp_path)
    ladder = "q8_0,q5_1,q4_0"
    report = tmp_path / "pre.jsonl"
    subprocess.run([str(runner_bin), "-m", str(parent), "--quant-error", str(report),
                    "--quant", ladder], check=True, capture_output=True)
    rows = [json.loads(l) for l in report.read_text().splitlines() if l.strip()]
    hi = sum(r["types"]["q8_0"]["bytes"] for r in rows)
    lo = sum(r["types"]["q4_0"]["bytes"] for r in rows)
    target = parent.stat().st_size - (hi - lo) // 2 - sum(
        r["rows"] * r["cols"] * 4 for r in rows) + hi
    out = tmp_path / "ladder.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", str(target), "--ladder", ladder)
    assert rc == 0, se[-1500:]
    assert "derive: ladder q8_0,q5_1,q4_0: demoted" in se
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    r = rec["recipe"]
    assert r["ladder"] == ladder.split(",") and r["high"] == "q8_0" and r["low"] == "q4_0"
    assert set(r["demoted_to"]) == set(r["demoted"])
    assert set(r["demoted_to"].values()) <= {"q5_1", "q4_0"}
    ours = json.loads((out.parent / r["type_plan"]).read_text())
    p = subprocess.run([sys.executable, ROOT / "scripts/type-plan-by-sensitivity.py",
                        out.parent / r["quant_error"], "--ladder", ladder,
                        "--save-bytes", str(r["save_bytes"])],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert ours == json.loads(p.stdout)
    assert rec["file"]["bytes"] <= target
    card = pathlib.Path(str(out) + ".README.md").read_text()
    assert "--ladder q8_0,q5_1,q4_0" in card and "down the ladder" in card
    # --mid is the same ladder, and gives the same plan
    out2 = tmp_path / "mid.gguf"
    rc, _, se = derive(runner_bin, parent, out2, "--target-size", str(target),
                       "--high", "q8_0", "--mid", "q5_1", "--low", "q4_0")
    assert rc == 0, se[-1500:]
    rec2 = json.loads(pathlib.Path(str(out2) + ".derive.json").read_text())
    assert json.loads((out2.parent / rec2["recipe"]["type_plan"]).read_text()) == ours
    # refusals
    for extra, words in ((["--ladder", ladder, "--high", "q8_0"], "not both"),
                         (["--ladder", "q8_0,q8_0"], "two or more different types"),
                         (["--ladder", "q8_0,q7_x"], "not a writable type")):
        rc, _, se = derive(runner_bin, parent, tmp_path / "z.gguf", "--target-size", str(target), *extra)
        assert rc != 0 and words in se, se[-500:]
    rc, _, se = derive(runner_bin, parent, tmp_path / "z.gguf", "--quant", "q4_0", "--ladder", ladder)
    assert rc != 0 and "need --target-size" in se


def test_files_beside_the_binary_are_found_from_its_real_directory(runner_bin, tmp_path):
    """derive finds scripts/ and the default corpus beside the binary itself:
    the directory of the resolved executable (readlink of /proc/self/exe on
    Linux, not the directory of that literal path). A copy in another
    directory looks beside the copy, and says where it looked."""
    import shutil
    other = tmp_path / "elsewhere"
    other.mkdir()
    copy = other / runner_bin.name
    shutil.copy2(runner_bin, copy)
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    rc, _, se = derive(copy, parent, tmp_path / "c.gguf", "--quant", "q4_0", "--reference", f"hf:{hf}")
    assert rc != 0
    # the path derive printed, in one separator style (Windows prints
    # backslashes), against where the copy's own scripts/ would be
    m = re.search(r"\((.*gold-logits\.py) is not readable\)", se)
    assert m, se[-600:]
    printed = m.group(1)
    assert ("/" in printed) != ("\\" in printed), printed   # not mixed
    want = os.path.realpath(other / "scripts" / "gold-logits.py")
    assert os.path.normcase(os.path.normpath(printed)) == os.path.normcase(os.path.normpath(want))
    assert "/proc/self" not in se


def test_reference_args_reach_the_reference_script(runner_bin, tmp_path):
    """--reference-arg ARG (repeatable) passes ARG to gold-logits.py as given:
    how a reference too large for float32 in memory is run (--upcast-at-use,
    or --offload-dir DIR --max-memory GIB, #528). It belongs to --reference
    and is refused without it, rather than ignored."""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    seen = tmp_path / "argv.json"
    script = tmp_path / "fake_gold_argv.py"
    script.write_text(f'''import json, sys
a = sys.argv
json.dump(a, open({str(seen)!r}, "w"))
json.dump({{"summary": {{**{GOLD_PIN!r}, "positions": 40, "sides": {{"a": {{"mean_kld_vs_gold": 0.01,
    "max_kld_vs_gold": 0.1, "top1_agreement_pct": 99.0, "margin_qualified_top1_pct": 100.0}}}},
    "reference_class": "FakeForCausalLM", "reference_dtype": "float32 arithmetic on weights stored at torch.bfloat16, cast at use per decoder block (2 blocks)"}}, "rows": []}}, open(a[a.index("--out") + 1], "w"))
''')
    rc, _, se = derive(runner_bin, parent, tmp_path / "r.gguf", "--quant", "q4_0",
                       "--reference", f"hf:{hf}", "--reference-arg", "--upcast-at-use",
                       "--reference-arg", "--trust-remote-code",
                       env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1500:]
    argv = json.loads(seen.read_text())
    assert "--upcast-at-use" in argv and "--trust-remote-code" in argv
    rec = json.loads(pathlib.Path(str(tmp_path / "r.gguf") + ".derive.json").read_text())
    assert rec["reference"]["args"] == ["--upcast-at-use", "--trust-remote-code"]
    # the card names the reference's arithmetic as the instrument reported it
    assert rec["reference"]["dtype"].startswith("float32 arithmetic on weights stored at torch.bfloat16")
    card = pathlib.Path(str(tmp_path / "r.gguf") + ".README.md").read_text()
    assert "float32 arithmetic, BF16 weights upcast at use" in card
    rc, _, se = derive(runner_bin, parent, tmp_path / "s.gguf", "--quant", "q4_0",
                       "--reference-arg", "--upcast-at-use")
    assert rc != 0 and "--reference-arg" in se


def test_license_flag_fills_a_missing_license_and_never_overrides(runner_bin, tmp_path):
    """A parent that declares no general.license (Qwen's own Qwen3-30B-A3B
    GGUFs, whose repository states Apache-2.0) can be derived with
    --license ID; the card says the licence was given, not copied, and the
    record names its source. A parent that declares one keeps it: a
    different --license is refused, so derive never relicenses a file."""
    bare = make_parent(tmp_path, "bare", license_id=None)
    out = tmp_path / "given.gguf"
    rc, _, se = derive(runner_bin, bare, out, "--quant", "q4_0", "--license", "apache-2.0")
    assert rc == 0, se[-1500:]
    card = pathlib.Path(str(out) + ".README.md").read_text()
    assert "license: apache-2.0" in card.split("\n---\n", 1)[0]
    assert "given with `--license`" in card
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["parent"]["license"] == "apache-2.0" and rec["parent"]["license_source"] == "--license"
    licensed = make_parent(tmp_path, "mit", license_id="mit")
    rc, _, se = derive(runner_bin, licensed, tmp_path / "x.gguf", "--quant", "q4_0",
                       "--license", "apache-2.0")
    assert rc != 0 and "license" in se and not (tmp_path / "x.gguf").exists()
    rc, _, se = derive(runner_bin, licensed, tmp_path / "y.gguf", "--quant", "q4_0", "--license", "mit")
    assert rc == 0, se[-800:]


def test_card_from_record_rewrites_the_card_without_measuring(made, runner_bin, tmp_path):
    """derive writes its card from the record it just wrote, so the record is
    the card's one source; `runner derive --card-from REC` rewrites the card
    from the record alone (a newer runner's wording, no new measurement) and
    gives the same bytes derive wrote."""
    _, _, out, _, _ = made
    rec = pathlib.Path(str(out) + ".derive.json")
    card = pathlib.Path(str(out) + ".README.md")
    want = card.read_bytes()
    redo = tmp_path / "again.README.md"
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(rec), "-o", str(redo)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert redo.read_bytes() == want
    # without -o: the card beside the record, under the file's own name
    card.unlink()
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(rec)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert card.read_bytes() == want
    bad = tmp_path / "not-a-record.json"
    bad.write_text('{"schema_version": "something.else"}')
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(bad), "-o", str(tmp_path / "x.md")],
                       capture_output=True, text=True)
    assert p.returncode != 0 and "derive record" in p.stderr


def test_card_from_an_older_record_reads_the_arithmetic_from_its_gold_run(runner_bin, tmp_path):
    """A record from before reference.dtype existed: the card takes the
    reference's arithmetic from the gold run's own summary instead."""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    script = tmp_path / "fake_gold_dtype.py"
    script.write_text('''GOLD_PIN = %r\nimport json, sys
a = sys.argv
json.dump({"summary": {**GOLD_PIN, "positions": 40, "sides": {"a": {"mean_kld_vs_gold": 0.01,
    "max_kld_vs_gold": 0.1, "top1_agreement_pct": 99.0, "margin_qualified_top1_pct": 100.0}},
    "reference_class": "FakeForCausalLM", "reference_dtype": "float32 arithmetic on weights stored at torch.bfloat16, cast at use per decoder block (2 blocks)"}, "rows": []}, open(a[a.index("--out") + 1], "w"))
''' % GOLD_PIN)
    out = tmp_path / "old.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1200:]
    rec = pathlib.Path(str(out) + ".derive.json")
    d = json.loads(rec.read_text())
    del d["reference"]["dtype"]
    rec.write_text(json.dumps(d))
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(rec)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "float32 arithmetic, BF16 weights upcast at use" in pathlib.Path(str(out) + ".README.md").read_text()


def test_base_model_and_credits_name_what_the_files_cannot(runner_bin, tmp_path):
    """A parent GGUF without a repo URL and a reference held in a local folder
    leave the card unable to name the publisher's repository; --base-model
    REPO[@REV] names it (front matter base_model, and the reference by name and
    revision), and --credit TEXT (repeatable) credits inputs such as someone
    else's importance matrix. Both go into the record, and --card-from can
    give them for a record that lacks them, without measuring again."""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    out = tmp_path / "named.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       "--base-model", "Org/Model-7B@abc1234", "--credit", "imatrix by someone (Apache-2.0)",
                       env={"RUNNER_GOLD_LOGITS": str(_fake_gold(tmp_path, 0.01, 99.0))})
    assert rc == 0, se[-1200:]
    card = pathlib.Path(str(out) + ".README.md").read_text()
    front, body = card.split("\n---\n", 1)
    assert "base_model: Org/Model-7B" in front and "abc1234" not in front
    assert "`Org/Model-7B` at `abc1234`" in body
    assert "## Credits" in body and "- imatrix by someone (Apache-2.0)" in body
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["parent"]["base_model_repo"] == "Org/Model-7B@abc1234"
    assert rec["credits"] == ["imatrix by someone (Apache-2.0)"]
    # an older record without them: --card-from fills them in
    del rec["credits"]
    rec["parent"]["base_model_repo"] = None
    old = tmp_path / "old.derive.json"
    old.write_text(json.dumps(rec))
    card2 = tmp_path / "old.md"
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(old), "-o", str(card2),
                        "--base-model", "Org/Model-7B@abc1234", "--credit", "imatrix by someone (Apache-2.0)"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert card2.read_text() == card


def _fake_gold_rows(tmp, name, rows_a, rows_b=None, mean=0.01, mq=99.0):
    """A stand-in gold run with per-position rows (pos, gold_margin, a/b kld and agree)."""
    rows = []
    for i, (k, ag) in enumerate(rows_a):
        r = {"pos": 8 + 4 * i, "gold_margin": 1.0 if i % 3 else 0.2, "a": {"kld": k, "agree": ag}}
        if rows_b:
            r["b"] = {"kld": rows_b[i][0], "agree": rows_b[i][1]}
        rows.append(r)
    out = tmp / name
    out.write_text(json.dumps({"summary": {**GOLD_PIN, "positions": len(rows), "reference_class": "FakeForCausalLM",
        "sides": {"a": {"mean_kld_vs_gold": sum(k for k, _ in rows_a) / len(rows_a)}}}, "rows": rows}))
    return out


def test_compare_renders_other_files_in_the_same_window_unflattering_first(runner_bin, tmp_path):
    """--compare LABEL=GOLD.json[:SIDE][:BYTES] (repeatable) puts other files
    measured in the same window on the card, with the paired tests: Wilcoxon on
    per-position KLD and McNemar on margin-qualified top-1, the numbers
    scripts/gold-logits.py computes (its functions are the anchor here). A file
    closer than this one is named before a file this one beats."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gold_logits", ROOT / "scripts" / "gold-logits.py")
    gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    n = 40
    ours = [(0.010 + 0.0005 * (i % 7), True) for i in range(n)]
    better = [(0.007 + 0.0004 * (i % 5), True) for i in range(n)]
    worse = [(0.090 + 0.001 * (i % 9), i % 4 != 0) for i in range(n)]
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    script = tmp_path / "fake_gold_rows.py"
    script.write_text(f'''import json, shutil, sys
a = sys.argv
shutil.copy({str(tmp_path / "ours.json")!r}, a[a.index("--out") + 1])
''')
    ours_g = _fake_gold_rows(tmp_path, "ours.json", ours)
    d = json.loads(ours_g.read_text())
    d["summary"]["sides"]["a"].update({"max_kld_vs_gold": 0.02, "top1_agreement_pct": 96.0,
                                       "margin_qualified_top1_pct": 99.0})
    ours_g.write_text(json.dumps(d))
    other = _fake_gold_rows(tmp_path, "other.json", worse, better)
    out = tmp_path / "cmp.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       "--compare", f"worse file={other}:a:300000",
                       "--compare", f"better file={other}:b:400000",
                       env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1500:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert all(rec["reference"][k] == v for k, v in GOLD_PIN.items() if k != "reference_dtype")
    by = {c["label"]: c for c in rec["comparisons"]}
    for label, rows in (("worse file", worse), ("better file", better)):
        z, pw, _ = gl.wilcoxon_signed_rank([o[0] - r[0] for o, r in zip(ours, rows)])
        assert by[label]["wilcoxon_p"] == pytest.approx(pw, rel=1e-9)
        mq = [i for i in range(n) if i % 3]
        b = sum(1 for i in mq if ours[i][1] and not rows[i][1])
        c = sum(1 for i in mq if rows[i][1] and not ours[i][1])
        assert by[label]["mcnemar_p"] == pytest.approx(gl.mcnemar_exact(b, c), rel=1e-9)
    card = pathlib.Path(str(out) + ".README.md").read_text()
    sec = card.split("## Against other files in the same window", 1)[1]
    assert sec.index("better file") < sec.index("worse file")   # the unflattering comparison first
    assert "closer to the float32 model than this file" in sec
    # a record moved off the machine that measured it: --card-from finds the
    # gold run by name beside the record, computes the same comparisons, and
    # the recipe names the reference by repository, not the local folder
    moved = tmp_path / "moved"
    moved.mkdir()
    r2 = dict(rec)
    r2.pop("comparisons")
    r2["base_model_repo"] = None
    r2["measurement"] = dict(rec["measurement"], reference_score="/nowhere/" + pathlib.Path(
        rec["measurement"]["reference_score"]).name)   # an older record's full path
    (moved / "m.derive.json").write_text(json.dumps(r2))
    shutil.copy(out.parent / rec["measurement"]["reference_score"], moved)
    card2 = moved / "m.md"
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(moved / "m.derive.json"), "-o",
                        str(card2), "--base-model", "org/model@abc123",
                        "--compare", f"worse file={other}:a:300000",
                        "--compare", f"better file={other}:b:400000"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    t2 = card2.read_text()
    assert t2.split("## Against other files in the same window", 1)[1].split("## ")[0] == \
        sec.split("## ")[0]
    assert "--reference hf:org/model@abc123" in t2 and f"--reference hf:{hf.name} " not in t2
    # Same positions and numbers, but a different checkpoint or an unreliable token mapping.
    for field, value in (("reference_sha256", "9" * 64), ("window_sha256", "8" * 64),
                         ("id_spelling_mismatches", 1), ("dropped_gold_mass", 0.1)):
        altered = json.loads(other.read_bytes())
        target = altered["summary"] if field.endswith("sha256") else altered["rows"][0]["a"]
        target[field] = value
        bad = tmp_path / "altered.json"
        bad.write_text(json.dumps(altered))
        p = subprocess.run([runner_bin, "derive", "--card-from", moved / "m.derive.json",
                            "--compare", f"altered={bad}"], capture_output=True, text=True)
        assert p.returncode and "--compare" in p.stderr, field
    # a gold run from another window is refused, not paired over the overlap
    short = _fake_gold_rows(tmp_path, "short.json", worse[: n // 2])
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(moved / "m.derive.json"), "-o",
                        str(moved / "x.md"), "--compare", f"half={short}"], capture_output=True, text=True)
    assert p.returncode != 0 and "window" in p.stderr
    # a label is Markdown as written, so a reader can follow a link to the file
    link = "[org/other-GGUF Q4_K_M (official)](https://huggingface.co/org/other-GGUF)"
    p = subprocess.run([str(runner_bin), "derive", "--card-from", str(moved / "m.derive.json"), "-o",
                        str(moved / "l.md"), "--compare", f"{link}={other}:a:300000"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-1500:]
    t3 = (moved / "l.md").read_text()
    assert f"than {link} (0.00 GB" in t3 and f"`{link}`" not in t3


def test_a_failed_rewrite_leaves_nothing_beside_out(runner_bin, tmp_path):
    """The parent is scored before the rewrite; a rewrite that fails (here a
    type name the quantizer does not take) left OUT.parent.score.json behind,
    a measurement of a file that was never made (the pre-1.12.0 sweep)."""
    parent = make_parent(tmp_path)
    out = tmp_path / "out" / "child.gguf"
    out.parent.mkdir()
    rc, _, err = derive(runner_bin, parent, out, "--quant", "Q4_K_M")
    assert rc != 0 and "the rewrite failed" in err, err
    assert sorted(p.name for p in out.parent.iterdir()) == ["corpus.txt"], \
        sorted(p.name for p in out.parent.iterdir())


def test_a_row_the_low_type_cannot_describe_is_costed_at_the_rewrite_fallback(runner_bin, tmp_path):
    """A tensor whose rows q4_k's 256-block does not divide (a MoE expert
    width of 896; here ffn_down at 352) is written by the rewrite at the
    32-block fallback q5_0. The --quant-error report costs it at that type,
    says so in written_as, and derive --target-size plans and writes through
    it instead of refusing the plan for a missing q4_k entry."""
    parent = tmp_path / "wide.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", str(parent),
                    "--wide", "--n-ff", "352", "--license", "apache-2.0"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    report = tmp_path / "qe.jsonl"
    subprocess.run([str(runner_bin), "-m", str(parent), "--quant-error", str(report),
                    "--quant", "q8_0,q4_k"], check=True, capture_output=True)
    rows = [json.loads(l) for l in report.read_text().splitlines() if l.strip()]
    by = {r["tensor"]: r for r in rows}
    down = by["blk.0.ffn_down.weight"]
    assert down["cols"] == 352
    q4 = down["types"]["q4_k"]
    assert q4["written_as"] == "q5_0"
    assert q4["bytes"] == 352 // 32 * 22 * down["rows"]   # a q5_0 block: 22 bytes per 32
    assert q4["error"] > 0
    attn = by["blk.0.attn_q.weight"]["types"]["q4_k"]
    assert attn["bytes"] > 0 and "written_as" not in attn
    hi = sum(r["types"]["q8_0"]["bytes"] for r in rows)
    lo = sum(r["types"]["q4_k"]["bytes"] for r in rows)
    target = parent.stat().st_size - (hi - lo) // 2 - sum(
        r["rows"] * r["cols"] * 4 for r in rows) + hi
    out = tmp_path / "sized.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", str(target),
                       "--high", "q8_0", "--low", "q4_k")
    assert rc == 0, se[-1500:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["file"]["bytes"] <= target
    assert "has no q4_k entry" not in se


def _tensor_types(path):
    """name -> ggml type id, read from the GGUF header (independent of Runner)."""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def text(f):
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def skip(f, t):
        if t in sizes:
            f.read(sizes[t])
        elif t == 8:
            text(f)
        else:
            et, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                skip(f, et)

    out = {}
    with open(path, "rb") as f:
        f.read(8)
        nt, nk = struct.unpack("<QQ", f.read(16))
        for _ in range(nk):
            text(f)
            skip(f, struct.unpack("<I", f.read(4))[0])
        for _ in range(nt):
            name = text(f)
            (nd,) = struct.unpack("<I", f.read(4))
            f.read(8 * nd)
            ty, _off = struct.unpack("<IQ", f.read(12))
            out[name] = ty
    return out


def test_a_demoted_tensor_does_not_take_the_tensors_named_after_it(runner_bin, tmp_path):
    """R6.68.99: a plan's rules match by substring, the first that matches
    wins, and --target-size wrote one rule per demoted tensor. A demoted
    token_embd.weight then also took per_layer_token_embd.weight (gemma-4's
    E-series), as output.weight takes every attn_output.weight: tensors the
    ranking left at the high type were written at the low one, and the
    record named 13 demoted tensors for a file with 14. Every tensor a rule
    would catch by its name now has its own rule before it."""
    parent = tmp_path / "es.gguf"
    subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", "--eseries", "3,16",
                    str(parent)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    out = tmp_path / "sized.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--target-size", "300000", "--high", "q8_0",
                       "--low", "q4_0", "--group", "tensor", "--license", "mit")
    assert rc == 0, se[-1500:]
    r = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())["recipe"]
    demoted = set(r["demoted"])
    # the case under test: the short name demoted, the long one not
    assert "token_embd.weight" in demoted and "per_layer_token_embd.weight" not in demoted, demoted
    before, after = _tensor_types(parent), _tensor_types(out)
    Q4_0, Q8_0 = 2, 8   # ggml type ids
    low = {n for n, t in after.items() if t == Q4_0}
    assert low == demoted, (sorted(low - demoted), sorted(demoted - low))
    assert after["per_layer_token_embd.weight"] == Q8_0
    assert set(after) == set(before)
    # and the reference planner writes the same plan from the same report
    ours = json.loads((out.parent / r["type_plan"]).read_text())
    p = subprocess.run([sys.executable, ROOT / "scripts/type-plan-by-sensitivity.py",
                        out.parent / r["quant_error"], "--high", "q8_0", "--low", "q4_0",
                        "--group", "tensor", "--save-bytes", str(r["save_bytes"])],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == ours
    assert ours["rules"][0] == {"match": "per_layer_token_embd.weight", "type": "q8_0"}



# ---- R4.46: the bar's verdict carries an interval, and the default window more positions ----

BOOT_SEED, BOOT_RESAMPLES = 1, 10000


def _splitmix(state):
    """splitmix64, the generator derive's bootstrap documents: (next state, value)."""
    m = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & m
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return state, z ^ (z >> 31)


def _block_bootstrap(klds, agree, margin):
    """The interval derive documents, computed here independently: a circular
    block bootstrap over the scored positions in order. The block is the
    smallest b with b^3 >= n; each resample draws block starts (value mod n)
    from one splitmix64 stream until it holds n positions, the last block cut
    short; mean KLD and margin-qualified top-1 come from the same draws. The
    interval is sorted[R*25//1000] to sorted[ceil(R*975/1000) - 1]."""
    n, b = len(klds), 1
    while b * b * b < n:
        b += 1
    qual = [1 if m > 0.5 else 0 for m in margin]
    hit = [1 if (a and q) else 0 for a, q in zip(agree, qual)]
    k2, q2, h2 = klds + klds, qual + qual, hit + hit
    state, means, mqs = BOOT_SEED, [], []
    for _ in range(BOOT_RESAMPLES):
        s, q, h, filled = 0.0, 0, 0, 0
        while filled < n:
            state, x = _splitmix(state)
            start, ln = x % n, min(b, n - filled)
            blk = 0.0
            for v in k2[start:start + ln]:
                blk += v
            s += blk
            q += sum(q2[start:start + ln])
            h += sum(h2[start:start + ln])
            filled += ln
        means.append(s / n)
        mqs.append(100.0 * h / q if q else 0.0)
    means.sort()
    mqs.sort()
    lo, hi = BOOT_RESAMPLES * 25 // 1000, -(-BOOT_RESAMPLES * 975 // 1000) - 1
    return b, (means[lo], means[hi]), (mqs[lo], mqs[hi])


def _rows_gold(tmp, klds, agree=None, margin=None):
    """A stand-in reference script whose result has per-position rows and the
    summary scripts/gold-logits.py writes for them."""
    n = len(klds)
    agree = agree or [True] * n
    margin = margin or [1.0] * n
    rows = [{"pos": 8 + i, "gold_margin": margin[i], "a": {"kld": klds[i], "agree": agree[i]}}
            for i in range(n)]
    qual = [i for i in range(n) if margin[i] > 0.5]
    side = {"mean_kld_vs_gold": sum(klds) / n, "max_kld_vs_gold": max(klds),
            "top1_agreement_pct": 100.0 * sum(agree) / n,
            "margin_qualified_top1_pct": 100.0 * sum(agree[i] for i in qual) / max(1, len(qual))}
    out = tmp / "rows-gold.json"
    out.write_text(json.dumps({"summary": {**GOLD_PIN, "positions": n, "reference_class": "FakeForCausalLM",
                                           "sides": {"a": side}}, "rows": rows}))
    script = tmp / "rows_gold.py"
    script.write_text("import shutil, sys\na = sys.argv\n"
                      f"shutil.copy({str(out)!r}, a[a.index('--out') + 1])\n")
    return script


def _derive_rows(runner_bin, tmp_path, klds, agree=None, margin=None):
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir(exist_ok=True)
    out = tmp_path / "pub.gguf"
    rc, so, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                        env={"RUNNER_GOLD_LOGITS": str(_rows_gold(tmp_path, klds, agree, margin))})
    assert rc == 0, se[-1500:]
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    body = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8").split("\n---\n", 1)[1]
    return rec, body.strip().split("\n\n"), so


HEAVY_TAIL = [0.0005] * 290 + [1.2] * 10            # mean 0.0405: under the bar as a point
CLEAR_PASS = [0.008 + 0.0001 * (i % 9) for i in range(300)]
CLEAR_FAIL = [0.19 + 0.001 * (i % 11) for i in range(300)]
# 240 of 300 positions margin-qualified; 234 of those agree: 97.5% as a point
SOME_MARGIN = [0.2 if i % 5 == 4 else 1.0 for i in range(300)]
SOME_AGREE = [i % 50 != 0 for i in range(300)]


@pytest.mark.parametrize("klds,agree,margin,verdict,phrase", [
    (CLEAR_PASS, None, None, "pass", "passes the bar"),
    (CLEAR_FAIL, None, None, "fail", "fails the bar"),
    # a mean under the bar that ten positions in three hundred could carry over it
    (HEAVY_TAIL, None, None, "not_decided", "is not decided"),
    # margin-qualified top-1 over the bar as a point, its interval across it
    (CLEAR_PASS, SOME_AGREE, SOME_MARGIN, "not_decided", "is not decided"),
])
def test_the_bar_is_called_only_when_the_interval_is_clear_of_it(runner_bin, tmp_path, klds, agree,
                                                                 margin, verdict, phrase):
    """A mean over a few hundred positions with a heavy tail can sit on either
    side of the bar by chance (Gemma 4 31B, 2026-11-15: two files read over
    97% margin-qualified top-1 on 300 positions and under it on 3,600). The
    record carries a 95% interval for mean KLD and for margin-qualified top-1,
    and says pass or fail only when both are clear of the bar."""
    n = len(klds)
    rec, paras, so = _derive_rows(runner_bin, tmp_path, klds, agree, margin)
    bar = rec["measurement"]["bar"]
    assert bar["verdict"] == verdict and bar["passes"] is (verdict == "pass"), bar
    mean, mqp = rec["measurement"]["mean_kld"], rec["measurement"]["margin_qualified_top1_pct"]
    # the interval is the documented one, computed here independently
    b, (lo, hi), (q_lo, q_hi) = _block_bootstrap(klds, agree or [True] * n, margin or [1.0] * n)
    assert bar["bootstrap"] == {"method": "circular block", "block": b, "seed": BOOT_SEED,
                                "resamples": BOOT_RESAMPLES}
    assert bar["mean_kld_ci95"] == [pytest.approx(lo, rel=1e-9), pytest.approx(hi, rel=1e-9)]
    assert bar["margin_qualified_top1_ci95"] == [pytest.approx(q_lo, rel=1e-9),
                                                  pytest.approx(q_hi, rel=1e-9)]
    assert lo < mean < hi
    # the verdict follows from the interval and the bar, and from nothing else
    want = ("pass" if hi <= 0.05 and q_lo >= 97.0 else
            "fail" if lo > 0.05 or q_hi < 97.0 else "not_decided")
    assert want == verdict
    # the control for "not decided": the point estimate alone would have passed
    if verdict == "not_decided":
        assert mean <= 0.05 and mqp >= 97.0
        assert f"{n} positions" in paras[2] and "--window" in paras[2]
        assert "not decided" in so
    assert phrase in paras[2] and paras[2].count("95% interval") == 2, paras[2]
    assert f"{lo:.4f} to {hi:.4f}" in paras[2] and f"{q_lo:.2f}% to {q_hi:.2f}%" in paras[2]


def test_the_interval_is_the_same_on_every_run(runner_bin, tmp_path):
    a, _, _ = _derive_rows(runner_bin, tmp_path, HEAVY_TAIL)
    b, _, _ = _derive_rows(runner_bin, tmp_path, HEAVY_TAIL)
    assert a["measurement"]["bar"]["mean_kld_ci95"] is not None
    assert a["measurement"]["bar"] == b["measurement"]["bar"]


def test_a_reference_result_without_rows_keeps_the_point_verdict_and_says_so(runner_bin, tmp_path):
    """An older or hand-made result with a summary alone has nothing to
    resample: the verdict is the point estimate's, and the card says no
    interval was computed."""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    out = tmp_path / "pub.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       env={"RUNNER_GOLD_LOGITS": str(_fake_gold(tmp_path, 0.012, 99.0))})
    assert rc == 0, se[-1500:]
    bar = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())["measurement"]["bar"]
    assert bar["verdict"] == "pass" and bar["passes"] is True
    assert bar["mean_kld_ci95"] is None and bar["margin_qualified_top1_ci95"] is None
    assert bar["bootstrap"] is None
    card = pathlib.Path(str(out) + ".README.md").read_text(encoding="utf-8")
    assert "no interval" in card


def test_the_default_window_scores_five_times_the_positions_of_the_same_text(runner_bin, tmp_path):
    """The default window was 8:15:300. The score run and the reference's
    forward cover the whole span whatever the stride, so 8:3:1500 reads the
    same 4,510 tokens and costs no forward more; the interval is about 2.2
    times narrower. (Every position would hold 4,500 rows of the whole
    vocabulary in the reference run: 4.7 GB for a 262,144-token one.)"""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    argv_file = tmp_path / "argv.json"
    canned = _rows_gold(tmp_path, CLEAR_PASS)
    script = tmp_path / "argv_gold.py"
    script.write_text("import json, runpy, sys\n"
                      f"json.dump(sys.argv, open({str(argv_file)!r}, 'w'))\n"
                      f"runpy.run_path({str(canned)!r}, run_name='__main__')\n")
    out = tmp_path / "wide.gguf"
    p = subprocess.run([str(runner_bin), "derive", "-m", str(parent), "-o", str(out),
                        "--quant", "q4_0", "--reference", f"hf:{hf}", "-t", "2", "--gpu", "off"],
                       cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env={**os.environ, "RUNNER_GOLD_LOGITS": str(script)})
    assert p.returncode == 0, p.stderr[-1500:]
    a = json.loads(argv_file.read_text())
    assert a[a.index("--min-prefix") + 1] == "8" and a[a.index("--stride") + 1] == "3"
    assert a[a.index("--max-positions") + 1] == "1500"
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["measurement"]["window"] == {"start": 8, "stride": 3, "count": 1500}
    # the same span as the old default: a BOS and 8 + 4500 + 1 tokens of text
    score = json.loads(pathlib.Path(str(out) + ".score.json").read_text())
    assert len(score["tokens"]) == 1 + 8 + 15 * 300 + 1 == 1 + 8 + 3 * 1500 + 1


def test_the_paired_test_corrects_its_variance_for_ties(runner_bin, tmp_path):
    """Tied differences shrink the Wilcoxon statistic's variance by
    sum(t^3 - t) / 48 over the tie groups. Without the correction a set of
    equal differences reads less significant than it is."""
    import importlib.util
    import math
    spec = importlib.util.spec_from_file_location("gold_logits", ROOT / "scripts" / "gold-logits.py")
    gl = importlib.util.module_from_spec(spec); spec.loader.exec_module(gl)
    n = 40
    # binary fractions, so every |difference| is exactly 0.03125: one tie group of 40
    ours = [(0.0625, True)] * n
    other = [(0.03125 if i % 10 < 7 else 0.09375, True) for i in range(n)]
    assert {abs(o[0] - r[0]) for o, r in zip(ours, other)} == {0.03125}
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    script = tmp_path / "fake_gold_rows.py"
    script.write_text("import shutil, sys\na = sys.argv\n"
                      f"shutil.copy({str(tmp_path / 'ours.json')!r}, a[a.index('--out') + 1])\n")
    ours_g = _fake_gold_rows(tmp_path, "ours.json", ours)
    d = json.loads(ours_g.read_text())
    d["summary"]["sides"]["a"].update({"max_kld_vs_gold": 0.0625, "top1_agreement_pct": 100.0,
                                       "margin_qualified_top1_pct": 100.0})
    ours_g.write_text(json.dumps(d))
    other_g = _fake_gold_rows(tmp_path, "other.json", other)
    out = tmp_path / "ties.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       "--compare", f"other={other_g}:a:300000",
                       env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1500:]
    got = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())["comparisons"][0]
    # by hand: 40 nonzero differences in one tie group, each of rank 20.5; 28 are positive
    w = 20.5 * sum(1 for o, r in zip(ours, other) if o[0] - r[0] > 0)
    assert w == 20.5 * 28
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - (n ** 3 - n) / 48.0
    z = (w - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    assert got["wilcoxon_z"] == pytest.approx(z, rel=1e-9)
    assert got["wilcoxon_p"] == pytest.approx(p, rel=1e-9)
    # the control: the uncorrected variance gives another p, so the test can tell
    p0 = math.erfc(abs((w - mu) / math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)) / math.sqrt(2.0))
    assert abs(p0 - p) > 0.05 * p
    # and the reference script's own function agrees with the engine's
    assert gl.wilcoxon_signed_rank([o[0] - r[0] for o, r in zip(ours, other)])[1] == pytest.approx(p, rel=1e-9)


# ---- second read of R4.46 (2026-11-15): three holes it found ----

def test_a_failed_interval_gives_no_verdict(runner_bin, tmp_path):
    """Rows exist, so the verdict must come from their interval. When the
    interval cannot be computed (an allocation failure, stood in for by a
    seam), derive stops: before this, the missing interval read as "a result
    without rows" and the point estimate was used, so HEAVY_TAIL, which is not
    decided, came out a pass."""
    # the control: with the interval these rows are not decided
    rec, _, _ = _derive_rows(runner_bin, tmp_path, HEAVY_TAIL)
    assert rec["measurement"]["bar"]["verdict"] == "not_decided"
    parent = make_parent(tmp_path, "p2")
    hf = tmp_path / "hf"
    out = tmp_path / "failed.gguf"
    rc, so, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                        env={"RUNNER_GOLD_LOGITS": str(_rows_gold(tmp_path, HEAVY_TAIL)),
                             "RUNNER_TEST_DERIVE_INTERVAL_FAIL": "1"})
    assert rc != 0, so[-800:]
    assert "test seam: RUNNER_TEST_DERIVE_INTERVAL_FAIL" in se and "no verdict is given without it" in se, se[-800:]
    assert "passes the bar" not in so and not pathlib.Path(str(out) + ".derive.json").exists()


def test_a_compared_file_gets_its_verdict_from_its_own_interval(runner_bin, tmp_path):
    """--compare gives the other file a verdict too. It comes from that file's
    interval over the shared positions, not from its two point estimates: a
    side whose mean is under the bar by a tail the window happened to miss is
    "not decided", in the record and on the card."""
    n = 300
    ours = [(0.008 + 0.0001 * (i % 9), True) for i in range(n)]
    tail = [(0.0005, True)] * 290 + [(1.2, True)] * 10          # mean 0.0405: a pass as a point
    bad = [(0.19 + 0.001 * (i % 11), True) for i in range(n)]
    good = [(0.004, True)] * n
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    script = tmp_path / "fake_gold_rows.py"
    script.write_text("import shutil, sys\na = sys.argv\n"
                      f"shutil.copy({str(tmp_path / 'ours.json')!r}, a[a.index('--out') + 1])\n")
    ours_g = _fake_gold_rows(tmp_path, "ours.json", ours)
    d = json.loads(ours_g.read_text())
    d["summary"]["sides"]["a"].update({"max_kld_vs_gold": 0.0088, "top1_agreement_pct": 100.0,
                                       "margin_qualified_top1_pct": 100.0})
    ours_g.write_text(json.dumps(d))
    two = _fake_gold_rows(tmp_path, "two.json", tail, bad)
    one = _fake_gold_rows(tmp_path, "one.json", good)
    out = tmp_path / "cmpv.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       "--compare", f"tail file={two}:a:300000", "--compare", f"bad file={two}:b:300000",
                       "--compare", f"good file={one}:a:300000", env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1500:]
    by = {c["label"]: c for c in json.loads(pathlib.Path(str(out) + ".derive.json").read_text())["comparisons"]}
    # the control for the case: as two points the tail file passes the bar
    assert by["tail file"]["mean_kld"] <= 0.05 and by["tail file"]["margin_qualified_top1_pct"] >= 97.0
    assert (by["tail file"]["bar_verdict"], by["tail file"]["fails_bar"]) == ("not_decided", False)
    assert (by["bad file"]["bar_verdict"], by["bad file"]["fails_bar"]) == ("fail", True)
    assert (by["good file"]["bar_verdict"], by["good file"]["fails_bar"]) == ("pass", False)
    lines = {l.split("](")[0]: l for l in pathlib.Path(str(out) + ".README.md").read_text().splitlines()
             if l.startswith("- ")}
    line = lambda label: next(l for l in lines.values() if label in l)
    assert "Whether that file passes the bar is not decided at these positions." in line("tail file")
    assert "That file fails the bar." in line("bad file")
    assert "the bar" not in line("good file")


def test_rows_without_a_kld_give_no_verdict(runner_bin, tmp_path):
    """Rows that carry no KLD cannot be resampled, and a result that has rows
    is not "a result without rows": every row must carry its KLD or derive
    stops. Before this, 40 such rows beside a passing summary gave exit 0,
    verdict pass and null intervals (a second read, 2026-11-15)."""
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    for case, rows in (("none", [{"pos": 8 + i, "gold_margin": 1.0, "a": {"agree": True}} for i in range(40)]),
                       ("null", [{"pos": 8 + i, "gold_margin": 1.0, "a": {"kld": None, "agree": True}} for i in range(40)]),
                       ("some", [{"pos": 8 + i, "gold_margin": 1.0, "a": ({"kld": 0.01, "agree": True} if i % 2 else
                                                                         {"agree": True})} for i in range(40)])):
        gold = tmp_path / f"gold-{case}.json"
        gold.write_text(json.dumps({"summary": {**GOLD_PIN, "positions": 40, "reference_class": "FakeForCausalLM", "sides": {"a": {
            "mean_kld_vs_gold": 0.01, "max_kld_vs_gold": 0.02, "top1_agreement_pct": 100.0,
            "margin_qualified_top1_pct": 100.0}}}, "rows": rows}))
        script = tmp_path / f"gold_{case}.py"
        script.write_text("import shutil, sys\na = sys.argv\n"
                          f"shutil.copy({str(gold)!r}, a[a.index('--out') + 1])\n")
        out = tmp_path / f"rows-{case}.gguf"
        rc, so, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                            env={"RUNNER_GOLD_LOGITS": str(script)})
        assert rc != 0, (case, so[-600:])
        assert "carry a KLD" in se and "no verdict is given" in se, (case, se[-600:])
        assert not pathlib.Path(str(out) + ".derive.json").exists(), case


def test_a_failed_interval_for_a_compared_file_writes_no_card(runner_bin, tmp_path):
    """The same rule on the comparison's side, where the first test never
    reaches (it stops in the file's own measurement): --card-from with a
    --compare computes the other file's interval, and when that fails no card
    is written."""
    n = 300
    ours = [(0.008 + 0.0001 * (i % 9), True) for i in range(n)]
    parent = make_parent(tmp_path)
    hf = tmp_path / "hf"
    hf.mkdir()
    script = tmp_path / "fake_gold_rows.py"
    script.write_text("import shutil, sys\na = sys.argv\n"
                      f"shutil.copy({str(tmp_path / 'ours.json')!r}, a[a.index('--out') + 1])\n")
    ours_g = _fake_gold_rows(tmp_path, "ours.json", ours)
    d = json.loads(ours_g.read_text())
    d["summary"]["sides"]["a"].update({"max_kld_vs_gold": 0.0088, "top1_agreement_pct": 100.0,
                                       "margin_qualified_top1_pct": 100.0})
    ours_g.write_text(json.dumps(d))
    other = _fake_gold_rows(tmp_path, "other.json", [(0.004, True)] * n)
    out = tmp_path / "base.gguf"
    rc, _, se = derive(runner_bin, parent, out, "--quant", "q4_0", "--reference", f"hf:{hf}",
                       env={"RUNNER_GOLD_LOGITS": str(script)})
    assert rc == 0, se[-1500:]
    rec = pathlib.Path(str(out) + ".derive.json")
    args = [str(runner_bin), "derive", "--card-from", str(rec), "--compare", f"other file={other}:a:300000"]
    # the control: without the seam the card is written, with the other file's verdict
    good = tmp_path / "good.md"
    p = subprocess.run([*args, "-o", str(good)], capture_output=True, text=True)
    assert p.returncode == 0 and "other file" in good.read_text(), p.stderr[-800:]
    bad = tmp_path / "bad.md"
    p = subprocess.run([*args, "-o", str(bad)], capture_output=True, text=True,
                       env={**os.environ, "RUNNER_TEST_DERIVE_INTERVAL_FAIL": "1"})
    assert p.returncode != 0 and "--compare other file" in p.stderr and "no verdict is given without it" in p.stderr
    assert not bad.exists()


def test_derive_strict_type_plan_forwards_and_records_written_types(runner_bin, tmp_path):
    parent = make_parent(tmp_path)
    plan, out = tmp_path / "plan.json", tmp_path / "strict.gguf"
    plan.write_text(json.dumps({"default": "keep", "rules": [
        {"name": "blk.0.attn_q.weight", "type": "q8_0"}
    ]}))
    rc, _, err = derive(runner_bin, parent, out, "--type-plan", str(plan), "--type-plan-strict")
    assert rc == 0, err
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["recipe"]["type_plan_strict"] is True
    assert "--type-plan-strict" in rec["command"]
    assert rec["file"]["tensor_types"]["blk.0.attn_q.weight"].lower() == "q8_0"
    assert rec["file"]["tensor_types"]["token_embd.weight"].lower() == "f32"


@pytest.mark.parametrize("typ", ["q4_k", "iq2_s"])
def test_derive_strict_type_plan_decline_leaves_no_output(runner_bin, tmp_path, typ):
    parent = make_parent(tmp_path)
    plan, out = tmp_path / "plan.json", tmp_path / "bad.gguf"
    plan.write_text(json.dumps({"default": "keep", "rules": [
        {"name": "blk.0.attn_q.weight", "type": typ}
    ]}))
    rc, _, err = derive(runner_bin, parent, out, "--type-plan", str(plan), "--type-plan-strict")
    assert rc != 0 and "the rewrite failed" in err, err
    assert not list(tmp_path.glob("bad.gguf*"))


def test_task_pairs_every_answer_without_changing_the_bar(runner_bin, tmp_path):
    import hashlib

    parent = make_parent(tmp_path)
    # This byte-fallback fixture copies A, B and C as its next token on both
    # sides. C is outside the task alphabet and must stay in the denominator.
    task = tmp_path / "answers.json"
    task.write_text(json.dumps({"task": "copy", "version": "1.0", "choices": ["A", "B"],
                                "items": [{"prompt": "private " + x, "answer": "A"} for x in "ABC"]}))
    hf = tmp_path / "hf"
    hf.mkdir()
    out = tmp_path / "paired.gguf"
    rc, _, err = derive(runner_bin, parent, out, "--quant", "q4_0", "--task", str(task),
                        "--reference", f"hf:{hf}", env={"RUNNER_GOLD_LOGITS": str(_fake_gold(tmp_path, 0.01, 99))})
    assert rc == 0, err
    record = tmp_path / "paired.gguf.derive.json"
    rec = json.loads(record.read_text())
    assert rec["measurement"]["bar"]["verdict"] == "pass"
    data = rec["task"]
    assert data["task"] == "copy" and data["version"] == "1.0"
    assert data["sha256"] == hashlib.sha256(task.read_bytes()).hexdigest()
    assert data["instrument"] == "raw-greedy-one-v1"
    assert data["items"] == 3 and data["parent_valid"] == data["file_valid"] == 2
    assert (data["both_correct"], data["both_wrong"], data["lost"], data["gained"]) == (1, 2, 0, 0)
    card = (tmp_path / "paired.gguf.README.md").read_text()
    assert "No task benchmark" not in card and "lost 0" in card and "gained 0" in card
    assert "private A" not in card + record.read_text()
    task.unlink()
    parent.unlink()
    out.unlink()
    peer = tmp_path / "regenerated.md"
    subprocess.run([runner_bin, "derive", "--card-from", record, "-o", peer], check=True)
    assert peer.read_text() == card


def test_task_reuse_checks_parent_settings_coverage_and_order(runner_bin, tmp_path):
    parent = make_parent(tmp_path)
    other = make_parent(tmp_path, "other", license_id="mit")
    task = tmp_path / "answers.json"
    cases = {"task": "lookup", "version": "2", "choices": ["A", "B"],
             "items": [{"prompt": x, "answer": "A"} for x in "AB"]}
    task.write_text(json.dumps(cases))
    def run(name, model=parent, *args):
        return derive(runner_bin, model, tmp_path / (name + ".gguf"), "--quant", "q4_0",
                      "--task", str(task), *args)
    assert run("base")[0] == 0
    record = tmp_path / "base.gguf.derive.json"
    data = json.loads(record.read_text())
    reuse = ["--task-parent", str(record)]
    rc, _, err = run("next", parent, *reuse)
    assert rc == 0, err
    cached = json.loads((tmp_path / "next.gguf.derive.json").read_text())["task"]
    assert cached["parent_cached"] and cached["parent_results"] == data["task"]["parent_results"] == "10"
    assert cached["parent_key"] == data["task"]["parent_key"]
    for name, model, extra in (("parent-mismatch", other, []), ("threads", parent, ["-t", "1"]),
                               ("ctx", parent, ["-c", "512"])):
        assert run(name, model, *reuse, *extra)[0] != 0
        assert not (tmp_path / (name + ".gguf")).exists()
    for i, bad in enumerate(("1", "1-", "11", "1X")):
        data["task"]["parent_results"] = bad
        record.write_text(json.dumps(data))
        assert run("bad" + str(i), parent, *reuse)[0] != 0
    data["task"]["parent_results"] = "10"
    record.write_text(json.dumps(data))
    assert len(data["task"]["prompt_tokens_sha256"]) == 64
    data["task"]["prompt_tokens_sha256"] = "0" * 64
    record.write_text(json.dumps(data))
    assert run("tokens", parent, *reuse)[0] != 0
    data["task"]["prompt_tokens_sha256"] = cached["prompt_tokens_sha256"]
    record.write_text(json.dumps(data))
    cases["items"].reverse()
    task.write_text(json.dumps(cases))
    assert run("order", parent, *reuse)[0] != 0
    cases["items"][0]["answer"] = "C"
    task.write_text(json.dumps(cases))
    assert run("invalid")[0] != 0 and not (tmp_path / "invalid.gguf").exists()


def _make_moe_parent(tmp: pathlib.Path, name: str = "moe_parent") -> pathlib.Path:
    out = tmp / f"{name}.gguf"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/make-test-model.py"), str(out),
         "--arch", "deepseek2", "--ds2-moe", "--n-embd", "256", "--n-ff", "256",
         "--license", "apache-2.0"],
        check=True, cwd=ROOT, stdout=subprocess.DEVNULL,
    )
    return out


def test_protect_spine_splits_mixed_moe_blocks_and_refuses_unsafe_floors(runner_bin, tmp_path):
    moe = _make_moe_parent(tmp_path)

    # 1. Refuses top rung below q6_k and whole-file --quant below q6_k.
    rc, _, err = derive(runner_bin, moe, tmp_path / "bad_top.gguf",
                        "--target-size", str(moe.stat().st_size), "--high", "q4_k", "--low", "q3_k",
                        "--protect-spine")
    assert rc != 0 and "q6_k" in err

    rc, _, err = derive(runner_bin, moe, tmp_path / "bad_quant.gguf",
                        "--quant", "q4_k", "--protect-spine")
    assert rc != 0 and "q6_k" in err

    # 2. Full q8_0 reference size establishes exact mixed-layer target budget (32-block fits all ds2-moe widths under --type-plan-strict).
    out_q8 = tmp_path / "all_q8_0.gguf"
    rc, _, err = derive(runner_bin, moe, out_q8, "--quant", "q8_0", "--protect-spine")
    assert rc == 0, err
    sz_q8 = out_q8.stat().st_size

    # Budget slightly below all-q8_0 forces demotion inside mixed MoE block:
    # routed *_exps must demote to q4_0 while MLA/shared/router spine stays Q8_0/F32!
    target = sz_q8 - 20000
    out_prot = tmp_path / "prot_2rung.gguf"
    rc, _, err = derive(runner_bin, moe, out_prot,
                        "--target-size", str(target), "--high", "q8_0", "--low", "q4_0",
                        "--protect-spine", "--type-plan-strict")
    assert rc == 0, err
    rec = json.loads((tmp_path / "prot_2rung.gguf.derive.json").read_text())
    assert rec["recipe"]["protect_spine"] is True
    assert "--protect-spine" in rec["command"]
    ttypes = rec["file"]["tensor_types"]
    exps_types = {v for k, v in ttypes.items() if "_exps" in k}
    spine_2d_types = {v for k, v in ttypes.items()
                      if "_exps" not in k and ("attn_" in k or "_shexp" in k or "token_embd" in k or k == "output.weight")}
    assert "Q4_0" in exps_types
    assert not ({"Q3_K", "Q4_0", "Q4_K", "Q5_K"} & spine_2d_types), f"spine leaked below Q6_K: {spine_2d_types}"

    # 3. Multi-rung ladder (q8_0,q6_k,q4_k): spine may step q8_0 -> q6_k (or Q8_0 fallback on 64-wide rows), never to q4_k/q4_0.
    out_lad = tmp_path / "prot_ladder.gguf"
    rc, _, err = derive(runner_bin, moe, out_lad,
                        "--target-size", str(target),
                        "--ladder", "q8_0,q6_k,q4_k", "--protect-spine")
    assert rc == 0, err
    ltypes = json.loads((tmp_path / "prot_ladder.gguf.derive.json").read_text())["file"]["tensor_types"]
    spine_lad = {v for k, v in ltypes.items()
                 if "_exps" not in k and ("attn_" in k or "_shexp" in k or "token_embd" in k or k == "output.weight")}
    assert not ({"Q4_K", "Q4_0"} & spine_lad), f"ladder spine leaked below Q6_K: {spine_lad}"

    # 4. Lossy sub-q6_k parent spine is refused under BOTH --target-size AND direct --quant.
    lossy_parent = tmp_path / "lossy_q4k.gguf"
    rc, _, err = derive(runner_bin, moe, lossy_parent, "--quant", "q4_k")
    assert rc == 0, err
    rc, _, err = derive(runner_bin, lossy_parent, tmp_path / "fake_recover.gguf",
                        "--target-size", str(lossy_parent.stat().st_size * 2),
                        "--high", "q6_k", "--low", "q3_k", "--protect-spine")
    assert rc != 0 and "lossy" in err
    rc, _, err = derive(runner_bin, lossy_parent, tmp_path / "fake_direct_q8.gguf",
                        "--quant", "q8_0", "--protect-spine")
    assert rc != 0 and "lossy" in err


def test_derive_kld_mode_full_vocab_f64_via_emitted_manifest(runner_bin, tmp_path):
    bos_parent = make_parent(tmp_path)
    # Build a no-BOS variant (add_bos_token = False) to exercise n_special == 0 with surplus corpus!
    pbytes = bos_parent.read_bytes()
    needle = b"tokenizer.ggml.add_bos_token\x07\x00\x00\x00\x01"
    assert needle in pbytes
    parent = tmp_path / "nobos_parent.gguf"
    parent.write_bytes(pbytes.replace(needle, b"tokenizer.ggml.add_bos_token\x07\x00\x00\x00\x00", 1))
    hf = tmp_path / "hf_dir"
    hf.mkdir()

    # Without --reference, --kld-mode is refused.
    rc, _, err = derive(runner_bin, parent, tmp_path / "no_ref.gguf",
                        "--quant", "q4_0", "--kld-mode", "full-vocab-f64")
    assert rc != 0 and "--reference" in err

    # Stand-in gold-logits.py supporting --emit-ref-manifest on a no-BOS parent with surplus corpus (>200 tokens).
    corpus = tmp_path / "long_corpus.txt"
    corpus.write_text(CORPUS * 4, encoding="utf-8")
    pscore_json = tmp_path / "probe.score.json"
    subprocess.run(
        [str(runner_bin), "-m", str(parent), "--score", "--score-top", "20",
         "-f", str(corpus), "--score-out", str(pscore_json), "--score-tokens", "240",
         "--gpu", "off", "-c", "256", "-t", "2"],
        check=True, cwd=ROOT,
    )
    probe = json.loads(pscore_json.read_text())
    toks = probe["tokens"]
    n_spec = probe.get("n_special", 0)
    assert n_spec == 0 and len(toks) >= 200, "fixture must exercise no-BOS model with surplus corpus tokens"
    n_vocab = probe["n_vocab"]

    fake_emit = tmp_path / "fake_emit_gold.py"
    fake_emit.write_text(f"""import hashlib, json, os, struct, sys
a = sys.argv
man_path = a[a.index("--emit-ref-manifest") + 1]
min_p = int(a[a.index("--min-prefix") + 1])
stride = int(a[a.index("--stride") + 1])
count = int(a[a.index("--max-positions") + 1])
cpath = a[a.index("--corpus") + 1]
csha = hashlib.sha256(open(cpath, "rb").read()).hexdigest()
toks = {toks!r}
n_spec = {n_spec}
V = {n_vocab}
span = toks[:n_spec + min_p + count * stride + 1]
scored = [n_spec + min_p + n * stride - 1 for n in range(count)]
raw_rel = os.path.basename(man_path) + ".logits.f32"
raw_abs = os.path.join(os.path.dirname(man_path), raw_rel)
with open(raw_abs, "wb") as rf:
    for r in scored:
        row = [4.0 if j == (r % V) else 0.0 for j in range(V)]
        rf.write(struct.pack(f"<{{V}}f", *row))
rsha = hashlib.sha256(open(raw_abs, "rb").read()).hexdigest()
man = {{
    "schema_version": "xyntetik.runner.ref-logits.v1",
    "n_vocab": V,
    "n_special": n_spec,
    "tokens": span,
    "corpus": {{"sha256": csha}},
    "logits": {{"path": raw_rel, "format": "raw-f32", "dtype": "float32",
               "shape": [len(scored), V], "row_indices": scored, "sha256": rsha}},
    "reference": {{"repo": "org/fake", "revision": "1" * 40, "class": "FakeForCausalLM",
                  "dtype": "float32", "device": "cpu", "producer": "scripts/gold-logits.py",
                  "producer_mode": "float32", "weights_sha256": "a" * 64}},
}}
with open(man_path, "w") as mf:
    json.dump(man, mf)
""", encoding="utf-8")

    out = tmp_path / "child_full_kl.gguf"
    rc, _, err = derive(
        runner_bin, parent, out,
        "--quant", "q4_0", "--reference", f"hf:{hf}", "--kld-mode", "full-vocab-f64",
        "--window", "4:4:16", "--corpus", str(corpus),
        "--base-model", "org/fake@1111111111111111111111111111111111111111",
        env={"RUNNER_GOLD_LOGITS": str(fake_emit)},
    )
    assert rc == 0, err
    rec = json.loads(pathlib.Path(str(out) + ".derive.json").read_text())
    assert rec["reference_kind"] == "publisher-float32"
    assert rec["reference"]["kl_method"] == "full-vocab-f64"
    assert rec["reference"]["bar_eligible"] is True
    assert "--kld-mode full-vocab-f64" in rec["command"]
    card_regen = tmp_path / "regen_full.md"
    subprocess.run([str(runner_bin), "derive", "--card-from", str(out) + ".derive.json", "-o", str(card_regen)],
                   check=True, cwd=ROOT)
    assert "full-vocabulary float64 KL" in card_regen.read_text()

    # Explicit --kld-mode top20-floor2 must be refused against ANY --reference logits: manifest (pooled top-K included).
    topk_dir = tmp_path / "topk_man"
    topk_dir.mkdir()
    csha = hashlib.sha256(corpus.read_bytes()).hexdigest()
    scored_k = [4 + n * 4 - 1 for n in range(4)]
    span_k = toks[: 4 + 4 * 4 + 1]
    K = 8
    (topk_dir / "vals.f32").write_bytes(struct.pack(f"<{len(scored_k) * K}f", *([1.0] * (len(scored_k) * K))))
    (topk_dir / "ids.i32").write_bytes(struct.pack(f"<{len(scored_k) * K}i", *([j for _ in scored_k for j in range(K)])))
    (topk_dir / "tail.f32").write_bytes(struct.pack(f"<{len(scored_k)}f", *([-5.0] * len(scored_k))))
    topk_man = topk_dir / "manifest.json"
    topk_man.write_text(json.dumps({
        "schema_version": "xyntetik.runner.ref-logits.v1",
        "n_vocab": n_vocab,
        "n_special": 0,
        "tokens": span_k,
        "corpus": {"sha256": csha},
        "logits": {
            "path": "vals.f32",
            "format": "topk",
            "dtype": "float32",
            "topk": K,
            "shape": [len(scored_k), K],
            "row_indices": scored_k,
            "sha256": hashlib.sha256((topk_dir / "vals.f32").read_bytes()).hexdigest(),
            "ids_path": "ids.i32",
            "ids_sha256": hashlib.sha256((topk_dir / "ids.i32").read_bytes()).hexdigest(),
            "tail_path": "tail.f32",
            "tail_sha256": hashlib.sha256((topk_dir / "tail.f32").read_bytes()).hexdigest(),
        },
    }), encoding="utf-8")
    rc, _, err = derive(
        runner_bin, parent, tmp_path / "bad_top20_on_topk.gguf",
        "--quant", "q4_0", "--window", "4:4:4",
        "--reference", f"logits:{topk_man}", "--kld-mode", "top20-floor2",
        "--corpus", str(corpus),
    )
    assert rc != 0 and "top20-floor2" in err
