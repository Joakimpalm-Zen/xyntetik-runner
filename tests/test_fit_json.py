"""R10.32: `--info fit --format json`, the fit's documented JSON form (schema xyntetik.runner.fit.v1, MANUAL "Fit
check as JSON").

A client (Dojo's Runner control plane, the Suite) reads this object and not the text report, so the object is held
three ways here:
- a golden on the tiny fixture at a fixed host budget (a cgroup fixture through RUNNER_TEST_CGROUP_ROOT, which can
  only lower what the machine has, so the figures are the same on every machine with more than the budget free);
- parity with the text report on the same input and budget: the verdict, the memory and cache figures, the KV
  formats on offer, the gates and the notes say the same thing in both;
- the refusals, the missing input, unknown RAM, the gated family and Inkling 2's own planner, each with the text
  report's exit status, and stdout holding exactly one object.
"""
import errno
import json
import math
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "test.gguf"
sys.path.insert(0, str(ROOT / "tests"))
from _no_device import NO_DEVICE  # noqa: E402

TOP = {"schema_version", "runner_version", "path", "model", "context", "estimate", "machine", "verdict", "plans",
       "refusal", "gates", "notes", "detail"}
VERDICTS = {"fits", "fits_with_kv", "pages", "does_not_fit", "unknown", "will_not_load"}
REFUSALS = {"no_model", "unreadable", "invalid_split", "missing_part", "inconsistent_part", "no_memory",
            "loader_refuses", "no_geometry", "invalid_setting", "mtp_partial_split"}
NOTES = {"runs_on_cpu", "available_ram_unknown", "cpu_moe_partial", "sparse_hot_set", "row_gathered_excluded",
         "kv_ring_charged", "kv_ring_cannot_form", "kv_ring_possible", "kv_format_fallback", "kv_ring_always",
         "qsa_kv_paged", "device_not_requested", "device_route_cpu_only", "device_unknown", "mtp_kv_unmodelled"}
GATES = {"qwen4_unverified", "mtp_partial_split"}
KV = {"f16", "q8", "k8v4", "fp4", "f32", "f32_round_trip"}
TEXT_KV = {"FITS": ("fits", "f16"), "FITS WITH --kv q8": ("fits_with_kv", "q8"),
           "FITS WITH --kv k8v4": ("fits_with_kv", "k8v4"), "FITS WITH --kv fp4": ("fits_with_kv", "fp4")}
GIB = 1 << 30


def _version():
    return re.search(r'#define RUNNER_VERSION "([^"]+)"', (ROOT / "src/runner.h").read_text()).group(1)


def _budget(tmp_path, available):
    """A cgroup2 fixture leaving `available` bytes of a 1 GiB limit."""
    root = tmp_path / "cg"
    root.mkdir(exist_ok=True)
    (root / "cgroup.controllers").write_text("memory\n")
    (root / "memory.max").write_text(f"{GIB}\n")
    (root / "memory.current").write_text(f"{GIB - available}\n")
    return {"RUNNER_TEST_CGROUP_ROOT": str(root)}


def _env(extra=None):
    env = {k: v for k, v in os.environ.items()
           if k not in ("RUNNER_TEST_CGROUP_ROOT", "RUNNER_ALLOW_UNVERIFIED_QWEN4", "RUNNER_INKLING2_ROUTE",
                        "RUNNER_INKLING2_CUDA")}
    # no CUDA card is visible: the device-route case below runs without --gpu off
    # (R6.162: RUNNER_GPU was never a switch; R6.152.8.1: an empty CUDA_VISIBLE_DEVICES hid nothing on Windows)
    return {**env, **NO_DEVICE, **(extra or {})}


def _run(runner_bin, args, env=None):
    return subprocess.run([str(runner_bin), *args], cwd=ROOT, capture_output=True, text=True, errors="replace",
                          timeout=180, env=_env(env))


def _shape(obj):
    """Every v1 object: all top-level keys, closed code lists."""
    assert set(obj) == TOP, sorted(set(obj) ^ TOP)
    assert obj["schema_version"] == "xyntetik.runner.fit.v1"
    assert obj["runner_version"] == _version()
    assert obj["verdict"]["code"] in VERDICTS, obj["verdict"]
    assert set(obj["verdict"]) == {"code", "plan", "kv_format", "spare_bytes"}
    if obj["verdict"]["kv_format"] is not None:
        assert obj["verdict"]["kv_format"] in KV
    if obj["refusal"] is not None:
        assert obj["refusal"]["code"] in REFUSALS, obj["refusal"]
        assert set(obj["refusal"]) == {"code", "message", "part", "part_count"}
        assert obj["verdict"]["code"] in ("will_not_load", "unknown")
    assert isinstance(obj["gates"], list) and isinstance(obj["notes"], list)
    assert {g["code"] for g in obj["gates"]} <= GATES, obj["gates"]
    assert {n["code"] for n in obj["notes"]} <= NOTES, obj["notes"]
    if obj["plans"] is not None:
        assert set(obj["plans"]) == {"host", "device"}


def _json(runner_bin, args, env=None):
    p = _run(runner_bin, [*args, "--format", "json"], env)
    lines = p.stdout.splitlines()
    assert len(lines) == 1, ("stdout holds one object and nothing else", p.stdout, p.stderr)
    obj = json.loads(lines[0])
    _shape(obj)
    return p, obj


def _gib(n):
    return f"{n / GIB:.2f} GiB"


def _parity(text, obj):
    """The text report and the JSON object of the same input say the same."""
    t = text.stdout
    v = re.search(r"^  verdict       (FITS WITH --kv \w+|FITS|PAGES|UNKNOWN)", t, re.M)
    assert v, t
    word = v.group(1)
    if word in TEXT_KV:
        assert (obj["verdict"]["code"], obj["verdict"]["kv_format"]) == TEXT_KV[word], (word, obj["verdict"])
    else:
        assert obj["verdict"]["code"] == word.lower(), (word, obj["verdict"])
    est = obj["estimate"]
    assert f"  weights       {_gib(est['weights_bytes'])}\n" in t, (t, est)
    kv = est["kv_flat_bytes"]
    kvline = re.search(r"^  kv cache      (.*)$", t, re.M).group(1)
    assert kvline.startswith(f"{_gib(kv['f16'])} at ctx {obj['context']['effective']}, f16"), (kvline, kv)
    for fmt in ("q8", "k8v4", "fp4"):
        if kv[fmt] is None:
            assert f"with --kv {fmt}" not in kvline, (fmt, kvline)
        else:
            assert f"{_gib(kv[fmt])} with --kv {fmt}" in kvline, (fmt, kvline, kv)
    ram = obj["machine"]["available_ram_bytes"]
    if ram is None:
        assert "available RAM unknown" in t and obj["verdict"]["code"] == "unknown"
    else:
        assert f"  available RAM {_gib(ram)} right now" in t, (t, ram)
    if obj["verdict"]["code"] == "fits" and obj["verdict"]["plan"] == "host":
        assert f"— {_gib(obj['verdict']['spare_bytes'])} to spare" in t, (t, obj["verdict"])
    gated = any(g["code"] == "qwen4_unverified" for g in obj["gates"])
    assert gated == ("  note          Qwen4 inference" in t)
    assert all(g["message"] in t for g in obj["gates"]), (t, obj["gates"])
    notes = {n["code"] for n in obj["notes"]}
    assert ("sparse_hot_set" in notes) == ("the verdict uses the hot set" in t)
    assert ("row_gathered_excluded" in notes) == ("excludes the full row-gathered table" in t)
    assert bool(notes & {"kv_ring_charged", "kv_ring_cannot_form", "kv_ring_possible"}) == (
        "KV is the flat cache" in t)
    for n in obj["notes"]:
        if n["code"].startswith("kv_ring_"):
            assert f"  note          {n['message']}\n" in t, (n, t)
    slots = est["slots"]
    assert (slots > 1) == ("  slots         " in t)


@pytest.fixture
def fixture():
    if not FIXTURE.exists():
        pytest.skip("test.gguf not generated")
    return FIXTURE


def test_the_golden_on_the_tiny_fixture(runner_bin, fixture, tmp_path):
    budget = _budget(tmp_path, 512 << 20)
    p, obj = _json(runner_bin, ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", "512", "-t", "1"], budget)
    assert p.returncode == 0, p.stderr
    kv_f16 = 2 * 2 * 16 * 2 * 2 * 512          # test_fit_matches_load's anchor row, at ctx 512
    weights = 370080                            # make-test-model.py's tensors, as the header lists them
    scratch = obj["estimate"]["cpu_matvec_scratch_bytes"]
    assert scratch > 0 and scratch % 64 == 0
    need = weights + kv_f16 + scratch
    assert obj == {
        "schema_version": "xyntetik.runner.fit.v1",
        "runner_version": _version(),
        "path": "test.gguf",
        "model": {"architecture": "llama", "layers": 2, "experts": None, "experts_used": None, "sparse": False,
                  "nextn_blocks_declared": 0, "nextn_blocks_charged": False, "split_parts": 1},
        "context": {"requested": 512, "effective": 512, "trained": 256, "cap": None},
        "estimate": {"weights_bytes": weights, "hot_set_bytes": weights, "cpu_matvec_scratch_bytes": scratch,
                     "row_gathered_bytes": None, "slots": 1,
                     "kv_flat_bytes": {"f16": kv_f16, "q8": None, "k8v4": None, "fp4": kv_f16 * 9 // 32}},
        "machine": {"available_ram_bytes": 512 << 20, "gpu": None},
        "verdict": {"code": "fits", "plan": "host", "kv_format": "f16", "spare_bytes": (512 << 20) - need},
        "plans": {"host": {"code": "fits", "kv_format": "f16", "required_host_bytes": need,
                           "available_host_bytes": 512 << 20, "spare_host_bytes": (512 << 20) - need},
                  "device": None},
        "refusal": None, "gates": [], "notes": [], "detail": None,
    }, json.dumps(obj, indent=1)


def test_cpu_matvec_scratch_is_charged_once_for_the_pool(runner_bin, fixture, tmp_path):
    budget = _budget(tmp_path, 512 << 20)
    args = ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", "512"]
    for threads, slots in ((1, 1), (1, 3), (2, 1)):
        p, obj = _json(runner_bin, args + ["-t", str(threads), "--parallel", str(slots)], budget)
        assert p.returncode == 0, p.stderr
        est = obj["estimate"]
        scratch = est["cpu_matvec_scratch_bytes"]
        if threads == slots == 1:
            per_worker = scratch
        assert scratch == per_worker * threads
        assert obj["plans"]["host"]["required_host_bytes"] == (
            est["hot_set_bytes"] + est["kv_flat_bytes"]["f16"] + scratch)


def test_external_mtp_fit_charges_only_companion_tensors_without_tensor_data(runner_bin, tmp_path):
    trunk = tmp_path / "trunk.gguf"
    head = tmp_path / "head.gguf"
    for path, extra in ((trunk, []), (head, ["--mtp-layers", "1"])):
        subprocess.run([sys.executable, ROOT / "scripts/make-test-model.py", *extra, str(path)],
                       check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    sys.path.insert(0, str(ROOT / "scripts"))
    from gguf_fixture import read_header
    with trunk.open("rb") as f:
        _, trunk_tensors, _ = read_header(f)
    with head.open("rb") as f:
        head_meta, head_tensors, end = read_header(f)
    names = {t[0] for t in trunk_tensors}
    extra = [(dims, ty) for name, dims, ty, _ in head_tensors if name not in names]
    assert extra and len(extra) < len(head_tensors) and all(ty == 0 for _, ty in extra)
    head_bytes = sum(math.prod(dims) * 4 for dims, _ in extra)  # F32 fixture, no duplicate tensors
    # The companion's data need not even be downloaded for a fit check.
    align = head_meta.get("general.alignment", 32)
    with head.open("r+b") as f:
        f.truncate((end + align - 1) // align * align)
    args = ["--info", "fit", "-m", str(trunk), "--mtp-file", str(head), "--gpu", "off",
            "--parallel", "4", "-c", "512", "-b", "64"]
    budget = _budget(tmp_path, 512 << 20)
    p, obj = _json(runner_bin, args, budget)
    assert p.returncode == 0, (p.stderr, obj)
    assert obj["model"]["nextn_blocks_declared"] == 1
    assert obj["model"]["nextn_blocks_charged"] is True
    assert obj["model"]["split_parts"] == 1
    assert obj["estimate"]["weights_bytes"] == trunk.stat().st_size + head_bytes
    # 2 trunk layers + 1 MTP layer, 2 KV heads of width 16, K and V, F16.
    assert obj["estimate"]["kv_flat_bytes"]["f16"] == 4 * 512 * 3 * 2 * 16 * 2 * 2
    assert obj["verdict"]["code"] == "fits" and obj["verdict"]["plan"] == "host"
    assert obj["refusal"] is None and not obj["gates"]
    text = _run(runner_bin, args, budget)
    assert text.returncode == 0 and "1 NextN/MTP block charged" in text.stdout
    _parity(text, obj)
    # The ordinary loader must still demand the predictor's data section.
    p = _run(runner_bin, ["-m", str(trunk), "--mtp-file", str(head), "--gpu", "off", "-p", "hi", "-n", "1"])
    assert p.returncode != 0 and "--mtp-file: cannot open" in p.stderr
    bad = args.copy()
    bad[bad.index("--mtp-file") + 1] = str(trunk)
    p, refused = _json(runner_bin, bad, budget)
    assert p.returncode == 1 and refused["refusal"]["code"] == "loader_refuses"
    assert "the companion must declare exactly one predictor block" in refused["refusal"]["message"]


@pytest.mark.parametrize("available,ctx,slots", [
    (512 << 20, 512, 1),            # fits
    (512 << 20, 4096, 2),           # fits, two slots
    (440_000, 512, 1),              # the f16 cache is over; fp4 fits
    (300_000, 512, 1),              # pages even with the smallest cache
], ids=["fits", "slots", "fits-with-kv", "pages"])
def test_the_text_and_the_json_say_the_same(runner_bin, fixture, tmp_path, available, ctx, slots):
    budget = _budget(tmp_path, available)
    args = ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", str(ctx)]
    if slots > 1:
        args += ["--parallel", str(slots)]
    text = _run(runner_bin, args, budget)
    p, obj = _json(runner_bin, args, budget)
    assert p.returncode == text.returncode == 0, (p.stderr, text.stderr)
    assert obj["estimate"]["slots"] == slots
    _parity(text, obj)


def test_unknown_ram_is_null_not_zero(runner_bin, fixture, tmp_path):
    budget = _budget(tmp_path, 0)
    args = ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", "512"]
    text = _run(runner_bin, args, budget)
    p, obj = _json(runner_bin, args, budget)
    if obj["machine"]["available_ram_bytes"] is not None:
        pytest.skip("this platform's capacity read does not take the cgroup fixture")
    assert p.returncode == text.returncode == 0
    assert obj["verdict"] == {"code": "unknown", "plan": "host", "kv_format": None, "spare_bytes": None}
    assert obj["plans"]["host"]["available_host_bytes"] is None
    assert "available_ram_unknown" in {n["code"] for n in obj["notes"]}
    _parity(text, obj)


def test_a_missing_split_part_is_a_refusal_with_the_part_named(runner_bin, fixture, tmp_path):
    prefix = tmp_path / "shards"
    subprocess.run([sys.executable, ROOT / "scripts/gguf-split.py", str(FIXTURE), str(prefix), "2"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    parts = sorted(tmp_path.glob("shards-0000?-of-00002.gguf"))
    p, whole = _json(runner_bin, ["--fit", str(parts[0]), "--gpu", "off", "-c", "512"])
    assert p.returncode == 0 and whole["model"]["split_parts"] == 2, p.stderr
    parts[1].unlink()
    args = ["--fit", str(parts[0]), "--gpu", "off", "-c", "512"]
    text = _run(runner_bin, args)
    p, obj = _json(runner_bin, args)
    assert p.returncode == text.returncode != 0
    assert "part 2/2" in p.stderr, p.stderr            # the diagnostic stays on stderr
    assert obj["verdict"] == {"code": "will_not_load", "plan": None, "kv_format": None, "spare_bytes": None}
    assert obj["refusal"]["code"] == "missing_part", obj["refusal"]
    assert (obj["refusal"]["part"], obj["refusal"]["part_count"]) == (2, 2)
    assert obj["path"] == str(parts[0])                # as given
    assert obj["model"] is obj["estimate"] is obj["plans"] is None


def test_an_unreadable_file_is_a_refusal(runner_bin, tmp_path):
    bad = tmp_path / "not.gguf"
    bad.write_bytes(b"not a gguf at all")
    args = ["--fit", str(bad), "--gpu", "off"]
    text = _run(runner_bin, args)
    p, obj = _json(runner_bin, args)
    assert p.returncode == text.returncode == 1
    assert obj["refusal"]["code"] == "unreadable" and obj["verdict"]["code"] == "will_not_load"


def test_without_m_the_object_names_the_missing_input(runner_bin):
    text = _run(runner_bin, ["--info", "fit"])
    assert text.returncode == 1 and text.stdout == "" and "give -m PATH" in text.stderr
    p, obj = _json(runner_bin, ["--info", "fit"])
    assert p.returncode == 1
    assert obj["path"] is None
    assert obj["verdict"]["code"] == "unknown"
    assert obj["refusal"] == {"code": "no_model", "message": "--info fit estimates whether -m fits; give -m PATH",
                              "part": None, "part_count": None}


def test_format_is_the_fits_alone(runner_bin, fixture):
    p = _run(runner_bin, ["-m", "test.gguf", "-p", "hi", "-n", "1", "--format", "json"])
    assert p.returncode == 1 and p.stdout == "" and "--format shapes the fit's report" in p.stderr, p.stderr
    p = _run(runner_bin, ["--info", "fit", "-m", "test.gguf", "--format", "yaml"])
    assert p.returncode == 1 and p.stdout == "" and "--format takes text or json" in p.stderr, p.stderr
    text = _run(runner_bin, ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", "512"])
    same = _run(runner_bin, ["--info", "fit", "-m", "test.gguf", "--gpu", "off", "-c", "512", "--format", "text"])
    strip = lambda s: re.sub(r"\d+\.\d\d GiB", "X GiB", s)   # free RAM moves between two runs
    assert strip(same.stdout) == strip(text.stdout) and same.returncode == text.returncode == 0


def _qwen4(tmp_path):
    model = tmp_path / "q4.gguf"
    env = {**os.environ, "QWEN4EXP_TEST_CTX": "4096", "QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_PLE_SCALE": "1"}
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(model)], env=env, check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL, timeout=60)
    return model


def test_the_gated_family_names_the_switch_and_the_cap(runner_bin, tmp_path):
    model = _qwen4(tmp_path)
    budget = _budget(tmp_path, 512 << 20)
    args = ["--info", "fit", "-m", str(model), "--gpu", "off", "-c", "128"]
    text = _run(runner_bin, args, budget)
    p, obj = _json(runner_bin, args, budget)
    assert p.returncode == text.returncode == 0, p.stderr
    # the gate is not a refusal: the file fits, and inference is held by a switch. The CPU route is checked
    # for the checked geometries only (R22.11); this toy is another, so it is gated on every route (the
    # seam stands in for a device). The CPU route admits the sparse attention up to 33,215 tokens.
    gate = [{"code": "qwen4_unverified", "switch": "RUNNER_ALLOW_UNVERIFIED_QWEN4=1", "context_cap": 1048576,
             "message": "Qwen4 inference is gated for this file: its geometry is not one checked against the publisher's reference"}]
    assert obj["refusal"] is None and obj["verdict"]["code"] == "fits", obj["verdict"]
    assert obj["gates"] == gate and obj["context"]["cap"] == 1048576
    _parity(text, obj)
    dev = {**budget, "RUNNER_TEST_QWEN4_DEVICE_ROUTE": "1"}
    dargs = ["--info", "fit", "-m", str(model), "-c", "128"]
    text = _run(runner_bin, dargs, dev)
    p, obj = _json(runner_bin, dargs, dev)
    assert p.returncode == text.returncode == 0, p.stderr
    assert obj["refusal"] is None and obj["gates"] == gate, obj
    _parity(text, obj)
    # past the cap the loader refuses, which is a refusal and not the gate: CUDA now admits QSA up to
    # the 1M trained cap (1,048,576), matching CPU (and Metal declines qwen4exp to CPU)
    dev_cap = "1048576"
    declined = {**dev, "RUNNER_TEST_GPU_DECLINE": "1"}
    for a, env, cap in ((dargs, dev, dev_cap), (list(dargs), declined, "1048576"), (args, budget, "1048576")):
        a[-1] = str(int(cap) + 1)
        text = _run(runner_bin, a, env)
        p, obj = _json(runner_bin, a, env)
        assert p.returncode == text.returncode == 1
        assert obj["refusal"]["code"] == "loader_refuses" and cap in obj["refusal"]["message"], obj["refusal"]
        assert obj["refusal"]["message"] in text.stdout


def test_a_header_the_loader_refuses_reads_as_its_words(runner_bin, tmp_path):
    """The plan's refusal (R6.68.29) is the JSON's refusal message, word for word."""
    model = _qwen4(tmp_path)
    args = ["--info", "fit", "-m", str(model), "--gpu", "off", "-c", "1100000"]
    text = _run(runner_bin, args)
    p, obj = _json(runner_bin, args)
    assert p.returncode == text.returncode == 1
    m = re.search(r"WILL NOT LOAD — the loader refuses this file: (.*)$", text.stdout, re.M)
    assert m and obj["refusal"]["message"] == m.group(1), (text.stdout, obj["refusal"])


def test_inkling2_reports_its_own_planner(runner_bin, tmp_path):
    from inkling2_tiny import _kvs, _tensors, _write
    model = _write(tmp_path / "tiny-bf16.gguf", _kvs(), _tensors(dense="bf16"))
    budget = _budget(tmp_path, 512 << 20)
    for route in (None, "reference"):
        env = {**budget, **({"RUNNER_INKLING2_ROUTE": route} if route else {})}
        args = ["--info", "fit", "-m", str(model), "--gpu", "off", "-c", "64"]
        text = _run(runner_bin, args, env)
        p, obj = _json(runner_bin, args, env)
        assert p.returncode == text.returncode == 0, p.stderr
        d = obj["detail"]["inkling2_loop"]
        assert d["route"] == ("reference" if route else "fast")
        assert (d["dense_f32_bytes"] is None) == (route is None)
        assert (d["expert_cache_bytes"] is None) == (route is None)
        assert d["device"] is None and obj["plans"]["device"] is None
        assert obj["model"]["architecture"] == "inkling2_loop"
        assert obj["estimate"]["weights_bytes"] == d["mapped_bytes"]
        assert obj["estimate"]["kv_flat_bytes"] == {d["cache_kv_format"]: d["cache_bytes"]}
        total = d["total_bytes"]
        assert f"  total         {total / GIB:.2f} GiB of RAM ({total / 1e9:.2f} GB)" in text.stdout
        host = obj["plans"]["host"]
        assert host["required_host_bytes"] == total and host["available_host_bytes"] == 512 << 20
        want = "FITS" if total <= 512 << 20 else "DOES NOT FIT"
        assert f"  verdict       {want} (" in text.stdout
        assert obj["verdict"] == {"code": "fits" if want == "FITS" else "does_not_fit", "plan": "host",
                                  "kv_format": d["cache_kv_format"], "spare_bytes": (512 << 20) - total}
        assert f"  context       {obj['context']['effective']} (trained {obj['context']['trained']}), " \
               f"batch {d['batch']}" in text.stdout
    # an unknown route is the planner's refusal, in its words
    env = {**budget, "RUNNER_INKLING2_ROUTE": "warp"}
    text = _run(runner_bin, ["--info", "fit", "-m", str(model), "--gpu", "off"], env)
    p, obj = _json(runner_bin, ["--info", "fit", "-m", str(model), "--gpu", "off"], env)
    assert p.returncode == text.returncode == 1
    assert obj["refusal"]["code"] == "invalid_setting" and obj["refusal"]["message"] in text.stdout


def test_a_path_the_object_must_escape(runner_bin, fixture, tmp_path):
    """The writer escapes on its own (fitjson.h needs libc alone): a quote, a backslash and a tab in the path of a
    file that loads still give one valid object, with the path as given."""
    if sys.platform == "win32":
        pytest.skip("the name holds characters Windows does not allow")
    link = tmp_path / 'q"b\\s\tt.gguf'
    os.symlink(str(FIXTURE), link)
    p = subprocess.run([str(runner_bin), "--fit", str(link), "--gpu", "off", "--format", "json"], cwd=ROOT,
                       capture_output=True, timeout=120, env=_env())
    assert p.returncode == 0, p.stderr
    lines = p.stdout.decode("utf-8").splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    _shape(obj)
    assert obj["path"] == str(tmp_path) + '/q"b\\s\tt.gguf', obj["path"]


def _fit_bytes(runner_bin, path):
    return subprocess.run([str(runner_bin), "--fit", path, "--gpu", "off", "--format", "json"], cwd=ROOT,
                          capture_output=True, timeout=120, env=_env())


def test_a_path_byte_that_is_not_utf8_is_written_as_u_fffd(runner_bin, fixture, tmp_path):
    """A path byte that is not UTF-8 is written as U+FFFD, so the object stays valid UTF-8. The path need not
    exist: the refusal carries the path as given, through the same writer, so this holds on every file system,
    including one that refuses such a name (APFS does, with EILSEQ)."""
    if sys.platform == "win32":
        pytest.skip("a command-line argument on Windows cannot carry a byte that is not UTF-8")
    path = os.path.join(os.fsencode(str(tmp_path)), b'absent', b'q"b\\s\tt\xff.gguf')
    p = _fit_bytes(runner_bin, path)
    assert p.returncode == 1, p.stderr
    lines = p.stdout.decode("utf-8").splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    _shape(obj)
    assert obj["refusal"]["code"] == "unreadable", obj["refusal"]
    assert obj["path"] == str(tmp_path) + '/absent/q"b\\s\tt\ufffd.gguf', obj["path"]


def test_a_file_that_loads_under_a_name_that_is_not_utf8(runner_bin, fixture, tmp_path):
    """The same byte in the name of a file that loads: one valid object and a fit answer. It needs a file system
    that stores such a name; APFS refuses it (EILSEQ), and only that refusal skips."""
    if sys.platform == "win32":
        pytest.skip("the name holds characters Windows does not allow")
    link = os.path.join(os.fsencode(str(tmp_path)), b'q"b\\s\tt\xff.gguf')
    try:
        os.symlink(str(FIXTURE), link)
    except OSError as e:
        if e.errno != errno.EILSEQ:
            raise
        pytest.skip("this file system refuses a name that is not UTF-8 (EILSEQ); "
                    "test_a_path_byte_that_is_not_utf8_is_written_as_u_fffd covers the writer here")
    p = _fit_bytes(runner_bin, link)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.decode("utf-8").splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    _shape(obj)
    assert obj["path"] == str(tmp_path) + '/q"b\\s\tt\ufffd.gguf', obj["path"]


@pytest.mark.parametrize("ctx,batch,one", [(8, 8, 0), (256, 64, 10272),
                                         (2048, 64, 34848)])
def test_qwen4_host_index_includes_nextn(runner_bin, tmp_path, ctx, batch, one):
    from test_qwen4_qsa import make
    # D=8, ratio=4, top_k=8. At ctx2048 raw ring cap is 576 and there
    # are 513 group rows: 4*(576+513)*8 = 34848 bytes per index slot.
    model = make(tmp_path / "mtp.gguf", QWEN4EXP_TEST_MTP="1",
                 QWEN4EXP_TEST_CTX=str(max(256, ctx)))
    for mtp in (False, True):
        args = ["-m", str(model), "--info", "fit", "--gpu", "off", "-c", str(ctx), "-b", str(batch)]
        if mtp:
            args.append("--mtp")
        proc, obj = _json(runner_bin, args, {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"})
        assert proc.returncode == 0 and obj["plans"]["host"]["kv_format"] == "f16", obj
        est = obj["estimate"]
        charged = (obj["plans"]["host"]["required_host_bytes"] - est["hot_set_bytes"]
                   - est["kv_flat_bytes"]["f16"] - est["cpu_matvec_scratch_bytes"])
        assert charged == one * (1 + mtp)


@pytest.mark.parametrize("ctx,slot", [(8, 0), (256, 164352), (2048, 557568)])
def test_qwen4_mtp_host_slots_independent_of_paging_mode(runner_bin, tmp_path, ctx, slot):
    from test_qwen4_qsa import make
    # Head width64 and index128 are a valid rotary geometry. With b64 the
    # raw ring is 256/576 rows, with 65/513 complete-group table rows.
    model = make(tmp_path / "mtp.gguf", QWEN4EXP_TEST_MTP="1",
                 QWEN4EXP_TEST_HEAD_DIM="64", QWEN4EXP_TEST_CTX=str(max(256, ctx)))
    for mode in ("0", "1", "small"):
        for mtp in (False, True):
            args = ["-m", str(model), "--info", "fit", "--gpu", "off", "-c", str(ctx), "-b", "64"]
            if mtp:
                args.append("--mtp")
            proc, obj = _json(runner_bin, args, {"RUNNER_TEST_QSA_PAGED": mode})
            assert proc.returncode == 0 and obj["plans"]["host"]["kv_format"] == "f16", obj
            e = obj["estimate"]
            charge = (obj["plans"]["host"]["required_host_bytes"] - e["hot_set_bytes"]
                      - e["kv_flat_bytes"]["f16"] - e["cpu_matvec_scratch_bytes"])
            assert charge == slot * (1 + mtp)
