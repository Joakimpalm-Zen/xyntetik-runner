"""scripts/tier-smoke.py, the per-release smoke over the model roster.

The script is driven through its command line. The runner it calls is a
stand-in process (tests/fixtures/tier_smoke_fake_runner.py) that answers
--caps, --adapt-info and --serve (GET /health, POST /v1/chat/completions) the
way the real binary does, so these tests hold the smoke's own decisions
(hash the file first, ask through the model's chat template, pin once,
compare bytes, require the backend's banner, the outside fact and a pin long
enough to catch a change) without a model on the CI host. The real binary's run on a real Tier 1 file is the
committed pin and the roster cells it recorded.

Absolute anchors: the sha256 of the fixture file is computed here with
hashlib, outside the code under test, and the fact the prompt asks for
("Mercury" is the planet closest to the Sun) is a fact about the world, not
about Runner.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SMOKE = ROOT / "scripts" / "tier-smoke.py"
FAKE = ROOT / "tests" / "fixtures" / "tier_smoke_fake_runner.py"
sys.path.insert(0, str(ROOT / "tests"))
from _no_device import NO_DEVICE, NO_DEVICE_VALUE  # noqa: E402
# the build commit the stand-in names by default: a clean build (R6.67)
CLEAN = "d" * 40

spec = importlib.util.spec_from_file_location("model_tiers", ROOT / "scripts" / "model-tiers.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)

DEVICES = {
    "schema": "xyntetik.runner.device-evidence.v1",
    "policy": {"default_max_age_days": 45},
    "classes": [{"id": "macos-arm64-metal",
                 "expect": {"os": "macos", "arch": "arm64", "gpu_backend": "metal"}}],
}


PROMPT = ("List the eight planets of the Solar System in order from the Sun, "
          "one per line, then describe each in one sentence.")
# what the stand-in runner answers PROMPT with unless told otherwise
LONG = ("Here they are, in order from the Sun:\n\n1. Mercury: the smallest planet "
        "and the closest to the Sun.\n2. Venus: the hottest planet.")


@pytest.fixture
def world(tmp_path):
    model = tmp_path / "toy-Q8_0.gguf"
    model.write_bytes(b"GGUF toy weights, not a model")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    roster = {
        "schema": mt.SCHEMA,
        "policy": {"backends": ["cpu", "cuda", "metal"]},
        "exempt": [],
        "rows": [{
            "id": "toy-q8_0", "model": "Toy", "family": "Toy", "tier": "tier1",
            "claim": "A toy Tier 1 row.", "architecture": "llama",
            "upstream": {"checkpoint": "toy/toy", "revision": None},
            "licence": {"id": "apache-2.0", "from": "toy/toy"},
            "files": [{"name": "toy-Q8_0.gguf", "sha256": sha,
                       "bytes": model.stat().st_size}],
            "envelope": {"features": ["text"], "fp32_reference": "measured",
                         "anchor": "toy", "evidence": ["docs/model-evidence.md"]},
            "smoke": {"device_class": "macos-arm64-metal", "backend": "metal"},
            "backends": {"cpu": None, "cuda": None, "metal": None},
            "lora": None,
            "transitions": [{"tier": "tier1", "effective": "2026-10-22",
                           "reason": "test", "last_validated_release": None}],
        }],
    }
    paths = {
        "roster": tmp_path / "model-tiers.json",
        "devices": tmp_path / "device-evidence.json",
        "manifest": tmp_path / "tier-smoke.json",
        "pins": tmp_path / "pins",
        "out": tmp_path / "result.json",
        "model": model,
    }
    mt.save(roster, paths["roster"])
    paths["devices"].write_text(json.dumps(DEVICES), encoding="utf-8")
    paths["manifest"].write_text(json.dumps({
        "schema": "xyntetik.runner.tier-smoke.v1",
        "defaults": {"prompt": PROMPT, "n_predict": 48, "expect": "Mercury",
                     "min_generated_bytes": 96, "ctx": 512,
                     "server_args": ["-b", "64"],
                     "request": {"enable_thinking": False}},
        "rows": {},
    }), encoding="utf-8")
    return paths


def smoke(world, *extra, env=None):
    cmd = [sys.executable, str(SMOKE), "--runner", str(FAKE),
           "--roster", str(world["roster"]),
           "--device-evidence", str(world["devices"]),
           "--manifest", str(world["manifest"]), "--pins", str(world["pins"]),
           "--row", "toy-q8_0", "--model", str(world["model"]),
           "--out", str(world["out"])] + list(extra)
    # a None value removes the variable from the smoke's environment; the
    # stand-in names a clean build commit unless the test says otherwise,
    # since writing a pin needs one (R6.67)
    e = dict(os.environ, FAKE_RUNNER_COMMIT=CLEAN)
    e = {k: v for k, v in dict(e, **(env or {})).items() if v is not None}
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=e)


def result(world):
    return json.loads(world["out"].read_text(encoding="utf-8"))


def test_the_first_run_pins_and_the_second_compares(world, tmp_path):
    log = tmp_path / "requests.jsonl"
    r = smoke(world, "--backend", "metal", "--pin",
              env={"FAKE_RUNNER_REQUEST_LOG": str(log)})
    assert r.returncode == 0, r.stdout
    assert result(world)["status"] == "pinned"
    pin = world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt"
    # the pin is the assistant's reply through the chat template, as bytes
    assert pin.read_bytes() == LONG.encode("utf-8")
    req = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert req["messages"] == [{"role": "user", "content": PROMPT}]
    assert (req["temperature"], req["max_tokens"], req["stream"]) == (0, 48, False)
    assert req["enable_thinking"] is False
    r = smoke(world, "--backend", "metal")
    assert r.returncode == 0, r.stdout
    res = result(world)
    assert res["status"] == "match"
    assert res["expect"] == {"substring": "Mercury", "found": True}
    assert res["output"]["sha256"] == hashlib.sha256(pin.read_bytes()).hexdigest()
    assert res["banner"].startswith("gpu: Metal backend on")
    assert res["threads"] == 4
    assert res["adapt_info"]["training"]["supported"] is True


def inkling_cuda(world, opt_in="1", architecture="inkling2_loop"):
    """The real Inkling bind banner, not the generic CUDA loader's banner."""
    roster = mt.load(world["roster"])
    roster["rows"][0]["architecture"] = architecture
    roster["rows"][0]["smoke"] = {"device_class": "linux-x86_64-cuda", "backend": "cuda"}
    mt.save(roster, world["roster"])
    world["devices"].write_text(json.dumps({
        "classes": [{"id": "linux-x86_64-cuda",
                     "expect": {"os": "linux", "arch": "x86_64", "gpu_backend": "cuda"}}]}))
    caps = world["out"].with_name("caps.json")
    caps.write_text(json.dumps({"version": "9.8.7", "os": "linux", "arch": "x86_64",
                               "gpu": {"backend": "cuda", "name": "Fake CUDA"}}))
    man = json.loads(world["manifest"].read_text())
    man["rows"]["toy-q8_0"] = ({"backend_env": {"cuda": {"RUNNER_INKLING2_CUDA": opt_in}}}
                                if opt_in is not None else {})
    world["manifest"].write_text(json.dumps(man))
    return {"FAKE_RUNNER_CAPS": str(caps), "FAKE_RUNNER_INKLING2": "1",
            "RUNNER_INKLING2_CUDA": None}


def test_inkling_cuda_opt_in_reaches_the_server_and_the_pin_and_record(world):
    env = inkling_cuda(world)
    r = smoke(world, "--backend", "cuda", "--pin", env=env)
    assert r.returncode == 0, r.stdout
    man = json.loads(world["manifest"].read_text())
    pinned = man["rows"]["toy-q8_0"]["pins"]["linux-x86_64-cuda/cuda"]
    assert pinned["spec"].get("backend_env") == {"RUNNER_INKLING2_CUDA": "1"}
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode == 0, r.stdout
    cell = mt.load(world["roster"])["rows"][0]["backends"]["cuda"]
    assert cell["result"] == "pass"
    assert cell["ran"].startswith("env RUNNER_GPU_FALLBACK=fail RUNNER_INKLING2_CUDA=1 runner ")
    assert result(world)["banner"].startswith("inkling2_loop: the weights on CUDA (")
    # Changing only the backend environment changes the pin's contract.
    man["rows"]["toy-q8_0"]["backend_env"]["cuda"]["RUNNER_INKLING2_CUDA"] = "0"
    world["manifest"].write_text(json.dumps(man))
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode != 0 and "different settings" in r.stdout


def test_the_successful_inkling_bind_banner_can_record_the_opted_in_row(world):
    env = inkling_cuda(world)
    # Even with the caller also opting in, the old generic-only banner
    # check refused the successful bind. This isolates that second red.
    env["RUNNER_INKLING2_CUDA"] = "1"
    assert smoke(world, "--backend", "cuda", "--pin", env=env).returncode == 0
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["cuda"]["result"] == "pass"


@pytest.mark.parametrize("opt_in", [None, "1"])
def test_inkling_cuda_records_the_bind_by_default_and_with_explicit_opt_in(world, opt_in):
    env = inkling_cuda(world, opt_in, "inkling2_loop")
    assert smoke(world, "--backend", "cuda", "--pin", env=env).returncode == 0
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert result(world)["banner"].startswith("inkling2_loop: the weights on CUDA (")


@pytest.mark.parametrize("opt_in,architecture,fallback,ambient", [
    ("0", "inkling2_loop", False, "1"),   # the row must override the caller
    ("1", "llama", False, None),          # another architecture's line is not evidence
    ("1", "inkling2_loop", True, None),   # an opted-in request that fell back
    (None, "inkling2_loop", True, None),  # a default request that fell back
])
def test_inkling_cuda_is_never_recorded_from_an_opt_out_or_fallback(
        world, opt_in, architecture, fallback, ambient):
    env = inkling_cuda(world, opt_in, architecture)
    env.update(RUNNER_INKLING2_CUDA=ambient, FAKE_RUNNER_FALLBACK="1" if fallback else None)
    pin = smoke(world, "--backend", "cuda", "--pin", env=env)
    assert pin.returncode != 0 and "banner" in pin.stdout, pin.stdout
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode != 0 and "banner" in r.stdout, r.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["cuda"] is None


def nemochonk_cuda(world, where, architecture="nemochonk"):
    """The NemoChonk loader's own summary line. It prints no generic CUDA backend line."""
    env = inkling_cuda(world, None, architecture)
    del env["FAKE_RUNNER_INKLING2"]
    env["FAKE_RUNNER_NEMOCHONK"] = where
    return env


@pytest.mark.parametrize("where", ["cuda(sm_120)+cpu(warm)",   # hot experts on the device, warm on the CPU
                                   "cuda(sm_120)",             # every expert hot: the device's alone
                                   "cuda(sm_86)+cpu(warm)",    # Ampere sm_86 multi-arch unpack route
                                   "cuda(sm_89)"])             # Ada sm_89 full-device route
def test_the_nemochonk_load_summary_records_a_cuda_cell(world, where):
    env = nemochonk_cuda(world, where)
    assert smoke(world, "--backend", "cuda", "--pin", env=env).returncode == 0
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["cuda"]["result"] == "pass"
    assert result(world)["banner"].startswith("nemochonk: 40 trunk blocks ")
    assert f"backend={where}," in result(world)["banner"]


@pytest.mark.parametrize("where,architecture,fallback", [
    ("cpu", "nemochonk", False),                      # the family's host route says so itself
    ("cuda(sm_120)+cpu(warm)", "llama", False),       # another architecture's line is not evidence
    ("cuda(sm_120)+cpu(warm)", "nemochonk", True),    # a load that fell back, whatever printed
    ("metal+cpu(warm)", "nemochonk", False),          # a Metal load cannot verify CUDA
    ("metal", "nemochonk", False),
])
def test_nemochonk_cuda_is_never_recorded_from_the_host_route(world, where, architecture, fallback):
    env = nemochonk_cuda(world, where, architecture)
    env["FAKE_RUNNER_FALLBACK"] = "1" if fallback else None
    pin = smoke(world, "--backend", "cuda", "--pin", env=env)
    assert pin.returncode != 0 and "banner" in pin.stdout, pin.stdout
    r = smoke(world, "--backend", "cuda", "--record", env=env)
    assert r.returncode != 0 and "banner" in r.stdout, r.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["cuda"] is None


def nemochonk_metal(world, architecture="nemochonk"):
    roster = mt.load(world["roster"])
    roster["rows"][0]["architecture"] = architecture
    mt.save(roster, world["roster"])
    manifest = json.loads(world["manifest"].read_text())
    manifest["rows"]["toy-q8_0"] = {"backend_args": {"metal": ["--hot-experts", "512"]}}
    world["manifest"].write_text(json.dumps(manifest))


def test_nemochonk_metal_records_all_experts_on_device(world):
    nemochonk_metal(world)
    env = {"FAKE_RUNNER_NEMOCHONK": "metal"}
    assert smoke(world, "--backend", "metal", "--pin", env=env).returncode == 0
    run = smoke(world, "--backend", "metal", "--record", env=env)
    assert run.returncode == 0, run.stdout
    cell = mt.load(world["roster"])["rows"][0]["backends"]["metal"]
    assert cell["result"] == "pass" and "--hot-experts 512" in cell["ran"]
    assert "14336 on the device, 0 on the CPU" in result(world)["banner"]


@pytest.mark.parametrize("where,architecture,fallback", [
    ("cpu", "nemochonk", False),
    ("cuda(sm_120)", "nemochonk", False),
    ("metal+cpu(warm)", "nemochonk", False),
    ("metal", "llama", False),
    ("metal", "nemochonk", True),
    (None, "nemochonk", False),  # A generic Metal banner cannot confirm this engine's placement.
])
def test_nemochonk_metal_refuses_an_unproven_full_placement(world, where, architecture, fallback):
    nemochonk_metal(world, architecture)
    env = {"FAKE_RUNNER_NEMOCHONK": where, "FAKE_RUNNER_FALLBACK": "1" if fallback else None}
    pin = smoke(world, "--backend", "metal", "--pin", env=env)
    assert pin.returncode != 0 and "banner" in pin.stdout, pin.stdout
    run = smoke(world, "--backend", "metal", "--record", env=env)
    assert run.returncode != 0 and "banner" in run.stdout, run.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["metal"] is None


def test_nemochonk_rejects_an_inconsistent_device_total(world):
    nemochonk_metal(world)
    env = {"FAKE_RUNNER_NEMOCHONK": "metal", "FAKE_RUNNER_NC_PLACED": "14335"}
    pin = smoke(world, "--backend", "metal", "--pin", env=env)
    assert pin.returncode != 0 and "banner" in pin.stdout, pin.stdout
    run = smoke(world, "--backend", "metal", "--record", env=env)
    assert run.returncode != 0 and "banner" in run.stdout, run.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["metal"] is None


def test_the_nemochonk_host_route_records_a_cpu_cell(world):
    env = nemochonk_cuda(world, "cpu")
    assert smoke(world, "--backend", "cpu", "--pin", env=env).returncode == 0
    r = smoke(world, "--backend", "cpu", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert result(world)["banner"] is None


def test_cuda_environment_is_not_applied_to_the_cpu_backend(world):
    env = inkling_cuda(world)
    r = smoke(world, "--backend", "cpu", "--pin", env=env)
    assert r.returncode == 0, r.stdout
    man = json.loads(world["manifest"].read_text())
    pinned = man["rows"]["toy-q8_0"]["pins"]["linux-x86_64-cuda/cpu"]
    assert "backend_env" not in pinned["spec"]
    assert result(world)["ran"].startswith("runner ")
    assert smoke(world, "--backend", "cpu", "--record", env=env).returncode == 0


def set_metal_opt_in(world, architecture, switch):
    roster = mt.load(world["roster"])
    roster["rows"][0]["architecture"] = architecture
    mt.save(roster, world["roster"])
    manifest = json.loads(world["manifest"].read_text())
    manifest["rows"]["toy-q8_0"] = {"backend_env": {"metal": {switch: "1"}}} if switch else {}
    world["manifest"].write_text(json.dumps(manifest))


@pytest.mark.parametrize("opt_in", [False, True])
def test_inkling_metal_records_the_bind(world, opt_in):
    set_metal_opt_in(world, "inkling2_loop", "RUNNER_INKLING2_METAL" if opt_in else None)
    env = {"FAKE_RUNNER_INKLING2": "1", "RUNNER_INKLING2_CUDA": None,
           "RUNNER_INKLING2_METAL": None}
    assert smoke(world, "--backend", "metal", "--pin", env=env).returncode == 0
    run = smoke(world, "--backend", "metal", "--record", env=env)
    assert run.returncode == 0, run.stdout
    assert result(world)["banner"].startswith("inkling2_loop: the weights on Metal (")


@pytest.mark.parametrize("recurrence,crlf,offloaded", [
    ("Metal", None, True), ("Metal", "1", True), ("host", None, False), (None, None, False),
])
@pytest.mark.parametrize("opt_in", [False, True])
def test_qwen4_metal_requires_projections_attention_and_recurrence(world, recurrence, crlf, offloaded, opt_in):
    set_metal_opt_in(world, "qwen4exp", "RUNNER_QWEN4_METAL" if opt_in else None)
    env = {"FAKE_RUNNER_QWEN4": recurrence, "FAKE_RUNNER_CRLF": crlf, "RUNNER_QWEN4_METAL": None}
    pin = smoke(world, "--backend", "metal", "--pin", env=env)
    assert (pin.returncode == 0) == offloaded, pin.stdout
    run = smoke(world, "--backend", "metal", "--record", env=env)
    if offloaded:
        assert run.returncode == 0, run.stdout
        assert result(world)["banner"].endswith("Metal attention and Metal DeltaNet recurrence")
    else:
        assert run.returncode != 0 and "banner" in run.stdout, run.stdout
        assert mt.load(world["roster"])["rows"][0]["backends"]["metal"] is None


def test_record_writes_the_cell_and_the_lora_answer(world):
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "metal", "--record")
    assert r.returncode == 0, r.stdout
    row = mt.load(world["roster"])["rows"][0]
    assert row["backends"]["metal"]["result"] == "pass"
    assert row["backends"]["metal"]["runner_version"] == "9.8.7"
    assert row["lora"]["training"] == {"supported": True, "reason": None}
    assert row["backends"]["cpu"] is None


def test_a_recorded_cell_names_the_build_that_wrote_it(world):
    """A partial split's CPU layers move with the compiler, so the cell
    carries the serving binary's sha256, compiler, flags, and provenance
    (R6.46, R6.147.3)."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "metal", "--record")
    assert r.returncode == 0, r.stdout
    cell = mt.load(world["roster"])["rows"][0]["backends"]["metal"]
    assert cell["build"] == {"binary_sha256": "ab" * 32, "compiler": "13.3.0",
                             "commit": CLEAN, "dirty": False,
                             "flags": "-O3 -mcpu=apple-m1",
                             "release_asset": False, "provenance": "local build"}
    assert result(world)["build"] == cell["build"]


def test_a_runner_without_the_provenance_route_records_no_build(world):
    env = {"FAKE_RUNNER_NO_PROVENANCE": "1"}
    # no route, no commit: a pin needs --allow-unknown-commit (R6.67)
    assert smoke(world, "--backend", "metal", "--pin", "--allow-unknown-commit",
                 env=env).returncode == 0
    r = smoke(world, "--backend", "metal", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert result(world)["build"] is None
    assert "build" not in mt.load(world["roster"])["rows"][0]["backends"]["metal"]
    man = json.loads(world["manifest"].read_text(encoding="utf-8"))
    assert "build" not in man["rows"]["toy-q8_0"]["pins"]["macos-arm64-metal/metal"]["pinned"]


def test_a_cpu_run_is_pinned_and_recorded_on_its_own(world):
    """A backend's pin is its own: the CPU never inherits the Metal pin."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "cpu")
    assert r.returncode != 0
    assert "no pin" in r.stdout
    assert smoke(world, "--backend", "cpu", "--pin").returncode == 0
    assert smoke(world, "--backend", "cpu", "--record").returncode == 0
    row = mt.load(world["roster"])["rows"][0]
    assert row["backends"]["cpu"]["result"] == "pass"
    assert row["backends"]["metal"] is None


def test_a_changed_output_is_a_mismatch_and_records_a_fail(world):
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "metal", "--record",
              env={"FAKE_RUNNER_TEXT": LONG.replace("closest", "nearest")})
    assert r.returncode != 0
    assert result(world)["status"] == "mismatch"
    assert mt.load(world["roster"])["rows"][0]["backends"]["metal"]["result"] == "fail"


def test_a_file_that_is_not_the_rows_is_refused_before_it_runs(world):
    world["model"].write_bytes(b"some other file")
    r = smoke(world, "--backend", "metal", "--pin")
    assert r.returncode != 0
    assert "sha256" in r.stdout
    assert not (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").exists()


def test_an_existing_pin_is_never_overwritten(world):
    """Re-pinning is a decision with a reason in a commit: delete the pin
    and pin again. The script does not do it quietly."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "metal", "--pin")
    assert r.returncode != 0
    assert "already pinned" in r.stdout


def test_a_metal_run_that_fell_back_to_the_cpu_cannot_record(world):
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    r = smoke(world, "--backend", "metal", "--record",
              env={"FAKE_RUNNER_FALLBACK": "1"})
    assert r.returncode != 0
    assert "banner" in r.stdout
    assert mt.load(world["roster"])["rows"][0]["backends"]["metal"] is None


@pytest.mark.parametrize("backend", ["metal", "cuda", "cpu"])
def test_device_gate_owns_the_runtime_fallback_policy(world, tmp_path, backend):
    env = inkling_cuda(world) if backend == "cuda" else {}
    log = tmp_path / "policy.txt"
    env.update(RUNNER_GPU_FALLBACK="allow", FAKE_RUNNER_FALLBACK_LOG=str(log))
    man = json.loads(world["manifest"].read_text())
    row = man["rows"].setdefault("toy-q8_0", {})
    row.setdefault("backend_env", {}).setdefault(backend, {})["RUNNER_GPU_FALLBACK"] = "allow"
    world["manifest"].write_text(json.dumps(man))
    r = smoke(world, "--backend", backend, "--pin", env=env)
    assert r.returncode == 0, r.stdout
    assert log.read_text() == ("allow" if backend == "cpu" else "fail")


@pytest.mark.parametrize("message", [
    " - releasing the backend, continuing on CPU",
    " - falling back to CPU",
    " - this run finished on the CPU",
    " - RUNNER_GPU_FALLBACK=fail ends the process (exit status 3)",
    ": continuing on the CPU, which reads the same rows and pages",
])
def test_device_release_after_the_banner_never_pins_or_records(world, message):
    # A runner that ignores the fail switch can still give the expected answer.
    env = {"FAKE_RUNNER_RUNTIME_FALLBACK": message}
    before = world["manifest"].read_bytes()
    r = smoke(world, "--backend", "metal", "--pin", env=env)
    assert r.returncode != 0 and "fallback" in r.stdout, r.stdout
    assert world["manifest"].read_bytes() == before and not list(world["pins"].glob("*.txt"))
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    before = world["roster"].read_bytes()
    for extra in ([], ["--record"]):
        r = smoke(world, "--backend", "metal", *extra, env=env)
        assert r.returncode != 0 and "fallback" in r.stdout, r.stdout
    assert world["roster"].read_bytes() == before


def test_possible_future_kv_fallback_does_not_invalidate_the_device(world):
    env = {"FAKE_RUNNER_RUNTIME_FALLBACK": " - a grow that does not fit in RAM continues on the CPU"}
    r = smoke(world, "--backend", "metal", "--pin", env=env)
    assert r.returncode == 0, r.stdout


def test_the_pin_manifest_records_what_was_pinned(world):
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    man = json.loads(world["manifest"].read_text(encoding="utf-8"))
    pin = man["rows"]["toy-q8_0"]["pins"]["macos-arm64-metal/metal"]
    data = (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").read_bytes()
    assert pin["sha256"] == hashlib.sha256(data).hexdigest()
    assert pin["bytes"] == len(data)
    assert pin["pinned"]["runner_version"] == "9.8.7"
    # the binary that wrote the pin, as it states itself (R6.46, R6.147.3)
    assert pin["pinned"]["build"] == {"binary_sha256": "ab" * 32, "compiler": "13.3.0",
                                      "commit": CLEAN, "dirty": False,
                                      "flags": "-O3 -mcpu=apple-m1",
                                      "release_asset": False, "provenance": "local build"}
    assert pin["pinned"]["provenance"] == "local build"


def manifest_of(world):
    return json.loads(world["manifest"].read_text(encoding="utf-8"))


def test_a_pin_shorter_than_the_minimum_is_refused(world):
    """A pin of a two-token answer catches almost no change: the first E2B
    pins were 7 generated bytes (" Paris." and end of text)."""
    r = smoke(world, "--backend", "metal", "--pin",
              env={"FAKE_RUNNER_TEXT": " Mercury."})
    assert r.returncode != 0
    assert "toy-q8_0" in r.stdout and "9 bytes" in r.stdout and "96" in r.stdout
    assert not (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").exists()
    assert "toy-q8_0" not in manifest_of(world)["rows"]


def test_a_row_can_set_its_own_minimum(world):
    man = manifest_of(world)
    man["rows"]["toy-q8_0"] = {"min_generated_bytes": 8}
    world["manifest"].write_text(json.dumps(man), encoding="utf-8")
    r = smoke(world, "--backend", "metal", "--pin",
              env={"FAKE_RUNNER_TEXT": " Mercury."})
    assert r.returncode == 0, r.stdout


def test_backend_args_reach_only_their_backend_and_the_pin_spec(world):
    """A split for the GPU cell (a file larger than the card) is not passed to
    the CPU cell, and the pin records it, so the ran line shows the split."""
    man = manifest_of(world)
    man["rows"]["toy-q8_0"] = {"backend_args": {"metal": ["--gpu", "20"]}}
    world["manifest"].write_text(json.dumps(man), encoding="utf-8")
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    assert result(world)["ran"].split("; ")[0].endswith("-b 64 --gpu 20")
    assert smoke(world, "--backend", "cpu", "--pin").returncode == 0
    assert "--gpu 20" not in result(world)["ran"]
    pins = manifest_of(world)["rows"]["toy-q8_0"]["pins"]
    assert pins["macos-arm64-metal/metal"]["spec"]["backend_args"] == ["--gpu", "20"]
    assert "backend_args" not in pins["macos-arm64-metal/cpu"]["spec"]


def test_a_pin_under_the_minimum_is_not_compared_against(world):
    """Raising the minimum retires the short pins it no longer accepts: the
    compare refuses them instead of passing on them."""
    man = manifest_of(world)
    man["rows"]["toy-q8_0"] = {"min_generated_bytes": 8}
    world["manifest"].write_text(json.dumps(man), encoding="utf-8")
    assert smoke(world, "--backend", "metal", "--pin",
                 env={"FAKE_RUNNER_TEXT": " Mercury."}).returncode == 0
    man = manifest_of(world)
    del man["rows"]["toy-q8_0"]["min_generated_bytes"]
    world["manifest"].write_text(json.dumps(man), encoding="utf-8")
    r = smoke(world, "--backend", "metal", env={"FAKE_RUNNER_TEXT": " Mercury."})
    assert r.returncode != 0
    assert "retire" in r.stdout


def test_retire_takes_the_pin_its_entry_and_the_cell_that_cites_it(world):
    """Re-pinning after an intended token change: the pin, its manifest
    entry and the roster cell whose evidence it is go together, so the roster
    never cites a pin that is gone and no cell is edited by hand."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    assert smoke(world, "--backend", "metal", "--record").returncode == 0
    r = subprocess.run([sys.executable, str(SMOKE), "--retire",
                        "--roster", str(world["roster"]),
                        "--device-evidence", str(world["devices"]),
                        "--manifest", str(world["manifest"]),
                        "--pins", str(world["pins"]), "--row", "toy-q8_0",
                        "--backend", "metal", "--device-class", "macos-arm64-metal"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout
    assert not (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").exists()
    assert "macos-arm64-metal/metal" not in \
        manifest_of(world).get("rows", {}).get("toy-q8_0", {}).get("pins", {})
    row = mt.load(world["roster"])["rows"][0]
    assert row["backends"]["metal"] is None
    # the file's --adapt-info answer is not the pin's evidence and stays
    assert row["lora"]["training"]["supported"] is True
    assert mt.validate(mt.load(world["roster"]), DEVICES) == []
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0


def test_a_pin_made_with_another_prompt_is_not_compared_against(world):
    """A pin holds what one prompt produced. After the manifest's prompt or
    settings change, comparing a new run with it would report a mismatch
    whose cause is the manifest, so the compare refuses and names it."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    pin = manifest_of(world)["rows"]["toy-q8_0"]["pins"]["macos-arm64-metal/metal"]
    assert pin["spec"]["prompt"] == PROMPT and pin["spec"]["n_predict"] == 48
    man = manifest_of(world)
    man["defaults"]["n_predict"] = 64
    world["manifest"].write_text(json.dumps(man), encoding="utf-8")
    r = smoke(world, "--backend", "metal")
    assert r.returncode != 0
    assert "different" in r.stdout


# --- the device class: matched from --caps, and a refusal that says why -------

# a Linux x86_64 build's --caps with the GPU hidden: src/main.c prints
# "gpu":null when no device answers
NO_GPU_CAPS = ROOT / "tests" / "fixtures" / "tier_smoke_caps_linux_no_gpu.json"
TWO_CLASSES = {
    "schema": "xyntetik.runner.device-evidence.v1",
    "policy": {"default_max_age_days": 45},
    "classes": [
        {"id": "linux-x86_64-cuda",
         "expect": {"os": "linux", "arch": "x86_64", "gpu_backend": "cuda"}},
        {"id": "macos-arm64-metal",
         "expect": {"os": "macos", "arch": "arm64", "gpu_backend": "metal"}},
    ],
}


def test_a_hidden_gpu_is_refused_with_the_classes_and_what_differed(world):
    """The Linux CUDA lab box, a CPU row run with the GPU hidden: --caps
    reported no GPU, no class matched, and the refusal said only that
    ("matches device classes []"). It now names every class the ledger has,
    the caps fields each one expected otherwise, and the two ways a GPU
    class's CPU cell is run."""
    world["devices"].write_text(json.dumps(TWO_CLASSES), encoding="utf-8")
    r = smoke(world, "--backend", "cpu", "--pin",
              env={"FAKE_RUNNER_CAPS": str(NO_GPU_CAPS), **NO_DEVICE})
    assert r.returncode != 0
    out = r.stdout
    assert "no device class in" in out and "(os linux, arch x86_64, no GPU)" in out
    assert "caps report no GPU; class linux-x86_64-cuda expects gpu_backend cuda" in out
    assert ("caps report os linux, arch x86_64, no GPU; class macos-arm64-metal "
            "expects os macos, arch arm64, gpu_backend metal") in out
    assert f"CUDA_VISIBLE_DEVICES is {NO_DEVICE_VALUE!r} in this environment" in out
    assert "with the GPU visible and --backend cpu" in out and "--gpu off" in out
    # the one class this machine differs from only by the hidden GPU is named
    assert "--device-class linux-x86_64-cuda" in out
    assert "--device-class macos-arm64-metal" not in out
    assert not world["pins"].exists()


def test_the_refusal_names_cuda_visible_devices_only_when_it_is_set(world):
    world["devices"].write_text(json.dumps(TWO_CLASSES), encoding="utf-8")
    r = smoke(world, "--backend", "cpu", "--pin",
              env={"FAKE_RUNNER_CAPS": str(NO_GPU_CAPS), "CUDA_VISIBLE_DEVICES": None})
    assert r.returncode != 0
    assert "caps report no GPU; class linux-x86_64-cuda expects gpu_backend cuda" in r.stdout
    assert "CUDA_VISIBLE_DEVICES" not in r.stdout


def test_a_named_class_runs_the_cpu_cell_with_the_gpu_hidden(world):
    """The explicit class is the other way the refusal offers, and it runs."""
    world["devices"].write_text(json.dumps(TWO_CLASSES), encoding="utf-8")
    r = smoke(world, "--backend", "cpu", "--pin", "--device-class", "linux-x86_64-cuda",
              env={"FAKE_RUNNER_CAPS": str(NO_GPU_CAPS), **NO_DEVICE})
    assert r.returncode == 0, r.stdout
    assert (world["pins"] / "toy-q8_0.linux-x86_64-cuda.cpu.txt").exists()
    assert result(world)["caps"]["gpu_backend"] is None


def test_an_unknown_named_class_lists_the_classes(world):
    world["devices"].write_text(json.dumps(TWO_CLASSES), encoding="utf-8")
    r = smoke(world, "--backend", "cpu", "--pin", "--device-class", "linux-cuda",
              env={"FAKE_RUNNER_CAPS": str(NO_GPU_CAPS)})
    assert r.returncode != 0
    assert "unknown device class 'linux-cuda'" in r.stdout
    assert "linux-x86_64-cuda, macos-arm64-metal" in r.stdout


# --- a companion runs with the row it names -----------------------------------

def add_companion(world, kind, how, name):
    comp = world["model"].parent / name
    comp.write_bytes(b"GGUF companion bytes for " + kind.encode())
    doc = mt.load(world["roster"])
    row = json.loads(json.dumps(doc["rows"][0]))
    row.update(id="toy-" + kind, file_kind=kind,
               runs_with={"row": "toy-q8_0", "as": how},
               files=[{"name": name, "sha256": hashlib.sha256(comp.read_bytes()).hexdigest(),
                       "bytes": comp.stat().st_size}])
    doc["rows"].append(row)
    mt.save(doc, world["roster"])
    return comp


def companion_smoke(world, comp, row, *extra, env=None):
    cmd = [sys.executable, str(SMOKE), "--runner", str(FAKE),
           "--roster", str(world["roster"]),
           "--device-evidence", str(world["devices"]),
           "--manifest", str(world["manifest"]), "--pins", str(world["pins"]),
           "--row", row, "--model", str(comp), "--with-model", str(world["model"]),
           "--backend", "metal", "--out", str(world["out"])] + list(extra)
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True,
                          env=dict(os.environ, FAKE_RUNNER_COMMIT=CLEAN, **(env or {})))


def test_a_head_runs_beside_its_trunk_and_pins_under_its_own_row(world):
    head = add_companion(world, "mtp-head", "mtp-file", "toy-mtp.gguf")
    r = companion_smoke(world, head, "toy-mtp-head", "--pin")
    assert r.returncode == 0, r.stdout
    res = result(world)
    assert "-m toy-Q8_0.gguf" in res["ran"] and "--mtp-file toy-mtp.gguf" in res["ran"]
    assert res["with"]["row"] == "toy-q8_0"
    assert (world["pins"] / "toy-mtp-head.macos-arm64-metal.metal.txt").exists()
    assert companion_smoke(world, head, "toy-mtp-head", "--record").returncode == 0
    rows = {r["id"]: r for r in mt.load(world["roster"])["rows"]}
    assert rows["toy-mtp-head"]["backends"]["metal"]["result"] == "pass"
    assert rows["toy-q8_0"]["backends"]["metal"] is None


def test_an_adapter_runs_on_its_base(world):
    lora = add_companion(world, "adapter", "lora", "toy-lora.gguf")
    r = companion_smoke(world, lora, "toy-adapter", "--pin")
    assert r.returncode == 0, r.stdout
    assert "--lora toy-lora.gguf" in result(world)["ran"]
    # the stand-in marks a run that applied an adapter, so this is the
    # composed run's output and not the base's
    pin = world["pins"] / "toy-adapter.macos-arm64-metal.metal.txt"
    assert b"(adapter applied)" in pin.read_bytes()


def test_a_trunk_that_is_not_the_named_rows_is_refused(world):
    head = add_companion(world, "mtp-head", "mtp-file", "toy-mtp.gguf")
    world["model"].write_bytes(b"another trunk")
    r = companion_smoke(world, head, "toy-mtp-head", "--pin")
    assert r.returncode != 0
    assert "sha256" in r.stdout



# --- the chat path: what is pinned, and when a pin is refused ----------------

def test_a_pin_without_the_fact_is_refused_and_shows_the_reply(world):
    """Windows CUDA host, round 1: an instruct model given the raw prompt
    continued it ("**Constraints:** The response must be...") and the pin
    was written with the fact missing. A pin now always holds the fact."""
    reply = "The response must be exactly nine lines long, " * 4
    r = smoke(world, "--backend", "metal", "--pin", env={"FAKE_RUNNER_TEXT": reply})
    assert r.returncode != 0
    assert "Mercury" in r.stdout and "exactly nine lines" in r.stdout
    assert not (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").exists()
    assert "toy-q8_0" not in manifest_of(world)["rows"]


def test_reasoning_only_reply_stays_unpinned_and_reports_the_channel_size(world):
    reasoning = "Mercury " + "\u00e9" * 100
    r = smoke(world, "--backend", "metal", "--pin",
              env={"FAKE_RUNNER_TEXT": "", "FAKE_RUNNER_REASONING": reasoning})
    assert r.returncode != 0
    assert f"reasoning_content held {len(reasoning.encode('utf-8'))} UTF-8 bytes" in r.stdout
    assert not (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").exists()
    assert "toy-q8_0" not in manifest_of(world)["rows"]
    assert not world["out"].exists()


def test_the_manifest_entry_is_the_pinned_bytes_and_how_the_turn_ended(world):
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    pin = manifest_of(world)["rows"]["toy-q8_0"]["pins"]["macos-arm64-metal/metal"]
    data = (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").read_bytes()
    assert pin["bytes"] == len(data) == len(LONG.encode("utf-8"))
    assert (pin["finish_reason"], pin["completion_tokens"]) == ("length", 48)
    assert pin["spec"]["request"] == {"enable_thinking": False}


def test_reply_bytes_are_pinned_as_sent_never_through_text_mode(world):
    """CRLF: a pin is the reply's UTF-8 bytes, so a host whose text mode
    writes CRLF cannot change it, and a reply's own LF stays one byte."""
    text = LONG + " Sol\u00e8il.\n"
    assert smoke(world, "--backend", "metal", "--pin",
                 env={"FAKE_RUNNER_TEXT": text}).returncode == 0
    data = (world["pins"] / "toy-q8_0.macos-arm64-metal.metal.txt").read_bytes()
    assert data == text.encode("utf-8") and b"\r" not in data


def _crlf_open(real):
    """open() as a Windows host's text mode behaves: newline=None writes CRLF."""
    def crlf_open(file, mode="r", *a, newline=None, **k):
        if "b" not in mode and newline is None and ("w" in mode or "a" in mode):
            newline = "\r\n"
        return real(file, mode, *a, newline=newline, **k)
    return crlf_open


def test_json_is_written_with_lf_on_a_crlf_host(tmp_path, monkeypatch):
    import builtins
    smoke_spec = importlib.util.spec_from_file_location("tier_smoke", SMOKE)
    ts = importlib.util.module_from_spec(smoke_spec)
    smoke_spec.loader.exec_module(ts)
    crlf = _crlf_open(builtins.open)
    # the control: a plain text-mode write on the simulated host is CRLF
    with crlf(tmp_path / "control.json", "w", encoding="utf-8") as f:
        f.write("{\n}\n")
    assert b"\r\n" in (tmp_path / "control.json").read_bytes()
    monkeypatch.setattr(mt, "open", crlf, raising=False)
    monkeypatch.setattr(ts, "open", crlf, raising=False)
    monkeypatch.setattr(ts.mt, "open", crlf, raising=False)
    mt.save({"schema": mt.SCHEMA, "rows": []}, tmp_path / "roster.json")
    ts.write_json({"a": [1, 2]}, tmp_path / "manifest.json")
    for name in ("roster.json", "manifest.json"):
        data = (tmp_path / name).read_bytes()
        assert b"\n" in data and b"\r" not in data, name



def test_every_committed_pin_entry_has_its_text_at_the_recorded_digest():
    """The registry entry and its pin text travel together. A pull request
    once carried 20 CUDA entries without their texts (the diff was applied,
    the new files were not copied) and CI passed; --record then refused every
    row with "no pin to compare against". Each committed entry must name a
    file that exists, with the recorded sha256 and byte count, and no text
    may sit in the pin directory without an entry."""
    reg = json.loads((ROOT / "tests" / "compatibility" / "tier-smoke.json").read_text(encoding="utf-8"))
    pin_dir = ROOT / "tests" / "compatibility" / "tier-smoke"
    listed = set()
    for row, body in reg["rows"].items():
        for cell, pin in (body.get("pins") or {}).items():
            path = ROOT / pin["path"]
            listed.add(path.resolve())
            assert path.is_file(), f"{row} {cell}: {pin['path']} is missing"
            data = path.read_bytes()
            assert len(data) == pin["bytes"], (row, cell, len(data), pin["bytes"])
            assert hashlib.sha256(data).hexdigest() == pin["sha256"], (row, cell)
    stray = sorted(p.name for p in pin_dir.glob("*.txt") if p.resolve() not in listed)
    assert not stray, f"pin texts without an entry: {stray}"


def test_every_committed_pin_spec_carries_its_rows_backend_args():
    """--record compares a pin's spec to the settings it would run with now,
    and those include the row's arguments for the pin's backend. Six CUDA pins
    made on 2026-10-24 (1.5.1) predate the spec's backend_args field, so their
    rows' --gpu split was missing from the stored spec and a smoke of each was
    refused as "pinned with different settings". A pin's spec must name the
    same backend_args for its backend as the row does, or none when the row
    has none."""
    reg = json.loads((ROOT / "tests" / "compatibility" / "tier-smoke.json").read_text(encoding="utf-8"))
    defaults = reg.get("defaults") or {}
    for row, body in reg["rows"].items():
        rowargs = body.get("backend_args", defaults.get("backend_args")) or {}
        for cell, pin in (body.get("pins") or {}).items():
            backend = cell.split("/")[1]
            want = list(rowargs.get(backend) or [])
            got = list(pin["spec"].get("backend_args") or [])
            assert got == want, f"{row} {cell}: pin spec backend_args {got}, row {want}"
            want_env = (body.get("backend_env", defaults.get("backend_env")) or {}).get(backend) or {}
            got_env = pin["spec"].get("backend_env") or {}
            assert got_env == want_env, f"{row} {cell}: pin spec backend_env {got_env}, row {want_env}"


# R6.67: a pin's commit is the commit the serving binary was built from, as
# the binary states it, never the HEAD of the checkout that runs the script
# (a binary built in another worktree or on a branch pinned a commit that
# never produced its bytes). Writing a pin needs that commit; a run that only
# checks against pins records null without one.
OTHER = "c" * 40
UNCLEAN = [({"FAKE_RUNNER_COMMIT": None}, "reports no build commit"),
           ({"FAKE_RUNNER_NO_PROVENANCE": "1"}, "reports no build commit"),
           ({"FAKE_RUNNER_DIRTY": "1"}, "tracked changes")]


def _pins(world):
    if not world["manifest"].exists():
        return {}
    man = json.loads(world["manifest"].read_text(encoding="utf-8"))
    return (man.get("rows", {}).get("toy-q8_0") or {}).get("pins", {})


def test_a_pin_records_the_commit_the_binary_was_built_from(world):
    env = {"FAKE_RUNNER_COMMIT": OTHER}
    assert smoke(world, "--backend", "metal", "--pin", env=env).returncode == 0
    assert _pins(world)["macos-arm64-metal/metal"]["pinned"]["commit"] == OTHER
    r = smoke(world, "--backend", "metal", "--record", env=env)
    assert r.returncode == 0, r.stdout
    assert result(world)["commit"] == OTHER
    assert mt.load(world["roster"])["rows"][0]["backends"]["metal"]["commit"] == OTHER


@pytest.mark.parametrize("env,why", UNCLEAN)
def test_no_pin_is_written_without_the_binary_commit(world, env, why):
    """A pin is what an admission rests on: with no commit named (an older or
    unstamped binary, a runner without the provenance route) or a build with
    tracked changes, --pin refuses, says how to fix it, and writes nothing."""
    p = smoke(world, "--backend", "metal", "--pin", env=env)
    assert p.returncode != 0, p.stdout
    assert "not pinned" in p.stdout and why in p.stdout, p.stdout
    assert "clean checkout" in p.stdout and "--allow-unknown-commit" in p.stdout
    assert "macos-arm64-metal/metal" not in _pins(world)
    assert not any(f.is_file() for f in world["pins"].glob("**/*"))


@pytest.mark.parametrize("env,why", UNCLEAN)
def test_allow_unknown_commit_writes_the_pin_with_null_and_says_why(world, env, why):
    p = smoke(world, "--backend", "metal", "--pin", "--allow-unknown-commit", env=env)
    assert p.returncode == 0, p.stdout
    pinned = _pins(world)["macos-arm64-metal/metal"]["pinned"]
    assert pinned["commit"] is None
    assert why in pinned["commit_unknown"], pinned


@pytest.mark.parametrize("env,why", UNCLEAN)
def test_a_check_against_a_pin_records_null_and_warns_once(world, env, why):
    """Checking and recording against an existing pin only reads it: the
    result says commit null, never the checkout's HEAD, and the run warns
    once; nothing is refused."""
    assert smoke(world, "--backend", "metal", "--pin").returncode == 0
    for extra in ((), ("--record",)):
        r = smoke(world, "--backend", "metal", *extra, env=env)
        assert r.returncode == 0, r.stdout
        assert r.stdout.count(why) == 1, r.stdout   # stderr is merged into stdout
        assert result(world)["commit"] is None


# --- R6.163: separate part-count mismatches from missing files ----------------

def _make_sharded(world, n_parts=4):
    """Turn toy-q8_0 into an n_parts sharded row with real files on disk."""
    base_dir = world["model"].parent
    parts = []
    entries = []
    for i in range(1, n_parts + 1):
        p = base_dir / f"toy-Q8_0-{i:05d}-of-{n_parts:05d}.gguf"
        data = f"GGUF toy shard {i} of {n_parts}".encode("utf-8")
        p.write_bytes(data)
        parts.append(p)
        entries.append({"name": p.name, "sha256": hashlib.sha256(data).hexdigest(),
                        "bytes": len(data)})
    doc = mt.load(world["roster"])
    doc["rows"][0]["files"] = entries
    mt.save(doc, world["roster"])
    return parts


def _run_smoke_raw(world, *args):
    cmd = [sys.executable, str(SMOKE), "--runner", str(FAKE),
           "--roster", str(world["roster"]),
           "--device-evidence", str(world["devices"]),
           "--manifest", str(world["manifest"]), "--pins", str(world["pins"]),
           "--backend", "metal", "--out", str(world["out"])] + list(args)
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, env=dict(os.environ, FAKE_RUNNER_COMMIT=CLEAN))


def test_model_part_count_mismatch_reports_counts_not_file_not_found(world):
    """R6.163: passing 1 existing shard of a 4-part row must say how many parts
    the row expects and how many --model gave, never 'file not found'."""
    parts = _make_sharded(world, n_parts=4)
    r = _run_smoke_raw(world, "--row", "toy-q8_0", "--model", str(parts[0]), "--pin")
    assert r.returncode != 0
    assert "row toy-q8_0 has 4 parts; 1 given with --model" in r.stdout, r.stdout
    assert "file not found" not in r.stdout
    assert "no such file" not in r.stdout


def test_missing_model_path_names_the_missing_file(world):
    """R6.163: an explicit --model path that does not exist prints '<path>: no such file'."""
    missing = world["model"].parent / "does-not-exist.gguf"
    r = _run_smoke_raw(world, "--row", "toy-q8_0", "--model", str(missing), "--pin")
    assert r.returncode != 0
    assert f"{missing}: no such file" in r.stdout, r.stdout
    assert "Traceback" not in r.stdout
    assert "has 1 part" not in r.stdout


def test_with_model_part_count_mismatch_reports_counts_not_file_not_found(world):
    """R6.163: passing 1 existing shard for a 4-part runs_with row names the
    base row, expected parts, and --with-model count."""
    parts = _make_sharded(world, n_parts=4)
    comp = add_companion(world, "mtp-head", "mtp-file", "toy-mtp.gguf")
    r = _run_smoke_raw(world, "--row", "toy-mtp-head",
                       "--model", str(comp), "--with-model", str(parts[0]), "--pin")
    assert r.returncode != 0
    assert "row toy-q8_0 has 4 parts; 1 given with --with-model" in r.stdout, r.stdout
    assert "not found" not in r.stdout
    assert "no such file" not in r.stdout


def test_missing_with_model_path_names_the_missing_file(world):
    """R6.163: an explicit --with-model path that does not exist prints '<path>: no such file'."""
    comp = add_companion(world, "mtp-head", "mtp-file", "toy-mtp.gguf")
    missing = world["model"].parent / "missing-base.gguf"
    r = _run_smoke_raw(world, "--row", "toy-mtp-head",
                       "--model", str(comp), "--with-model", str(missing), "--pin")
    assert r.returncode != 0
    assert f"{missing}: no such file" in r.stdout, r.stdout
    assert "Traceback" not in r.stdout


def test_models_dir_missing_file_names_the_file_and_dir(world, tmp_path):
    """R6.163: --models DIR missing a part names the missing file, not a generic skip."""
    empty = tmp_path / "empty-models"
    empty.mkdir()
    r = _run_smoke_raw(world, "--row", "toy-q8_0", "--models", str(empty), "--pin")
    assert r.returncode != 0
    assert f"toy-Q8_0.gguf: no such file in {empty}" in r.stdout, r.stdout


# --- R6.147.3: mandatory, measured build provenance on new pins ---------------

@pytest.mark.parametrize("env,substr", [
    ({"FAKE_RUNNER_NO_BUILD_SHA": "1"}, "binary_sha256"),
    ({"FAKE_RUNNER_NO_COMPILER": "1"}, "compiler"),
    ({"FAKE_RUNNER_NO_FLAGS": "1"}, "build flags"),
])
def test_pin_refuses_incomplete_build_provenance(world, env, substr):
    """R6.147.3: every new pin must record binary_sha256, compiler, flags, and
    measured provenance."""
    p = smoke(world, "--backend", "metal", "--pin", env=env)
    assert p.returncode != 0, p.stdout
    assert "not pinned" in p.stdout and substr in p.stdout, p.stdout
    assert "macos-arm64-metal/metal" not in _pins(world)


def test_pin_verifies_release_and_candidate_provenance_from_sums_and_compiler(world, tmp_path):
    """R6.147.3: 'release binary' and 'release-recipe build' are recorded ONLY
    when the binary's sha256 appears in SHA256SUMS beside BUILD-INFO.txt,
    commits agree, and compilers agree. Anything else stays 'local build', and
    --build-origin may only lower provenance, never raise it."""
    fake_sha = "ab" * 32
    env = {"FAKE_RUNNER_NO_FLAGS": "1"}

    # 1. Verified release binary (BUILD-INFO.txt + matching SHA256SUMS + matching compiler)
    rel_dir = tmp_path / "rel"
    rel_dir.mkdir()
    bi_rel = rel_dir / "BUILD-INFO.txt"
    bi_rel.write_text(
        f"runner 1.24.0\n"
        f"tag:        v1.24.0\n"
        f"commit:     {CLEAN}\n"
        f"runner-os:  ubuntu-24.04\n"
        f"compiler:   gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\n"
        f"cflags:     -O3 -ffast-math -march=x86-64-v3\n",
        encoding="utf-8",
    )
    (rel_dir / "SHA256SUMS").write_text(
        f"{fake_sha}  runner-linux-x86_64\n", encoding="utf-8")
    r = smoke(world, "--backend", "metal", "--pin", "--build-info", str(bi_rel), env=env)
    assert r.returncode == 0, r.stdout
    pin = _pins(world)["macos-arm64-metal/metal"]["pinned"]
    assert pin["provenance"] == "release binary"
    assert pin["build"]["release_asset"] is True
    assert pin["build"]["release_tag"] == "v1.24.0"
    assert pin["build"]["flags"] == "-O3 -ffast-math -march=x86-64-v3"
    assert pin["build"]["build_info"]["arch_flags"] == "-march=x86-64-v3"

    # 2. Verified candidate (release-recipe build)
    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    bi_cand = cand_dir / "BUILD-INFO.txt"
    bi_cand.write_text(
        f"runner 1.24.0\n"
        f"candidate:  not published\n"
        f"commit:     {CLEAN}\n"
        f"runner-os:  ubuntu-24.04\n"
        f"compiler:   gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\n"
        f"cflags:     -O3 -ffast-math -march=x86-64-v3\n",
        encoding="utf-8",
    )
    (cand_dir / "SHA256SUMS").write_text(
        f"{fake_sha}  runner-linux-x86_64\n", encoding="utf-8")
    r2 = smoke(world, "--backend", "cpu", "--pin", "--build-info", str(bi_cand), env=env)
    assert r2.returncode == 0, r2.stdout
    pin2 = _pins(world)["macos-arm64-metal/cpu"]["pinned"]
    assert pin2["provenance"] == "release-recipe build"
    assert pin2["build"]["release_asset"] is False
    assert "release_tag" not in pin2["build"]

    # 3. RED PROOF: local build (different sha256) beside a real BUILD-INFO.txt + SHA256SUMS
    #    is refused the higher label and recorded as 'local build' (and cannot be raised by flag).
    local_env = {"FAKE_RUNNER_BUILD_SHA": "cd" * 32, "FAKE_RUNNER_FLAGS": "-O3 -march=native"}
    r3 = smoke(world, "--backend", "cpu", "--build-info", str(bi_cand), env=local_env)
    assert r3.returncode == 0, r3.stdout
    assert "not listed in" in r3.stdout, r3.stdout
    assert result(world)["build"]["provenance"] == "local build"
    assert result(world)["build"]["release_asset"] is False
    assert "build_info" not in result(world)["build"]

    # 4. RED PROOF: compiler mismatch (binary says 15.2.0 beside gcc 13.3.0 BUILD-INFO) -> 'local build'
    comp_env = {"FAKE_RUNNER_COMPILER": "15.2.0", "FAKE_RUNNER_FLAGS": "-O3 -march=native"}
    r4 = smoke(world, "--backend", "cpu", "--build-info", str(bi_rel), env=comp_env)
    assert r4.returncode == 0, r4.stdout
    assert "disagrees with binary compiler" in r4.stdout, r4.stdout
    assert result(world)["build"]["provenance"] == "local build"
    assert result(world)["build"]["release_asset"] is False

    # 5. RED PROOF: ELF .comment vendor mismatch beside BUILD-INFO -> 'local build'
    comment_env = {"FAKE_RUNNER_COMMENT": "GCC: (Debian 13.3.0-1) 13.3.0", "FAKE_RUNNER_FLAGS": "-O3"}
    r5 = smoke(world, "--backend", "cpu", "--build-info", str(bi_rel), env=comment_env)
    assert r5.returncode == 0, r5.stdout
    assert result(world)["build"]["provenance"] == "local build"

    # 6. RED PROOF: --build-origin claiming 'release binary' or 'release-recipe build' without sums -> REFUSED
    for claimed in ("release binary", "release-recipe build"):
        r_raise = smoke(world, "--backend", "cpu", "--build-origin", claimed)
        assert r_raise.returncode != 0, r_raise.stdout
        assert "may only lower provenance, never raise it" in r_raise.stdout, r_raise.stdout

    # 7. --build-origin MAY lower a verified release binary to 'local build'
    r_lower = smoke(world, "--backend", "cpu", "--build-info", str(bi_rel),
                    "--build-origin", "local build", env=env)
    assert r_lower.returncode == 0, r_lower.stdout
    assert result(world)["build"]["provenance"] == "local build"
    assert result(world)["build"]["release_asset"] is False

    # 8. Stale BUILD-INFO.txt with another commit -> refused
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    bi_stale = stale_dir / "BUILD-INFO.txt"
    bi_stale.write_text(
        f"runner 1.24.0\n"
        f"tag:        v1.24.0\n"
        f"commit:     {'e' * 40}\n"
        f"compiler:   gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0\n"
        f"cflags:     -O3 -march=x86-64-v3\n",
        encoding="utf-8",
    )
    (stale_dir / "SHA256SUMS").write_text(f"{fake_sha}  runner-linux-x86_64\n", encoding="utf-8")
    r_stale = smoke(world, "--backend", "cpu", "--build-info", str(bi_stale), env=env)
    assert r_stale.returncode != 0
    assert "disagrees" in r_stale.stdout, r_stale.stdout


def test_every_committed_linux_pin_carries_a_provenance_mark():
    """R6.147.3: every Linux pin in tests/compatibility/tier-smoke.json carries
    an explicit provenance mark ('release binary', 'release-recipe build',
    'local build', or 'unknown' for pre-R6.46 records without a binary hash),
    validated by model-tiers.py."""
    man = json.loads((ROOT / "tests" / "compatibility" / "tier-smoke.json").read_text(encoding="utf-8"))
    assert mt.validate_manifest(man) == []
    linux_pins = [
        (rid, key, pin["pinned"])
        for rid, body in man["rows"].items()
        for key, pin in (body.get("pins") or {}).items()
        if key.startswith("linux-")
    ]
    assert len(linux_pins) > 0
    for rid, key, pinned in linux_pins:
        prov = pinned.get("provenance")
        assert prov in mt.PIN_PROVENANCE, (rid, key, prov)
        if prov == "unknown":
            assert "build" not in pinned, (rid, key)
        else:
            b = pinned["build"]
            assert b.get("binary_sha256") and b.get("compiler"), (rid, key, b)
            assert isinstance(b.get("release_asset"), bool), (rid, key, b)
            assert b["release_asset"] == (prov == "release binary"), (rid, key, b)

