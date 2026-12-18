import importlib.util
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests" / "compatibility" / "models.json"


def load_module():
    spec = importlib.util.spec_from_file_location(
        "compat_matrix", ROOT / "scripts" / "compat_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_manifest_covers_every_claimed_architecture():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["schema_version"] == "xyntetik.runner.model-compat.v2"
    # No manifest-wide reference revision. Rows carry their own (asserted
    # below, and every harness reads it there); a single header claim went
    # stale the moment muse and granite pinned b10353 and trinity pinned
    # b10280 while the header still said b10076 for all 24 rows. A field
    # nothing reads and nothing can keep true is a lie with a schema.
    assert "reference_revision" not in data
    # cpu_cuda certifies at 128 generated tokens (owner decision 2026-08-08),
    # which is also cpu_cuda_check.py's own default. The ledger's params were
    # authored later and declared 64, silently re-weakening the gate every
    # time it ran; pin the decided number so a param cannot walk it back.
    for model in data["models"]:
        params = model.get("check_params", {}).get("cpu_cuda")
        if params:
            assert params.get("tokens") == 128, model["id"]
    models = data["models"]
    assert {m["architecture"] for m in models} == {
        "llama", "qwen2", "qwen3", "qwen35", "phi3", "gemma3", "gemma4",
        "qwen3moe", "gemma4-moe", "gpt-oss", "apertus", "afmoe",
        "muse-glimmer", "granite", "stablelm", "granitehybrid",
        "nemotron_h", "nemotron_h_moe", "mellum", "lfm2", "lfm2moe", "spark2_5", "k2-horizon",
        "flint", "clef", "qwen35moe", "mistral3", "deepseek2", "olmo2", "nemochonk",
    }
    assert len({m["id"] for m in models}) == len(models)
    for model in models:
        assert len(model["sha256"]) == 64
        int(model["sha256"], 16)
        # Every row that claims llama.cpp-derived evidence must pin the
        # revision it was taken against. A row whose reference is not
        # llama.cpp at all (the selective-precision flagship: its fidelity
        # reference is its own Q8_0 source under bar v2) may omit the field,
        # but then it must not declare llama.cpp-dependent checks, and the
        # gap has to be explained in notes rather than passed over silently.
        if "reference" in model:
            assert model["reference"]["implementation"] == "llama.cpp"
            assert model["reference"]["revision"]
        else:
            assert "greedy_reference" not in model["checks"], model["id"]
            # the tokenizer check compares with the publisher's tokenizer, not
            # with llama.cpp, so a row without a llama.cpp reference may claim
            # it, but only through a pinned capture of that tokenizer's ids
            if "tokenizer" in model["checks"]:
                assert model.get("tokenizer_reference_ids"), model["id"]
                assert model.get("tokenizer_reference_revision"), model["id"]
            assert model.get("notes"), model["id"]
        assert model["checks"]
        capture_path = model.get("tokenizer_reference_ids")
        if capture_path:
            capture = json.loads((ROOT / capture_path).read_text(encoding="utf-8"))
            assert capture["ref"] == model["tokenizer_reference"]
            assert capture["ref_revision"] == model["tokenizer_reference_revision"]
            assert len(capture["ids"]) == 721


def test_manifest_validation_rejects_duplicate_ids(tmp_path):
    module = load_module()
    manifest = {
        "schema_version": "xyntetik.runner.model-compat.v1",
        "models": [
            {"id": "same", "architecture": "llama", "file": "a.gguf",
             "sha256": "0" * 64, "checks": ["load"]},
            {"id": "same", "architecture": "qwen2", "file": "b.gguf",
             "sha256": "1" * 64, "checks": ["load"]},
        ],
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        module.load_manifest(path)
    except ValueError as exc:
        assert "duplicate model id" in str(exc)
    else:
        raise AssertionError("duplicate IDs were accepted")


def test_consumer_gate_covers_requested_integration_layers():
    data = json.loads(
        (ROOT / "tests" / "compatibility" / "consumers.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "xyntetik.runner.consumer-compat.v1"
    assert {consumer["id"] for consumer in data["consumers"]} >= {
        "openai-python", "openai-node", "anthropic-python",
        "anthropic-node", "litellm", "langchain-openai",
    }
    for consumer in data["consumers"]:
        assert consumer["version"]
        assert consumer["surface"] in {
            "chat_completions", "responses", "messages", "gateway"
        }


def test_reference_comparator_normalizes_openai_completion_text():
    spec = importlib.util.spec_from_file_location(
        "reference_compare", ROOT / "scripts" / "reference_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.completion_text({
        "choices": [{"text": " alpha"}], "usage": {"completion_tokens": 1}
    }) == " alpha"
    try:
        module.completion_text({"choices": []})
    except ValueError as exc:
        assert "completion text" in str(exc)
    else:
        raise AssertionError("malformed completion response was accepted")

    assert module.port_pair(9300) == (9300, 9301)
    with __import__("pytest").raises(ValueError):
        module.port_pair(9399)


# --- RNR-007: the gate refuses to mark unexecuted checks complete ----------

def _write_manifest(tmp_path, checks):
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"not a real model")
    import hashlib
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "xyntetik.runner.model-compat.v1",
        "models": [{
            "id": "m", "architecture": "llama", "file": str(model_file),
            "sha256": digest, "checks": checks,
        }],
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_declared_but_unexecuted_checks_are_recorded_not_omitted(tmp_path):
    module = load_module()
    manifest = _write_manifest(tmp_path, ["load", "tokenizer", "greedy_reference"])
    out = tmp_path / "report.json"
    # a files-only run executes none of the declared checks
    rc = module.main(["--manifest", str(manifest), "--verify-files",
                      "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    model = report["models"][0]
    # every declared check is present and explicitly not_executed — never omitted
    for name in ("load", "tokenizer", "greedy_reference"):
        assert model["checks"][name]["status"] == "not_executed"
    assert model["complete"] is False
    assert report["complete"] is False
    # without --require-complete, a clean file hash is not itself a gate failure
    assert rc == 0


def test_require_complete_fails_an_incomplete_report(tmp_path):
    module = load_module()
    manifest = _write_manifest(tmp_path, ["load", "greedy_reference"])
    out = tmp_path / "report.json"
    rc = module.main(["--manifest", str(manifest), "--verify-files",
                      "--require-complete", "--out", str(out)])
    assert rc == 1, "an incomplete report must fail the gate under --require-complete"


def test_reports_are_append_only(tmp_path):
    module = load_module()
    manifest = _write_manifest(tmp_path, ["load"])
    out = tmp_path / "report.json"
    assert module.main(["--manifest", str(manifest), "--verify-files",
                        "--out", str(out)]) == 0
    # a second run to the same path must refuse rather than clobber evidence
    with __import__("pytest").raises(SystemExit):
        module.main(["--manifest", str(manifest), "--verify-files",
                     "--out", str(out)])
    # ...unless explicitly forced
    assert module.main(["--manifest", str(manifest), "--verify-files",
                        "--out", str(out), "--force"]) == 0


def _executable(path, body):
    if os.name == "nt":
        # CreateProcess cannot execute a POSIX shebang script.  Keep this an
        # integration test of the real subprocess boundary by giving Windows
        # its native no-op wrapper instead of mocking the runner calls away.
        path = path.with_suffix(".cmd")
        body = "@exit /b 0\r\n"
    else:
        body = "#!/bin/sh\n" + body
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_resolves_pinned_basename_recursively_and_executes_supported_checks(tmp_path):
    module = load_module()
    model = tmp_path / "models" / "publisher" / "model.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture model")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "xyntetik.runner.model-compat.v1",
        "models": [{
            "id": "m", "architecture": "llama", "file": "models/model.gguf",
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "tokenizer_reference": "local/tokenizer",
            "checks": ["load", "tokenizer", "greedy_reference"],
        }],
    }), encoding="utf-8")
    runner = _executable(tmp_path / "runner", "exit 0\n")
    reference = _executable(tmp_path / "llama-server", "exit 0\n")
    tokenizer = tmp_path / "difftok.py"
    tokenizer.write_text("print('0/721 strings differ')\n", encoding="utf-8")
    greedy = tmp_path / "reference-compare.py"
    greedy.write_text("print('{\"totals\":{\"passed\":5,\"failed\":0}}')\n", encoding="utf-8")
    module.TOKENIZER_SCRIPT = tokenizer
    module.GREEDY_SCRIPT = greedy
    out = tmp_path / "report.json"
    assert module.main([
        "--manifest", str(manifest), "--models-root", str(tmp_path / "models"),
        "--runner", str(runner), "--reference", str(reference),
        "--verify-files", "--execute-checks", "--out", str(out),
    ]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    item = report["models"][0]
    assert report["runner"]["path"] == runner.name
    assert report["reference"]["path"] == reference.name
    assert item["resolved_file"] == "models/model.gguf"
    assert str(tmp_path) not in out.read_text(encoding="utf-8")
    assert {name: check["status"] for name, check in item["checks"].items()} == {
        "load": "pass", "tokenizer": "pass", "greedy_reference": "pass",
    }
    assert item["complete"] is True
    assert report["summary"] == {
        "models": 1,
        "files": {"pass": 1},
        "checks": {
            "load": {"pass": 1},
            "tokenizer": {"pass": 1},
            "greedy_reference": {"pass": 1},
        },
    }


def test_unavailable_executable_check_records_specific_reason(tmp_path):
    module = load_module()
    manifest = _write_manifest(tmp_path, ["greedy_reference"])
    out = tmp_path / "report.json"
    assert module.main([
        "--manifest", str(manifest), "--models-root", str(tmp_path),
        "--verify-files", "--execute-checks", "--out", str(out),
    ]) == 0
    check = json.loads(out.read_text(encoding="utf-8"))["models"][0]["checks"]["greedy_reference"]
    assert check == {"status": "not_executed", "reason": "reference_binary_not_provided"}


def test_unavailable_tokenizer_reference_is_skip_not_failure(tmp_path):
    module = load_module()
    script = tmp_path / "difftok.py"
    script.write_text(
        "import sys\nprint('Access to model is restricted', file=sys.stderr)\nsys.exit(1)\n", encoding="utf-8")
    module.TOKENIZER_SCRIPT = script
    result = module.run_tokenizer(
        tmp_path / "model.gguf", "gated/model",
        ROOT / "tests/fixtures/tokenizer-corpus.txt", 10)
    assert result["status"] == "not_executed"
    assert result["reason"] == "tokenizer_reference_unavailable"


def test_tokenizer_tool_that_cannot_build_is_skip_not_failure(tmp_path):
    """A matrix process without a compiler on PATH produced 16 tokenizer
    "fail" rows on 2026-09-02 that had compared nothing. difftok says "not
    run" by its exit status; the words beside it are the operating system's
    and are not read (here make's message in Swedish)."""
    module = load_module()
    script = tmp_path / "difftok.py"
    script.write_text(
        "import sys\nprint('make: cc: Det går inte att hitta filen', file=sys.stderr)\n"
        f"raise SystemExit({module.DIFFTOK_EXIT_TOOL_UNAVAILABLE})\n", encoding="utf-8")
    module.TOKENIZER_SCRIPT = script
    result = module.run_tokenizer(
        tmp_path / "model.gguf", "org/model",
        ROOT / "tests/fixtures/tokenizer-corpus.txt", 10)
    assert result["status"] == "not_executed"
    assert result["reason"] == "tokenizer_tool_unavailable"


def test_a_missing_make_is_not_run_whatever_the_message_says(tmp_path, monkeypatch):
    """The Windows CUDA host's first matrix run had no make on PATH and its
    tokenizer check came back "fail": the OS reported the missing file in
    Swedish, which the old "no such file or directory" match missed. The real
    difftok, given a make that does not exist, reports not run."""
    module = load_module()
    monkeypatch.setenv("MAKE", str(tmp_path / "no-such-make"))
    result = module.run_tokenizer(
        tmp_path / "model.gguf", "org/model",
        ROOT / "tests/fixtures/tokenizer-corpus.txt", 60)
    assert result["status"] == "not_executed", result
    assert result["reason"] == "tokenizer_tool_unavailable"
    assert result["returncode"] == module.DIFFTOK_EXIT_TOOL_UNAVAILABLE


def test_difftok_reads_the_exception_type_not_its_text(monkeypatch):
    """An OSError worded in another language (winerror 2 on a Swedish
    Windows) is still a tool that could not start."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("difftok", ROOT / "scripts/difftok.py")
    difftok = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(difftok)
    def missing(*a, **k):
        raise OSError(2, "Det går inte att hitta filen")
    monkeypatch.setattr(difftok.subprocess, "run", missing)
    with pytest.raises(SystemExit) as e:
        difftok.build(str(ROOT), "difftok")
    assert e.value.code == difftok.EXIT_TOOL_UNAVAILABLE


def test_the_exit_statuses_agree_with_difftok():
    import importlib.util
    spec = importlib.util.spec_from_file_location("difftok", ROOT / "scripts/difftok.py")
    difftok = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(difftok)
    module = load_module()
    assert module.DIFFTOK_EXIT_TOOL_UNAVAILABLE == difftok.EXIT_TOOL_UNAVAILABLE
    assert module.DIFFTOK_EXIT_HARNESS_FAILED == difftok.EXIT_HARNESS_FAILED


def test_tokenizer_capture_is_replayed_without_network_reference(tmp_path):
    module = load_module()
    script = tmp_path / "difftok.py"
    script.write_text(
        "import sys\nprint('ARGS ' + ' '.join(sys.argv[1:]))\n", encoding="utf-8")
    module.TOKENIZER_SCRIPT = script
    capture = tmp_path / "reference-ids.json"
    capture.write_text("{}", encoding="utf-8")
    result = module.run_tokenizer(
        tmp_path / "model.gguf", "gated/model",
        ROOT / "tests/fixtures/tokenizer-corpus.txt", 10,
        reference_ids=capture)
    assert result["status"] == "pass"
    assert f"--ref-ids {capture}" in result["stdout_tail"]
    assert "--ref gated/model" not in result["stdout_tail"]


# ------------------------------------------- executable check contracts (v2)
#
# cpu_cuda, chat and tool were declared in the manifest for months and landed as
# not_executed with reason "check_class_not_executable": the ledger listed a
# contract it could not run. v2 gives each of them structured parameters, so the
# manifest states WHAT the check means for that model and the runner can execute
# it. RNR-007 honesty is preserved: a check whose parameters are missing or whose
# prerequisites are absent is still not_executed with a specific reason, never a
# silent pass and never omitted.

def _write_manifest_v2(tmp_path, checks, params=None, schema="xyntetik.runner.model-compat.v2"):
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"not a real model")
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    entry = {"id": "m", "architecture": "llama", "file": str(model_file),
             "sha256": digest, "checks": checks}
    if params is not None:
        entry["check_params"] = params
    manifest = {"schema_version": schema, "models": [entry]}
    path = tmp_path / "models.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_manifest_accepts_structured_check_parameters():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["schema_version"] == "xyntetik.runner.model-compat.v2"
    # every model declaring one of the parameterised classes carries params for
    # it: a declared contract with no definition is the thing v2 removes
    for m in data["models"]:
        for cls in ("cpu_cuda", "chat", "tool"):
            if cls in m.get("checks", []):
                assert cls in m.get("check_params", {}), (m["id"], cls)


def test_cpu_cuda_params_declare_pins_and_a_minimum_prompt_length():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    seen = 0
    for m in data["models"]:
        p = m.get("check_params", {}).get("cpu_cuda")
        if not p:
            continue
        seen += 1
        assert isinstance(p.get("pins"), dict) and p["pins"], m["id"]
        # the TC bug sat one token past the old 15-token maximum; a cpu_cuda
        # contract that does not reach batch>16 prefill cannot catch that class
        assert p.get("min_prompt_tokens", 0) >= 24, m["id"]
    assert seen > 0, "no model declares cpu_cuda parameters"


def test_missing_check_params_are_not_executed_with_a_specific_reason(tmp_path):
    module = load_module()
    manifest = _write_manifest_v2(tmp_path, ["cpu_cuda", "chat"], params={})
    out = tmp_path / "report.json"
    module.main(["--manifest", str(manifest), "--verify-files",
                 "--execute-checks", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    checks = report["models"][0]["checks"]
    for cls in ("cpu_cuda", "chat"):
        assert checks[cls]["status"] == "not_executed"
        assert checks[cls]["reason"] == f"{cls}_params_not_declared"


def test_v1_manifests_still_load(tmp_path):
    # the schema bump must not orphan an older manifest
    module = load_module()
    manifest = _write_manifest_v2(tmp_path, ["load"], params=None,
                                  schema="xyntetik.runner.model-compat.v1")
    out = tmp_path / "report.json"
    rc = module.main(["--manifest", str(manifest), "--verify-files",
                      "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["models"][0]["file_status"] == "pass"


# The ledger is a claim about ONE binary. run_cpu_cuda and run_tool shell out
# to sibling scripts whose --runner defaults to the repo root's ./runner, so a
# runner argument they do not forward certifies whichever binary happens to be
# lying there instead of the one under test.

def _captured_run(recorded):
    class Completed:
        returncode = 0
        stdout = "9/9 identical\n"
        stderr = ""

    def run(cmd, timeout, **kwargs):
        recorded.append(cmd)
        return Completed()
    return run


def test_cpu_cuda_check_is_run_against_the_binary_under_test(monkeypatch, tmp_path):
    module = load_module()
    recorded = []
    monkeypatch.setattr(module, "run_group", _captured_run(recorded))

    module.run_cpu_cuda(tmp_path / "runner-candidate", tmp_path / "m.gguf",
                        {"tokens": 128}, 60)

    assert "--runner" in recorded[0]
    assert recorded[0][recorded[0].index("--runner") + 1] == \
        str(tmp_path / "runner-candidate")


def test_tool_matrix_is_run_against_the_binary_under_test(monkeypatch, tmp_path):
    module = load_module()
    recorded = []
    monkeypatch.setattr(module, "run_group", _captured_run(recorded))

    module.run_tool(tmp_path / "runner-candidate", tmp_path / "m.gguf",
                    {"scenario_matrix": "agent-torture"}, 60)

    assert "--runner" in recorded[0]
    assert recorded[0][recorded[0].index("--runner") + 1] == \
        str(tmp_path / "runner-candidate")


# The detailed per-row/totals evidence must survive on disk and be referenced
# from the ledger, not collapse to a 400-1200 char tail: the 2026-08-15 run
# could not attribute three cpu_cuda failures without re-running them by hand
# because only the tail (which held the PASSING prompts) was kept.

def test_cpu_cuda_writes_and_references_a_per_row_report(monkeypatch, tmp_path):
    module = load_module()

    def run(cmd, timeout, **kwargs):
        # mimic cpu_cuda_check.py: honour --out by writing the full per-row
        # report there, and print the verdict line run_cpu_cuda parses.
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps({"model": "m", "tokens": 128,
                                   "routing": "eager", "rows": [{"kind": "ok"}]}), encoding="utf-8")

        class Completed:
            returncode = 0
            stdout = "cpu_cuda: pass — 9/9 exact, 0 near-tie (eager routing)\n"
            stderr = ""
        return Completed()

    monkeypatch.setattr(module, "run_group", run)

    report_dir = tmp_path / "reports"
    check = module.run_cpu_cuda(tmp_path / "runner", tmp_path / "m.gguf",
                                {"tokens": 128}, 60,
                                report_dir=report_dir, model_id="my-model")

    expected = report_dir / "cpu_cuda" / "my-model.json"
    assert check["report"] == str(expected)
    assert expected.is_file(), "the full per-row report must be written to disk"
    written = json.loads(expected.read_text(encoding="utf-8"))
    assert written["rows"] == [{"kind": "ok"}]


def test_tool_writes_and_references_a_totals_sidecar(monkeypatch, tmp_path):
    module = load_module()

    def run(cmd, timeout, **kwargs):
        class Completed:
            returncode = 0
            stdout = ("report: /x/report.json\nraw: /x/raw.jsonl\n"
                      "runtime=runner requests=120 passed=118 failed=2\n")
            stderr = ""
        return Completed()

    monkeypatch.setattr(module, "run_group", run)

    report_dir = tmp_path / "reports"
    check = module.run_tool(tmp_path / "runner", tmp_path / "m.gguf",
                            {"scenario_matrix": "agent-torture"}, 60,
                            report_dir=report_dir, model_id="my-model")

    # totals are parsed and retained inline, not lost to the tail
    assert check["totals"] == {"requests": 120, "passed": 118, "failed": 2}
    sidecar = report_dir / "tool" / "my-model.json"
    assert check["report"] == str(sidecar)
    assert sidecar.is_file(), "the tool totals must be written to a sidecar json"
    assert json.loads(sidecar.read_text(encoding="utf-8"))["totals"] == {
        "requests": 120, "passed": 118, "failed": 2}


def test_per_row_reports_are_referenced_from_the_ledger(monkeypatch, tmp_path):
    """A full --execute-checks run threads report_dir (args.out.parent) down to
    the row runners, so the ledger names its own evidence files."""
    module = load_module()

    def run_cpu_cuda(runner, model, params, timeout, report_dir=None, model_id=None):
        # the ledger must hand these through, keyed by the model's manifest id
        assert report_dir is not None and model_id == "m"
        path = Path(report_dir) / "cpu_cuda" / f"{model_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        return {"status": "pass", "report": str(path)}

    monkeypatch.setattr(module, "run_cpu_cuda", run_cpu_cuda)

    model = tmp_path / "m.gguf"
    model.write_bytes(b"fixture model")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "xyntetik.runner.model-compat.v2",
        "models": [{
            "id": "m", "architecture": "llama", "file": str(model),
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "checks": ["cpu_cuda"],
            "check_params": {"cpu_cuda": {"tokens": 128, "pins": {"X": "1"},
                                          "min_prompt_tokens": 24}},
        }],
    }), encoding="utf-8")
    out = tmp_path / "report.json"
    module.main(["--manifest", str(manifest), "--models-root", str(tmp_path),
                 "--runner", str(tmp_path / "runner"),
                 "--verify-files", "--execute-checks", "--out", str(out)])

    check = json.loads(out.read_text(encoding="utf-8"))["models"][0]["checks"]["cpu_cuda"]
    # relative to the ledger's own directory: the ledger is committed as
    # public evidence and names its files, not the machine (R6.2.x)
    assert check["report"] == "cpu_cuda/m.json"
    assert (out.parent / check["report"]).is_file()
    assert (out.parent / "cpu_cuda" / "m.json").is_file()


def _process_state(pid):
    """'gone', 'zombie' or 'live' -- the question kill(pid, 0) cannot answer.

    A zombie is a process-table entry, not a process: it has exited, holds
    nothing, and no signal can move it further, but it answers kill(pid, 0)
    until its parent wait()s -- which may never happen (a supervisor that does
    not reap, a container whose PID 1 is not an init). macOS's launchd reaps
    promptly and hides this; the CI Linux leg does not. src/compat.c's
    plat_pid_alive reads the state for the same reason.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return "gone"
    except PermissionError:
        return "live"                # someone else's process: exists, not ours
    stat = Path("/proc/%d/stat" % pid)
    if stat.exists():                # Linux
        try:
            data = stat.read_text(encoding="utf-8")
        except OSError:
            return "gone"
        # The state letter follows the parenthesised comm, which may itself
        # contain spaces and brackets -- so scan from the LAST ')'.
        letter = data.rpartition(")")[2].strip()[:1]
        return "zombie" if letter in ("Z", "X") else "live"
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                         capture_output=True, text=True)
    letter = out.stdout.strip()[:1]
    if out.returncode != 0 or not letter:
        return "gone"
    return "zombie" if letter == "Z" else "live"


def _pid_is_dead(pid):
    return _process_state(pid) != "live"


def _spawn_zombie():
    """A dead-but-unreaped process: the parent exits its child and never wait()s."""
    import subprocess
    import sys

    code = ("import os, sys, time\n"
            "pid = os.fork()\n"
            "if pid == 0: os._exit(0)\n"
            "sys.stdout.write('%d\\n' % pid); sys.stdout.flush()\n"
            "time.sleep(60)\n")
    parent = subprocess.Popen([sys.executable, "-c", code],
                              stdout=subprocess.PIPE, text=True)
    return parent, int(parent.stdout.readline())


def test_the_liveness_probe_calls_a_zombie_dead():
    """kill(pid, 0) is not the question 'is this process still running'.

    A zombie -- exited, not yet reaped -- answers it happily, so a probe built
    on kill alone reports a killed process as alive until somebody wait()s for
    it. macOS's launchd reaps promptly and hides that; a container whose PID 1
    is not an init does not, which is why the CI Linux leg saw it first.
    """
    import os
    import time

    import pytest

    if os.name == "nt":
        pytest.skip("no zombies on Windows")

    parent, zombie = _spawn_zombie()
    try:
        for _ in range(50):
            if _process_state(zombie) != "live":
                break
            time.sleep(0.1)
        assert _process_state(zombie) == "zombie", \
            "test never produced an unreaped zombie"
        os.kill(zombie, 0)           # the trap: the entry still answers signals
        assert _pid_is_dead(zombie)
    finally:
        parent.kill()
        parent.wait()


@pytest.mark.parametrize("start_delay", [0.0, 1.5])
def test_a_timeout_kills_the_grandchildren_too(tmp_path, start_delay):
    """The check scripts spawn `runner --serve` of their own. subprocess.run's
    timeout kills the direct child only, and the fix written for that read the
    group leader off TimeoutExpired.process -- an attribute the exception does
    not have, so it always killed nothing."""
    import os

    import pytest

    if os.name == "nt":
        pytest.skip("no process groups on Windows")
    module = load_module()
    _check_a_timeout_kills_the_grandchildren(module, module.run_group, tmp_path, start_delay)


def test_the_grandchild_check_sees_an_earlier_attempts_group(tmp_path):
    """codex's second read of PR E: the check retries a run killed before the
    spawner wrote its marker, and looked only at the last attempt's grandchild.
    A grandchild started on an earlier attempt, between the fork and the marker
    write, could survive unseen. The stand-in leaves attempt 1's grandchild
    alive with no marker and lets the real run_group handle attempt 2; the
    check must fail."""
    import os
    import signal
    import subprocess
    import time

    import pytest

    if os.name == "nt":
        pytest.skip("no process groups on Windows")
    module = load_module()
    marker = tmp_path / "grandchild.pid"
    real = module.run_group
    leaked = []

    def leaky(cmd, timeout, **kw):
        if leaked:
            return real(cmd, timeout, **kw)
        proc = module.subprocess.Popen(cmd, start_new_session=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        leaked.append(proc.pid)
        for _ in range(100):
            if marker.exists() and marker.read_text(encoding="utf-8").strip():
                break
            time.sleep(0.05)
        marker.unlink()          # as if killed before the marker was written
        proc.kill()              # the direct child only: its grandchild lives on
        proc.wait()
        raise subprocess.TimeoutExpired(cmd, timeout)

    try:
        with pytest.raises(pytest.fail.Exception, match="outlived the timeout"):
            _check_a_timeout_kills_the_grandchildren(module, leaky, tmp_path, 0.0)
    finally:
        for g in leaked:
            try:
                os.killpg(g, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _live_in_group(pgid):
    """The live (not zombie) processes in process group pgid.

    A killed grandchild is reparented to PID 1 and keeps its group; where PID 1
    does not reap (the CI container) it stays a zombie in that group forever,
    so a zombie is not a survivor (_process_state says why)."""
    import subprocess
    from pathlib import Path

    live = []
    proc = Path("/proc")
    if proc.is_dir() and (proc / "self" / "stat").exists():      # Linux
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                data = (d / "stat").read_text(encoding="utf-8")
            except OSError:
                continue
            # after the parenthesised comm: state, ppid, pgrp
            fields = data.rpartition(")")[2].split()
            if len(fields) > 2 and int(fields[2]) == pgid and fields[0] not in ("Z", "X"):
                live.append(int(d.name))
        return live
    out = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True,
                         text=True, check=True)
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and int(parts[1]) == pgid and not parts[2].startswith("Z"):
            live.append(int(parts[0]))
    return live


def test_the_group_probe_sees_a_live_group_and_not_a_dead_one():
    """The control for the grandchild check: a sleeping group is seen, and once
    killed and reaped it is not."""
    import os
    import signal
    import subprocess

    import pytest

    if os.name == "nt":
        pytest.skip("no process groups on Windows")
    p = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        assert _live_in_group(p.pid) == [p.pid]
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    assert _live_in_group(p.pid) == []


def test_the_grandchild_check_sees_a_grandchild_that_left_the_group(tmp_path):
    """codex's third read of PR E: a grandchild that calls setsid() before the
    group is killed lives outside every recorded group, so an empty group does
    not show it dead. The stand-in spawner's marked child starts a session of
    its own; the check must fail."""
    import os
    import shlex
    import signal
    import sys

    import pytest

    if os.name == "nt":
        pytest.skip("no process groups on Windows")
    module = load_module()
    marker = tmp_path / "grandchild.pid"
    escapee = (f"{shlex.quote(sys.executable)} -c "
               "'import os, time; os.setsid(); time.sleep(120)'")
    try:
        with pytest.raises(pytest.fail.Exception, match="outlived the timeout"):
            _check_a_timeout_kills_the_grandchildren(module, module.run_group, tmp_path, 0.0,
                                                     grandchild=escapee)
    finally:
        text = marker.read_text(encoding="utf-8").strip() if marker.exists() else ""
        if text:
            try:
                os.kill(int(text), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def _check_a_timeout_kills_the_grandchildren(module, run_group, tmp_path, start_delay,
                                             grandchild="sleep 120"):
    import os
    import signal
    import subprocess
    import time
    import types

    import pytest

    marker = tmp_path / "grandchild.pid"
    script = tmp_path / "spawner.sh"
    # start_delay: a script that starts slowly, as on a loaded machine, where
    # it once had not written its marker when the timeout killed it
    script.write_text("#!/bin/sh\n"
                      + (f"sleep {start_delay}\n" if start_delay else "") +
                      # its output away from run_group's pipes: a grandchild
                      # that escapes the kill must not hold communicate() open
                      f"{grandchild} </dev/null >/dev/null 2>&1 &\n"
                      f"echo $! > {marker}\n"
                      "sleep 120\n", encoding="utf-8")
    script.chmod(0o755)

    # The timeout under test only begins to matter once the grandchild exists:
    # a run killed before the spawner wrote the marker proves nothing about
    # grandchildren (a loaded machine can start the script later than any fixed
    # timeout), so it is run again with the timeout doubled, up to 16 s.
    #
    # Every attempt's process group must end with no live process, marker or
    # not: a grandchild can be started between the fork and the marker write.
    # The groups are read where the spawner starts (its own session, so its
    # group is its PID), not from the marker.
    groups = []

    class Recording(subprocess.Popen):
        def __init__(self, args, *a, **kw):
            super().__init__(args, *a, **kw)
            if kw.get("start_new_session") and list(args) == [str(script)]:
                groups.append(os.getpgid(self.pid))
                assert groups[-1] == self.pid, "the spawner did not get a group of its own"

    seen = types.ModuleType("subprocess")
    seen.__dict__.update(subprocess.__dict__)
    seen.Popen = Recording
    module.subprocess = seen         # this test's own load of the module

    timeout = 1.0
    attempts = 0
    while True:
        attempts += 1
        with pytest.raises(subprocess.TimeoutExpired):
            run_group([str(script)], timeout, grace=0.2, capture_output=True, text=True)
        if marker.exists() and marker.read_text(encoding="utf-8").strip():
            break
        timeout *= 2
        assert timeout <= 16, "the spawner never wrote its marker within 16 s"
    assert len(groups) == attempts, f"{attempts} attempts, {len(groups)} groups seen"

    # Both must hold: every recorded group is empty, and the marked grandchild
    # is dead wherever it is (one that called setsid() or setpgid() before the
    # kill is in no recorded group). Not kill(pid, 0) for the marked one: a
    # killed grandchild reparented to a PID 1 that does not reap stays a
    # signal-answering zombie (_process_state).
    survivors = {}
    for g in groups:
        for _ in range(50):
            live = _live_in_group(g)
            if not live:
                break
            time.sleep(0.1)
        else:
            survivors[g] = live
    for g in survivors:
        try:
            os.killpg(g, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    grandchild = int(marker.read_text(encoding="utf-8"))
    for _ in range(50):
        if _pid_is_dead(grandchild):
            break
        time.sleep(0.1)
    else:
        try:
            os.kill(grandchild, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        survivors["marked"] = [grandchild]
    if survivors:
        pytest.fail(f"processes outlived the timeout: {survivors} "
                    f"(of {len(groups)} attempts)")


def test_chat_smoke_asks_for_the_non_thinking_prompt_shape(monkeypatch, tmp_path):
    """The chat smoke measures answer-and-stop, not deliberation budget."""
    module = load_module()
    seen = {}

    class Proc:
        returncode = 0
        stdout = "4\n"
        stderr = ""

    def fake_run_group(cmd, timeout, **kw):
        seen["cmd"] = cmd
        return Proc()
    monkeypatch.setattr(module, "run_group", fake_run_group)
    r = module.run_chat(tmp_path / "runner", tmp_path / "m.gguf", {}, 10)
    assert r["status"] == "pass"
    assert "--no-think" in seen["cmd"]
    module.run_chat(tmp_path / "runner", tmp_path / "m.gguf", {"thinking": True}, 10)
    assert "--no-think" not in seen["cmd"]


def test_cpu_cuda_vram_refusal_is_not_executed_with_the_reason(monkeypatch, tmp_path):
    """A shared device that refused the load compared nothing. On 2026-09-04
    the Qwen3-30B-A3B row read "fail" because the MIG slice had 16.2 GB free
    against 19.3 GB requested by the CUDA side; the identity was never run."""
    module = load_module()

    class Proc:
        returncode = 1
        stdout = "[off] 'prompt one' -> ' answer'\nloading CUDA backend...\n"
        stderr = ("server exited during startup (rc=1): error: 19.3GB of VRAM "
                  "requested on GPU-399a, but only 16.2GB is available\n")

    monkeypatch.setattr(module, "run_group", lambda cmd, timeout, **kw: Proc())
    r = module.run_cpu_cuda(tmp_path / "runner", tmp_path / "m.gguf",
                            {"tokens": 128, "pins": {"RUNNER_MOE_EAGER": "1"}}, 60)
    assert r["status"] == "not_executed"
    assert r["reason"] == "insufficient_vram"
    assert "16.2GB" in r["detail"]


def test_chat_smoke_follows_a_cpu_only_matrix(monkeypatch, tmp_path):
    """--gpu off on the harness means the smoke runs on the CPU path even when
    the row pins "auto"; a pinned auto on a full shared device waited 300 s
    for VRAM and timed out without asking the question (2026-09-04)."""
    module = load_module()
    seen = {}

    class Proc:
        returncode = 0
        stdout = "4\n"
        stderr = ""

    monkeypatch.setattr(module, "run_group",
                        lambda cmd, timeout, **kw: seen.__setitem__("cmd", cmd) or Proc())
    r = module.run_chat(tmp_path / "runner", tmp_path / "m.gguf", {"gpu": "auto"}, 10,
                        gpu_mode="off")
    assert r["status"] == "pass" and r["gpu"] == "off"
    assert seen["cmd"][seen["cmd"].index("--gpu") + 1] == "off"
    assert "--wait-for-vram" not in seen["cmd"]
    module.run_chat(tmp_path / "runner", tmp_path / "m.gguf", {"gpu": "auto"}, 10)
    assert seen["cmd"][seen["cmd"].index("--gpu") + 1] == "auto"
    assert "--wait-for-vram" in seen["cmd"]


def test_python_children_get_a_utf8_console(monkeypatch, tmp_path):
    """A Windows pipe is cp1252 by default; the identity check died printing
    granite's greedy text on the Windows CUDA host (2026-09-22) and was recorded as a
    cpu_cuda fail that was never a CPU-vs-CUDA fact. Every python child the
    matrix spawns is told to speak UTF-8."""
    module = load_module()
    envs = []

    class Completed:
        returncode = 0
        stdout = "9/9 identical\n"
        stderr = ""

    def run(cmd, timeout, **kwargs):
        envs.append(kwargs.get("env"))
        return Completed()

    monkeypatch.setattr(module, "run_group", run)
    module.run_cpu_cuda(tmp_path / "runner", tmp_path / "m.gguf", {"tokens": 128}, 60)
    module.run_tool(tmp_path / "runner", tmp_path / "m.gguf",
                    {"scenario_matrix": "agent-torture"}, 60)
    assert len(envs) == 2
    for env in envs:
        assert env is not None
        assert env["PYTHONUTF8"] == "1"
        assert env["PYTHONIOENCODING"] == "utf-8"


def test_child_pipes_are_decoded_as_utf8(monkeypatch, tmp_path):
    """The children speak UTF-8 (above), but text=True decodes their pipes
    with the locale encoding, cp1252 on Windows: the 2026-10-29 Windows
    compat report stored runner's em dashes as mojibake. Every pipe the
    matrix reads is decoded as UTF-8, on every platform."""
    module = load_module()
    seen = []

    class Proc:
        pid = 1
        returncode = 0

        def __init__(self, cmd, **kwargs):
            seen.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def communicate(self, stdin_text=None, timeout=None):
            return "", "gemma4: E-series \u2014 verified\n"

    monkeypatch.setattr(module.subprocess, "Popen", Proc)
    proc = module.run_group(["runner"], 5, capture_output=True, text=True)
    assert proc.stderr == "gemma4: E-series \u2014 verified\n"
    assert seen[0]["encoding"] == "utf-8" and seen[0]["errors"] == "replace"

    def run(cmd, **kwargs):
        seen.append(kwargs)
        return type("C", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(module.subprocess, "run", run)
    module.command_version(tmp_path / "runner")
    module.run_command([str(tmp_path / "runner")], 5)
    module.run_load(tmp_path / "runner", tmp_path / "m.gguf", "off", 5)
    assert len(seen) == 4
    for kwargs in seen[1:]:
        assert kwargs["encoding"] == "utf-8" and kwargs["errors"] == "replace"


def test_reports_carry_no_machine_paths(tmp_path):
    """R6.2.x: every string of a report is rewritten relative to the models
    root, the repository, the output directory or the home directory, so a
    committed report names files, not the machine that read them."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "cm", Path(__file__).resolve().parents[1] / "scripts/compat_matrix.py")
    cm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cm)
    home = Path.home()
    models = tmp_path / "shelf"
    report = {"load": {"stderr_tail": f"loaded {models}/m.gguf | llama"},
              "report": str(cm.ROOT / "docs/compat-reports/cpu_cuda/m.json"),
              "note": f"cache in {home}/.cache/x", "plain": "no paths here",
              # a Windows host writes the part below the root with
              # backslashes; the report names it with forward slashes
              "winsep": f"{models}\\cpu_cuda\\m.json"}
    out = cm.scrub_paths(report, [models, cm.ROOT, None, home])
    text = repr(out)
    assert str(models) not in text and str(cm.ROOT) not in text
    assert str(home) not in text
    assert out["load"]["stderr_tail"] == "loaded m.gguf | llama"
    assert out["report"] == "docs/compat-reports/cpu_cuda/m.json"
    assert out["note"] == "cache in ~/.cache/x"
    assert out["winsep"] == "cpu_cuda/m.json"
    assert out["plain"] == "no paths here"


def _linked_model(module, tmp_path, monkeypatch):
    """A worktree whose models/ is a link to a folder under the home directory,
    run as the release checklist runs it, with --models-root at the worktree:
    the file resolves out of every root but the home."""
    home = tmp_path / "home"
    shelf = home / "AI_projects" / "main" / "models"
    shelf.mkdir(parents=True)
    model = shelf / "m.gguf"
    model.write_bytes(b"GGUF")
    tree = tmp_path / "worktree"
    tree.mkdir()
    try:
        (tree / "models").symlink_to(shelf, target_is_directory=True)
    except OSError as e:
        # R6.150: an account without the right to make links (Windows without Developer Mode or the
        # privilege; CI's Windows jobs have it, so these still run there) skips, as test_cached's link
        # test does; any other failure is a failure
        if os.name == "nt" and getattr(e, "winerror", None) == 1314:   # ERROR_PRIVILEGE_NOT_HELD
            pytest.skip("this account cannot create symlinks")
        raise
    monkeypatch.setattr(module.Path, "home", classmethod(lambda cls: home.resolve()))
    monkeypatch.setattr(module, "ROOT", tree)
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"schema_version": "xyntetik.runner.model-compat.v1", "models": [{
        "id": "m", "architecture": "llama", "family": "Llama", "file": "models/m.gguf",
        "sha256": hashlib.sha256(b"GGUF").hexdigest(), "tokenizer_reference": "m/m",
        "checks": ["load", "cpu_cuda"], "check_params": {"cpu_cuda": {"tokens": 1}}}]}), encoding="utf-8")
    return manifest, tree


def test_a_model_reached_through_a_link_is_recorded_as_models_and_its_name(monkeypatch, tmp_path):
    """R6.14: the report's stderr_tail held `loaded ~/AI_projects/.../models/m.gguf`."""
    module = load_module()
    manifest, models = _linked_model(module, tmp_path, monkeypatch)
    monkeypatch.setattr(module, "run_load", lambda runner, model, gpu, timeout: {
        "status": "pass", "stderr_tail": f"loaded {model} | llama"})
    out = tmp_path / "out" / "report.json"
    module.main(["--manifest", str(manifest), "--models-root", str(models), "--runner", str(_executable(tmp_path / "runner", "exit 0\n")),
                 "--verify-files", "--load", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["models"][0]["checks"]["load"]["stderr_tail"] == "loaded models/m.gguf | llama"


def test_a_report_a_check_wrote_beside_the_ledger_is_scrubbed_too(monkeypatch, tmp_path):
    """cpu_cuda_check.py and run_tool write their own files, which the ledger's
    scrub never saw: committed ones name the model under a home tree."""
    module = load_module()
    manifest, models = _linked_model(module, tmp_path, monkeypatch)

    def fake_cpu_cuda(runner, model, params, timeout, report_dir=None, model_id=None):
        path = Path(report_dir) / "cpu_cuda" / f"{model_id}.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"model": str(model), "tokens": 128}), encoding="utf-8")
        return {"status": "pass", "report": str(path)}
    monkeypatch.setattr(module, "run_cpu_cuda", fake_cpu_cuda)
    monkeypatch.setattr(module, "run_load", lambda *a: {"status": "pass"})
    out = tmp_path / "out" / "report.json"
    module.main(["--manifest", str(manifest), "--models-root", str(models), "--runner", str(_executable(tmp_path / "runner", "exit 0\n")),
                 "--verify-files", "--execute-checks", "--out", str(out)])
    written = json.loads((tmp_path / "out" / "cpu_cuda" / "m.json").read_text(encoding="utf-8"))
    assert written == {"model": "models/m.gguf", "tokens": 128}


def test_a_report_a_check_left_broken_does_not_lose_the_ledger(monkeypatch, tmp_path):
    module = load_module()
    manifest, models = _linked_model(module, tmp_path, monkeypatch)

    def fake_cpu_cuda(runner, model, params, timeout, report_dir=None, model_id=None):
        path = Path(report_dir) / "cpu_cuda" / f"{model_id}.json"
        path.parent.mkdir(parents=True)
        path.write_text("{ not json", encoding="utf-8")
        return {"status": "pass", "report": str(path)}
    monkeypatch.setattr(module, "run_cpu_cuda", fake_cpu_cuda)
    monkeypatch.setattr(module, "run_load", lambda *a: {"status": "pass"})
    out = tmp_path / "out" / "report.json"
    module.main(["--manifest", str(manifest), "--models-root", str(models), "--runner", str(_executable(tmp_path / "runner", "exit 0\n")),
                 "--verify-files", "--execute-checks", "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["models"][0]["id"] == "m"


def test_the_vocabulary_comparison_gates_only_where_a_row_declares_its_count(monkeypatch, tmp_path):
    """difftok --vocab compares over the publisher's whole vocabulary. A row
    that declares expect_vocab_divergences gates on it; any other row reports
    the count. Without the tokenizer.json (no network) it was not run."""
    module = load_module()
    calls = []

    def fake(command, timeout):
        calls.append(command)
        rc = 0 if "--report-only" in command or command[-1] == "86" else 1
        return {"status": "pass" if rc == 0 else "fail", "returncode": rc,
                "stdout_tail": "vocabulary: 126638 entries compared\n86/126638 strings differ\n"}
    monkeypatch.setattr(module, "run_command", fake)
    reported = module.run_tokenizer_vocab(tmp_path / "m.gguf", "org/m", "a" * 40, 60)
    assert reported == {"gated": False, "expect": None, "differ": 86, "of": 126638, "status": "pass"}
    assert "--report-only" in calls[-1] and calls[-1][calls[-1].index("--ref-revision") + 1] == "a" * 40
    assert module.run_tokenizer_vocab(tmp_path / "m.gguf", "org/m", None, 60, 86)["status"] == "pass"
    assert module.run_tokenizer_vocab(tmp_path / "m.gguf", "org/m", None, 60, 0)["status"] == "fail"
    monkeypatch.setattr(module, "run_command", lambda c, t: {
        "status": "fail", "returncode": 1, "stdout_tail": "", "stderr_tail": "Repository Not Found"})
    gone = module.run_tokenizer_vocab(tmp_path / "m.gguf", "org/m", None, 60, 0)
    assert gone["status"] == "not_executed" and gone["reason"] == "tokenizer_reference_unavailable"


def casefold_collisions(paths):
    """Groups of distinct paths that name one file on a case-insensitive file system."""
    groups = {}
    for p in paths:
        groups.setdefault(p.casefold(), set()).add(p)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def test_no_two_manifest_paths_are_one_file_on_a_case_insensitive_file_system():
    """macOS (by default) and Windows fold case in file names, so two entries whose
    paths differ only in case would share one file there, and the second download
    would overwrite the first. Qwen's qwen2.5-1.5b-instruct-q8_0.gguf and bartowski's
    Qwen2.5-1.5B-Instruct-Q8_0.gguf were the first such pair (R4.39.2)."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert casefold_collisions([m["file"] for m in manifest["models"]]) == []


@pytest.mark.parametrize("status,complete", [("pass_margin_qualified", True), ("fail", False)])
def test_completeness_counts_the_passing_statuses_cpu_cuda_check_defines(monkeypatch, tmp_path, status, complete):
    """A model is complete when every declared check passed, and `pass_margin_qualified` is a passing status:
    cpu_cuda_check.py exits 0 on it and certify-envelope.py gates it as a pass (owner-ratified 2026-08-20;
    dense models since 2026-10-02). The matrix counted only "pass", so a run whose every check passed read
    incomplete (R4.50.6.1, the 7B Think row: 8 of 9 exact and one near tie in the band). A failing check
    still leaves it incomplete."""
    module = load_module()
    monkeypatch.setattr(module, "run_cpu_cuda",
                        lambda runner, model, params, timeout, report_dir=None, model_id=None: {"status": status})
    model = tmp_path / "m.gguf"
    model.write_bytes(b"fixture model")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "xyntetik.runner.model-compat.v2",
        "models": [{
            "id": "m", "architecture": "llama", "file": str(model),
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "checks": ["cpu_cuda"],
            "check_params": {"cpu_cuda": {"tokens": 128, "pins": {"X": "1"}, "min_prompt_tokens": 24}},
        }],
    }), encoding="utf-8")
    out = tmp_path / "report.json"
    rc = module.main(["--manifest", str(manifest), "--models-root", str(tmp_path), "--runner", str(tmp_path / "runner"),
                      "--verify-files", "--execute-checks", "--require-complete", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["models"][0]["checks"]["cpu_cuda"]["status"] == status
    assert (report["models"][0]["complete"], report["complete"], rc == 0) == (complete, complete, complete), (rc, report)
