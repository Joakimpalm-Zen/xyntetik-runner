"""The Qwen4 Metal inference gate on generated fixtures."""

import json
import os
import platform
import re
import sys

import pytest

from test_qwen4_qsa import ROOT, TEXT, make, run, sparse  # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the Qwen4 Metal library requires macOS 15 or later",
)


@pytest.fixture(autouse=True)
def clear_metal_override(monkeypatch):
    monkeypatch.delenv("RUNNER_QWEN4_METAL", raising=False)


@pytest.mark.parametrize("kv", ["f16", "f32"])
def test_metal_qwen4_projections_keep_sparse_score_and_draft(runner_bin, tmp_path, kv):
    model = make(tmp_path / "metal-qwen4.gguf", QWEN4EXP_TEST_MTP="1")
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2", "--kv", kv)
    rc, cpu, err = run(runner_bin, model, *args, "--gpu", "off")
    assert rc == 0, err
    metal_env = dict(RUNNER_DEBUG_ROUTE=1)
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


@pytest.mark.parametrize("stage", ["workspace", "encoder", "command"])
def test_metal_qwen4_attention_failure_aborts_score(runner_bin, sparse, stage):
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2")
    rc, out, err = run(runner_bin, sparse, *args, RUNNER_TEST_METAL_QWEN4_ATTN_FAILURE=stage)
    assert "Metal attention and" in err, err
    assert rc != 0 and json.loads(out)["logprobs"] == [], (rc, out, err)
    assert f"Qwen4 Metal attention failed at {stage}" in err, err


def test_metal_qwen4_fit_charges_private_workspace_for_each_slot(runner_bin, sparse):
    args = ("--info", "fit", "--format", "json", "-c", "128", "-b", "8", "-t", "2")
    env = dict(RUNNER_DEBUG_VRAM=1)
    rc, out, err = run(runner_bin, sparse, *args, "--gpu", "off", **env)
    assert rc == 0, err
    cpu = json.loads(out)
    assert "qwen4_metal_workspace_bytes" not in cpu["estimate"]
    rc, out, err = run(runner_bin, sparse, *args, "--gpu", "auto", **env)
    assert rc == 0, err
    metal = json.loads(out)
    assert cpu["verdict"]["plan"] == "host" and cpu["plans"]["device"] is None
    assert metal["verdict"]["plan"] == "device"
    dev = metal["plans"]["device"]
    placement = dev["placement"]
    assert placement["backend"] == "metal" and placement["memory"] == "unified"
    assert placement["mode"] == "mixed" and placement["device"] == metal["machine"]["gpu"]
    assert dev["required_host_bytes"] == metal["plans"]["host"]["required_host_bytes"]
    assert placement["per_kv_format"] is None  # projections, not a trunk split
    single = metal["estimate"]["qwen4_metal_workspace_bytes"]
    assert (metal["plans"]["host"]["required_host_bytes"] -
            cpu["plans"]["host"]["required_host_bytes"]) == single
    # The score tile alone needs 8 rows x 128 keys x 4 query heads x f32.
    assert single >= 8 * 128 * 4 * 4
    rc, out, err = run(runner_bin, sparse, *args, "--gpu", "auto", "--parallel", "3", **env)
    assert rc == 0, err
    assert json.loads(out)["estimate"]["qwen4_metal_workspace_bytes"] == 3 * single
    rc, _, err = run(runner_bin, sparse, "--score", "-p", TEXT[:46],
                     "-c", "128", "-b", "8", "-t", "2", **env)
    assert rc == 0 and f"Qwen4 Metal workspace: {single} bytes per slot" in err, err


def test_metal_qwen4_server_reports_its_expert_route(runner_bin, sparse, tmp_path):
    sys.path.insert(0, str(ROOT / "tests" / "conformance"))
    from harness import RunnerServer

    cpu_note = "its experts are running on the CPU"
    env = dict(os.environ, RUNNER_ALLOW_UNVERIFIED_QWEN4="1")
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


@pytest.mark.parametrize("control", ["disabled", "startup-failure"])
def test_metal_qwen4_auto_can_use_cpu(runner_bin, sparse, control):
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2")
    rc, cpu, err = run(runner_bin, sparse, *args, "--gpu", "off")
    assert rc == 0, err
    env = ({"RUNNER_QWEN4_METAL": "0"} if control == "disabled"
           else {"RUNNER_METAL_INIT_INJECT_FAILURE": "device"})
    rc, out, err = run(runner_bin, sparse, *args, "--gpu", "auto", **env)
    assert rc == 0, err
    actual, expected = json.loads(out), json.loads(cpu)
    assert actual["tokens"] == expected["tokens"]
    assert actual["logprobs"] == expected["logprobs"]
    assert "Qwen4 Metal projections active" not in err, err
    if control == "startup-failure":
        assert "Qwen4 Metal projections could not start; using CPU" in err, err


@pytest.mark.parametrize("case,extra,env,host", [
    ("everything on the device", (), {}, False),
    ("experts kept on the host", ("--cpu-moe",), {}, True),
    ("a type without its kernel", (), {"RUNNER_METAL_INIT_INJECT_FAILURE": "no-kernel:F32"}, True),
])
def test_metal_qwen4_counts_its_host_share(runner_bin, sparse, case, extra, env, host):
    """The route record counts the host's share beside Metal's dispatches: a product the route declined
    (host_projections) and an attention call it declined (host_qwen4_attention), zero where the device ran all."""
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2", *extra)
    rc, out, err = run(runner_bin, sparse, *args, **env)
    assert rc == 0 and "Qwen4 Metal projections active" in err, err
    prefix = "score: route "
    route = json.loads(next(line[len(prefix):] for line in err.splitlines() if line.startswith(prefix)))
    kernels = route["kernels"]
    assert route["backend"] == "metal" and kernels["host_qwen4_attention"] == 0, (case, kernels)
    assert (kernels["host_projections"] > 0) == host, (case, kernels)
    if not host:
        assert kernels["metal_projections"] > 0
        # Debugging one pass forces its attention onto the host while the other passes stay on Metal.
        rc, _, err = run(runner_bin, sparse, *args, RUNNER_DEBUG_ACT="1")
        assert rc == 0, err
        debug = json.loads(next(line[len(prefix):] for line in err.splitlines() if line.startswith(prefix)))["kernels"]
        assert 0 < debug["metal_qwen4_attention"] < kernels["metal_qwen4_attention"]
        assert debug["host_qwen4_attention"] > 0 and debug["host_projections"] == 0
    rc, cpu, err = run(runner_bin, sparse, *args, "--gpu", "off")
    assert rc == 0 and json.loads(cpu)["tokens"] == json.loads(out)["tokens"], err


@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_metal_qwen4_grouped_projections_match_unfused_and_cut_buffers(runner_bin, sparse, chunked):
    args = ("--score", "-p", TEXT, "-c", "256", "-b", "16", "-t", "2")
    base_env = {"RUNNER_GPU_FALLBACK": "fail", "RUNNER_TEST_METAL_PRODUCT_BUFFERS": "1"}
    if chunked:
        base_env["RUNNER_SCORE_CHUNKED"] = "1"
    pat = re.compile(r"test: metal product dispatches=(\d+) buffers=(\d+)")

    rc0, out0, err0 = run(runner_bin, sparse, *args, **base_env, RUNNER_MV_FUSE="0")
    rc1, out1, err1 = run(runner_bin, sparse, *args, **base_env, RUNNER_MV_FUSE="1")
    assert rc0 == 0 and rc1 == 0, (rc0, err0, rc1, err1)
    assert out1 == out0, "grouped Qwen4 Metal projections must be byte-identical to unfused"
    data = json.loads(out1)
    assert len(data["logprobs"]) > 8

    m0, m1 = pat.search(err0), pat.search(err1)
    assert m0 and m1, (err0, err1)
    disp0, bufs0 = int(m0.group(1)), int(m0.group(2))
    disp1, bufs1 = int(m1.group(1)), int(m1.group(2))
    assert disp1 > 0 and bufs1 < bufs0, (disp0, bufs0, disp1, bufs1)
    if chunked:
        assert disp1 <= disp0, (disp0, disp1)
    else:
        assert disp1 == disp0, (disp0, disp1)


@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_metal_qwen4_grouped_projection_failure_aborts_score(runner_bin, sparse, chunked):
    args = ("--score", "-p", TEXT[:46], "-c", "128", "-b", "8", "-t", "2")
    env = {"RUNNER_MV_FUSE": "1", "RUNNER_METAL_INJECT_FAILURE": "always"}
    if chunked:
        env["RUNNER_SCORE_CHUNKED"] = "1"
    rc, out, err = run(runner_bin, sparse, *args, **env)
    assert "Qwen4 Metal projections active" in err, err
    assert rc != 0 and json.loads(out)["logprobs"] == [], (rc, out, err)
