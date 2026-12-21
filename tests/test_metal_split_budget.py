"""A Metal partial split is priced against the whole machine (R3.67).

On unified memory the device's share is not the only thing that must stay resident. Metal allocates
the KV cache for the whole context and every layer up front, and it stays resident, beside the
wrapped weight prefix, the scratch, and the CPU layers' weights the host streams every token. The
split check counted the weights against available RAM and guessed the rest as an eighth of it, so on
an 8 GB Mac Phi-3.5-mini at -c 8192 took a split that ran at 0.09 to 0.5 tok/s and swapped, where the
CPU alone ran at 7 to 8 tok/s (its KV is paged in only as it is used). A split is now taken only when
the weights, the KV the load maps and the scratch fit in the RAM available; otherwise the load stays on
the CPU and says why. Since R3.68 the KV a load maps is its first step of rows (the rest grows with the
context, each grow checking the RAM again), so the fixture's refusal needs less RAM than its weights.

RUNNER_TEST_METAL_WORKING_SET_MB and RUNNER_TEST_RAM_AVAILABLE_MB stand in for the device's working set
and the machine's available RAM in the split decision only, so a small fixture meets both limits. A
seam says so on stderr at every load it changes, and only lowers a limit: a value above the measured
one keeps the measured one and says that.
"""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _metal_or_skip(runner_bin):
    caps = json.loads(subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE,
                                     timeout=60).stdout)
    if (caps.get("gpu") or {}).get("backend") != "metal":
        pytest.skip("the Metal backend's split budget")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    # 8 layers, 57 MB of weights; at -c 32768 its f16 KV is 0.12 GiB, twice the weights
    p = tmp_path_factory.mktemp("splitbudget") / "wide8.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-model.py", "--wide", "--n-ff", "2048",
                    "--layers", "8", str(p)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return p


def _load(runner_bin, model, ram_mb, ws_mb=560):
    env = dict(os.environ, RUNNER_TEST_METAL_WORKING_SET_MB=str(ws_mb), RUNNER_TEST_RAM_AVAILABLE_MB=str(ram_mb))
    p = subprocess.run([str(runner_bin), "-m", str(model), "--bench-json", "-n", "2", "-c", "32768"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    return json.loads(p.stdout)["gpu_layers"], p.stderr


def test_a_split_that_does_not_fit_in_ram_stays_on_the_cpu(runner_bin, model):
    """40 MiB available: the weights the split holds (about 55 MB), the first step's KV and the margin
    do not fit. At a 560 MiB working set the fixture needs a split: 6 of 8 layers fit."""
    _metal_or_skip(runner_bin)
    layers, err = _load(runner_bin, model, 40)
    assert layers == 0, err[-800:]
    assert "of KV for its first 256 rows" in err, err[-800:]


def test_a_split_that_fits_in_ram_is_still_taken(runner_bin, model):
    """The control: with RAM for all of it, the working set still decides and the split is taken."""
    _metal_or_skip(runner_bin)
    layers, err = _load(runner_bin, model, 400)
    assert 0 < layers < 8, err[-800:]


def test_a_seam_says_so_and_never_raises_a_limit(runner_bin, model):
    """codex's read of PR F: both seams were silent and could only loosen a real check (an inherited
    RUNNER_TEST_RAM_AVAILABLE_MB=1048576 bypassed the RAM check). Each now names itself and the
    measured value it stands in for, and a value above the measured one is not used."""
    _metal_or_skip(runner_bin)
    _, err = _load(runner_bin, model, 40)
    assert "test seam: RUNNER_TEST_METAL_WORKING_SET_MB=560 in place of the measured" in err, err[-800:]
    assert "test seam: RUNNER_TEST_RAM_AVAILABLE_MB=40 in place of the measured" in err, err[-800:]
    layers, err = _load(runner_bin, model, 1048576)
    assert "test seam: RUNNER_TEST_RAM_AVAILABLE_MB=1048576 is above the measured" in err, err[-800:]
    _, err = _load(runner_bin, model, 400, ws_mb=1048576)
    assert "test seam: RUNNER_TEST_METAL_WORKING_SET_MB=1048576 is above the measured" in err, err[-800:]


@pytest.mark.parametrize("ram_mb,ws_mb", [(40, 560), (400, 560), (400, 1024)])
def test_fit_uses_the_same_unified_placement_as_load(runner_bin, model, ram_mb, ws_mb):
    _metal_or_skip(runner_bin)
    layers, _ = _load(runner_bin, model, ram_mb, ws_mb)
    env = dict(os.environ, RUNNER_TEST_METAL_WORKING_SET_MB=str(ws_mb), RUNNER_TEST_RAM_AVAILABLE_MB=str(ram_mb))
    args = [str(runner_bin), "-m", str(model), "--info", "fit", "-c", "32768"]
    fit = json.loads(subprocess.check_output([*args, "--format", "json"], env=env, timeout=60))
    if ram_mb == 40:
        assert layers == 0 and fit["verdict"]["plan"] == "host"
        assert any(n["code"] == "runs_on_cpu" for n in fit["notes"])
        return
    assert fit["verdict"]["plan"] == "device"
    plan = fit["plans"]["device"]
    place = plan["placement"]
    assert place["backend"] == "metal" and place["memory"] == "unified"
    assert place["mode"] == ("partial" if ws_mb == 560 else "full")
    assert place["budget_bytes"] == ws_mb << 20
    assert place["per_kv_format"]["f16"]["gpu_layers"] == layers > 0
    assert plan["required_host_bytes"] == fit["plans"]["host"]["required_host_bytes"]
    assert "Metal" in subprocess.check_output(args, env=env, timeout=60, text=True)
    off = json.loads(subprocess.check_output([*args, "--gpu", "off", "--format", "json"], env=env, timeout=60))
    assert off["verdict"]["plan"] == "host" and off["plans"]["device"] is None
