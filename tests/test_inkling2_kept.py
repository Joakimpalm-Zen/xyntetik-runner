"""R4.48.53.1: the device memory the Inkling CUDA route keeps free beyond every term its fit counts, on a CUDA host.

Linux keeps 256 MiB: its driver never moves a process's plain device allocations, so what the route holds once loaded
stays its own. Windows keeps 512 MiB: its driver can move a process's device memory to shared memory.
tests/test_inkling2_fast.c (p) pins both figures on every platform make test runs on. Here the three places a user
reads the figure print the one the build used, read from the build and never written into a string: --info fit's
`dev kept` line, the load line, and the sentence when nothing fits. The fit's own threshold moves with it: the whole
placement fits at exactly its terms with the kept figure, and one byte under it does not.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inkling2_tiny import _kvs, _tensors, _write  # noqa: E402

CTX = 512
# the figure by hand: 256 MiB and 512 MiB in bytes
KEPT = 268435456 if sys.platform.startswith("linux") else 536870912


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("ink2kept")
    return _write(d / "tiny.gguf", _kvs(), _tensors())


def _env(**extra):
    e = dict(os.environ, RUNNER_INKLING2_CUDA="1")
    e.pop("RUNNER_INKLING2_ROUTE", None)
    for k in ("RUNNER_INKLING2_CUDA_TEST_FREE", "RUNNER_INKLING2_CUDA_TEST_PLACEMENT",
              "RUNNER_INKLING2_CUDA_TEST_HOST_VIEWS", "RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV",
              "RUNNER_INKLING2_CUDA_TEST_STEP", "RUNNER_INKLING2_CUDA_TEST_NO_STEP",
              "RUNNER_TEST_GPU_OS_BUDGET"):
        e.pop(k, None)
    e.update({k: v for k, v in extra.items() if v is not None})
    return e


def _fit(runner_bin, model, free=None):
    out = subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                          "--info", "fit"], capture_output=True, encoding="utf-8", errors="replace",
                         env=_env(RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)), timeout=600).stdout
    if "CUDA route:" not in out:
        pytest.skip("no CUDA device here: the device fit is a CUDA host's")
    f = {}
    for k in ("dev weights", "dev small", "dev slots", "dev kept"):
        m = re.search(re.escape(k) + r"\s+[0-9.]+ GiB \((\d+) bytes", out)
        assert m, (k, out)
        f[k] = int(m.group(1))
    f["whole"] = "CUDA route: every weight on the device" in out
    m = re.search(r"; (\d+) expert stacks on the host by the ladder", out)
    f["ladder"] = int(m.group(1)) if m else 0
    return f, out


def _load(runner_bin, model, free=None):
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", "-c", str(CTX), "-b", "16", "--kv", "q8",
                           "-p", "hello", "-n", "1", "--temp", "0"], capture_output=True, encoding="utf-8",
                          errors="replace", env=_env(RUNNER_INKLING2_CUDA_TEST_FREE=None if free is None else str(free)),
                          timeout=600)


def test_info_fit_keeps_the_platforms_figure_and_its_threshold_moves_with_it(runner_bin, tiny):
    f, out = _fit(runner_bin, tiny)
    assert f["dev kept"] == KEPT, out
    assert re.search(r"dev kept\s+0\.25 GiB \(268435456 bytes" if KEPT == 268435456 else
                     r"dev kept\s+0\.50 GiB \(536870912 bytes", out), out
    assert f["whole"], out
    base = f["dev weights"] + f["dev small"] + f["dev slots"] + KEPT
    at, out_at = _fit(runner_bin, tiny, free=base)
    assert at["whole"] and at["ladder"] == 0, out_at
    under, out_under = _fit(runner_bin, tiny, free=base - 1)
    assert under["ladder"] == 1, out_under


def test_the_load_line_says_what_it_kept(runner_bin, tiny):
    r = _load(runner_bin, tiny)
    if "inkling2_loop: the weights on CUDA" not in r.stderr:
        pytest.skip("no CUDA device here")
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"inkling2_loop: the weights on CUDA .*; (\d+) MiB of the device kept free", r.stderr)
    assert m and int(m.group(1)) * 1048576 == KEPT, r.stderr[-2000:]


def test_the_sentence_when_nothing_fits_reads_the_figure(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)   # skips on a host with no CUDA device
    r = _load(runner_bin, tiny, free=1)
    assert r.returncode == 0, r.stderr[-2000:]
    m = re.search(r"do not fit the [0-9.]+ GB free on .* with ([0-9.]+) GB kept\), not with its expert stacks", r.stderr)
    assert m and m.group(1) == f"{KEPT / 1e9:.2f}", r.stderr[-2000:]
    assert "running on the CPU" in r.stderr, r.stderr[-2000:]


# ---- the owner's condition, on the tiny file: once loaded, the route asks the driver for nothing more ----
#
# L1: every device allocation the route asks for after the load is refused (TEST-ONLY
# RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL=1, armed at the first forward). A server of two slots then serves a prompt and
# its decode, a long generation on one slot with a request on the other beside it, and a rewind (a prompt sharing the
# first one's start): every answer equals the same run's without the refusal, byte for byte, and no allocation was
# asked for. Exercise both the test-enabled resident decode step with resident prompt and the per-product
# route, whose products check their buffers at every call.
# L3: every buffer check refused as an allocation (=2) on the per-product route: the request fails as a device
# failure, the server stays up and answers the next request (that slot then refuses as a device failure: the existing
# rule, tests/test_inkling2_device_fail.py), and the process never exits.

import json  # noqa: E402
import threading  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "conformance"))
from harness import RunnerServer  # noqa: E402

BASE = " ".join(["the quick brown fox jumps over the lazy dog"] * 4)   # byte tokens: 179 of them
PER_PRODUCT = {"RUNNER_INKLING2_CUDA_TEST_NO_PROMPT_DEV": "1"}
REFUSED = "TEST-ONLY: inkling2_loop: a device allocation of"


def _post(srv, body):
    req = urllib.request.Request(srv.base_url + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _answer(code, body):
    if code != 200:
        return (code, body.get("error", {}).get("code"))
    c = body["choices"][0]
    return (code, c["text"], c["finish_reason"], body["usage"]["completion_tokens"])


def _reuse(body):   # how the slot arrived at the prompt (MANUAL: runner_telemetry.prompt_reuse)
    return body.get("runner_telemetry", {}).get("prompt_reuse")


# the slot held a history and the prompt left it after its first token: the slot's rewind ran (whichever way its cache
# takes it: rows kept, or a ring or fold reset)
NOT_A_REWIND = (None, "none", "extended", "mismatch")


def _scenario(runner_bin, model, extra_env, log):
    out = {}
    with RunnerServer(str(runner_bin), str(model), ctx=CTX, parallel=2, env=_env(**extra_env), log_path=str(log),
                      extra_args=["--gpu", "auto", "-t", "2", "-b", "16", "--kv", "q8"]) as srv:
        code, a = _post(srv, {"prompt": BASE + " one", "max_tokens": 8, "temperature": 0})
        out["prompt and decode"] = _answer(code, a)
        long_res = {}
        th = threading.Thread(target=lambda: long_res.update(r=_post(srv, {"prompt": BASE + " two", "max_tokens": 200,
                                                                          "temperature": 0, "ignore_eos": True})))
        th.start()
        code, b = _post(srv, {"prompt": BASE + " three", "max_tokens": 8, "temperature": 0})
        th.join()
        out["the other slot"] = _answer(code, b)
        out["long generation"] = _answer(*long_res["r"])
        code, r = _post(srv, {"prompt": BASE + " four", "max_tokens": 8, "temperature": 0})
        out["rewind"] = _answer(code, r)
        out["rewind reuse"] = _reuse(r) if code == 200 else None
        with urllib.request.urlopen(srv.base_url + "/health", timeout=30) as h:
            out["health"] = h.status
        out["alive"] = srv.proc.poll() is None
    return out, Path(log).read_text(errors="replace")


def test_retired_no_step_switch_warns_once_across_slots(runner_bin, tiny, tmp_path):
    _fit(runner_bin, tiny)
    log = tmp_path / "retired-switch.log"
    with RunnerServer(str(runner_bin), str(tiny), ctx=CTX, parallel=2,
                      env=_env(RUNNER_INKLING2_CUDA_TEST_NO_STEP="1"), log_path=str(log),
                      extra_args=["--gpu", "auto", "-t", "2", "-b", "16", "--kv", "q8"]) as srv:
        code, body = _post(srv, {"prompt": BASE, "max_tokens": 4, "temperature": 0})
    assert code == 200, body
    output = log.read_text(errors="replace")
    assert "inkling2_loop: the weights on CUDA" in output, output
    warning = ("RUNNER_INKLING2_CUDA_TEST_NO_STEP=1 selects per-op decode; "
               "RUNNER_INKLING2_CUDA_TEST_STEP=0 is the current switch")
    assert output.count(warning) == 1, output


@pytest.mark.parametrize("route", ["default", "resident", "per-product"])
def test_after_the_load_the_route_asks_for_no_device_memory(runner_bin, tiny, tmp_path, route):
    _fit(runner_bin, tiny)   # skips on a host with no CUDA device
    extra = {
        "default": {},
        "resident": {"RUNNER_INKLING2_CUDA_TEST_STEP": "1"},
        "per-product": {**PER_PRODUCT, "RUNNER_INKLING2_CUDA_TEST_STEP": "0"},
    }[route]
    plain, log_p = _scenario(runner_bin, tiny, extra, tmp_path / "plain.log")
    refused, log_r = _scenario(runner_bin, tiny, {**extra, "RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL": "1"},
                               tmp_path / "refused.log")
    assert "inkling2_loop: the weights on CUDA" in log_p and "inkling2_loop: the weights on CUDA" in log_r, log_r[-2000:]
    assert all(v[0] == 200 for k, v in plain.items() if isinstance(v, tuple)), plain
    assert plain["long generation"][3] == 200 and plain["rewind reuse"] not in NOT_A_REWIND, plain
    assert REFUSED not in log_r, log_r[-3000:]
    assert refused == plain, (refused, plain)


def test_a_refused_allocation_after_the_load_fails_the_request_and_the_server_stays_up(runner_bin, tiny, tmp_path):
    _fit(runner_bin, tiny)
    log = tmp_path / "refuse-every.log"
    with RunnerServer(str(runner_bin), str(tiny), ctx=CTX, parallel=1, log_path=str(log),
                      env=_env(**PER_PRODUCT, RUNNER_INKLING2_CUDA_TEST_ALLOC_FAIL="2"),
                      extra_args=["--gpu", "auto", "-t", "2", "-b", "16", "--kv", "q8"]) as srv:
        code, first = _post(srv, {"prompt": BASE + " one", "max_tokens": 8, "temperature": 0})
        code2, second = _post(srv, {"prompt": BASE + " two", "max_tokens": 8, "temperature": 0})
        with urllib.request.urlopen(srv.base_url + "/health", timeout=30) as h:
            health = h.status
        alive = srv.proc.poll() is None
    text = log.read_text(errors="replace")
    assert REFUSED in text, text[-3000:]
    assert code == 500 and first["error"]["code"] == "device_failed", (code, first)
    assert code2 == 500 and second["error"]["code"] == "device_failed", (code2, second)
    assert health == 200 and alive, text[-3000:]


# ---- R6.139: --reserve vram=P caps this route's fit, as it caps the generic CUDA route's budget ----
#
# The generic loader caps its CUDA budget at P% of the device's total (model_gpu_budget). inkling2_loop binds before
# that code, and its own fit read the driver's free memory alone, so the flag was accepted and silently ignored. Now
# everything the fit counts (the weights, small tensors, slots, the kept figure and the buffers it reserved) stays
# within P% of the total: --info fit prints the reservation, and its threshold is exact. The anchor is the device's
# total as the driver reports it, P% of it by the flag's own definition (MANUAL: --reserve vram=P).
# --reserve's RAM budget and the context auto-fit stay the generic loader's: the run says so instead.

def _run(runner_bin, model, args):
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", *args], capture_output=True,
                          encoding="utf-8", errors="replace", env=_env(), timeout=600)


def _fit_reserve(runner_bin, model, pct):
    out = _run(runner_bin, model, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--reserve", f"vram={pct}",
                                   "--info", "fit"]).stdout
    m = re.search(r"dev reserve\s+[0-9.]+ GiB \((\d+) bytes: --reserve vram=(\d+), \d+% of the device's (\d+) bytes", out)
    assert m and int(m.group(2)) == pct, out
    b = re.search(r"dev buffers\s+[0-9.]+ GiB \((\d+) bytes", out)
    assert b, out
    return int(m.group(1)), int(m.group(3)), int(b.group(1)), "CUDA route: every weight on the device" in out, out


def test_reserve_vram_caps_the_fit_and_its_threshold_is_exact(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)   # skips on a host with no CUDA device
    cap, total, buffers, whole, out = _fit_reserve(runner_bin, tiny, 100)
    assert cap == total // 100 * 100 and whole, out
    need = f["dev weights"] + f["dev small"] + f["dev slots"] + KEPT + buffers
    p = -(-need // (total // 100))   # the smallest P whose share of the device holds every term the fit counts
    assert 1 <= p <= 100, (need, total)
    cap, _, _, whole, out = _fit_reserve(runner_bin, tiny, p)
    assert cap == total // 100 * p and whole, out
    if p > 1:
        _, _, _, whole, out = _fit_reserve(runner_bin, tiny, p - 1)
        assert not whole, out


def test_the_load_line_names_the_reservation(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)
    r = _run(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--reserve", "vram=100", "-p", "hello",
                                "-n", "1", "--temp", "0"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert re.search(r"inkling2_loop: the weights on CUDA .* MiB of the device kept free; within --reserve vram=100 "
                     r"\([0-9.]+ GB\)", r.stderr), r.stderr[-2000:]


def test_reserve_ram_and_the_context_auto_fit_say_they_do_not_apply(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)
    r = _run(runner_bin, tiny, ["-b", "16", "--reserve", "ram=50", "-p", "hello", "-n", "1", "--temp", "0"])
    assert r.returncode == 0, r.stderr[-2000:]
    assert "note: inkling2_loop: --reserve ram=50 does not apply to this architecture" in r.stderr, r.stderr[-2000:]
    assert re.search(r"note: inkling2_loop: the context is not auto-fit to --reserve; it is \d+ \(-c sets another\)",
                     r.stderr), r.stderr[-2000:]


# ---- R6.141: Inkling 2 CUDA placement and fit respect the OS video-memory budget ----
#
# On Windows (WDDM), the OS publishes a per-process video-memory budget that can sit below the driver's free view.
# RUNNER_TEST_GPU_OS_BUDGET="<budget_bytes>[,<usage_bytes>]" injects that OS budget on any CUDA host (naming itself
# on stderr and never raising a real OS budget). Both --info fit (text and JSON, where budget_bytes now reports the
# effective budget rather than the device total) and the real load place within os_budget - os_usage, report when
# the OS budget bound, and refuse CUDA placement with a reason when nothing fits.

def _run_env(runner_bin, model, args, **extra):
    return subprocess.run([str(runner_bin), "-m", str(model), "--gpu", "auto", *args], capture_output=True,
                          encoding="utf-8", errors="replace", env=_env(**extra), timeout=600)


def test_os_budget_seam_bounds_inkling2_fit_and_load(runner_bin, tiny):
    f, _ = _fit(runner_bin, tiny)   # skips on a host with no CUDA device
    base = f["dev weights"] + f["dev small"] + f["dev slots"] + KEPT

    # Baseline JSON fit: plans.device.placement.budget_bytes reports the effective budget, not the device total
    pj = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--info", "fit", "--format", "json"])
    assert pj.returncode == 0, pj.stderr
    obj = json.loads(pj.stdout)
    dev_d = obj["detail"]["inkling2_loop"]["device"]
    placement = obj["plans"]["device"]["placement"]
    assert placement["device"] and placement["device"] == obj["machine"]["gpu"]
    assert placement["memory"] == "discrete" and placement["backend"] == "cuda"
    assert obj["plans"]["device"]["placement"]["budget_bytes"] == dev_d["free_bytes"], obj
    assert dev_d["free_bytes"] < dev_d["total_bytes"], dev_d

    # 1) Exact threshold: os_budget - os_usage == base (with non-zero usage) -> fits whole and says OS budget bound
    usage = 128 << 20
    seam_at = f"{base + usage},{usage}"
    ft_at = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--info", "fit"],
                     RUNNER_TEST_GPU_OS_BUDGET=seam_at)
    assert ft_at.returncode == 0, ft_at.stdout + ft_at.stderr
    assert "test seam: RUNNER_TEST_GPU_OS_BUDGET=" in ft_at.stderr, ft_at.stderr
    assert "CUDA route: every weight on the device" in ft_at.stdout, ft_at.stdout
    assert f"dev os budget" in ft_at.stdout and f"({base} bytes:" in ft_at.stdout and "bounds the fit" in ft_at.stdout, ft_at.stdout
    assert "bounded by the OS video-memory budget" in ft_at.stdout, ft_at.stdout

    fj_at = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--info", "fit", "--format", "json"],
                     RUNNER_TEST_GPU_OS_BUDGET=seam_at)
    assert fj_at.returncode == 0, fj_at.stderr
    obj_at = json.loads(fj_at.stdout)
    assert obj_at["plans"]["device"]["placement"]["budget_bytes"] == base, obj_at
    assert obj_at["detail"]["inkling2_loop"]["device"]["os_budget_bytes"] == base + usage
    assert obj_at["detail"]["inkling2_loop"]["device"]["os_usage_bytes"] == usage
    assert obj_at["detail"]["inkling2_loop"]["device"]["os_budget_bound"] is True

    ld_at = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "-p", "hello", "-n", "1", "--temp", "0"],
                     RUNNER_TEST_GPU_OS_BUDGET=seam_at)
    assert ld_at.returncode == 0, ld_at.stderr[-2000:]
    assert "test seam: RUNNER_TEST_GPU_OS_BUDGET=" in ld_at.stderr, ld_at.stderr[-2000:]
    assert re.search(r"inkling2_loop: the weights on CUDA .*; bounded by OS video-memory budget", ld_at.stderr), \
        ld_at.stderr[-2000:]

    # 2) One byte below whole need: ladder moves 1 expert stack to the host within the OS budget
    seam_under = f"{base - 1 + usage},{usage}"
    ft_under = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--info", "fit"],
                        RUNNER_TEST_GPU_OS_BUDGET=seam_under)
    assert ft_under.returncode == 0, ft_under.stdout + ft_under.stderr
    assert "; 1 expert stacks on the host by the ladder" in ft_under.stdout, ft_under.stdout
    ld_under = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "-p", "hello", "-n", "1", "--temp", "0"],
                        RUNNER_TEST_GPU_OS_BUDGET=seam_under)
    assert ld_under.returncode == 0, ld_under.stderr[-2000:]
    assert "within the OS video-memory budget" in ld_under.stderr, ld_under.stderr[-2000:]
    assert re.search(r"inkling2_loop: the weights on CUDA .*; 1 expert stacks stay on the host by the ladder.*; bounded by OS video-memory budget",
                     ld_under.stderr), ld_under.stderr[-2000:]

    # 3) Exhausted OS budget (usage > budget): nothing fits -> fit fails and load refuses CUDA with OS budget reason
    seam_zero = f"{usage},{usage * 2}"
    ft_zero = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "--info", "fit"],
                       RUNNER_TEST_GPU_OS_BUDGET=seam_zero)
    assert ft_zero.returncode == 1, ft_zero.stdout + ft_zero.stderr
    assert "DOES NOT FIT" in ft_zero.stdout and "within the OS video-memory budget" in ft_zero.stdout, ft_zero.stdout
    ld_zero = _run_env(runner_bin, tiny, ["-c", str(CTX), "-b", "16", "--kv", "q8", "-p", "hello", "-n", "1", "--temp", "0"],
                       RUNNER_TEST_GPU_OS_BUDGET=seam_zero)
    assert ld_zero.returncode == 0, ld_zero.stderr[-2000:]
    assert "inkling2_loop: the weights on CUDA" not in ld_zero.stderr, ld_zero.stderr[-2000:]
    assert "within the OS video-memory budget" in ld_zero.stderr and "running on the CPU" in ld_zero.stderr, \
        ld_zero.stderr[-2000:]
