"""RUNNER_QWEN4_METAL_CPU_ORDER on the Qwen4 products route, on make-test-qwen4exp.py's toys.

The route's products run on Metal in the order the CPU takes for the same call (model.c mv_cpu_order, mv_rows' own
choice): the native dot for a call that is not a prefill pass and is narrow or exact, the dequantize-then-f32 order
otherwise. =check (test-only) computes every product the CPU's way too and compares the two bit for bit, so these
tests hold the order at the call sites themselves: solo --score (one row a forward, not a prefill pass: native,
one column each), chunked --score (RUNNER_SCORE_CHUNKED=1: the batched keep forward is a prefill pass, and its
separate one-row step is not), expert slices included. On the text-export layout, which takes the route unforced,
and on the plain (Flash Next) layout, which asks for it (RUNNER_QWEN4_METAL=1). The default is unchanged without
the switch, and a type no CPU-order kernel holds fails the run by name: no product is computed another way.
"""
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 15,
    reason="the Qwen4 Metal library requires macOS 15 or later",
)
PROMPT = "hello world one two three four five six seven eight nine ten hello world"
ALLOW = {"RUNNER_ALLOW_UNVERIFIED_QWEN4": "1"}   # the toys' geometry is not a checked one
LINE = re.compile(r"^qwen4 cpu-order: type=(\S+) order=(native|batched) products=(\d+) experts=(\d+) columns=(\d+) "
                  r"checked=(\d+) differing=(\d+) max_abs=(\S+)$", re.M)
TOTAL = re.compile(r"^qwen4 cpu-order: total products=(\d+) checked=(\d+) differing=(\d+)$", re.M)
# =1 compared nothing, so its lines say what ran and nothing about agreement
PLAIN = re.compile(r"^qwen4 cpu-order: type=(\S+) order=(native|batched) products=(\d+) experts=(\d+) columns=(\d+)$",
                   re.M)
VERDICT = re.compile(r"^qwen4 cpu-order check: (ok|FAILED): .*$", re.M)


def _make(path, **env):
    subprocess.run([sys.executable, ROOT / "scripts/make-test-qwen4exp.py", str(path)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, env=dict(os.environ, **env))
    return path


@pytest.fixture(scope="module")
def toys(tmp_path_factory, runner_bin):
    d = tmp_path_factory.mktemp("cpu-order")
    fused = {"QWEN4EXP_TEST_FUSED": "1", "QWEN4EXP_TEST_TOPK": "8"}
    out = {"export": _make(d / "export.gguf", **fused),
           "flash": _make(d / "flash.gguf"),
           "bf16": _make(d / "bf16.gguf", QWEN4EXP_TEST_HC_BF16="1", **fused)}
    # quantized: a 256-wide export requantized by the runner, each K-quant and codebook kernel family in both orders
    wide = _make(d / "wide.gguf", QWEN4EXP_TEST_EMBD="256", QWEN4EXP_TEST_FF_EXP="256", **fused)
    for q in ("q4_k", "iq3_xxs"):
        out[q] = d / f"wide-{q}.gguf"
        subprocess.run([str(runner_bin), "-m", str(wide), "--quantize", str(out[q]), "--quant", q], check=True,
                       cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, **ALLOW))
    return out


def _score(runner_bin, model, chunked=False, metal=True, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("RUNNER_")}
    e.update(ALLOW)
    if chunked:
        e["RUNNER_SCORE_CHUNKED"] = "1"
    e.update(env)
    cmd = [str(runner_bin), "-m", str(model), "--score", "-p", PROMPT, "-c", "256", "-t", "2", "-b", "16"]
    if not metal:
        cmd += ["--gpu", "off"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600, env=e)
    route = next((json.loads(line[len("score: route "):]) for line in p.stderr.splitlines()
                  if line.startswith("score: route ")), None)
    return p, route


def _orders(err):
    out = {}
    for m in LINE.finditer(err):
        t, o, products, experts, cols, checked, differing, worst = m.groups()
        s = out.setdefault(o, {"products": 0, "experts": 0, "columns": 0, "checked": 0, "differing": 0, "types": set()})
        s["products"] += int(products); s["experts"] += int(experts); s["columns"] += int(cols)
        s["checked"] += int(checked); s["differing"] += int(differing); s["types"].add(t)
    return out


def test_without_the_switch_the_route_is_unchanged(runner_bin, toys):
    # the text export takes the route unforced; no product reports a CPU order, and an explicit 0 is the same run
    p, route = _score(runner_bin, toys["export"])
    assert p.returncode == 0, p.stderr[-2000:]
    assert "qwen4 cpu-order" not in p.stderr
    assert route and route["kernels"]["metal_projections"] > 0 and route["kernels"]["host_projections"] == 0, route
    q, _ = _score(runner_bin, toys["export"], RUNNER_QWEN4_METAL_CPU_ORDER="0")
    assert q.returncode == 0 and "qwen4 cpu-order" not in q.stderr
    assert json.loads(q.stdout) == json.loads(p.stdout)


@pytest.mark.parametrize("layout,force", [("export", {}), ("flash", {"RUNNER_QWEN4_METAL": "1"}), ("q4_k", {}),
                                          ("iq3_xxs", {})])
@pytest.mark.parametrize("chunked", [False, True], ids=["solo", "chunked"])
def test_every_product_is_the_cpus_own_at_its_call_site(runner_bin, toys, layout, force, chunked):
    p, route = _score(runner_bin, toys[layout], chunked=chunked, RUNNER_QWEN4_METAL_CPU_ORDER="check", **force)
    assert p.returncode == 0, p.stderr[-2000:]
    total = TOTAL.search(p.stderr)
    assert total, p.stderr[-2000:]
    products, checked, differing = map(int, total.groups())
    assert products > 0 and checked == products and differing == 0, p.stderr[-3000:]
    assert [m.group(1) for m in VERDICT.finditer(p.stderr)] == ["ok"] and "MISMATCH" not in p.stderr
    orders = _orders(p.stderr)
    # where the CPU takes each order: solo is never a prefill pass, one column a call; chunked runs its window as a
    # prefill pass and its separate one-row step natively
    if chunked:
        assert orders.get("batched", {}).get("products", 0) > 0, orders
        assert orders.get("native", {}).get("products", 0) > 0, orders
    else:
        assert "batched" not in orders, orders
        assert orders["native"]["columns"] == orders["native"]["products"], orders
    # the expert slices are among the products compared
    assert sum(o["experts"] for o in orders.values()) > 0, orders
    if layout in ("q4_k", "iq3_xxs"):
        assert all(layout.upper() in o["types"] for o in orders.values()), orders
    assert route and route["kernels"]["host_projections"] == 0, route


def test_the_plain_mode_reports_what_ran_and_claims_no_agreement(runner_bin, toys):
    p, route = _score(runner_bin, toys["export"], chunked=True, RUNNER_QWEN4_METAL_CPU_ORDER="1")
    assert p.returncode == 0, p.stderr[-2000:]
    assert PLAIN.search(p.stderr) and not LINE.search(p.stderr), p.stderr[-2000:]
    assert "checked=" not in p.stderr and "differing=" not in p.stderr and not VERDICT.search(p.stderr)
    assert re.search(r"^qwen4 cpu-order: total products=\d+$", p.stderr, re.M)


def test_a_difference_is_reported_as_a_mismatch(runner_bin, toys):
    # The injected discrepancy must fail the forward as well as print a verdict.
    p, _ = _score(runner_bin, toys["export"], chunked=True, RUNNER_QWEN4_METAL_CPU_ORDER="check",
                  RUNNER_TEST_QWEN4_CPU_ORDER_PERTURB="5")
    assert p.returncode != 0, p.stderr[-2000:]
    assert re.search(r"^qwen4 cpu-order check: MISMATCH \S+ \(\S+, (native|batched) order, \d+ columns\): 1 values "
                     r"differ, first column 0 row 0: Metal \S+, CPU \S+$", p.stderr, re.M), p.stderr[-2000:]
    assert [m.group(1) for m in VERDICT.finditer(p.stderr)] == ["FAILED"], p.stderr[-2000:]
    total = TOTAL.search(p.stderr)
    assert total and int(total.group(3)) == 1, p.stderr[-2000:]
    assert "error:" in p.stderr


def test_a_type_without_a_cpu_order_kernel_fails_the_run_by_name(runner_bin, toys):
    hide = {"RUNNER_METAL_INIT_INJECT_FAILURE": "no-kernel:BF16"}
    # the default route sends the hidden type's products to the host and counts them there
    p, route = _score(runner_bin, toys["bf16"], **hide)
    assert p.returncode == 0 and route and route["kernels"]["host_projections"] > 0, (p.stderr[-1500:], route)
    # the CPU order computes no product another way
    q, _ = _score(runner_bin, toys["bf16"], RUNNER_QWEN4_METAL_CPU_ORDER="1", **hide)
    assert q.returncode != 0, q.stderr[-1500:]
    assert re.search(r"error: Qwen4 Metal CPU-order product of \S+: no (native|batched) kernel for BF16", q.stderr), \
        q.stderr[-1500:]


def test_bad_order_switches_reject_the_run(runner_bin, toys):
    mode = "RUNNER_QWEN4_METAL_CPU_ORDER"
    perturb = "RUNNER_TEST_QWEN4_CPU_ORDER_PERTURB"
    for value in ("yes", "check ", "2", "-1"):
        p, _ = _score(runner_bin, toys["export"], **{mode: value})
        assert p.returncode != 0 and mode in p.stderr, (value, p.stderr[-500:])
    for value in ("1x", "-1", "0", " 2", "+3", "18446744073709551616"):
        p, _ = _score(runner_bin, toys["export"], **{mode: "check", perturb: value})
        assert p.returncode != 0 and perturb in p.stderr, (value, p.stderr[-500:])
