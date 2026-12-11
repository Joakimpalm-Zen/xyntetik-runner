"""--info fit names the cache format that puts every layer on the GPU (R3.63),
and a load with that format really holds them all.

A split costs speed even one layer short (the lab, a 31B dense model: 1.6x on
prompt reading and 1.26x on generation with 59 of 60 layers on the card), and
a compressed cache is often what the last layers lack. When the default f16
cache leaves layers on the CPU and a smaller format holds every layer, the
report adds a `full offload` line that names the first such format.

The fixture is a small llama-shaped model whose cache dominates (8 layers, a
512-wide KV row, run at -c 65536, about 1 GiB of f16 cache). --reserve-vram
squeezes the budget until f16 misses full offload and a smaller cache does
not. Needs a CUDA device; skips without. The arithmetic that picks the format
is held on every platform by tests/test_autofit.c.
"""
import json
import os
import re
import subprocess
import sys

import pytest

from conftest import ROOT

CTX = "65536"


def _cuda(runner_bin):
    caps = subprocess.run([str(runner_bin), "--caps"], cwd=ROOT, stdout=subprocess.PIPE, timeout=30)
    return (json.loads(caps.stdout.decode()).get("gpu") or {}).get("backend") == "cuda"


@pytest.fixture(scope="module")
def model(runner_bin, tmp_path_factory):
    if not _cuda(runner_bin):
        pytest.skip("needs a CUDA device")
    path = tmp_path_factory.mktemp("fitfull") / "cache-heavy.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-model.py", "--layers", "8",
                    "--heads", "8:8", "--head-dim", "64", str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return path


def _fit(runner_bin, model, extra):
    out = subprocess.run([str(runner_bin), "--info", "fit", "-m", str(model), "-c", CTX, "--kv-ring", "off",
                          *extra], cwd=ROOT, capture_output=True, timeout=120).stdout.decode()
    split = re.search(r"^\s+split\s+f16: (\d+) of (\d+) layers on the GPU", out, re.M)
    assert split, out
    hint = re.search(r"^\s+full offload\s+--kv (\S+) puts all (\d+) layers on the GPU at ctx (\d+); "
                     r"the default cache holds (\d+)\.", out, re.M)
    return int(split.group(1)), int(split.group(2)), hint, out


def _load_layers(runner_bin, model, extra):
    err = subprocess.run([str(runner_bin), "-m", str(model), "-p", "hi", "-n", "1", "--temp", "0", "-c", CTX,
                          "--kv-ring", "off", "-v", *extra], cwd=ROOT, capture_output=True,
                         timeout=300).stderr.decode(errors="replace")
    split = re.search(r"gpu-split: budget=\S+ fixed=\S+ G=(\d+)/(\d+)", err)
    assert split, err[-2000:]
    return int(split.group(1)), int(split.group(2))


@pytest.fixture(scope="module")
def case(runner_bin, model):
    """The first whole percent of the card at which f16 misses full offload and a smaller cache reaches it."""
    whole_at = None
    for pct in range(1, 101):
        g, n, hint, out = _fit(runner_bin, model, ["--reserve-vram", str(pct)])
        if hint:
            return pct, g, n, hint, out
        if g == n and whole_at is None:
            whole_at = pct
    pytest.skip(f"no whole percent of this card leaves f16 short and a smaller cache whole (f16 holds every layer "
                f"from --reserve-vram {whole_at})")


def test_the_line_names_a_format_and_the_split_it_replaces(case):
    pct, g, n, hint, out = case
    # the premise: this really is a split under the default cache
    assert 0 <= g < n, out
    fmt, all_layers, ctx, default_holds = hint.group(1), int(hint.group(2)), hint.group(3), int(hint.group(4))
    assert fmt in ("q8", "k8v4", "fp4") and all_layers == n and ctx == CTX and default_holds == g, out
    # it is the first format in the report's order that holds every layer
    per = dict(re.findall(r"--kv (\S+): (\d+) of \d+ layers on the GPU", out))
    first = next(k for k in ("q8", "k8v4", "fp4") if k in per and int(per[k]) == n)
    assert fmt == first, (fmt, per)


def test_a_load_with_the_named_format_holds_every_layer(runner_bin, model, case):
    """The gate R3.63 asks for: the setting the report names really loads whole,
    and the default cache at the same budget really does not."""
    pct, g, n, hint, _ = case
    fmt = hint.group(1)
    default_g, default_n = _load_layers(runner_bin, model, ["--reserve-vram", str(pct)])
    assert default_n == n and default_g == g and default_g < n
    named_g, named_n = _load_layers(runner_bin, model, ["--reserve-vram", str(pct), "--kv", fmt])
    assert (named_g, named_n) == (n, n)


def test_no_line_when_the_default_cache_holds_every_layer_or_the_split_is_set(runner_bin, model, case):
    pct, g, n, _, _ = case
    _, _, hint, out = _fit(runner_bin, model, ["--reserve-vram", "100"])
    assert "full offload" not in out, out                     # nothing is short at the whole card
    _, _, hint, out = _fit(runner_bin, model, ["--reserve-vram", str(pct), "--gpu-layers", str(max(1, g))])
    assert "full offload" not in out, out                     # the split is the user's


def test_autofit_context_respects_os_video_memory_budget(runner_bin, tmp_path):
    """R6.141: `-c 0 --reserve vram=P --gpu auto` sizes the automatic context
    from the smaller of driver free memory, the OS video-memory budget, and P%
    of total VRAM (through gpu_device_budget), not P% of total VRAM alone."""
    if not _cuda(runner_bin):
        pytest.skip("needs a CUDA device")
    path = tmp_path / "autofit-ctx.gguf"
    subprocess.run([sys.executable, ROOT / "scripts" / "make-test-model.py", "--layers", "8",
                    "--heads", "8:8", "--head-dim", "64", "--ctx", "16384", str(path)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)

    def pick_ctx(seam=None):
        env = {k: v for k, v in os.environ.items() if k != "RUNNER_TEST_GPU_OS_BUDGET"}
        if seam is not None:
            env["RUNNER_TEST_GPU_OS_BUDGET"] = seam
        p = subprocess.run([str(runner_bin), "-m", str(path), "--gpu", "auto", "-c", "0",
                            "--reserve", "vram=80", "-p", "hi", "-n", "1", "--temp", "0"],
                           cwd=ROOT, env=env, capture_output=True, text=True,
                           errors="replace", timeout=180)
        assert p.returncode == 0, p.stderr[-2000:]
        m = re.search(r"reservation: auto-fit context (\d+) \(train (\d+)\)", p.stderr)
        assert m, p.stderr[-2000:]
        return int(m.group(1)), int(m.group(2)), p.stderr

    base_ctx, train_ctx, _ = pick_ctx()
    assert train_ctx == 16384 and base_ctx == 16384, (base_ctx, train_ctx)

    # 320 MiB available (448 MiB budget, 128 MiB in use): below 80% of the card,
    # leaving ~50 MiB above the 256 MiB per-slot head + weights for f16 KV (~16 KiB/tok).
    usage = 128 << 20
    seam_mid = f"{(320 << 20) + usage},{usage}"
    mid_ctx, _, mid_err = pick_ctx(seam_mid)
    assert f"test seam: RUNNER_TEST_GPU_OS_BUDGET={seam_mid}" in mid_err, mid_err[-1000:]
    assert 512 <= mid_ctx < base_ctx, (mid_ctx, base_ctx, mid_err[-1000:])

    # Tighter OS budget (280 MiB available) shrinks the auto-fit context further.
    seam_tight = f"{(280 << 20) + usage},{usage}"
    tight_ctx, _, tight_err = pick_ctx(seam_tight)
    assert 512 <= tight_ctx < mid_ctx, (tight_ctx, mid_ctx, tight_err[-1000:])
